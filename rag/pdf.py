"""Built-in page triage and geometric reading order for born-digital PDFs."""

import base64
import itertools
import json
import math
import re
import threading
from collections import Counter, defaultdict

import pymupdf
import requests

from .blocks import block
from .config import Problem, atomic
from .pdf_tables import Line, finish_table, tables

# PyMuPDF does not support simultaneous calls from different threads.
PDF_LOCK = threading.RLock()
NO_TEXT = "无文字层"
# Newer PyMuPDF releases can reinterpret ruling lines with a neural layout
# engine, creating phantom columns around thick strokes. Use vector geometry.
if hasattr(pymupdf, "use_layout"):
    pymupdf.use_layout(False)


def render(page, width):
    if not 0 < page.rect.width or not 0 < page.rect.height:
        raise Problem("页面尺寸无效。")
    scale = width / page.rect.width
    if (
        not math.isfinite(scale)
        or scale * page.rect.height > 8000
        or width * scale * page.rect.height > 12_000_000
    ):
        raise Problem("页面过长，请选择较小的预览宽度。")
    return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, annots=False).tobytes(
        "png"
    )


def describe(png, cfg, local):
    image = "data:image/png;base64," + base64.b64encode(png).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": cfg.prompt or "描述图片中的信息。"},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        }
    ]
    if cfg.backend == "local":
        result = local.create_chat_completion(messages=messages, max_tokens=512)
    else:
        api = cfg.backend == "api"
        url = cfg.api_base_url if api else cfg.endpoint + "/v1"
        response = requests.post(
            url + "/chat/completions",
            headers={"Authorization": "Bearer " + cfg.api_key} if api else {},
            json={
                "model": cfg.api_model if api else "vision-model",
                "messages": messages,
                "max_tokens": 512,
            },
            timeout=180,
            allow_redirects=False,
        )
        response.raise_for_status()
        result = response.json()
    return result["choices"][0]["message"]["content"]


def join_lines(lines):
    text = ""
    for line in lines:
        if text.endswith("-") and re.match("[a-z]", line):
            text = text[:-1] + line
        elif not text or re.search(r"[\u3000-\u9fff]$", text) or re.match(r"[\u3000-\u9fff]", line):
            text += line
        else:
            text += " " + line
    return text


def ordered(items, width):
    # A spanning title/table divides the page into horizontal bands, then read columns.
    band = []

    def columns():
        left = [i for i in band if i[0][0] < width * 0.49]
        right = [i for i in band if i[0][0] >= width * 0.49]
        if left and right and max(i[0][2] for i in left) < min(i[0][0] for i in right):
            return left + right
        return band

    for item in sorted(items, key=lambda i: (round(i[0][1]), i[0][0])):
        box = item[0]
        if box[0] < width * 0.4 and box[2] > width * 0.6:
            yield from columns()
            band.clear()
            yield item
        else:
            band.append(item)
    yield from columns()


def usable(text):
    text = text.strip()
    return (
        bool(text) and sum(c == "\ufffd" or "\ue000" <= c <= "\uf8ff" for c in text) < len(text) * 0.1
    )


def normalize(text):
    # U+F0B7 and U+F0A7 are the Symbol and Wingdings bullets of office exports.
    return text.translate(
        {0xA0: " ", 0x200B: None, 0xAD: None, 0xF0B7: "•", 0xF0A7: "▪", 0x25E6: "•", 0x2023: "•"}
    )


def attach_bullets(lines):
    """A bullet glyph is often its own text line beside the item it belongs to."""
    result = []
    glyph = None
    for line in lines:
        if glyph:
            if abs(line.y - glyph.y) < 3 and 0 < line.x - glyph.box[2] < line.size * 4:
                line.bullet = True
            else:
                result.append(glyph)
            glyph = None
        if re.fullmatch("[•▪●]", line.text):
            glyph = line
        else:
            result.append(line)
    return result + ([glyph] if glyph else [])


def text_lines(raw, drawings):
    dots = [r for r in drawings if 1 < r.width < 6 and 1 < r.height < 6]
    for item in raw:
        for line in item.get("lines", []):
            spans = line["spans"]
            # Tabular text in a single PDF line may have a separate span on
            # either side of a column gutter. Split only across physical gaps.
            parts = []
            for span in spans:
                if not span["text"].strip() and not parts:
                    continue
                if parts and (
                    span["bbox"][0] - parts[-1]["bbox"][2] > span["size"] * 1.3
                    or not span["text"].strip()
                    and span["bbox"][2] - span["bbox"][0] > span["size"] * 0.55
                ):
                    yield make_line(parts, item["number"], dots)
                    parts = []
                    if not span["text"].strip():
                        continue
                parts.append(span)
            if parts:
                yield make_line(parts, item["number"], dots)


def make_line(spans, group, dots):
    box = pymupdf.Rect(spans[0]["bbox"])
    text = ""
    for span in spans:
        box.include_rect(span["bbox"])
        part = normalize(span["text"])
        if span["flags"] & 1 and part.strip() and re.fullmatch(r"\[?(?:\d+|[a-zA-Z])\]?", part.strip()):
            label = part.strip()
            if not label.startswith("["):
                label = "[" + label + "]"
            part = " " + label + " "
        text += part
    main = max(spans, key=lambda s: len(s["text"].strip()))
    bullet = any(
        2 < box.x0 - r.x1 < min(18, 2 * main["size"]) and box.y0 <= r.y0 <= box.y1 for r in dots
    )
    text = re.sub(r"^·(?=\s|$)", "•", text.strip())
    return Line(tuple(box), text, round(main["size"], 1), main["flags"], group, bullet)


def is_contents(lines, pages):
    # Dotted leaders may be emitted as one line, dozens of fragments in
    # reverse order, or a separate span between the title and page number.
    leaders = Counter()
    numbers = {}
    rows = set()
    for line in lines:
        y = round(line.y / 4)
        rows.add(y)
        leaders[y] += line.text.count(".") + 3 * line.text.count("…")
        if number := re.search(r"(\d{1,6})\s*$", line.text):
            numbers[y] = int(number[1])
    entries = [numbers[y] for y, n in leaders.items() if n >= 6 and y in numbers]
    # A price list or a table of measurements uses leaders too. Dropping real text is
    # worse than keeping a list of contents, so the numbers must be possible pages.
    return (
        len(entries) >= max(2, len(rows) * 0.4)
        and sum(n <= pages for n in entries) >= len(entries) * 0.8
    )


def squeeze(text):
    return re.sub(r"\s+", "", text).casefold()


def bookmark_lines(lines, bookmarks):
    matches = {}
    consumed = set()

    for level, title in bookmarks:
        expected = squeeze(title)
        for i, line in enumerate(lines):
            if i in consumed or not expected.startswith(squeeze(line.text)):
                continue
            part = ""
            for j in range(i, min(i + 6, len(lines))):
                part += squeeze(lines[j].text)
                if part == expected:
                    matches[i] = (level, title)
                    consumed.update(range(i + 1, j + 1))
                    break
                if not expected.startswith(part):
                    break
            if i in matches:
                break
        else:
            matches[-1 - len(matches)] = (level, title)
    return matches, consumed


def header_key(line, height):
    if line.box[3] < height * 0.055:
        return ("top", round(line.y), round(line.box[2]), line.size)
    if line.box[1] > height * 0.945:
        return ("bottom", round(line.y), round(line.x), line.size)
    return None


def running(line, key):
    """A running header keeps its words from page to page. Only its numbers change.

    Footnotes share the bottom margin, so "Table3" and "Table4" stay different there.
    """
    pattern = r"\d+" if key[0] == "top" else r"(?<![A-Za-z])\d+(?![A-Za-z])"
    return re.sub(pattern, "#", line.text)


def line_pitch(pages):
    """Distance between wrapped lines, per font size, learned from this document.

    Leading varies from 1.1 to 2 times the font size, so a fixed factor either
    glues paragraphs together or breaks every line into its own paragraph.
    """
    steps = defaultdict(Counter)
    for page in pages:
        for a, b in itertools.pairwise(page[0] if page else []):
            if a.size == b.size and abs(a.x - b.x) < 2 and 0 < b.y - a.y < a.size * 3:
                steps[a.size][round(b.y - a.y, 1)] += 1
    # Paragraph gaps can be frequent too. The smallest common step is the leading.
    return {
        size: min(step for step, n in found.items() if n >= max(found.values()) * 0.25)
        for size, found in steps.items()
        if found.total() >= 3
    }


def body_blocks(lines, images, bookmarks, levels, body, width, number, pitch):
    matches, consumed = bookmark_lines(lines, bookmarks)
    entries = []
    for i, (level, title) in matches.items():
        if i < 0:
            entries.append(((0, 0, width, 0), block(title, page=number, level=level)))
    # Reserve left-margin caption text for its figure. Flow the main column
    # independently even if the figure and its caption overlap several lines.
    for box, image in images:
        if box[2] < width * 0.45:
            caption = [
                (i, l)
                for i, l in enumerate(lines)
                if l.x >= box[0] - 32
                and l.box[2] < width * 0.45
                and 0 <= l.box[1] - box[3] < 110
                and l.size <= body
                and i not in consumed
            ]
            if caption:
                consumed.update(i for i, _ in caption)
                image["markdown"] += "\n\n" + join_lines([l.text for _, l in caption])
        entries.append((box, image))
    groups = []
    for i, line in enumerate(lines):
        if i in consumed:
            continue
        text = line.text
        level = 0
        if i in matches:
            level, text = matches[i]
        elif levels is not None:
            numbered = re.match(r"^(\d+(?:\.\d+)*)(?:[.)])?\s+[^\d]", text)
            if numbered and line.flags & 16:
                level = 1 + numbered[1].count(".")
            elif line.size in levels and len(text) < 180:
                level = levels[line.size]
            elif (
                line.flags & 16
                and line.size >= body
                and len(text) < 130
                and not text.endswith((":", "。", "."))
            ):
                level = min(6, 1 + sum(size > body * 1.38 for size in levels))
        if level:
            entries.append((line.box, block(text, page=number, level=level)))
            groups.clear()
            continue
        kind = "paragraph"
        if line.flags & 8:
            kind = "code"
        elif line.bullet or re.match(r"^(?:[•▪●]|\d+[.)]\s)", text):
            kind = "list"
            if line.bullet:
                text = "• " + text
        elif re.search(r"[∫∑√≈∂]|^\w\s*=\s*[-+\w(]", text) and len(text) < 150:
            kind = "formula"
            text = "$$" + text + "$$"
        if groups:
            last, item, count = groups[-1]
            same_column = abs(last.x - line.x) < max(16, line.size * 2)
            continuation = (
                same_column
                and 0 < line.y - last.y <= pitch.get(line.size, line.size * 1.5) * 1.2
                and line.size == last.size
                and (
                    kind == item["type"]
                    and kind in ("paragraph", "code")
                    or kind == "paragraph"
                    and item["type"] == "list"
                    and line.x > last.x - 3
                )
                # From the third line on, a shifted margin starts a new paragraph.
                # Earlier it is a first-line or a hanging indent.
                and (kind == "code" or count < 2 or abs(last.x - line.x) < line.size * 0.9)
            )
            if continuation:
                item["markdown"] = (
                    item["markdown"] + "\n" + text
                    if kind == "code"
                    else join_lines([item["markdown"], text])
                )
                groups[-1] = (line, item, count + 1)
                continue
        item = block(text, kind, number)
        entries.append((line.box, item))
        groups.append((line, item, 1))
    return entries


def char_count(text):
    return len("".join(normalize(text).split()))


def extract(path, assets, job):
    sizes = Counter()
    positions = Counter()
    repeated = Counter()
    pages = []
    zones = []
    toc = defaultdict(list)
    missing = []
    previous = None
    report = []
    with PDF_LOCK, pymupdf.open(path) as doc:
        bookmarks = doc.get_toc()
        for level, title, p in bookmarks:
            toc[p].append((level, normalize(title).strip()))
        for n, page in enumerate(doc, 1):
            job("解析 PDF", n - 1, len(doc), path.name)
            width, height = page.rect.width, page.rect.height
            raw = page.get_text("dict")["blocks"]
            drawings = [d["rect"] for d in page.get_drawings()]
            lines = attach_bullets([l for l in text_lines(raw, drawings) if l.text])
            count = char_count(page.get_text())
            audit = {"page": n, "raw": count, "removed": 0, "extracted": 0}
            report.append(audit)
            if is_contents(lines, len(doc)):
                audit.update(removed=count, reason="目录")
                pages.append(None)
                previous = None
                continue
            images = []
            has_scan = False
            for image in raw:
                if image["type"] != 1:
                    continue
                box = image["bbox"]
                if pymupdf.Rect(box).get_area() > width * height * 0.35:
                    has_scan = True
                if image["ext"] in ("jpg", "jpeg", "png", "webp") and len(image["image"]) < 32_000_000:
                    name = f"page-{n}-{image['number']}." + image["ext"]
                    (assets / name).write_bytes(image["image"])
                    images.append((box, block(f"![图](assets/{name})", "image", n)))
            entries, taken, previous, _ = tables(page, lines, drawings, previous)
            # Attribute text to its physical page before cross-page rows are combined.
            audit["extracted"] = sum(char_count(l.text) for l in lines if id(l) in taken)
            body = [line for line in lines if id(line) not in taken]
            for l in body:
                sizes[l.size] += len(l.text)
                if l.box[3] < height * 0.09 or l.box[1] > height * 0.91:
                    repeated[l.text] += 1
            zones.append({running(l, key) for l in body if (key := header_key(l, height))})
            positions.update({header_key(l, height) for l in body})
            pages.append((body, images, entries, width, height, has_scan))
    body = sizes.most_common(1)[0][0] if sizes else 12
    levels = sorted(
        {l.size for p in pages[1:] if p for l in p[0] if l.size >= body * 1.18}, reverse=True
    )
    if not levels:
        levels = sorted([size for size in sizes if size >= body * 1.18], reverse=True)
    levels = {size: min(6, i + 1) for i, size in enumerate(levels)}
    pitch = line_pitch(pages)
    titles = {squeeze(re.sub(r"^[\d.]+\s", "", normalize(title))) for _, title, _ in bookmarks}
    recurring = Counter(itertools.chain.from_iterable(zones))
    output = []
    for n, p in enumerate(pages, 1):
        audit = report[n - 1]
        if not p:
            # Preserve an explicit bookmark as a navigation anchor only.
            for level, title in toc[n]:
                output.append(block(title, page=n, level=level) | {"navigation_only": True})
            continue
        lines, images, entries, width, height, has_scan = p
        visible = []
        for l in lines:
            edge = l.box[3] < height * 0.09 or l.box[1] > height * 0.91
            key = header_key(l, height)
            page_number = re.fullmatch(
                r"[-–— ]*(?:第\s*|Page\s*)?\d+(?:\s*/\s*\d+|\s*页)?[-–— ]*", l.text, re.IGNORECASE
            )
            if (
                edge
                and l.size <= body
                and (
                    page_number
                    or repeated[l.text] >= max(2, len(pages) * 0.5)
                    or key
                    and positions[key] >= max(3, len(pages) * 0.35)
                    # Same place is not enough. A unique footnote sits there too.
                    and (
                        recurring[running(l, key)] > 1
                        or squeeze(l.text) in titles
                        or sum(other.text == l.text for other in lines) > 1
                    )
                    and l.size < body
                )
            ):
                audit["removed"] += char_count(l.text)
                continue
            visible.append(l)
        # A digital header or page number alone does not make a scan searchable.
        # A continued table may have all its text attached to the preceding page.
        if (
            (has_scan or visible)
            and not audit["extracted"]
            and not usable("".join(l.text for l in visible))
        ):
            missing.append(n)
            audit["reason"] = NO_TEXT
            visible = []
        style = None if bookmarks or (n == 1 and len(pages) > 1 and pages[1] is None) else levels
        entries.extend(body_blocks(visible, images, toc[n], style, body, width, n, pitch))
        for _, item in ordered(entries, width):
            if item["type"] == "table":
                finish_table(item)
            elif item["type"] != "image":
                audit["extracted"] += char_count(
                    item["markdown"].lstrip("#") if item["level"] else item["markdown"]
                )
            elif "\n\n" in item["markdown"]:
                audit["extracted"] += char_count(item["markdown"].split("\n\n", 1)[1])
            output.append(item)
    # Keep isolated covers and photo plates with a warning. A mostly unreadable book needs OCR.
    if missing and len(missing) * 2 >= sum(p is not None for p in pages):
        raise Problem(f"第 {missing[0]} 页为扫描件或文字损坏，请安装 MinerU 或先执行 OCR，再重新解析。")
    # The visible cover title is stronger evidence than stale file metadata.
    if pages and pages[0] and len(pages) > 1 and not toc[1]:
        title = " ".join(l.text for l in pages[0][0] if l.size >= body * 1.5 and len(l.text) < 150)
        if title and len(title) < 260 and output:
            output[0]["document_title"] = title
    atomic(assets.parent / "pages.json", json.dumps(report, ensure_ascii=False))
    return output
