"""Parsing produces ordered, source-preserving Markdown blocks before indexing."""

import csv
import io
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString
from bs4.dammit import EncodingDetector
from bs4.element import PreformattedString
from docx import Document
from docx.table import Table

from .catalog import uid


def decode(raw, markup=False):
    """Older Chinese documents are often GBK. Never reject a file for its encoding."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", "replace")
    declared = EncodingDetector.find_declared_encoding(raw, is_html=True) if markup else None
    for encoding in ("utf-8-sig", declared, "gb18030"):
        try:
            if encoding:
                return raw.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("cp1252", "replace")


def block(markdown, kind="paragraph", page=None, level=0):
    if level:
        kind = "heading"
        markdown = "#" * level + " " + markdown
    return {"type": kind, "markdown": markdown, "page": page, "level": level}


def table(rows):
    if not rows:
        return ""
    width = max(map(len, rows))

    def line(row):
        cells = [(text or "").replace("\n", "<br>").replace("|", "\\|") for text in row]
        return "| " + " | ".join(cells + [""] * (width - len(cells))) + " |"

    return "\n".join([line(rows[0]), line(["---"] * width), *map(line, rows[1:])])


PICTURE = re.compile(r"\s*(?:!\[[^\]]*\]\([^)]*\)\s*)+")


def markdown(text):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)", line)
        if heading:
            yield block(heading[2], level=len(heading[1]))
            continue
        start = i - 1
        fence = re.match(r"(`{3,})[^`]*$|(~{3,})", line)
        if fence:
            # Only a run at least as long as the opening one closes the block.
            kind = "code"
            marker = fence[1] or fence[2]
            closing = re.compile(marker + marker[0] + "*")
            while i < len(lines):
                i += 1
                if closing.fullmatch(lines[i - 1].strip()):
                    break
        elif line.startswith("$$"):
            kind = "formula"
            if len(line.strip()) == 2 or not line.rstrip().endswith("$$"):
                while i < len(lines):
                    i += 1
                    if lines[i - 1].strip().endswith("$$"):
                        break
        elif PICTURE.fullmatch(line):
            kind = "image"
        else:
            kind = "paragraph"
            if "|" in line and i < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[i]):
                kind = "table"
            elif re.match(r"^\s*(?:[-+*]|\d+\.)\s+", line):
                kind = "list"
            elif line.startswith(">"):
                kind = "quote"
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r"^(?:#{1,6}\s|```|~~~|\$\$)", lines[i])
            ):
                i += 1
        yield block("\n".join(lines[start:i]), kind)


def html(text):
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup.select("script,style,head,noscript"):
        tag.decompose()

    def walk(node):
        if isinstance(node, PreformattedString):
            return  # Comments, declarations and processing instructions.
        if isinstance(node, NavigableString):
            if node.strip():
                yield block(str(node).strip())
            return
        tag = node.name
        if tag == "table":
            yield block(
                table(
                    [
                        [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
                        for row in node.find_all("tr")
                    ]
                ),
                "table",
            )
        elif re.fullmatch("h[1-6]", tag):
            yield block(node.get_text(" ", strip=True), level=int(tag[1]))
        elif tag in ("p", "li", "pre", "blockquote") and not node.find("table"):
            kind = {"li": "list", "pre": "code", "blockquote": "quote"}.get(tag, "paragraph")
            yield block(node.get_text(), "code" if tag == "pre" else kind)
        else:
            for child in node.children:
                yield from walk(child)

    yield from walk(soup.body or soup)


def other(path: Path):
    ext = path.suffix.lower()
    if ext == ".docx":
        for item in Document(path).iter_inner_content():
            if isinstance(item, Table):
                yield block(table([[c.text for c in row.cells] for row in item.rows]), "table")
            elif item.text.strip():
                title = re.match(r"(?:heading|标题)\s*(\d+)", item.style.name, re.IGNORECASE)
                yield block(item.text, level=int(title[1]) if title else 0)
        return
    text = decode(path.read_bytes(), ext in (".htm", ".html"))
    if ext == ".csv":
        yield block(table(list(csv.reader(io.StringIO(text)))), "table")
    elif ext in (".srt", ".vtt"):
        for cue in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
            lines = cue.strip().splitlines()
            for i, line in enumerate(lines):
                if "-->" in line and i + 1 < len(lines):
                    yield block(line, level=2)
                    yield block(line + "\n" + "\n".join(lines[i + 1 :]))
                    break
    elif ext in (".htm", ".html"):
        yield from html(text)
    elif ext == ".ipynb":
        for cell in json.loads(text)["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                yield from markdown(source)
            else:
                yield block(source, "code")
    elif ext in (".py", ".json", ".yaml", ".yml"):
        yield block(text, "code")
    elif ext == ".md":
        yield from markdown(text)
    else:
        for para in re.split(r"\n\s*\n", text):
            if para.strip():
                yield block(para)


def sections(blocks, pages=None):
    outline = []
    parents = []
    has_heading = any(b["level"] for b in blocks)
    group = None
    for b in blocks:
        page = b["page"]
        part = (page - 1) // 10 if page else 0
        if b["level"] or not outline or (not has_heading and part != group):
            level = b["level"] or 1
            synthetic = not b["level"]
            title = b["markdown"].lstrip("#").strip()
            if page:
                title = re.sub(r"\s+\[(?:\d+|[a-z])\]$", "", title)
            if synthetic:
                title = "开头" if has_heading else "正文"
                if page and not has_heading:
                    title = f"第 {part * 10 + 1}–{min((part + 1) * 10, pages)} 页"
            while parents and parents[-1]["level"] >= level:
                parents.pop()
            s = {
                "section_id": uid(),
                "title": title,
                "level": level,
                "synthetic": synthetic,
                "parent_id": parents[-1]["section_id"] if parents else None,
                "path": [p["title"] for p in parents] + [title],
                "page_start": page,
                "page_end": page,
                "blocks": [],
            }
            if not synthetic:
                parents.append(s)
            outline.append(s)
            group = part
        end = max(b.get("row_pages") or [page]) if page else None
        for parent in parents:
            parent["page_end"] = end
        outline[-1]["page_end"] = end
        outline[-1]["blocks"].append(b | {"block_id": uid()})
    return outline
