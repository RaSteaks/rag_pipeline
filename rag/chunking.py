"""Each slice keeps its block IDs and unprefixed body. There is no character overlap."""

import re
from itertools import islice

from . import native
from .config import Problem

VERSION = 5


def limits(embedding, reranker, target=None):
    maximum = embedding.profile["max_input_tokens"] if embedding else 0
    owner = "embedding"
    if reranker and maximum > reranker.profile["max_input_tokens"] - 256:
        maximum = reranker.profile["max_input_tokens"] - 256
        owner = "reranker"
    hard = max(0, int(maximum * 0.9))
    recommended = min(512, hard)
    return {
        "hard_max_tokens": hard,
        "target_tokens": target if target is not None else recommended,
        "min_tokens": min(16, hard),
        "recommended_tokens": recommended,
        "limited_by": owner,
    }


def preferred_cut(text, pos, end, table, linewise):
    if native.core:
        return native.core.cut(text, pos, end, table, linewise)
    pattern = r"\n" if table or linewise else r"[。！？!?\n]|\.\s|<br>"
    window = text[pos : pos + end]
    cut = max((m.end() for m in re.finditer(pattern, window)), default=0)
    if cut and (table or cut >= end // 3):
        return cut
    # Without a sentence boundary, avoid breaking inside a word where possible.
    space = max((m.end() for m in re.finditer(r"\s", window)), default=0)
    return space if space >= end // 2 else 0


def pieces(text, prefix, count, limit, table=False, suffix="", linewise=False):
    # Binary search ends on a Unicode scalar, then retokenize the exact slice.
    # Splitting tokenizer IDs directly can split a UTF-8 sequence in byte-level BPE.
    header = ""
    if table:
        first = "".join(text.splitlines(keepends=True)[:2])
        if len(first) < limit * 16 and count(prefix + first) <= limit // 2:
            header = first
    pos = 0
    while pos < len(text):
        repeat = header if pos and text[pos - 1] == "\n" and pos >= len(header) else ""
        low, high = 1, min(len(text) - pos, limit * 16)
        end = 0
        while low <= high:
            n = (low + high) // 2
            if count(prefix + repeat + text[pos : pos + n] + suffix) <= limit:
                end = n
                low = n + 1
            else:
                high = n - 1
        if not end:
            raise Problem("一个字符与标题已超过切片上限，请增大目标长度。")
        if pos + end < len(text):
            cut = preferred_cut(text, pos, end, table, linewise)
            if cut and cut < end and count(prefix + repeat + text[pos : pos + cut] + suffix) <= limit:
                end = cut
        yield repeat + text[pos : pos + end]
        pos += end


def rows(item):
    """Whether the block is a pipe table, whose rows can be repeated under their header."""
    if item["type"] != "table":
        return False
    lines = item["markdown"].removeprefix(item.get("caption", "")).lstrip().splitlines()
    return len(lines) > 2 and "-" in lines[1] and set(lines[1]) <= set("|:- \t")


def table_pieces(item, prefix, count, limit):
    # The first cell identifies a logical record (for example a version).
    # Repeat it, the column names and the caption on every continuation.
    caption = item.get("caption", "")
    lines = item["markdown"].removeprefix(caption).lstrip().splitlines(keepends=True)
    pages = item.get("row_pages") or [item["page"]] * len(lines)
    header = (caption + "\n\n" if caption else "") + "".join(lines[:2])
    if len(lines) <= 2 or count(prefix + header) > limit - 8:
        if pages[0] == pages[-1]:
            for part in pieces(item["markdown"], prefix, count, limit, True):
                yield part, item["page"]
            return
        # The header cannot be repeated, but rows on later pages still need their own page.
        for part in pieces(header, prefix, count, limit, True):
            yield part, item["page"]
        header = ""
    for i, line in enumerate(lines[2:], 1):
        page = pages[i]
        if len(line) < limit * 16 and count(prefix + header + line) <= limit:
            yield header + line, page
            continue
        key = re.match(r"^\|(?:\\\||[^|])*\|", line)
        label = key[0] if key else ""
        if count(prefix + header + label) > limit - 8:
            label = ""
        # If one cell dominates the row, keep its short sibling cells on
        # every piece (a long change description may have a short fix column).
        cells = re.split(r"(?<!\\)\|", line)
        longest = max(range(len(cells)), key=lambda j: len(cells[j]))
        left = "|".join(cells[:longest]) + "|"
        right = "|" + "|".join(cells[longest + 1 :])
        if longest > 1 and count(prefix + header + left + right) < limit // 2:
            for part in pieces(cells[longest], prefix + header + left, count, limit, suffix=right):
                yield header + left + part + right, page
        else:
            repeated = header + label
            for part in pieces(line[len(label) :], prefix + repeated, count, limit):
                yield repeated + part, page


def searchable(outline, book_context):
    """Keep the reader's original heading tree, including duplicate chapter H1s."""
    duplicate = False
    for section in outline:
        if book_context:
            if not section["parent_id"]:
                duplicate = (
                    section["level"] == 1
                    and not section["synthetic"]
                    and section["title"] == book_context[1]
                )
            path = section["path"][1:] if duplicate else section["path"]
            section = section | {"path": [*book_context, *path]}
        yield section


def section_prefix(section):
    return " / ".join(section["path"]) + "\n\n"


def prefetch(sections, count_many, lengths, limit, budget, reused):
    """Batch only inputs the sequential packer will actually inspect."""

    def measure(texts):
        batch = list(dict.fromkeys(t for t in texts if t not in lengths and len(t) <= limit * 16))
        if batch:
            lengths.update(zip(batch, count_many(batch), strict=True))

    while window := list(islice(sections, 32)):
        lengths.clear()
        pending = [
            (section_prefix(s), s) for s in window if not reused or s["section_id"] not in reused
        ]
        measure(prefix for prefix, _ in pending)
        first = []
        for prefix, section in pending:
            # Oversized headings and page-spanning tables use a different
            # prefix or split path. Leave them to the regular packer.
            if lengths.get(prefix, budget + 1) > budget:
                continue
            blocks = (b for b in section["blocks"] if b["markdown"] and not b.get("navigation_only"))
            head = next(blocks, None)
            if not head or head["type"] == "table" or len(head["markdown"]) > limit * 16:
                continue
            following = next(blocks, None) if head["type"] == "heading" else None
            first.append((prefix + head["markdown"], following))
        measure(text for text, _ in first)
        # The first block after a fitting heading is always tried with it.
        # Count this exact concatenation, never add the two token counts.
        measure(
            text + "\n\n" + block["markdown"]
            for text, block in first
            if block
            and block["type"] != "table"
            and lengths.get(text, limit + 1) <= limit
            and len(block["markdown"]) <= limit * 16
        )
        yield from window


def chunk(outline, count, limit, book_context=None, *, adaptive=True, reused=None, count_many=None):
    chunks = []
    budget = limit - 8 if book_context else limit // 2
    sections = searchable(outline, book_context)
    lengths = {}
    if count_many:
        sections = prefetch(sections, count_many, lengths, limit, budget, reused)

    def length(text):
        return lengths[text] if text in lengths else count(text)

    def fits(text):
        # Do not send a multi-megabyte paragraph to /tokenize in one request.
        return len(text) <= limit * 16 and length(text) <= limit

    def emit(section, prefix, body, ids, page):
        text = prefix + body
        chunks.append(
            {
                "index": len(chunks),
                "tokens": length(text),
                "page_start": page,
                "path": section["path"],
                "section_id": section["section_id"],
                "block_ids": ids,
                "text": text,
                "body": body,
            }
        )

    for section in sections:
        if reused and section["section_id"] in reused:
            for item in reused[section["section_id"]]:
                chunks.append(item | {"index": len(chunks), "path": section["path"]})
            continue
        prefix = section_prefix(section)
        if len(prefix) > limit * 16 or length(prefix) > budget:
            # Long headings remain in the body. Prefer keeping the book and
            # chapter, which may exist only in the external table of contents.
            prefix = " / ".join(book_context) + "\n\n" if book_context else ""
            if prefix and (len(prefix) > limit * 16 or length(prefix) > budget):
                prefix = ""
        body = ""
        ids = []
        page = None
        previous = None
        for b in section["blocks"]:
            text = b["markdown"]
            if not text or b.get("navigation_only"):
                continue
            # Preserve self-contained code, tables and step lists. A heading
            # travels with its first block. Prose can stop at a natural break
            # before the hard limit without splitting a fitting paragraph.
            kind = b["type"]
            structured = ("code", "table", "list", "formula")
            if (
                adaptive
                and body
                and previous != "heading"
                and (
                    (kind != previous and (kind in structured or previous in structured))
                    or kind in ("table", "code")
                    or (kind == "paragraph" and length(prefix + body) >= limit * 0.75)
                )
            ):
                emit(section, prefix, body, ids, page)
                body = ""
                ids = []
            previous = kind
            # Keep a hit on a later page addressable even when the merged table fits in one chunk.
            pages = b.get("row_pages")
            if rows(b) and (pages and pages[0] != pages[-1] or not fits(prefix + text)):
                if body:
                    emit(section, prefix, body, ids, page)
                for part, number in table_pieces(b, prefix, length, limit):
                    emit(section, prefix, part, [b["block_id"]], number)
                body = ""
                ids = []
                continue
            combined = body + "\n\n" + text if body else text
            if fits(prefix + combined):
                if not ids:
                    page = b["page"]
                ids.append(b["block_id"])
                body = combined
                continue
            if body:
                emit(section, prefix, body, ids, page)
            ids = [b["block_id"]]
            page = b["page"]
            if fits(prefix + text):
                body = text
                continue
            for body in pieces(
                text,
                prefix,
                length,
                limit,
                kind == "table",
                linewise=adaptive and kind in ("code", "list"),
            ):
                emit(section, prefix, body, ids, page)
            body = ""
            ids = []
        if body:
            emit(section, prefix, body, ids, page)
    return chunks
