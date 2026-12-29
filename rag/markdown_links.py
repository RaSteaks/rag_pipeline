"""Resolve local references at read time, leaving cached Markdown and indexed text intact."""

import html
import os
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit

from .access import FULL_READER
from .config import Problem

IMAGES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}
REFERENCE = re.compile(
    r"(?P<literal><!--.*?-->|(?P<ticks>\x60+)[^\x60]*?(?P=ticks))"
    r"|(?<!\\)(?P<image>!)?\[[^\]\n]*\]\(\s*(?P<url><[^>\n]+>|(?:[^()\n]|\([^()\n]*\))+?)"
    r"""(?:\s+["'][^"'\n]*["'])?\s*\)"""
    r"""|<(?P<tag>img|a)\s+(?:[^<>"']|"[^"]*"|'[^']*')*?(?<!\S)(?P<attr>src|href)"""
    r"""\s*=\s*(?P<value>"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE | re.DOTALL,
)
ANCHOR = re.compile(r"""<a\s+[^>]*?\b(?:id|name)\s*=\s*["']([^"']+)["']|\{#([^}]+)\}""", re.IGNORECASE)


def local(raw):
    try:
        url = urlsplit(html.unescape(raw))
    except ValueError:
        return None
    name = unquote(url.path).replace("\\", "/")
    if (
        url.scheme
        or url.netloc
        or not name
        or ":" in name
        or "\0" in name
        or PureWindowsPath(name).anchor
    ):
        return None
    return Path(unicodedata.normalize("NFC", name)), unquote(url.fragment)


def locations(doc, target):
    source = Path(doc["relative_path"])
    # MkDocs may serve foo.md at foo/, so ../imgs can mean a sibling of foo.md.
    for parent in (source.parent, source.with_suffix("")):
        rel = Path(os.path.normpath(parent / target))
        if not rel.anchor:
            yield rel


def image_path(doc, target):
    root = Path(doc["root"])
    for rel in locations(doc, target):
        if ".." in rel.parts:
            continue
        path = root / rel
        try:
            if path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path:
                return path
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def is_image(path):
    # An allowed suffix alone must not turn a renamed text file into a download.
    with path.open("rb") as stream:
        header = stream.read(4096)
    ext = path.suffix.lower()
    if ext == ".svg":
        return bool(re.search(rb"<svg(?:\s|/?>)", header, re.IGNORECASE))
    if ext == ".webp":
        return header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    if ext == ".avif":
        return header[4:8] == b"ftyp" and b"avif" in header[:40]
    return header.startswith(
        {
            ".png": b"\x89PNG\r\n\x1a\n",
            ".jpg": b"\xff\xd8\xff",
            ".jpeg": b"\xff\xd8\xff",
            ".gif": (b"GIF87a", b"GIF89a"),
            ".bmp": b"BM",
        }[ext]
    )


def anchors(db, doc_id):
    result = {}
    for row in db.rows(
        """SELECT s.section_id,s.title,b.markdown FROM sections s LEFT JOIN blocks b
           ON b.section_id=s.section_id AND b.type NOT IN ('code','formula') AND
           (instr(lower(b.markdown),'<a ') OR instr(b.markdown,'{#'))
           WHERE s.doc_id=? ORDER BY s.position,b.position""",
        (doc_id,),
    ):
        title = row["title"].casefold()
        result.setdefault(title, row["section_id"])
        slug = re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", title).strip())
        result.setdefault(slug, row["section_id"])
        for name, custom in ANCHOR.findall(row["markdown"] or ""):
            result[(name or custom).casefold()] = row["section_id"]
    return result


def references(block):
    if block["type"] in ("code", "formula"):
        return
    for index, match in enumerate(REFERENCE.finditer(block["markdown"])):
        if match["literal"]:
            continue
        image = bool(match["image"])
        if match["tag"]:
            image = match["tag"].lower() == "img"
            if image != (match["attr"].lower() == "src"):
                continue
        start, end = match.span("value" if match["value"] else "url")
        raw = block["markdown"][start:end]
        if raw.startswith(('"', "'", "<")):
            raw, start, end = raw[1:-1], start + 1, end - 1
        target = local(raw)
        if not target:
            continue
        path, anchor = target
        ext = path.suffix.lower()
        if image:
            if ext in IMAGES:
                yield start, end, path, anchor, f"{block['block_id']}-{index}{ext}"
        elif ext == ".md":
            yield start, end, path, anchor, None


def document_at(db, doc, path, *, reader=FULL_READER):
    folder = doc["folder_id"]
    if ".." in path.parts:
        # Cross-folder links may address another visible document, never
        # arbitrary local files. Only compare catalogue paths here.
        absolute = Path(os.path.normpath(Path(doc["root"]) / path))
        visible, params = reader.folders
        for row in db.rows(f"SELECT id,path FROM folders f WHERE {visible}", params):
            if absolute.is_relative_to(row["path"]):
                folder, path = row["id"], absolute.relative_to(row["path"])
                break
        else:
            return None
    where = "relative_path=?" + (" COLLATE NOCASE" if sys.platform == "win32" else "")
    return db.one(
        f"SELECT doc_id FROM documents WHERE folder_id=? AND format='md' AND {where}",
        (folder, str(path)),
    )


def rewrite(db, doc, blocks, *, reader=FULL_READER, prefix=""):
    @lru_cache(maxsize=128)
    def destination(path):
        return document_at(db, doc, path, reader=reader)

    @lru_cache(maxsize=32)
    def sections(doc_id):
        return anchors(db, doc_id)

    for block in blocks:
        text = block["markdown"]
        parts = []
        last = 0
        for start, end, path, anchor, name in references(block):
            if name:
                if not image_path(doc, path):
                    continue
                url = f"/api/v1/library/documents/{doc['doc_id']}/media/{name}"
            else:
                target = next((d for p in locations(doc, path) if (d := destination(p))), None)
                if not target:
                    continue
                url = "/read/" + target["doc_id"]
                if anchor and (section := sections(target["doc_id"]).get(anchor.casefold())):
                    url += "?section=" + section
            parts.extend((text[last:start], prefix + url))
            last = end
        if parts:
            block["markdown"] = "".join(parts) + text[last:]


def media(db, doc, name):
    # The URL identifies a reference in a published block, never a caller-supplied path.
    missing = Problem("图片不存在。", 404)
    match = re.fullmatch(r"([a-f0-9]{32})-\d+\.[a-z]+", name)
    if doc["format"] != "md" or not match:
        raise missing
    block = db.one(
        """SELECT b.block_id,b.type,b.markdown FROM blocks b JOIN sections s ON s.section_id=b.section_id
           WHERE s.doc_id=? AND b.block_id=?""",
        (doc["doc_id"], match[1]),
    )
    if block:
        for _, _, path, _, key in references(block):
            if key == name and (file := image_path(doc, path)):
                try:
                    if is_image(file):
                        return file, IMAGES[path.suffix.lower()]
                except OSError:
                    raise missing from None
    raise missing
