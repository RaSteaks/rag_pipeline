import hashlib
import json
import zipfile

import pymupdf
import requests

from . import media, mineru, pdf
from .blocks import block, other, sections
from .catalog import encode
from .config import Problem, atomic
from .jobs import Cancelled
from .llama import digest

PARSER_VERSION = 9


def notes(data, cache):
    """What a successful parse could not turn into searchable text."""

    def pages(name, keep):
        file = data / "parsed" / cache / name
        found = [p for p in json.loads(file.read_text("utf-8")) if keep(p)] if file.is_file() else []
        return [p["page"] if isinstance(p, dict) else p for p in found]

    def shown(numbers):
        return "、".join(map(str, numbers[:8])) + (" 等" if len(numbers) > 8 else "")

    result = []
    if empty := pages("pages.json", lambda p: p.get("reason") == pdf.NO_TEXT):
        result.append(
            f"第 {shown(empty)} 页没有文字层，共 {len(empty)} 页未进入索引。安装 MinerU 后重新解析可识别。"
        )
    if failed := pages("undescribed.json", bool):
        result.append(
            f"第 {shown(failed)} 页的图像描述失败，共 {len(failed)} 页。检查视觉模型后重新解析可补全。"
        )
    return "".join(result) or None


def content_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        while buf := file.read(1024 * 1024):
            h.update(buf)
    return h.hexdigest()


def cache_key(content, engine, vision):
    return digest([content, engine, PARSER_VERSION, vision.model_dump() if vision.enabled else None])


def describe_pages(path, blocks, todo, vision, job):
    """Add image descriptions page by page. One bad page must not cost the others."""
    failed = []
    local = None
    for i, n in enumerate(todo):
        job("生成图像描述", i, len(todo), path.name)
        try:
            if vision.backend == "local" and local is None:
                from llama_cpp import Llama

                local = Llama(model_path=vision.model_path, n_ctx=2048, verbose=False)
            with pdf.PDF_LOCK, pymupdf.open(path) as doc:
                page = doc[n - 1]
                png = pdf.render(page, min(2000, int(page.rect.width * vision.dpi / 72)))
            if text := pdf.describe(png, vision, local):
                blocks.append(block("图像描述：" + text, page=n))
        except (
            Problem,
            ImportError,
            RuntimeError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            requests.RequestException,
        ):
            failed.append(n)
            if failed[-3:] == todo[max(0, i - 2) : i + 1] and len(failed) >= 3:
                # The model is down. Waiting for a timeout on every page helps nobody.
                failed.extend(todo[i + 1 :])
                break
    if failed:
        job.db.log(
            f"{path.name} 有 {len(failed)} 页图像描述失败，请检查视觉模型。已保留文档文字。", "WARNING"
        )
    blocks.sort(key=lambda b: b["page"])
    return failed


def parse_file(path, settings, job, force=False, *, reserve=None):
    """Returns the content hash, cache key, engine, page count and outline."""
    cfg = settings.cfg
    data = settings.data
    content = content_hash(path)
    fmt = path.suffix.lower()
    vision = cfg.image_description
    engine = fmt[1:]
    if fmt == ".pdf":
        engine = cfg.pdf_engine
        if engine == "auto":
            engine = "mineru" if mineru.available(data) else "pymupdf"

    def prepare(engine):
        mode = engine
        if fmt in media.PICTURES or fmt in media.VIDEO:
            mode = f"{engine}:visual-1:{cfg.media_ocr_language}"
        key = cache_key(content, mode, vision)
        if reserve:
            reserve(key)
        root = data / "parsed" / key
        assets = root / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        return key, root, assets, root / "blocks.json"

    key, root, assets, cache = prepare(engine)
    pages = None
    blocks = []
    todo = None
    if not force and cache.exists():
        result = json.loads(cache.read_text("utf-8"))
        engine, pages, blocks = result["engine"], result["pages"], result["blocks"]
        pending = root / "undescribed.json"
        todo = json.loads(pending.read_text("utf-8")) if pending.is_file() else []
        if not todo or not vision.enabled:
            return content, key, engine, pages, sections(blocks, pages)
    elif fmt in media.VIDEO:
        blocks = media.video_blocks(path, assets, cfg.media_ocr_language, job)
    elif fmt in media.PICTURES:
        raw, visual = media.picture(path, fmt)
        name = f"page-1-1{fmt}"
        (assets / name).write_bytes(raw)
        blocks = media.image_blocks(raw, visual, name, cfg.media_ocr_language)
        blocks.append(block("独立图片"))
    elif fmt != ".pdf":
        blocks = list(other(path))
    else:
        with pdf.PDF_LOCK, pymupdf.open(path) as doc:
            pages = len(doc)
        if engine == "mineru":
            try:
                blocks = mineru.convert(data, path, pages, assets, job, cfg.download_proxy)
                if not any(b["type"] != "image" and pdf.usable(b["markdown"]) for b in blocks):
                    raise Problem("无有效文字。")
            except Cancelled:
                raise
            except (Problem, OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
                engine = "pymupdf"
                key, root, assets, cache = prepare(engine)
                job.db.log("MinerU 解析失败，已改用 PyMuPDF。请检查引擎安装与模型下载。", "WARNING")
        if engine == "pymupdf":
            blocks = pdf.extract(path, assets, job)
        if vision.enabled:
            todo = list(range(1, min(pages, vision.max_pages_per_pdf) + 1))
    failed = describe_pages(path, blocks, todo, vision, job) if todo else []
    if not any(b["type"] != "image" and b["markdown"].strip() for b in blocks):
        raise Problem("未检测到可用文字，请检查文件或安装 MinerU 执行 OCR。")
    # The cache is addressed by content. Never file a newer file under an older hash.
    if content_hash(path) != content:
        raise Problem("文件仍在写入，稍后将自动重试。")
    atomic(root / "document.md", "\n\n".join(b["markdown"] for b in blocks))
    atomic(root / "undescribed.json", encode(failed))
    atomic(cache, encode({"engine": engine, "pages": pages, "blocks": blocks}))
    return content, key, engine, pages, sections(blocks, pages)
