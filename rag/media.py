"""Local visual similarity and time-aligned evidence, without sending media off-host."""

import json
import math
import subprocess
from contextlib import contextmanager

import pymupdf

from . import pdf
from .config import Problem

PICTURES = {".png", ".jpg", ".jpeg"}


@contextmanager
def open_picture(path, ext):
    if path.stat().st_size > 32_000_000:
        raise Problem("单张图片不能超过 32 MB。")
    raw = path.read_bytes()
    magic = b"\x89PNG\r\n\x1a\n" if ext == ".png" else b"\xff\xd8\xff"
    if not raw.startswith(magic):
        raise Problem("图片内容与文件类型不匹配。")
    try:
        with pdf.PDF_LOCK, pymupdf.open(stream=raw, filetype=ext.lstrip(".")) as image:
            page = image[0]
            # Page dimensions are in points and depend on the image's DPI.
            # Bound actual decoded pixels before rasterizing at either size.
            info = page.get_image_info()[0]
            width, height = info["width"], info["height"]
            if page.rect.is_empty or min(width, height) <= 0 or width * height > 48_000_000:
                raise Problem("图片尺寸超出范围。")
            yield raw, page, max(width, height)
    except (RuntimeError, ValueError, IndexError, pymupdf.FileDataError):
        raise Problem("图片解码失败。") from None


def picture(path, ext):
    # An 8x8 colour grid captures coarse layout, not semantic similarity.
    with open_picture(path, ext) as (raw, page, _):
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(8 / page.rect.width, 8 / page.rect.height),
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        return raw, [channel for y in range(8) for x in range(8) for channel in pix.pixel(x, y)]


def picture_preview(path):
    # Render from the published copy, including for older caches and retained
    # documents. Only the authenticated original endpoint serves source bytes.
    with open_picture(path, path.suffix) as (_, page, longest):
        scale = min(longest, 2000) / max(page.rect.width, page.rect.height)
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=True).tobytes("png")


def similar(db, scope, version, body):
    source = f""" FROM knowledge_items i JOIN chunks c ON i.chunk_id=c.chunk_id
        JOIN documents d ON c.doc_id=d.doc_id JOIN folders f ON d.folder_id=f.id
        WHERE i.kind='visual' AND c.version=? AND {scope.sql} AND d.deleted_at IS NULL"""
    args = (version, *scope.params, body.similar_to)
    query = db.one("SELECT i.data" + source + " AND d.doc_id=? ORDER BY c.position LIMIT 1", args, True)
    target = json.loads(query["data"])
    rows = db.rows(
        "SELECT i.data,c.chunk_id" + source + " AND d.doc_id<>? ORDER BY c.chunk_id LIMIT 2001", args
    )
    scores = []
    for row in rows[:2000]:
        dist = sum(abs(x - y) for x, y in zip(target, json.loads(row["data"]), strict=True))
        scores.append((dist, row["chunk_id"]))
    matches = sorted(scores)[: body.top_k]
    return {
        "metric": "rgb_grid_8x8",
        "truncated": len(rows) > 2000,
        "matches": [
            {"chunk_id": key, "distance": round(dist / len(target), 2)} for dist, key in matches
        ],
    }, [key for _, key in matches]


def evidence(db, items):
    keys = [k for item in items for k in item["chunk_ids"]]
    if not keys:
        return
    rows = db.rows(
        """SELECT chunk_id,term,data FROM knowledge_items WHERE kind='media'
                AND chunk_id IN (SELECT value FROM json_each(?))""",
        (json.dumps(keys),),
    )
    media = {}
    for row in rows:
        media.setdefault(row["chunk_id"], []).append({"type": row["term"]} | json.loads(row["data"]))
    for item in items:
        item["media"] = [info for key in item["chunk_ids"] for info in media.get(key, [])][:32]


VIDEO = {".mp4", ".mov"}


def run_local(command, *, data=None):
    try:
        result = subprocess.run(command, input=data, capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Problem("本地媒体工具无法运行或超时，请检查 FFmpeg、Tesseract 和语言包。", 503) from exc
    if result.returncode:
        raise Problem("本地媒体解析失败，请检查源文件或 OCR 语言包。")
    return result.stdout


def image_blocks(raw, grid, name, language):
    from .blocks import block

    result = [block(f"![图片](assets/{name})", "image") | {"visual": grid}]
    if language:
        text = (
            run_local(["tesseract", "stdin", "stdout", "-l", language], data=raw)
            .decode("utf-8", "replace")
            .strip()
        )
        if text:
            result.append(block("OCR 识别文字：" + text))
    return result


def video_blocks(path, assets, language, job):
    """Seek into local MOV/MP4 only. Never let a playlist choose another media source."""
    from .blocks import block

    options = ["-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0"]
    probe = run_local(
        [
            "ffprobe",
            *options,
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration:stream=width,height",
            "-of",
            "json",
            str(path),
        ]
    )
    try:
        info = json.loads(probe)
        duration = float(info["format"]["duration"])
        stream = info["streams"][0]
        if not 0 < duration <= 86400 or stream["width"] * stream["height"] > 48_000_000:
            raise ValueError
    except (ValueError, IndexError, KeyError, TypeError):
        raise Problem("视频轨道、时长或分辨率无效。") from None
    count = min(12, max(1, math.ceil(duration / 5)))
    result = []
    for i in range(count):
        job("提取视频画面", i, count, path.name)
        at = duration * i / count
        raw = run_local(
            [
                "ffmpeg",
                "-nostdin",
                *options,
                "-ss",
                f"{at:.3f}",
                "-threads",
                "1",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-vf",
                "scale=w='min(1280,iw)':h=-2",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ]
        )
        if not raw:
            continue
        name = f"page-{i + 1}-1.png"
        frame = assets / name
        frame.write_bytes(raw)
        _, grid = picture(frame, ".png")
        seconds = round(at * 1000)
        stamp = f"{seconds // 3600000:02}:{seconds // 60000 % 60:02}:{seconds // 1000 % 60:02}.{seconds % 1000:03}"
        result.append(block("视频帧 " + stamp, level=2))
        result.extend(image_blocks(raw, grid, name, language))
    return result
