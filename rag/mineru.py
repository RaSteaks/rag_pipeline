"""Local MinerU 4.x ZIP export. Never extract vendor-supplied paths."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

from .blocks import block, html
from .config import Problem
from .proxy import download_environment

VERSION = "4.4.6"


def program(data, name="mineru-kit"):
    return (
        data
        / "mineru"
        / ("Scripts" if os.name == "nt" else "bin")
        / (name + (".exe" if os.name == "nt" else ""))
    )


def available(data):
    """Fast check for engine selection. Only the manager diagnostic launches the CLI to verify it."""
    path = program(data)
    return os.path.isfile(path) and os.access(path, os.X_OK)


def environment(data, proxy_mode=None):
    # Offline diagnostics use the same cache paths without looking up network settings.
    env = download_environment(proxy_mode) if proxy_mode else os.environ
    return env | {
        "MINERU_HOME": str(data / "mineru-home"),
        "HF_HOME": str(data / "hf"),
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
    }


def run(data, args, job, proxy_mode=None):
    with (data / "mineru.log").open("ab") as log:
        child = subprocess.Popen(
            args,
            env=environment(data, proxy_mode),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            while child.poll() is None:
                job.check()
                time.sleep(0.25)
            if child.returncode:
                raise Problem("MinerU 运行失败，请检查磁盘空间、模型下载和 MinerU 日志。")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def install_requirement():
    if not (3, 11) <= sys.version_info[:2] < (3, 15):
        return "MinerU 需要 Python 3.11–3.14，请使用 Python 3.12 启动服务后重试。"


def install(data, job, proxy_mode="auto"):
    if requirement := install_requirement():
        raise Problem(requirement)
    job("创建独立环境")
    run(data, [sys.executable, "-m", "venv", str(data / "mineru")], job)
    job("安装 MinerU")
    python = str(program(data, "python"))
    uv = shutil.which("uv")
    command = [uv, "pip", "install", "--python", python] if uv else [python, "-m", "pip", "install"]
    run(data, [*command, f"mineru=={VERSION}"], job, proxy_mode)
    run(data, [str(program(data)), "parse", "--help"], job)
    return {"version": VERSION}


def convert(data, path, pages, assets, job, proxy_mode="auto"):
    blocks = []
    headers = {}
    for start in range(1, pages + 1, 32):
        job("MinerU 解析", start - 1, pages, path.name)
        with tempfile.TemporaryDirectory(dir=data) as tmp:
            out = Path(tmp) / "book.zip"
            end = min(start + 31, pages)
            run(
                data,
                [
                    str(program(data)),
                    "parse",
                    str(path),
                    "--pages",
                    f"{start}-{end}",
                    "--format",
                    "zip",
                    "--tier",
                    "flash",
                    "--ocr-mode",
                    "auto",
                    "-o",
                    str(out),
                ],
                job,
                proxy_mode,
            )
            with zipfile.ZipFile(out) as archive:
                content = json.loads(archive.read("structured_content.json"))
                if [p["page_idx"] for p in content["pages"]] != list(range(start - 1, end)):
                    raise Problem("MinerU 返回的页码不完整。")
                # Structured Content omits running headers. MinerU can also
                # classify chapter titles there, so retain non-repeating headings
                # from the lossless middle format, once per original page.
                middle = json.loads(archive.read("middle_json.json"))
                for page in middle["pages"]:
                    n = page["page_idx"] + 1
                    headers[n] = [
                        "".join(
                            span.get("content", "")
                            for span in item["content"]
                            if span["type"] == "text"
                        ).strip()
                        for item in page["blocks"]
                        if item["type"] == "header"
                    ]
                for page in content["pages"]:
                    n = page["page_idx"] + 1
                    for item in page["blocks"]:
                        kind = item["type"]
                        text = item.get("content", "")
                        if not isinstance(text, str):
                            raise Problem("MinerU 输出格式已变化，请检查版本。")
                        if kind in ("page_number", "header", "footer") or text.strip() == str(n):
                            continue
                        level = (
                            item.get("level", 1)
                            if kind in ("paragraph_title", "title", "doc_title")
                            else 0
                        )
                        if kind in ("interline_equation", "equation", "formula"):
                            kind = "formula"
                            if not text.startswith("$$"):
                                text = "$$" + text + "$$"
                        if kind not in ("table", "code", "formula", "list", "quote"):
                            kind = "paragraph"
                        if kind == "table" and "<table" in text:
                            text = "\n\n".join(b["markdown"] for b in html(text))
                        source = item.get("image_source")
                        if source and (not text or item["type"] == "image"):
                            suffix = Path(source).suffix.lower()
                            if (
                                suffix in (".png", ".webp", ".jpeg", ".jpg")
                                and archive.getinfo(source).file_size < 32_000_000
                            ):
                                name = f"page-{n}-{len(blocks)}{suffix}"
                                (assets / name).write_bytes(archive.read(source))
                                blocks.append(block(f"![图](assets/{name})", "image", n))
                        for caption in item.get("captions", []):
                            blocks.append(block(caption["content"], page=n))
                        if text:
                            blocks.append(block(text, kind, n, level))
                        for footnote in item.get("footnotes", []):
                            blocks.append(block(footnote["content"], page=n))
    counts = Counter(title for titles in headers.values() for title in titles)
    recovered = []
    for n, titles in headers.items():
        for title in titles:
            if (
                counts[title] != 1
                or not title
                or re.fullmatch(r"(?:Page\s*)?\d+", title, re.IGNORECASE)
            ):
                continue
            if any(b["page"] == n and b["markdown"].lstrip("# ") == title for b in blocks):
                continue
            recovered.append(block(title, page=n, level=1))
    return sorted(recovered + blocks, key=lambda b: b["page"])
