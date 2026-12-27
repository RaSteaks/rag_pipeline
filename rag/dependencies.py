"""On-demand manager checks. Never parse a library file or submit an inference request."""

import json
import os
import re
import subprocess
import tempfile
import time
from importlib.util import find_spec
from pathlib import Path
from zipfile import BadZipFile

import bs4
import docx
import pymupdf
import requests
from docx.opc.exceptions import OpcError

from . import mineru, pdf
from .config import Problem, Settings
from .jobs import Progress
from .parsing import parse_file


def item(key, state, detail, version=None):
    return {"id": key, "state": state, "detail": detail, "version": version}


def check(service):
    cfg = service.settings.cfg
    data = service.settings.data
    job = Progress(service.db)
    items = [
        document(data, job, "pdf", pymupdf.VersionBind),
        *mineru_checks(data, cfg.pdf_engine),
        vision_check(cfg.image_description),
        document(data, job, "docx", docx.__version__),
        document(data, job, "html", bs4.__version__),
    ]
    return {"checked_at": time.time(), "pdf_engine": cfg.pdf_engine, "items": items}


def document(data, job, fmt, version):
    # An ongoing book import can hold this lock for minutes. Do not queue diagnostics behind it.
    if fmt == "pdf" and not pdf.PDF_LOCK.acquire(timeout=1):
        return item(fmt, "warning", "PDF 引擎正忙，请等当前文件处理完再检测。", version)
    try:
        with tempfile.TemporaryDirectory(dir=data) as tmp:
            # A fresh configuration isolates the cache and keeps MinerU and vision services off.
            settings = Settings(Path(tmp) / "config.yaml")
            path = Path(tmp) / f"sample.{fmt}"
            marker = "Document conversion check"
            if fmt == "pdf":
                with pymupdf.open() as doc:
                    doc.new_page().insert_text((72, 144), marker)
                    doc.save(path)
            elif fmt == "docx":
                word = docx.Document()
                word.add_heading(marker, level=1)
                word.save(path)
            else:
                path.write_text(f"<h1>{marker}</h1>", encoding="utf-8")
            _, key, _, _, _ = parse_file(path, settings, job)
            output = settings.data / "parsed" / key / "document.md"
            expected = marker if fmt == "pdf" else "# " + marker
            if expected not in output.read_text("utf-8").splitlines():
                return item(fmt, "failed", "生成的 Markdown 与样本不符，请检查解析依赖。", version)
    except OSError:
        return item(fmt, "failed", "无法读写测试文件，请检查数据目录权限和磁盘空间。", version)
    except (
        Problem,
        RuntimeError,
        ValueError,
        ImportError,
        OpcError,
        BadZipFile,
        pymupdf.mupdf.FzErrorBase,
    ) as exc:
        # A parser failure must not hide the other results or expose raw library errors.
        return item(fmt, "failed", f"样本转换失败（{type(exc).__name__}），请检查解析依赖。", version)
    finally:
        if fmt == "pdf":
            pdf.PDF_LOCK.release()
    detail = (
        "已提取样本文字并写入 Markdown。" if fmt == "pdf" else "已将样本标题转为 Markdown 一级标题。"
    )
    return item(fmt, "ready", detail, version)


def mineru_checks(data, engine):
    program = mineru.program(data)
    try:
        installed = program.is_file()
    except OSError:
        return [item("mineru", "failed", "无法访问 MinerU 独立环境，请检查目录权限。")]
    if not installed:
        detail = mineru.install_requirement() or "可在“设置 → PDF 解析”安装 MinerU，用于识别扫描件。"
        state = "failed" if engine == "mineru" else "missing"
        return [item("mineru", state, "未找到 MinerU。" + detail)]

    def run(*args, timeout=5):
        return subprocess.run(
            [str(program), *args],
            env=mineru.environment(data)
            | {"MINERU_MODEL_SOURCE": "local", "MINERU_UPDATE_CHECK_ENABLED": "false"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        )

    try:
        info = json.loads(run("version", "--json").stdout)
        version = info.get("mineru_version") if isinstance(info, dict) else None
        if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+[\w.-]{0,24}", version):
            raise ValueError
        help_text = run("parse", "--help").stdout
        if not all(flag in help_text for flag in (b"--pages", b"--format", b"--tier", b"--ocr-mode")):
            raise ValueError
    except subprocess.TimeoutExpired:
        return [item("mineru", "failed", "启动超时，请检查独立环境后重试。")]
    except (OSError, ValueError, subprocess.CalledProcessError):
        return [item("mineru", "failed", "无法验证解析命令，请检查独立环境、执行权限和安装版本。")]

    cli = item("mineru", "ready", "解析命令可以启动，支持所需参数。未执行 OCR。", version)
    if version != mineru.VERSION:
        cli = item("mineru", "warning", f"解析命令可以启动，项目适配版本为 {mineru.VERSION}。", version)
    # Flash loads resources on demand. The CLI can check the full basic bundle, not a Flash subset.
    try:
        run("models", "verify", "--tier", "basic", timeout=15)
        models = item("mineru_models", "ready", "基础模型包校验通过，包含 OCR 和版面识别资源。")
    except subprocess.TimeoutExpired:
        models = item("mineru_models", "warning", "模型校验超时，请稍后重试。")
    except (OSError, subprocess.CalledProcessError):
        models = item(
            "mineru_models", "warning", "基础模型包未通过校验。首次识别时可能需要联网下载缺少的文件。"
        )
    return [cli, models]


def vision_check(cfg):
    if not cfg.enabled:
        return item(
            "vision", "disabled", "按页生成图像说明，可在配置文件中开启。不影响文字提取或 OCR。"
        )
    if cfg.backend == "local":
        if find_spec("llama_cpp") is None:
            return item("vision", "failed", "请在服务的 Python 环境中安装 llama-cpp-python。")
        try:
            path = Path(cfg.model_path)
            readable = path.is_file() and os.access(path, os.R_OK) and path.stat().st_size > 0
        except OSError:
            readable = False
        if not readable:
            return item("vision", "failed", "本地模型文件不可读，请检查 image_description.model_path。")
        return item("vision", "configured", "已找到 llama-cpp-python 和本地模型文件，未加载模型。")

    if cfg.backend == "api":
        if not cfg.api_base_url or not cfg.api_model.strip() or not cfg.api_key.strip():
            return item("vision", "failed", "请检查图像描述的 API 地址、模型名和密钥。")
        return item("vision", "configured", "在线 API 配置完整，未向外部服务发送请求。")

    if not cfg.endpoint:
        return item("vision", "failed", "请填写 image_description.endpoint。")
    try:
        # Query only the model list. Some compatible servers implement chat but omit this route.
        with requests.get(
            cfg.endpoint + "/v1/models", timeout=3, allow_redirects=False, stream=True
        ) as response:
            if response.status_code != 200:
                state = "warning" if response.status_code in (404, 405) else "failed"
                return item(
                    "vision",
                    state,
                    f"无法获取模型列表（HTTP {response.status_code}），请检查视觉服务。",
                )
            # A misconfigured endpoint may serve a download instead of a short JSON list.
            body = bytearray()
            for chunk in response.iter_content(16384):
                body.extend(chunk)
                if len(body) > 1024 * 1024:
                    return item("vision", "warning", "模型列表超过 1 MiB，请检查视觉服务地址。")
            result = json.loads(body)
    except requests.Timeout:
        return item("vision", "failed", "视觉服务响应超时，请检查网络和服务状态。")
    except (requests.RequestException, ValueError, RecursionError):
        return item("vision", "failed", "无法读取视觉服务的模型列表，请检查服务地址和响应格式。")
    models = result.get("data") if isinstance(result, dict) else None
    if not isinstance(models, list) or not any(
        isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip() for m in models
    ):
        return item("vision", "warning", "视觉服务没有返回可用的模型列表，请检查模型是否已加载。")
    return item("vision", "ready", "视觉服务已返回模型列表，未测试图像推理。")
