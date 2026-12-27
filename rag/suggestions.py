"""Optional folder suggestions from a short sample, without publishing any chunks."""

import json
import re
import zipfile
import zlib
from collections import defaultdict
from html import unescape
from pathlib import Path

import pymupdf

from .blocks import decode
from .config import Problem
from .graph import ALIKE
from .pdf import PDF_LOCK
from .upload_files import WordArchive


def sample(path, ext):
    if ext == ".pdf":
        # Another document may hold the lock until it is fully parsed. The caller
        # has claimed this upload, so waiting would also block saving it.
        if not PDF_LOCK.acquire(timeout=2):
            raise Problem("正在解析其他 PDF，暂时不能推荐，请手动选择文件夹。")
        try:
            with pymupdf.open(path, filetype="pdf") as book:
                return "\n".join(book[i].get_text()[:4096] for i in range(min(3, len(book))))
        finally:
            PDF_LOCK.release()
    if ext == ".docx":
        # python-docx would unpack the entire document, including embedded media.
        with WordArchive(path) as file, zipfile.ZipFile(file) as book:
            with book.open("word/document.xml") as body:
                xml = body.read(65536).decode("utf-8", "ignore")
            return " ".join(
                unescape(t) for t in re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", xml, re.DOTALL)
            )
    with path.open("rb") as file:
        raw = file.read(16384)
        # A cut through the last UTF-8 character must not make the whole
        # sample look like legacy text to the encoding detector.
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data":
                text = raw.decode("utf-8-sig", "ignore")
            else:
                text = decode(raw, ext in (".htm", ".html"))
    if ext in (".htm", ".html"):
        return unescape(re.sub("<[^>]+>", " ", text))
    return text


def suggest(service, upload_id):
    import numpy as np

    def unavailable(reason):
        return {"folder_id": None, "similar": [], "reason": reason}

    # Release the staged file before talking to the model. Administrators
    # can still cancel or confirm manually while a slow suggestion is running.
    with service.uploads.claim(upload_id) as (row, path):
        active = service.db.active()
        model = service.models.use("embedding")
        if (
            not active
            or not model
            or not service.models.alive(model)
            or json.loads(active["spec"])["model_id"] != model.spec["model_id"]
        ):
            return unavailable("向量模型或索引不可用，请手动选择文件夹。")
        ext = Path(row["name"]).suffix.lower()
        try:
            text = " ".join(sample(path, ext).split())
        except Problem as exc:
            return unavailable(str(exc))
        except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile, zlib.error):
            return unavailable("读取文件开头失败，请手动选择文件夹。")
    if not text:
        return unavailable("未能从文件开头提取文字，请手动选择。")
    folders = service.uploads.options()["folders"]
    targets = {f["id"]: f["name"] for f in folders if f["writable"] and ext in f["file_types"]}
    graph = service.graph
    with graph.lock:
        with service.db.lock:
            if service.db.version() != active["version"]:
                return unavailable("向量索引已切换，请稍后重试。")
            rows = graph.nodes()
        references = [d for d in rows if d["folder_id"] in targets and d["status"] == "ready"]
        # Missing vectors can bias the comparison toward whichever folder was
        # read first. A confirmed blank, unlike a failed read, is safe to skip.
        if not graph.load(rows, active["version"], 1.0) or any(
            d["doc_id"] not in graph.vectors for d in references
        ):
            return unavailable("正在读取文档向量，请稍后重试或手动选择。")
        docs = [d for d in references if graph.vectors[d["doc_id"]][1] is not None]
        vectors = [graph.vectors[d["doc_id"]][1] for d in docs]
    if len(docs) < 2:
        return unavailable("可选文件夹内的参考文档不足，请手动选择。")
    try:
        # At most three small inputs in one model call. Byte lengths bound the
        # tokenizer input without a separate request for every split point.
        prefix = json.loads(active["spec"]).get("document_prefix", "")
        width = min(1024, model.profile["max_input_tokens"] - len(prefix.encode()) - 4)
        if width < 4:
            return unavailable("可用上下文不足，请手动选择文件夹。")
        raw = text.encode()
        pieces = []
        while raw and len(pieces) < 3:
            piece = raw[:width].decode("utf-8", "ignore")
            pieces.append(prefix + piece)
            raw = raw[len(piece.encode()) :]
        if model is not service.models.use("embedding"):
            return unavailable("向量模型已切换，请稍后重试。")
        query = np.asarray(model.embed(pieces), dtype="float32").mean(0)
        if model is not service.models.use("embedding") or service.db.version() != active["version"]:
            return unavailable("向量索引已切换，请稍后重试。")
    except (
        Problem,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
    ):
        return unavailable("无法计算文件相似度，请手动选择文件夹。")

    groups = defaultdict(list)
    for i, d in enumerate(docs):
        groups[d["folder_id"]].append(i)
    # Each folder contributes equally to the common direction. Give a close
    # match in a mixed folder credit, without counting every document as a vote.
    matrix = np.stack(vectors)
    center = np.mean([matrix[indices].mean(0) for indices in groups.values()], axis=0)
    matrix -= center
    query = query / max(float(np.linalg.norm(query)), 1e-9) - center
    scores = (matrix @ query) / (
        np.maximum(np.linalg.norm(matrix, axis=1), 1e-4) * max(float(np.linalg.norm(query)), 1e-4)
    )
    ranking = []
    for key, indices in groups.items():
        top = np.sort(scores[indices])[-3:]
        ranking.append((0.65 * top[-1] + 0.35 * top.mean(), key))
    ranking.sort(reverse=True)
    similar = []
    for i in np.argsort(-scores)[:3]:
        d = docs[i]
        if scores[i] >= ALIKE:
            similar.append(
                {
                    "doc_id": d["doc_id"],
                    "title": d["title"],
                    "folder": {"id": d["folder_id"], "name": targets[d["folder_id"]]},
                    "score": round(float(scores[i]), 3),
                }
            )
    best, folder_id = ranking[0]
    # The administrator confirms every suggestion, so a modest lead is enough.
    if best < ALIKE or len(ranking) > 1 and best - ranking[1][0] < 0.05:
        return {"folder_id": None, "similar": similar, "reason": "没有明显更相似的文件夹，请手动选择。"}
    return {"folder_id": folder_id, "similar": similar, "reason": None}
