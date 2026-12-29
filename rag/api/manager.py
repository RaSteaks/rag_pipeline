import os
import platform
import string
import time
from pathlib import Path
from typing import Literal

import pymupdf
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .. import __version__, book_views, dependencies, mineru, placement
from ..config import Folder, Problem, Scheduling, validate_endpoint
from ..events import events
from ..jobs import present
from ..models import external
from ..suggestions import suggest
from .account import Verify
from .library import Limit, Offset, documents

Role = Literal["embedding", "reranker"]
Strategy = Literal["keep_search", "save_memory"]
MANAGER = "/api/v1/manager"


class JobIDs(BaseModel, extra="forbid"):
    ids: list[str] = Field(min_length=1, max_length=100)


class Runtime(BaseModel):
    directories: list[str] = []
    llama_server_path: str = ""


class Options(BaseModel):
    n_ctx: int = Field(2048, ge=64, le=131072)
    parallel: int = Field(1, ge=1, le=32)
    n_gpu_layers: int = Field(-1, ge=-1, le=1000)
    n_cpu_moe: int = Field(0, ge=-1, le=1000)
    gpu_device: str | None = Field(None, pattern=f"^{placement.DEVICE_ID}$")
    gpu_reserve_mb: int | None = Field(None, ge=0, le=65536)


class Selection(BaseModel):
    role: Role
    model_id: str
    options: Options = Options()
    strategy: Strategy = "keep_search"


class External(BaseModel):
    role: Role
    endpoint: str = Field(min_length=1)
    model: str = Field(min_length=1, max_length=256)
    _validate = field_validator("endpoint")(validate_endpoint)


class Target(BaseModel):
    target_tokens: int | None = Field(None, ge=1)


class Build(Target):
    strategy: Strategy = "keep_search"


class Preview(Target):
    doc_id: str
    limit: int = Field(20, ge=1, le=100)


class PatchFolder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    path: str | None = None
    enabled: bool | None = None
    guest_access: bool | None = None
    recursive: bool | None = None
    auto_index: bool | None = None
    weight: float | None = None
    file_types: list[str] | None = None
    book_mode: Literal["auto", "book", "files"] | None = None


class BookTitle(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: str | None = Field(min_length=1)


class SaveUpload(BaseModel):
    folder_id: str
    name: str | None = None


class Engine(BaseModel):
    engine: Literal["auto", "mineru", "pymupdf"]


class Apply(Verify):
    expected_commit: str = Field(pattern="^[0-9a-f]{40,64}$")
    checked_at: float | None = None


class Shutdown(BaseModel):
    force: bool = False


def filesystem(path):
    if not path:
        roots = (
            [Path(f"{c}:/") for c in string.ascii_uppercase if Path(f"{c}:/").is_dir()]
            if os.name == "nt"
            else [Path("/"), Path.home()]
        )
        dirs = roots
        parent = None
    else:
        p = Path(path)
        if (
            not p.is_absolute()
            or ".." in p.parts
            or "\x00" in path
            or p.is_symlink()
            or p.resolve() != p
        ):
            raise Problem("请选择有效的绝对目录路径。")
        try:
            dirs = sorted(
                [d for d in p.iterdir() if d.is_dir() and not d.is_symlink() and d.resolve() == d],
                key=lambda d: d.name.lower(),
            )
        except OSError:
            raise Problem("无法读取目录，请检查路径和权限。", 403) from None
        parent = str(p.parent) if p.parent != p else None
    return {
        "path": path or None,
        "parent": parent,
        "entries": [
            {"name": d.name or str(d), "path": str(d), "readable": os.access(d, os.R_OK)} for d in dirs
        ],
    }


def alerts(db, states, legacy):
    """Current problems only. The log page keeps the history."""
    items = []

    def add(level, code, message, section):
        items.append({"level": level, "code": code, "message": message, "section": section})

    for role, name in (("embedding", "Embedding"), ("reranker", "Reranker")):
        if states[role]["state"] == "failed":
            add("error", "model_failed", f"{name} 模型不可用。{states[role]['error'] or ''}", "models")
    for row in db.rows("SELECT name FROM folders WHERE enabled AND status='offline' ORDER BY name"):
        add("warning", "folder_offline", f"文件夹“{row['name']}”无法访问，已保留原有索引。", "folders")
    if states["candidate"]:
        add(
            "warning",
            "index_outdated",
            "新的 Embedding 模型已就绪，重建索引后才能使用语义搜索。",
            "models",
        )
    if n := db.count("documents", "status='failed'"):
        add("error", "files_failed", f"{n} 份文件处理失败。", "files?status=failed")
    if n := db.count("documents", "status='deleted'"):
        add(
            "info",
            "files_deleted",
            f"{n} 份文件的源文件已删除，索引到期后会自动清理。",
            "files?status=deleted",
        )
    if legacy:
        add("info", "legacy_index", f"发现 {len(legacy)} 处旧版索引文件，新版不再使用。", "indexes")
    return items


def router(s):
    api = APIRouter(prefix=MANAGER)
    db = s.db
    settings = s.settings
    models = s.models
    submit = s.jobs.submit

    @api.post("/graph/arrange")
    def arrange():
        return s.graph.arrange()

    @api.get("/uploads")
    def uploads():
        return s.uploads.options()

    @api.post("/uploads", status_code=201)
    async def upload(request: Request, name: str):
        return await s.uploads.receive(request, name)

    @api.get("/uploads/{id}/suggestion")
    def suggestion(id: str):
        return suggest(s, id)

    @api.post("/uploads/{id}/save", status_code=201)
    def save_upload(id: str, body: SaveUpload):
        return s.uploads.save(id, body.folder_id, body.name)

    @api.delete("/uploads/{id}")
    def discard_upload(id: str):
        return s.uploads.discard(id)

    @api.get("/overview")
    def overview():
        active = db.active()
        building = db.one(
            "SELECT job_id FROM jobs WHERE state='running' AND kind IN ('index_build','index_activate')"
        )
        states = {role: models.state(role) for role in ("embedding", "reranker")}
        waiting = "candidate" in models.clients and states["embedding"]["state"] == "not_selected"
        return {
            "service": {
                "version": __version__,
                "commit": s.update["commit"],
                "branch": s.update["branch"],
                "started_at": s.started,
                "supervised": bool(s.nonce),
                "platform": platform.system(),
            },
            "models": states,
            "index": {
                "active_version": active["version"] if active else None,
                "documents": db.count("documents", "folder_id IS NOT NULL"),
                "chunks": db.count("chunks", "version=?", (db.version(),)),
                "building_job_id": building["job_id"] if building else None,
            },
            "jobs": {
                state: db.count("jobs", "state=?", (state,))
                for state in ("running", "queued", "failed")
            },
            "watcher": {
                "running": s.watch.running,
                "folders": db.count("folders", "enabled AND auto_index"),
                "activity": s.watch.activity,
            },
            "update": {
                k: s.update[k] for k in ("target", "target_commit", "ahead", "behind", "checked_at")
            },
            "alerts": alerts(
                db, states | {"candidate": waiting and bool(active)}, s.legacy.result["items"]
            ),
        }

    @api.get("/agent-calls")
    def agent_calls(
        agent_id: str | None = None, task_id: str | None = None, limit: Limit = 50, offset: Offset = 0
    ):
        return s.auth.usage.page(agent_id, task_id, limit, offset)

    @api.get("/retrieval")
    def retrieval():
        return models.inference.stats(models.clients)

    @api.get("/models")
    def list_models():
        return models.describe()

    @api.get("/models/placement")
    def preview_placement(
        model_id: str | None = None,
        gpu_device: str | None = Query(None, pattern=f"^{placement.DEVICE_ID}$"),
        gpu_reserve_mb: int = Query(placement.DEFAULT_RESERVE_MB, ge=0, le=65536),
        n_cpu_moe: int = Query(0, ge=-1, le=1000),
    ):
        return models.placement(model_id, gpu_device, gpu_reserve_mb, n_cpu_moe)

    @api.put("/models/settings")
    def model_settings(body: Runtime):
        cfg = settings.save(
            models=settings.cfg.models.model_dump() | body.model_dump(exclude_unset=True)
        )
        return cfg.models.model_dump(include={"directories", "llama_server_path"})

    @api.post("/models/select", status_code=202)
    def select(body: Selection):
        spec = models.select(body.role, body.model_id, body.options.model_dump(exclude_unset=True))
        return submit("model_load", "加载模型", spec=spec, strategy=body.strategy)

    @api.post("/models/external", status_code=202)
    def select_external(body: External):
        return submit("model_load", "连接外部模型", spec=external(body.role, body.endpoint, body.model))

    @api.post("/models/reranker/disable")
    def disable():
        models.drop("reranker")
        return models.state("reranker")

    @api.delete("/models/candidate")
    def cancel_candidate():
        models.drop("candidate")
        return {"status": "ok"}

    @api.post("/models/{role}/restart", status_code=202)
    def restart_model(role: Role):
        db.one("SELECT 1 FROM profiles WHERE role=?", (role,), True)
        return submit("model_load", "重启模型", slot=role)

    @api.get("/chunk-plan")
    def plan(target_tokens: int | None = Query(None, gt=0)):
        return s.index.plan(target_tokens)

    @api.post("/chunk-preview")
    def preview(body: Preview):
        target = s.index.target(body.target_tokens)
        model = models.for_build()
        if not model:
            raise Problem("向量模型暂不可用。", 503)
        doc = s.watch.document(body.doc_id)
        s.index.check_embedding(doc["folder_id"])
        chunks = s.index.split(doc, s.index.outline(body.doc_id), model, target)
        return {
            "total": len(chunks),
            "items": [
                {k: c[k] for k in ("index", "tokens", "page_start", "path", "text")}
                for c in chunks[: body.limit]
            ],
        }

    @api.get("/indexes")
    def indexes():
        return {
            "items": db.rows("""SELECT v.version,v.state,v.model_name,v.dimension,v.target_tokens,
           count(DISTINCT d.doc_id) documents,count(c.version) chunks,NULL size_bytes,v.created_at,v.activated_at
           FROM versions v LEFT JOIN chunks c ON c.version=v.version
           LEFT JOIN documents d ON d.doc_id=c.doc_id AND d.folder_id IS NOT NULL
           GROUP BY v.version ORDER BY created_at DESC""")
        }

    @api.post("/indexes/build", status_code=202)
    def build(body: Build):
        return submit(
            "index_build", "构建索引", target=s.index.target(body.target_tokens), strategy=body.strategy
        )

    @api.get("/indexes/legacy")
    def legacy_indexes():
        return s.legacy.result

    @api.post("/indexes/legacy/check")
    def check_legacy_indexes():
        return s.legacy.check()

    @api.post("/indexes/{version}/activate", status_code=202)
    def activate(version: str):
        s.index.check_embedding()
        return submit("index_activate", "切换索引", version=version)

    @api.delete("/indexes/{version}")
    def delete(version: str):
        s.index.delete(version)
        return {"status": "ok"}

    @api.get("/folders")
    def folders(limit: Limit = 100, offset: Offset = 0):
        rows = s.watch.folders()
        return {"items": rows[offset : offset + limit], "total": len(rows)}

    @api.post("/folders")
    def add(body: Folder):
        return s.watch.change(
            None, body.model_dump(include=set(Folder.model_fields)), s.folders_changed
        )

    @api.patch("/folders/{id}")
    def patch(id: str, body: PatchFolder):
        return s.watch.change(id, body.model_dump(exclude_none=True), s.folders_changed)

    @api.delete("/folders/{id}")
    def remove(id: str):
        return s.watch.change(id, None, s.folders_changed)

    @api.post("/folders/{id}/scan", status_code=202)
    def scan(id: str):
        return submit("scan", "扫描文件夹", folder_id=id)

    @api.post("/scan", status_code=202)
    def scan_all():
        return submit("scan", "检查全部文件夹")

    @api.get("/fs")
    def fs(path: str = ""):
        return filesystem(path)

    @api.get("/files")
    def files(
        folder: str | None = None,
        status: str | None = None,
        book: str | None = None,
        q: str = "",
        limit: Limit = 50,
        offset: Offset = 0,
    ):
        return documents(
            db, folder, q, limit=limit, offset=offset, manager=True, status=status, book=book
        )

    @api.patch("/books/{book_id}")
    def rename_book(book_id: str, body: BookTitle):
        def rename(conn):
            conn.execute(
                """UPDATE books SET title=coalesce(?,auto_title),custom_title=?,updated_at=?
                   WHERE book_id=?""",
                (body.title, body.title, time.time(), book_id),
            )

        with s.watch.edit:
            current = db.one("SELECT * FROM books WHERE book_id=?", (book_id,), True)
            if current["custom_title"] != body.title:
                submit("book", "更新书名", prepare=rename, book_id=book_id, force=False)
            return book_views.detail(db, book_id, manager=True)

    @api.post("/books/{book_id}/reparse", status_code=202)
    def reparse_book(book_id: str):
        db.one("SELECT 1 FROM books WHERE book_id=?", (book_id,), True)
        return submit("book", "重新解析整本书", book_id=book_id, force=True)

    @api.post("/files/{doc_id}/{action}", status_code=202)
    def ingest(doc_id: str, action: Literal["retry", "reparse"]):
        return submit("ingest", "处理文件", id=doc_id, force=action == "reparse")

    @api.delete("/files/{doc_id}")
    def purge(doc_id: str):
        with s.watch.edit:
            if not s.watch.document(doc_id)["deleted_at"]:
                raise Problem("只能清理已删除的文件。", 409)
            s.index.purge(doc_id)
        return {"status": "ok"}

    @api.get("/scheduler")
    def scheduler():
        return s.scheduler.snapshot()

    @api.put("/scheduler")
    def configure_scheduler(body: Scheduling):
        return s.scheduler.configure(body)

    @api.post("/scheduler/{key}/cancel")
    def cancel_query(key: str):
        return s.scheduler.cancel(key)

    @api.get("/jobs")
    def jobs(state: str | None = None, limit: Limit = 50, offset: Offset = 0):
        where = "(? IS NULL OR state=?)"
        rows = db.rows(
            f"SELECT * FROM jobs WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (state, state, limit, offset),
        )
        return {"items": list(map(present, rows)), "total": db.count("jobs", where, (state, state))}

    @api.post("/jobs/batch")
    def jobs_batch(body: JobIDs):
        ids = list(dict.fromkeys(body.ids))
        marks = ",".join("?" * len(ids))
        rows = db.rows(f"SELECT * FROM jobs WHERE job_id IN ({marks})", ids)
        by_id = {row["job_id"]: present(row) for row in rows}
        return {"items": [by_id[key] for key in ids if key in by_id], "total": len(rows)}

    @api.get("/jobs/events")
    def job_events(
        request: Request,
        state: str | None = None,
        limit: Limit = 50,
        offset: Offset = 0,
        ids: str | None = None,
    ):
        if ids is not None:
            selected = JobIDs(ids=ids.split(","))
            return events(request, s, db.jobs_changed, lambda: jobs_batch(selected), terminal=True)
        return events(request, s, db.jobs_changed, lambda: jobs(state, limit, offset))

    @api.get("/jobs/{id}")
    def job(id: str):
        return present(db.one("SELECT * FROM jobs WHERE job_id=?", (id,), True))

    @api.post("/jobs/{id}/cancel")
    def cancel(id: str):
        return s.jobs.cancel(id)

    @api.post("/jobs/{id}/retry", status_code=202)
    def retry(id: str):
        return s.jobs.retry(id)

    @api.post("/dependencies/check")
    def check_dependencies():
        return dependencies.check(s)

    @api.get("/pdf")
    def engines():
        installed = mineru.available(settings.data)
        return {
            "engine": settings.cfg.pdf_engine,
            "items": [
                {
                    "id": "pymupdf",
                    "name": "PyMuPDF",
                    "installed": True,
                    "version": pymupdf.VersionBind,
                    "note": "内置，适合文字版 PDF。",
                },
                {
                    "id": "mineru",
                    "name": "MinerU",
                    "installed": installed,
                    # The installation pin is not evidence of the actual executable's version.
                    "version": None,
                    "note": "独立环境，首次解析需要下载模型，适合扫描件、表格与公式。",
                },
            ],
        }

    @api.put("/pdf")
    def engine(body: Engine):
        settings.save(pdf_engine=body.engine)
        return engines()

    @api.post("/pdf/engines/mineru/install", status_code=202)
    def install():
        return submit("engine_install", "安装 MinerU")

    @api.get("/update")
    def status():
        return s.update_status()

    @api.post("/update/fetch")
    @api.post("/update/check")
    def fetch():
        return s.check_update()

    @api.post("/update/pull", status_code=202)
    @api.post("/update/apply", status_code=202)
    def pull(body: Apply, request: Request):
        s.auth.verify(request, body.password)
        return s.request("apply", body.expected_commit, checked_at=body.checked_at)

    @api.post("/service/restart")
    def restart():
        return s.request("restart")

    @api.post("/service/shutdown")
    def shutdown(body: Shutdown | None = None):
        return s.request("shutdown", force=bool(body and body.force))

    return api
