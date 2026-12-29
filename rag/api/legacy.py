import time

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from ..config import Problem
from ..jobs import Cancelled
from ..retrieval import search


class LegacySearch(BaseModel):
    """Existing callers may send any length and number. The request size is limited anyway."""

    query: str
    top_k: int | None = None
    folder_id: str | None = None
    debug: bool = False
    allow_degrade: bool = True


class Sync(BaseModel):
    source_name: str | None = None
    rebuild: bool = False


class Shutdown(BaseModel):
    wait_for_indexing: bool = True
    timeout_seconds: int = Field(300, ge=0, le=3600)
    force: bool = False
    reason: str | None = "update"


def router(s):
    api = APIRouter()

    @api.post("/search")
    async def query(body: LegacySearch, request: Request):
        def execute(work):
            data = search(
                s,
                body.query,
                min(1000, max(1, body.top_k or s.settings.cfg.retrieval.final_top_k)),
                body.folder_id,
                legacy=True,
                debug=body.debug,
                call=work,
            )
            data["results"] = data.pop("items")
            return data

        return await s.scheduler.run(request, body, execute, cost=15, cacheable=False)

    @api.post("/sync")
    def sync(body: Sync | None = None):
        body = body or Sync()
        if s.stopping:
            return {"status": "shutting_down", "message": "正在关闭服务。"}
        if not s.watch.lock.acquire(False):
            return {"status": "busy", "message": "正在同步。", "mode": s.watch.sync_state["mode"]}
        try:
            return s.watch.scan(
                s.models.progress(),
                source_name=body.source_name,
                rebuild=body.rebuild,
            )
        except Cancelled:
            return {"status": "shutting_down", "message": "正在关闭服务。"}
        except Problem as exc:
            return {"status": "error", "message": str(exc)}
        finally:
            s.watch.lock.release()

    @api.get("/stats")
    def stats():
        cfg = s.settings.cfg
        return {
            "total_chunks": s.db.count("chunks", "version=?", (s.db.version(),)),
            "knowledge_sources": [
                f.model_dump(include={"name", "path", "enabled"}) for f in cfg.knowledge_sources
            ],
            "indexed_files": s.db.count("documents", "revision IS NOT NULL"),
            "reranker_enabled": cfg.reranker.enabled,
        }

    @api.get("/status")
    def status():
        cfg = s.settings.cfg
        counts = stats()
        active = s.db.active()
        sources = [
            f.model_dump(include={"name", "path", "enabled", "recursive", "weight", "file_types"})
            for f in cfg.knowledge_sources
        ]
        result = {
            "api": {"status": "online", "uptime_seconds": round(time.time() - s.started, 1)},
            "indexes": {
                "chroma_chunks": s.db.count(
                    "chunks", "version=? AND revision<>'deferred'", (active["version"],)
                )
                if active
                else 0,
                "indexed_files": counts["indexed_files"],
                "bm25_ready": bool(counts["total_chunks"]),
                "bm25_docs": counts["total_chunks"],
            },
            "watcher": {
                "enabled": cfg.watchdog.enabled,
                "running": s.watch.running,
                "debounce_seconds": cfg.watchdog.debounce_seconds,
            },
            "image_indexing": {
                "enabled": cfg.image_description.enabled,
                "pending_jobs": 0,
                "active_jobs": 0,
            },
            "config": {
                "source_count": len(sources),
                "enabled_source_count": sum(r["enabled"] for r in sources),
                "sources": sources,
            },
            "sync": s.watch.sync_state,
            "last_sync": s.watch.last or {"at": None, "result": None},
            "shutdown": {"requested": s.stopping, "started_at": s.shutdown_at, "reason": s.reason},
        }
        for role in ("embedding", "reranker"):
            client = s.models.clients.get(role)
            if getattr(cfg, role).enabled:
                probe = client.ping() if client else {"status": "offline"}
            else:
                probe = {"status": "disabled"}
            result[role] = {
                "http_status": None,
                "latency_ms": None,
                "endpoint": client.endpoint if client else getattr(cfg, role).endpoint,
                "error": s.models.state(role)["error"],
            } | probe
        until = s.models.circuit["until"]
        result["reranker"]["circuit"] = {
            "open": until > time.time(),
            "open_until": until if until > time.time() else None,
            "failure_count": s.models.circuit["failures"],
        }
        return result

    @api.post("/shutdown")
    def shutdown(body: Shutdown | None = None):
        body = body or Shutdown()
        deadline = time.monotonic() + body.timeout_seconds
        while (
            (s.jobs.live or s.watch.sync_state["running"])
            and body.wait_for_indexing
            and not body.force
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        busy = bool(s.jobs.live or s.watch.sync_state["running"])
        state = {
            "busy": busy,
            "sync": s.watch.sync_state,
            "image_indexing": {"pending_jobs": 0, "active_jobs": 0},
        }
        if busy and not body.force:
            return {"status": "busy", "message": "索引任务正在运行，请稍后再试。", "indexing": state}
        s.request("shutdown", force=body.force, reason=body.reason)
        return {
            "status": "shutting_down",
            "reason": body.reason,
            "force": body.force,
            "indexing": state,
        }

    return api
