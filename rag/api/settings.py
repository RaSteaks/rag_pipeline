from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from ..config import AccessMode, Problem, Retrieval, dump, parse, redact
from ..proxy import ProxyMode
from .library import Limit, Offset

BASE = "/api/v1/manager"


class AccessPatch(BaseModel):
    mode: AccessMode | None = None
    public_read: bool | None = None
    guest_folders: list[str] | None = None
    trusted_proxies: list[str] | None = None
    proxy_url: str | None = None


class SettingsPatch(BaseModel):
    access: AccessPatch = AccessPatch()
    download_proxy: ProxyMode | None = None
    port: int | None = Field(None, ge=1, le=65535)
    deleted_retention_days: int | None = Field(None, ge=1, le=3650)
    retrieval: Retrieval = Retrieval()
    password: str = ""


class Text(BaseModel):
    yaml_text: str
    # The value read together with the text. Without it another change may be lost.
    version: str


class LegacyText(BaseModel):
    yaml_text: str
    version: str | None = None


class Source(BaseModel):
    name: str
    path: str


class Quick(BaseModel):
    embedding_model: str | None = None
    reranker_model: str | None = None
    knowledge_sources: list[Source] = []


def router(s):
    api = APIRouter()
    settings = s.settings
    db = s.db

    @api.get(BASE + "/settings")
    def read(request: Request):
        with s.watch.edit, settings.lock:
            cfg = settings.cfg
            access = cfg.access.model_dump(include={"mode", "public_read", "trusted_proxies"})
            if cfg.access.proxy_url:
                access["proxy_url"] = cfg.access.proxy_url
            access["guest_folders"] = [
                row["id"] for row in db.rows("SELECT id FROM folders WHERE guest_access ORDER BY name")
            ]
        client = request.state.connection
        return {
            "access": access,
            "connection": {
                "peer": request.client.host if request.client else None,
                "trusted": client.trusted,
                "forwarded": client.forwarded,
                "url": client.origin + client.prefix,
            },
            "port": cfg.server.port,
            "download_proxy": cfg.download_proxy,
            "deleted_retention_days": cfg.deleted_retention_days,
            "retrieval": cfg.retrieval.model_dump(include=set(Retrieval.model_fields)),
            "restart_required": cfg.server.port != settings.port
            or cfg.access.mode != settings.mode
            or s.models.outdated(),
        }

    @api.patch(BASE + "/settings")
    def patch(body: SettingsPatch, request: Request):
        with s.watch.edit, settings.lock:
            cfg = settings.cfg
            selected = body.access.guest_folders
            if selected is not None:
                ids = {row["path"]: row["id"] for row in db.rows("SELECT id,path FROM folders")}
                selected = set(selected)
                if selected.difference(ids.values()):
                    raise Problem("所选文件夹不存在，请刷新后重试。")
            if (
                body.access.mode in ("public", "proxy")
                and cfg.access.mode != body.access.mode
                or body.access.public_read
                and not cfg.access.public_read
            ):
                s.auth.verify(request, body.password)
            supplied = body.retrieval.model_dump(exclude_unset=True)
            changes = {
                "access": cfg.access.model_dump()
                | body.access.model_dump(exclude_none=True, exclude={"guest_folders"}),
                "server": cfg.server.model_dump() | {"port": body.port or cfg.server.port},
                "download_proxy": body.download_proxy or cfg.download_proxy,
                "deleted_retention_days": body.deleted_retention_days or cfg.deleted_retention_days,
                "retrieval": cfg.retrieval.model_dump()
                | {k: v for k, v in supplied.items() if k in Retrieval.model_fields},
            }
            if selected is None:
                settings.save(**changes)
            else:
                sources = [
                    source.model_copy(update={"guest_access": ids[source.path] in selected})
                    for source in cfg.knowledge_sources
                ]
                # Hold publication until the single YAML write succeeds. A rejected
                # save rolls back the entire list, including any revocations.
                with db.transaction() as conn:
                    conn.executemany(
                        "UPDATE folders SET guest_access=? WHERE path=? AND guest_access<>?",
                        [(f.guest_access, f.path, f.guest_access) for f in sources],
                    )
                    settings.save(**changes, knowledge_sources=sources)
            return read(request)

    @api.get(BASE + "/config")
    def config():
        with settings.lock:
            return {
                "yaml_text": dump(redact(settings.cfg.model_dump())),
                "path": str(settings.path),
                "version": settings.tag(),
            }

    @api.get("/config/editor")
    def editor():
        current = config()
        return {
            "path": current["path"],
            "exists": True,
            "raw_yaml": current["yaml_text"],
            "version": current["version"],
            "config": redact(settings.cfg.model_dump()),
            "parse_error": None,
        }

    def apply(text, version=None):
        with s.watch.edit, settings.lock:
            old = settings.cfg
            if version is not None and version != settings.tag():
                raise Problem(
                    "配置在打开编辑后已被修改，未保存。请复制你的改动，重新打开后再编辑。", 409
                )
            cfg = parse(text, old)
            if cfg.access != old.access or cfg.data_dir != old.data_dir:
                raise Problem(
                    "请通过账户和设置页面更改访问权限。运行数据目录只能在本机停服后修改。", 409
                )
            settings.save(**cfg.model_dump())
            job_id = s.watch.configure(s.folders_changed)
        return {"status": "reloaded", "sources": len(cfg.knowledge_sources)}, job_id

    @api.put(BASE + "/config")
    def save(body: Text):
        _, job_id = apply(body.yaml_text, body.version)
        return config() | {"job_id": job_id}

    @api.post("/config/save-text")
    def save_legacy(body: LegacyText):
        result, _ = apply(body.yaml_text, body.version)
        return {
            "status": "ok",
            "path": str(settings.path),
            "backup": str(settings.path) + ".bak",
            "reload": result,
        }

    @api.post("/config/save-quick")
    def quick(body: Quick):
        raw = settings.cfg.model_dump()
        if body.embedding_model:
            raw["embedding"]["model"] = body.embedding_model
        if body.reranker_model:
            raw["reranker"]["model"] = body.reranker_model
        for source in body.knowledge_sources:
            for row in raw["knowledge_sources"]:
                if row["name"] == source.name:
                    row["path"] = source.path
        return save_legacy(LegacyText(yaml_text=dump(raw)))

    @api.post("/reload-config")
    def reload_config():
        with s.watch.edit, settings.lock:
            cfg = settings.reload()
            s.watch.configure(s.folders_changed)
        return {"status": "reloaded", "sources": len(cfg.knowledge_sources)}

    @api.get("/logs")
    @api.get(BASE + "/logs")
    def logs(limit: int = Query(200, ge=1, le=1000), min_level: str = "DEBUG"):
        levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        threshold = levels.index(min_level.upper()) if min_level.upper() in levels else 0
        args = levels[threshold:]
        rows = db.rows(
            "SELECT * FROM logs WHERE level IN ("
            + ",".join("?" * len(args))
            + ") ORDER BY id DESC LIMIT ?",
            [*args, limit],
        )
        return {
            "items": rows[::-1],
            "count": len(rows),
            "max_id": db.one("SELECT coalesce(max(id),0) n FROM logs")["n"],
        }

    @api.get(BASE + "/history")
    def history(keyword: str = "", limit: Limit = 50, offset: Offset = 0):
        where = "instr(lower(query),lower(?))>0"
        rows = db.rows(
            f"SELECT * FROM history WHERE {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            (keyword, limit, offset),
        )
        return {"items": rows, "total": db.count("history", where, (keyword,))}

    @api.delete(BASE + "/history")
    def clear():
        db.write("DELETE FROM history")
        return {"status": "ok"}

    return api
