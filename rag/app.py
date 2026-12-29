import os
import secrets
from contextlib import asynccontextmanager, nullcontext
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.routing import Route

from . import __version__
from .api import account, audit, knowledge, legacy, library, manager, memories, settings, workspaces
from .auth import Security, error
from .config import ROOT, Problem, Settings
from .service import Service


def create_app(config=None, templates_dir=None):
    mcp = None
    if os.getenv("RAG_MCP_HTTP") == "1":
        from .mcp_server import http_manager

        mcp = http_manager()
    service = Service(config or Settings())

    @asynccontextmanager
    async def lifespan(app):
        service.start()
        try:
            async with mcp.run() if mcp else nullcontext():
                yield
        finally:
            await run_in_threadpool(service.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = service
    app.state.mcp_http = mcp is not None
    app.add_middleware(Security, auth=service.auth, scheduler=service.scheduler)
    if mcp:
        app.router.routes.append(Route("/mcp", mcp.asgi_app, methods=["POST", "GET", "DELETE"]))
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    templates = Jinja2Templates(directory=str(templates_dir or ROOT / "templates"))
    version = service.update["commit"] or __version__

    @app.exception_handler(Problem)
    async def problem(request, exc):
        if request.state.agent_call:
            request.state.agent_call.details["error"] = exc.code
        return error(exc)

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def invalid(request, exc):
        return error(Problem("请求参数无效，请检查输入内容。"))

    @app.exception_handler(HTTPException)
    async def missing(request, exc):
        return error(Problem("请求地址不存在或不支持此操作。", exc.status_code))

    @app.exception_handler(Exception)
    async def failed(request, exc):
        service.db.log(f"请求失败（{type(exc).__name__}），请检查服务状态。", "ERROR")
        return error(Problem("请求失败，请检查服务状态。", 500, "internal_error"))

    @app.get("/health")
    def health(request: Request):
        result = {"status": "ok"}
        if service.nonce and secrets.compare_digest(
            service.nonce.encode(), request.headers.get("x-rag-supervisor", "").encode()
        ):
            result.update(
                instance=service.nonce,
                loaded=service.loaded,
                models=service.models.ready_ids(),
                loading_model=next(iter(service.models.pending.copy()), None),
                model_errors={
                    slot: message for slot, (_, message) in service.models.errors.copy().items()
                },
            )
        return result

    @app.get("/")
    @app.get("/library")
    @app.get("/read/{doc_id}")
    @app.get("/manager")
    @app.get("/manager/{section}")
    @app.get("/login")
    def page(request: Request):
        path = request.state.route
        prefix = request.state.connection.prefix
        name = "reader"
        if path == "/login":
            name = "login"
            dest = request.query_params.get("next", prefix + "/")
            # A browser resolves percent-encoded dot segments before navigation.
            # Validate only the path, preserving search terms such as "../file".
            dest_path = unquote(dest.split("?", 1)[0].split("#", 1)[0])
            if (
                not dest.startswith(prefix + "/")
                or dest_path[len(prefix) :].startswith("//")
                or ".." in dest_path.split("/")
                or "\\" in dest_path
                or any(ord(c) < 32 for c in dest)
            ):
                raise Problem("登录跳转地址必须是站内路径。")
        elif path.startswith("/manager"):
            name = "manager"
        # A direct request and several proxy mounts can share this application.
        # Keep paths per request and relative to the browser's own origin.
        return templates.TemplateResponse(
            request=request,
            name=name + ".html",
            context={
                "asset_version": version,
                "base_path": prefix,
                "asset": lambda name: prefix + app.url_path_for("static", path=name),
            },
        )

    for module in (account, audit, knowledge, library, manager, memories, settings, workspaces, legacy):
        app.include_router(module.router(service))
    return app
