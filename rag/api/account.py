import secrets
from typing import Annotated

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from ..auth import COOKIE, digest, set_account, setup_code
from ..config import Problem

Password = Annotated[str, Field(min_length=1, max_length=1024)]
Username = Annotated[str, Field(min_length=1, max_length=128)]


class Verify(BaseModel):
    password: Password


class Login(Verify):
    username: Username


class Setup(Login):
    setup_code: str


class Change(BaseModel):
    current_password: Password
    username: Username | None = None
    new_password: Password | None = None


def router(s):
    api = APIRouter(prefix="/api/v1")
    auth = s.auth
    settings = s.settings

    @api.get("/auth/session")
    def session(request: Request):
        return auth.session(request.state.role)

    @api.post("/auth/login")
    def login(body: Login, request: Request, response: Response):
        with settings.lock:
            auth.verify(request, body.password, body.username)
            return auth.issue(response, request)

    @api.post("/auth/setup")
    def setup(body: Setup, request: Request, response: Response):
        auth.rate(request)
        with settings.lock:
            if not secrets.compare_digest(setup_code(settings).encode(), body.setup_code.encode()):
                raise Problem("设置码不正确，请在本机查看一次性设置码。", 403)
            set_account(settings, body.username, body.password)
            return auth.issue(response, request)

    @api.post("/auth/logout")
    def logout(request: Request, response: Response):
        s.db.write("DELETE FROM sessions WHERE digest=?", (digest(request.cookies.get(COOKIE, "")),))
        response.delete_cookie(
            COOKIE,
            path=request.state.connection.prefix or "/",
            secure=request.state.connection.scheme == "https",
            httponly=True,
        )
        return auth.session("anonymous")

    @api.post("/manager/account")
    def change(body: Change, request: Request, response: Response):
        with settings.lock:
            auth.verify(request, body.current_password)
            set_account(
                settings,
                body.username or settings.cfg.access.username,
                body.new_password or body.current_password,
            )
            s.db.write("DELETE FROM sessions")
            response.delete_cookie(COOKIE)
        return {"status": "ok"}

    @api.get("/manager/api-token")
    def token():
        return {"configured": bool(settings.cfg.access.api_token)}

    @api.post("/manager/api-token")
    def rotate(body: Verify, request: Request):
        auth.verify(request, body.password)
        raw = secrets.token_urlsafe(32)
        with settings.lock:
            settings.save(
                access=settings.cfg.access.model_dump() | {"api_token": "sha256:" + digest(raw)}
            )
        return {"token": raw}

    @api.delete("/manager/api-token")
    def revoke():
        with settings.lock:
            settings.save(access=settings.cfg.access.model_dump() | {"api_token": ""})
        return token()

    return api
