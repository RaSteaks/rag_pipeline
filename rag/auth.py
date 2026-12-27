"""Route-level capabilities and opaque sessions. No trust based on loopback origin."""

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque

from fastapi import Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Match

from .config import Problem, atomic
from .forwarded import PROXY_HEADERS, base_url, connection

COOKIE = "rag_session"
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; "
    "frame-ancestors 'none'; form-action 'self'"
)
MAX_BODY = 1024 * 1024
LEGACY = {"/search", "/sync", "/stats", "/status"}
AUTH = "/api/v1/auth/"
UPLOAD = "/api/v1/manager/uploads"


def error(exc):
    return JSONResponse(
        {"error": {"code": exc.code, "message": str(exc), **exc.details}},
        status_code=exc.status,
        headers={"Retry-After": "60"} if exc.status == 429 else None,
    )


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    return salt + "$" + hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 600000).hex()


def valid(password, stored):
    return bool(stored) and hmac.compare_digest(
        password_hash(password, stored.split("$")[0]).encode(), stored.encode()
    )


def set_account(settings, name, password):
    if not name.strip() or len(name) > 128 or not 10 <= len(password) <= 1024:
        raise Problem("请输入用户名，密码至少 10 位且最多 1024 位。")
    settings.save(
        access=settings.cfg.access.model_dump()
        | {"username": name.strip(), "password_hash": password_hash(password)}
    )
    (settings.data / "setup-code").unlink(missing_ok=True)


def setup_code(settings):
    if settings.cfg.access.password_hash:
        raise Problem("管理员已经设置，请使用 set-password 重设密码。", 409)
    path = settings.data / "setup-code"
    if not path.exists():
        atomic(path, secrets.token_urlsafe(18))
    return path.read_text("utf-8")


def is_guest(role, mode, public_read):
    return role == "anonymous" and mode != "local" and public_read


def allowed(path, role, mode, public_read):
    if (
        role == "admin"
        or path in ("/", "/library", "/login", "/manager", "/health")
        or path.startswith(("/read/", "/manager/", "/static/", AUTH))
    ):
        return True
    if path.endswith("/original"):
        return False
    if path in ("/api/v1/search", "/api/v1/context") or path.startswith("/api/v1/library/"):
        return role == "api" or mode == "local" or public_read
    if path in LEGACY:
        return role == "api" or mode == "local"
    return role == "api" and path in {"/reload-config", "/shutdown"}


class Auth:
    def __init__(self, settings, db):
        self.settings = settings
        self.db = db
        self.attempts = deque()
        self.lock = threading.Lock()

    @property
    def mode(self):
        # Never grant anonymous local access while a previously exposed
        # listener is still running or a new external mode is taking effect.
        modes = (self.settings.mode, self.settings.cfg.access.mode)
        if "public" in modes:
            return "public"
        return "proxy" if "proxy" in modes else "local"

    def session(self, role):
        cfg = self.settings.cfg.access
        mode = self.mode
        return {
            "authenticated": role != "anonymous",
            "role": role,
            "username": cfg.username if role == "admin" else None,
            "setup_required": not cfg.password_hash,
            "can_read": allowed("/api/v1/search", role, mode, cfg.public_read),
            "guest": is_guest(role, mode, cfg.public_read),
            "access_mode": mode,
        }

    def identify(self, request):
        cfg = self.settings.cfg.access
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and cfg.api_token:
            value = "sha256:" + digest(token) if cfg.api_token.startswith("sha256:") else token
            if hmac.compare_digest(cfg.api_token.encode(), value.encode()):
                return "api"
        cookie = request.cookies.get(COOKIE)
        if cookie and self.db.one(
            "SELECT 1 FROM sessions WHERE digest=? AND expires>? AND account=?",
            (digest(cookie), time.time(), digest(cfg.password_hash)),
        ):
            return "admin"
        return "anonymous"

    def rate(self, request):
        now = time.monotonic()
        source = request.state.source
        with self.lock:
            while self.attempts and self.attempts[0][0] < now - 60:
                self.attempts.popleft()
            if len(self.attempts) >= 60 or sum(ip == source for _, ip in self.attempts) >= 8:
                raise Problem("尝试次数过多，请一分钟后重试。", 429)
            self.attempts.append((now, source))

    def verify(self, request, password, name=None):
        self.rate(request)
        cfg = self.settings.cfg.access
        if not valid(password, cfg.password_hash) or name is not None and name != cfg.username:
            # Not login_required: the session is fine, only the typed password is not.
            raise Problem("用户名或密码不正确，请重新输入。", 401, "wrong_password")

    def issue(self, response, request):
        cookie = secrets.token_urlsafe(32)
        self.db.write("DELETE FROM sessions WHERE expires<=?", (time.time(),))
        self.db.write(
            "INSERT INTO sessions VALUES(?,?,?)",
            (digest(cookie), time.time() + 86400, digest(self.settings.cfg.access.password_hash)),
        )
        response.set_cookie(
            COOKIE,
            cookie,
            path=request.state.connection.prefix or "/",
            secure=request.state.connection.scheme == "https",
            httponly=True,
            samesite="lax",
            max_age=86400,
        )
        return self.session("admin")


def route_path(scope, client):
    """Give routing, permissions and redirects the same view of the public mount."""
    path = scope["path"]
    prefix = client.prefix
    if prefix:
        # Support gateways that strip the prefix as well as ones that pass it
        # through. Starlette expects the full path and removes root_path itself.
        included = path == prefix or path.startswith(prefix + "/")
        if included and not scope.get("root_path"):
            # A mount may share a name with a route, e.g. /manager/manager/logs.
            # Prefer a valid native route after proxy stripping. Ask the actual
            # router so new endpoints don't need a second route table here.
            probe = scope | {"path": path.rstrip("/") or "/"}
            included = not any(r.matches(probe)[0] == Match.FULL for r in scope["app"].routes)
        if included:
            path = path[len(prefix) :] or "/"
        elif "raw_path" in scope:
            scope["raw_path"] = prefix.encode("ascii") + scope["raw_path"]
        scope["path"] = prefix + path
        scope["root_path"] = prefix
    if client.forwarded:
        scope["scheme"] = client.scheme
        scope["headers"] = [(k, v) for k, v in scope["headers"] if k != b"host"]
        scope["headers"].append((b"host", client.host.encode("ascii")))
    return path


class Security:
    def __init__(self, app, auth):
        self.app = app
        self.auth = auth

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        cfg = self.auth.settings.cfg.access
        path = ""

        async def secure(message):
            if message["type"] == "http.response.start":
                message["headers"].extend(
                    [
                        (b"content-security-policy", CSP.encode()),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"cache-control", b"no-cache" if path.startswith("/static/") else b"no-store"),
                    ]
                )
            await send(message)

        try:
            client = connection(request, cfg)
        except ValueError:
            return await error(Problem("站点地址或反向代理转发头无效。", 400))(scope, receive, secure)
        route = route_path(scope, client)
        path = route.rstrip("/") or "/"
        request.state.source = client.source
        request.state.connection = client
        request.state.route = route
        role = (
            await run_in_threadpool(self.auth.identify, request)
            if COOKIE in request.cookies
            else self.auth.identify(request)
        )
        request.state.role = role
        mode = self.auth.mode
        request.state.guest = is_guest(role, mode, cfg.public_read)
        try:
            if mode == "local" and (
                client.forwarded
                or request.url.hostname not in ("127.0.0.1", "localhost", "::1", "testserver")
                # A gateway can replace Host with the loopback address. Even
                # ignored headers must not grant anonymous access to local data.
                or role == "anonymous"
                and any(k in request.headers for k in PROXY_HEADERS)
                and not allowed(path, role, "public", False)
            ):
                raise Problem("仅本机模式不接受代理访问，请先在本机设置反向代理或外部访问。", 403)
            if not allowed(path, role, mode, cfg.public_read):
                if role == "anonymous":
                    raise Problem("请先登录管理员账户。", 401)
                raise Problem("此操作需要管理员登录。", 403)
            if request.method not in ("GET", "HEAD", "OPTIONS") and role != "api":
                origins = request.headers.getlist("origin")
                if origins:
                    try:
                        same_origin = len(origins) == 1 and base_url(origins[0]) == client.origin
                    except ValueError:
                        same_origin = False
                    if not same_origin:
                        raise Problem(
                            "请求来源与当前站点不符，请检查可信代理、外部协议、域名和端口。", 403
                        )
                if (role == "admin" or path.startswith(AUTH)) and request.headers.get(
                    "x-requested-with"
                ) != "rag":
                    raise Problem("请求缺少站内验证标记，请刷新后重试。", 403)
            if len(scope["query_string"]) > 8192 or len(path) > 4096:
                raise Problem("请求地址过长。", 413)
            # Only this authenticated endpoint counts actual bytes as it streams to disk.
            if role == "admin" and request.method == "POST" and route == UPLOAD:
                return await self.app(scope, receive, secure)
            body = bytearray()
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return
                body.extend(event.get("body", b""))
                if len(body) > MAX_BODY:
                    raise Problem("请求超过 1 MiB，请缩小后重试。", 413)
                if not event.get("more_body"):
                    break
            sent = False

            async def replay():
                nonlocal sent
                if sent:
                    return await receive()
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, secure)
        except Problem as exc:
            await error(exc)(scope, receive, secure)
