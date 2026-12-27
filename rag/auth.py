"""Route-level capabilities and opaque sessions. No trust based on loopback origin."""

import hashlib
import hmac
import ipaddress
import secrets
import threading
import time
from collections import deque

from fastapi import Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .config import Problem, atomic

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
    return role == "anonymous" and mode == "public" and public_read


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
        # While transitioning from public to local the listening socket is still public.
        return "public" if "public" in (self.settings.mode, self.settings.cfg.access.mode) else "local"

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
            secure=request.state.proto == "https",
            httponly=True,
            samesite="lax",
            max_age=86400,
        )
        return self.session("admin")


def client_info(request, proxies):
    source = request.client.host if request.client else ""
    proto = request.url.scheme
    trusted = False
    networks = [ipaddress.ip_network(p, strict=False) for p in proxies]
    try:
        if any(ipaddress.ip_address(source) in net for net in networks):
            trusted = True
            forwarded = request.headers.get("x-forwarded-proto", "").split(",")[-1].strip().lower()
            if forwarded in ("http", "https"):
                proto = forwarded
            for address in reversed(request.headers.get("x-forwarded-for", "").split(",")):
                if not address.strip():
                    continue
                source = str(ipaddress.ip_address(address.strip()))
                if not any(ipaddress.ip_address(source) in net for net in networks):
                    break
    except ValueError:
        pass
    return source, proto, trusted


class Security:
    def __init__(self, app, auth):
        self.app = app
        self.auth = auth

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = scope["path"].rstrip("/") or "/"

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

        cfg = self.auth.settings.cfg.access
        source, proto, trusted = client_info(request, cfg.trusted_proxies)
        request.state.source = source
        request.state.proto = proto
        role = (
            await run_in_threadpool(self.auth.identify, request)
            if COOKIE in request.cookies
            else self.auth.identify(request)
        )
        request.state.role = role
        mode = self.auth.mode
        request.state.guest = is_guest(role, mode, cfg.public_read)
        try:
            if (
                mode == "local"
                and request.url.hostname not in ("127.0.0.1", "localhost", "::1", "testserver")
                and not trusted
            ):
                raise Problem("本地模式仅允许通过回环地址访问。", 403)
            if not allowed(path, role, mode, cfg.public_read):
                if role == "anonymous":
                    raise Problem("请先登录管理员账户。", 401)
                raise Problem("此操作需要管理员登录。", 403)
            if request.method not in ("GET", "HEAD", "OPTIONS") and role != "api":
                origin = request.headers.get("origin")
                if origin and origin.lower() != f"{proto}://{request.headers.get('host', '')}".lower():
                    raise Problem("请求来源与当前站点不符。", 403)
                if (role == "admin" or path.startswith(AUTH)) and request.headers.get(
                    "x-requested-with"
                ) != "rag":
                    raise Problem("请求缺少站内验证标记，请刷新后重试。", 403)
            if len(scope["query_string"]) > 8192 or len(path) > 4096:
                raise Problem("请求地址过长。", 413)
            # Only this authenticated endpoint counts actual bytes as it streams to disk.
            if role == "admin" and request.method == "POST" and scope["path"] == UPLOAD:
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
