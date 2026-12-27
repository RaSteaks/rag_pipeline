"""HTTP requests at the upstream side of a TLS-terminating reverse proxy."""

import re
from contextlib import closing
from http.cookies import SimpleCookie

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag.app import create_app
from rag.auth import COOKIE, set_account
from rag.config import Problem, Settings

ORIGIN = "https://kb.example:8901"
PREFIX = "/tools/rag"
AUTH = "/api/v1/auth"
MANAGER = "/api/v1/manager"
DOCS = "/api/v1/library/documents"
LOGIN = {"username": "owner", "password": "long-password"}
HEADERS = {
    "Host": "127.0.0.1:8900",
    "X-Forwarded-Host": "kb.example",
    "X-Forwarded-Port": "8901",
    "X-Forwarded-Proto": "https",
    "X-Forwarded-Prefix": PREFIX + "/",
    "Origin": ORIGIN,
    "X-Requested-With": "rag",
}


def client_from(app, peer, *, strip=False, **options):
    async def upstream(scope, receive, send):
        # The browser must apply Secure and Path to the public URL before
        # the gateway terminates HTTPS and optionally removes the mount.
        if scope["type"] == "http":
            scope.update(scheme="http", client=(peer, 41000))
            if strip:
                scope["path"] = scope["path"].removeprefix(PREFIX)
                scope["raw_path"] = scope["raw_path"].removeprefix(PREFIX.encode())
        await app(scope, receive, send)

    return TestClient(upstream, **options)


@pytest.fixture
def proxy(settings, request):
    set_account(settings, LOGIN["username"], LOGIN["password"])
    settings.save(access=settings.cfg.access.model_dump() | {"mode": "proxy"})
    app = create_app(Settings(settings.path))
    strip = getattr(request, "param", "preserve") == "strip"
    with client_from(app, "127.0.0.1", base_url=ORIGIN, headers=HEADERS, strip=strip) as client:
        yield client


@pytest.mark.parametrize("proxy", ["preserve", "strip"], indirect=True)
def test_proxy_login_manage_upload_and_logout(proxy):
    auth = PREFIX + AUTH
    manager = PREFIX + MANAGER
    assert proxy.get(manager + "/models").status_code == 401
    assert proxy.get(PREFIX + DOCS).status_code == 401
    assert proxy.get(PREFIX + "/stats").status_code == 401
    for route, script in (("/manager/models", "manager"), ("/login", "login"), ("/", "reader")):
        page = proxy.get(PREFIX + route)
        assert page.status_code == 200 and f"{PREFIX}/static/app/{script}.js" in page.text
    asset = proxy.get(PREFIX + "/static/app/manager.js")
    assert asset.status_code == 200 and asset.headers["cache-control"] == "no-cache"
    redirect = proxy.get(PREFIX + "/manager/?a=1", follow_redirects=False)
    assert redirect.status_code == 307
    assert redirect.headers["location"] == ORIGIN + PREFIX + "/manager?a=1"
    login = proxy.post(auth + "/login", json=LOGIN)
    assert login.status_code == 200
    cookie = SimpleCookie(login.headers["set-cookie"])[COOKIE]
    assert cookie["secure"] and cookie["httponly"] and cookie["samesite"].lower() == "lax"
    assert cookie["path"] == PREFIX and not cookie["domain"]
    assert proxy.get(manager + "/models").status_code == 200
    assert proxy.get(manager + "/settings").json()["connection"]["url"] == ORIGIN + PREFIX
    for bad in (
        {"Origin": "https://kb.example"},
        {"Origin": "https://kb.example:8900"},
        {"Origin": "http://kb.example:8901"},
        {"Origin": "null"},
        {"X-Requested-With": "x"},
    ):
        assert proxy.post(auth + "/logout", headers=bad).status_code == 403

    payload = b"A" * (1024 * 1024 + 1)
    uploaded = proxy.post(
        manager + "/uploads?name=guide.txt",
        content=payload,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert uploaded.status_code == 201
    assert proxy.delete(manager + "/uploads/" + uploaded.json()["upload_id"]).status_code == 200
    assert proxy.post(manager + "/scan", content=payload).status_code == 413
    logout = proxy.post(auth + "/logout")
    expired = SimpleCookie(logout.headers["set-cookie"])[COOKIE]
    assert expired["secure"] and expired["path"] == PREFIX and expired["max-age"] == "0"
    assert COOKIE not in proxy.cookies
    assert proxy.get(manager + "/models").status_code == 401


def test_mounts_share_the_service_but_not_links_or_login_cookies(proxy):
    proxy.post(PREFIX + AUTH + "/login", json=LOGIN).raise_for_status()
    alternate = {
        "X-Forwarded-Prefix": "/mirror",
        "X-Forwarded-Host": "kb.example:8901",
        "X-Forwarded-Port": "443",  # Port of an intermediate proxy, not the browser's port.
    }
    assert proxy.get("/mirror" + MANAGER + "/models", headers=alternate).status_code == 401
    assert "/mirror/static/app/manager.js" in proxy.get("/mirror/manager", headers=alternate).text
    proxy.post("/mirror" + AUTH + "/login", json=LOGIN, headers=alternate).raise_for_status()
    assert PREFIX + "/static/app/manager.js" in proxy.get(PREFIX + "/manager").text
    proxy.post(PREFIX + AUTH + "/logout").raise_for_status()
    assert proxy.get(PREFIX + MANAGER + "/models").status_code == 401
    assert proxy.get("/mirror" + MANAGER + "/models", headers=alternate).status_code == 200


def test_login_return_url_stays_under_the_public_mount(proxy):
    login = PREFIX + "/login"
    for path in ("/other/app", PREFIX + "/../outside", PREFIX + "/%2e%2E/outside", PREFIX + "/.%2e/x"):
        assert proxy.get(login, params={"next": path}).status_code == 422, path
    target = PREFIX + "/manager/files?q=../file"
    assert proxy.get(login, params={"next": target}).status_code == 200


def test_already_stripped_prefix_matching_a_route_is_not_removed_twice(proxy):
    # These are the paths received by the backend after e.g. /manager/manager/models.
    page = proxy.get("/manager/models", headers={"X-Forwarded-Prefix": "/manager"})
    assert page.status_code == 200 and "/manager/static/app/manager.js" in page.text
    session = proxy.get(AUTH + "/session", headers={"X-Forwarded-Prefix": "/api"})
    assert session.status_code == 200 and session.json()["role"] == "anonymous"
    asset = proxy.get("/static/app/manager.js", headers={"X-Forwarded-Prefix": "/static"})
    assert asset.status_code == 200 and "javascript" in asset.headers["content-type"]
    # Both /logs and /manager/logs exist. The former is a privileged legacy API.
    logs = proxy.get("/manager/logs", headers={"X-Forwarded-Prefix": "/manager"})
    assert logs.status_code == 200 and "/manager/static/app/manager.js" in logs.text
    models = proxy.get(MANAGER + "/models", headers={"X-Forwarded-Prefix": "/api/v1"})
    assert models.status_code == 401 and models.json()["error"]["code"] == "login_required"


def test_prefixed_markdown_media_download_and_context(proxy, books):
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8))
    image.clear_with(255)
    (books / "sample.png").write_bytes(image.tobytes("png"))
    (books / "guide.md").write_text("needle [see more](other.md)\n\n![sample](sample.png)")
    (books / "other.md").write_text("Related chapter")
    proxy.post(PREFIX + AUTH + "/login", json=LOGIN).raise_for_status()
    assert proxy.post(PREFIX + "/sync").json()["indexed_files"] == 2
    docs = proxy.get(PREFIX + DOCS).json()["items"]
    ids = {doc["title"]: doc["doc_id"] for doc in docs}
    url = PREFIX + DOCS + "/" + ids["guide"]
    section = proxy.get(url).json()["outline"][0]["section_id"]
    blocks = proxy.get(url + "/sections/" + section).json()["blocks"]
    text = "\n".join(b["markdown"] for b in blocks)
    assert f"]({PREFIX}/read/{ids['other']})" in text
    media = re.search(r"!\[sample\]\(([^)]+)\)", text)[1]
    assert (
        media.startswith(url + "/media/")
        and proxy.get(media).content == (books / "sample.png").read_bytes()
    )
    assert proxy.get(url + "/original").content == (books / "guide.md").read_bytes()
    result = proxy.post(PREFIX + "/api/v1/context", json={"query": "needle"}).json()
    assert result["evidence"][0]["url"].startswith(f"{PREFIX}/read/{ids['guide']}?section={section}&")


def test_proxy_mode_requires_password_and_limits_guests(admin, settings):
    access = {"mode": "proxy"}
    endpoint = MANAGER + "/settings"
    assert admin.patch(endpoint, json={"access": access, "password": "wrong"}).status_code == 401
    saved = admin.patch(endpoint, json={"access": access, "password": LOGIN["password"]})
    assert saved.json()["restart_required"]
    assert Settings(settings.path).cfg.server.host == "127.0.0.1"
    admin.patch(
        endpoint, json={"access": {"public_read": True}, "password": LOGIN["password"]}
    ).raise_for_status()
    admin.cookies.clear()
    assert admin.get(AUTH + "/session").json()["guest"]
    assert admin.get("/api/v1/library/home").json()["folders"] == []
    for url in (MANAGER + "/overview", DOCS + "/missing/original", "/stats"):
        assert admin.get(url).status_code == 401


def test_invalid_proxy_configuration_is_not_saved(settings):
    before = settings.path.read_bytes()
    with pytest.raises(Problem):
        settings.save(access={"mode": "proxy"})
    for url in ("https://user:secret@kb.example", "https://kb.example/../x", "https://kb.example?a=1"):
        with pytest.raises(Problem):
            settings.save(access={"proxy_url": url})
    assert settings.path.read_bytes() == before


def test_local_anonymous_access_cannot_be_forwarded_to_a_loopback_host(web):
    # The web fixture already owns the app lifespan, just close this client's session.
    with closing(client_from(web.app, "127.0.0.1", base_url="http://127.0.0.1:8900")) as client:
        assert client.get(DOCS).status_code == 200
        assert client.get("/stats").status_code == 200
        client.headers.update(HEADERS)
        # Isolate anonymous permissions from the independent Origin check.
        client.headers.pop("Origin")
        for path in (DOCS, "/stats"):
            assert client.get(path).status_code == 403
        for path in ("/api/v1/search", "/api/v1/context", "/search"):
            assert client.post(path, json={"query": "needle"}).status_code == 403


def test_untrusted_headers_cannot_change_origin_or_mount(admin, settings):
    assert admin.post(AUTH + "/logout", headers=HEADERS).status_code == 403
    status = admin.get(MANAGER + "/settings", headers=HEADERS).json()["connection"]
    assert not status["forwarded"] and status["url"] == "http://127.0.0.1:8900"
    assert admin.get("/manager", headers=HEADERS).text.endswith(" /static/app.js")
    settings.save(
        access=settings.cfg.access.model_dump()
        | {"mode": "public", "trusted_proxies": ["192.0.2.0/24"], "proxy_url": ORIGIN + PREFIX}
    )
    with closing(client_from(admin.app, "203.0.113.10", headers=HEADERS)) as client:
        assert client.post(AUTH + "/login", json=LOGIN).status_code == 403
        client.headers["Origin"] = "http://127.0.0.1:8900"
        login = client.post(AUTH + "/login", json=LOGIN)
        cookie = SimpleCookie(login.headers["set-cookie"])[COOKIE]
        assert not cookie["secure"] and cookie["path"] == "/"
        status = client.get(MANAGER + "/settings").json()["connection"]
        assert not status["forwarded"] and not status["trusted"]
        assert status["url"] == client.headers["Origin"]
        assert client.get("/manager").text.endswith(" /static/app.js")


def test_forwarded_ipv6_and_fixed_proxy_url(admin, settings):
    access = settings.cfg.access.model_dump() | {"mode": "public", "trusted_proxies": ["192.0.2.0/24"]}
    settings.save(access=access)
    headers = {
        "X-Requested-With": "rag",
        "Forwarded": 'for="[2001:db8::1]:3456";proto=https;host="[2001:db8::2]:443"',
        "Origin": "https://[2001:db8::2]",
    }
    with closing(client_from(admin.app, "192.0.2.10", headers=headers)) as client:
        response = client.post(AUTH + "/login", json=LOGIN)
        assert response.status_code == 200 and "Secure" in response.headers["set-cookie"]
        settings.save(access=access | {"proxy_url": ORIGIN + PREFIX + "/"})
        assert client.post(AUTH + "/login", json=LOGIN).status_code == 403
        response = client.post(AUTH + "/login", headers={"Origin": ORIGIN}, json=LOGIN)
        assert response.status_code == 200 and f"Path={PREFIX}" in response.headers["set-cookie"]
        assert admin.get("/manager").text.endswith(" /static/app.js")


def test_proxy_rejects_malformed_forwarding_headers(proxy):
    for key, value in (
        ("Host", "user@kb.example"),
        ("Host", "kb.example/unsafe"),
        ("Port", "65536"),
        ("Proto", "file"),
        ("Prefix", "//external.example"),
        ("Prefix", "/kb/../outside"),
        ("Prefix", "/kb/%2Foutside"),
    ):
        response = proxy.get(PREFIX + "/manager", headers={"X-Forwarded-" + key: value})
        assert response.status_code == 400, (key, value)


def test_rate_limit_stops_at_first_untrusted_hop(proxy):
    # The gateway appends a trusted hop to the right of the actual client.
    # Changing an earlier client-supplied address must not reset its limit.
    def attempt(spoof, actual):
        return proxy.post(
            PREFIX + AUTH + "/login",
            headers={
                "X-Forwarded-For": f"192.0.2.{spoof}, {actual}, 127.0.0.2",
                "X-Forwarded-Proto": "http, https, http",
                "X-Forwarded-Host": "spoof.example, kb.example, upstream",
            },
            json=LOGIN | {"password": "wrong"},
        )

    for i in range(8):
        assert attempt(i, "198.51.100.1").status_code == 401
    assert attempt(9, "198.51.100.1").status_code == 429
    assert attempt(9, "198.51.100.2").status_code == 401
