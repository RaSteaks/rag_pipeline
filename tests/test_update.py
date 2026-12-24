"""Only disposable repositories are ever mutated by update tests."""

import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from rag import mineru, proxy, update
from rag.config import ROOT


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    source = tmp_path / "source"
    checkout = tmp_path / "checkout"
    source.mkdir()

    def run(root, *args):
        assert root.resolve().is_relative_to(tmp_path)
        subprocess.run(
            ["git", "-c", "user.email=fixture@example.invalid", "-c", "user.name=fixture", *args],
            cwd=root,
            check=True,
            capture_output=True,
        )

    run(source, "init", "-b", "main")
    (source / "item").write_text("one")
    run(source, "add", "item")
    run(source, "commit", "-m", "first")
    run(tmp_path, "clone", str(source), str(checkout))
    (source / "item").write_text("two")
    run(source, "commit", "-am", "second")
    status = update.inspect(checkout, True, True)
    assert status["can_update"] and status["behind"] == 1 and status["files_changed"] == 1
    data = tmp_path / "supervisor-data"
    data.mkdir()
    path = tmp_path / "supervisor-config.yaml"
    path.write_text("original")
    supervisor = update.Supervisor(checkout, path, data)
    request = {"from": status["commit"], "to": status["target_commit"], "models": {"embedding": "a"}}
    return supervisor, request, run


@pytest.fixture
def download_server(repo, monkeypatch):
    """Serve a disposable dumb HTTP Git remote and record direct vs absolute proxy requests."""
    supervisor, _, run = repo
    source = supervisor.root.parent / "source"
    run(source, "update-server-info")
    for name in list(os.environ):
        if name.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy", "pip_proxy"}:
            monkeypatch.delenv(name)
    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args):
            super().__init__(*args, directory=str(source / ".git"))

        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(self.path)
            self.path = urlsplit(self.path).path
            super().do_GET()

        def do_CONNECT(self):
            requests.append(self.path)
            self.send_error(407)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(proxy, "system_proxies", lambda: {"http": url, "https": url})
        try:
            yield url, requests
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("mode", ["auto", "system", "tun"])
def test_download_route_for_check_and_preflight(repo, download_server, monkeypatch, mode):
    supervisor, request, run = repo
    root = supervisor.root
    url, seen = download_server
    target = url if mode == "tun" else "http://repo.invalid"
    run(root, "remote", "set-url", "origin", target)
    monkeypatch.setenv("NO_PROXY", "internal.invalid")
    if mode != "auto":
        # A saved per-remote proxy normally takes precedence over HTTP_PROXY.
        stale = "http://127.0.0.1:1"
        run(root, "config", "remote.origin.proxy", stale)
        run(root, "config", f"http.{target}/.proxy", stale)
        monkeypatch.setenv("http_proxy", stale)
    result = update.inspect(root, True, fetch=True, proxy_mode=mode)
    assert result["can_update"], result["block_reason"]
    prefix = "/info/refs" if mode == "tun" else "http://repo.invalid/info/refs"
    assert seen[0].startswith(prefix)
    seen.clear()
    assert update.preflight(root, request["to"], proxy_mode=mode) == request["from"]
    assert seen[0].startswith(prefix)
    if mode != "auto":
        assert update.git(root, "config", "--get", "remote.origin.proxy") == stale
        assert os.environ["http_proxy"] == stale


def test_https_proxy_error_is_safe_and_not_masked_by_supervisor(repo, download_server, monkeypatch):
    supervisor, _, run = repo
    url, seen = download_server
    run(supervisor.root, "remote", "set-url", "origin", "https://repo.invalid/project.git")
    secret = url.replace("://", "://login:secret@")
    monkeypatch.setattr(proxy, "system_proxies", lambda: {"https": secret})
    result = update.inspect(supervisor.root, False, fetch=True, proxy_mode="system")
    assert seen and seen[0] == "repo.invalid:443"
    assert not result["can_update"] and "代理" in result["block_reason"]
    assert "secret" not in json.dumps(result)
    monkeypatch.setattr(proxy, "system_proxies", dict)
    result = update.inspect(supervisor.root, True, fetch=True, proxy_mode="system")
    assert "没有检测到系统代理" in result["block_reason"]


def test_proxy_settings_and_supervisor_handoff(admin, settings, repo, monkeypatch):
    supervisor, request, _ = repo
    base = "/api/v1/manager"
    assert admin.get(base + "/settings").json()["download_proxy"] == "auto"
    assert admin.patch(base + "/settings", json={"download_proxy": "unknown"}).status_code == 422
    response = admin.patch(base + "/settings", json={"download_proxy": "tun"})
    assert response.status_code == 200 and not response.json()["restart_required"]
    assert settings.reload().download_proxy == "tun"
    assert admin.get(base + "/update").json()["download_proxy"] == "tun"
    service = admin.app.state.service
    monkeypatch.setattr("rag.service.ROOT", supervisor.root)
    monkeypatch.setenv("HTTPS_PROXY", "http://login:secret@localhost:1234")
    service.nonce = "test"
    service.request("apply", request["to"])
    control = (settings.data / "control.json").read_text()
    assert json.loads(control)["download_proxy"] == "tun" and "secret" not in control


def test_download_environment_uses_live_proxy_and_preserves_exceptions(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "intranet.local")
    monkeypatch.setenv("https_proxy", "http://env.invalid:9000")
    monkeypatch.setenv("ALL_PROXY", "socks5h://env.invalid:9001")
    monkeypatch.setenv("PIP_PROXY", "http://env.invalid:9002")
    native = {"https": "http://localhost:8123", "http": "http://localhost:8124"}
    monkeypatch.setattr(proxy, "system_proxies", lambda: native)
    auto = proxy.download_environment("auto")
    assert auto["HTTPS_PROXY"] == auto["https_proxy"] == "http://env.invalid:9000"
    system = proxy.download_environment("system")
    assert system["HTTPS_PROXY"] == system["https_proxy"] == native["https"]
    assert system["HTTP_PROXY"] == system["http_proxy"] == native["http"]
    assert {"intranet.local", "localhost", "127.0.0.1", "::1"} <= set(system["no_proxy"].split(","))
    native["https"] = "http://localhost:8125"
    env = mineru.environment(tmp_path, "system")
    assert env["https_proxy"] == native["https"] and env["HF_HOME"] == str(tmp_path / "hf")
    tun = mineru.environment(tmp_path, "tun")
    assert tun["no_proxy"] == tun["NO_PROXY"] == "*"
    assert not any(k.lower() in {"http_proxy", "https_proxy", "all_proxy", "pip_proxy"} for k in tun)
    assert os.environ["https_proxy"] == "http://env.invalid:9000"


@pytest.mark.parametrize("uv", [True, False])
def test_installer_uses_download_network(tmp_path, monkeypatch, uv):
    calls = []
    monkeypatch.setenv("HTTPS_PROXY", "http://unused.invalid:1234")
    monkeypatch.setattr(update.shutil, "which", lambda name: "uv" if uv else None)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: calls.append((cmd, kwargs["env"])))
    update.install(tmp_path, "tun")
    command, env = calls[0]
    assert ("uv" in command) == uv
    assert "HTTPS_PROXY" not in env and env["no_proxy"] == "*"


@pytest.mark.parametrize("fail", [None, "model", "install"])
def test_update_and_rollback(repo, monkeypatch, fail):
    supervisor, request, _ = repo
    request["download_proxy"] = "tun"
    installs = []
    checked = []

    def deps(root, proxy_mode):
        assert proxy_mode == "tun"
        installs.append((root / "item").read_text())
        if fail == "install" and len(installs) == 1:
            raise OSError

    def check(payload):
        checked.append((supervisor.root / "item").read_text())
        if fail == "model" and len(checked) == 1:
            supervisor.path.write_text("broken")
            raise update.UpdateError("模型无法加载")

    monkeypatch.setattr(update, "install", deps)
    monkeypatch.setattr(supervisor, "check", check)
    supervisor.apply(request)
    state = update.read(supervisor.data / "update.json")
    assert state["phase"] == ("rolled_back" if fail else "done")
    assert installs == (["two", "one"] if fail else ["two"])
    assert checked[-1] == ("one" if fail else "two")
    assert update.git(supervisor.root, "rev-parse", "HEAD") == request["from" if fail else "to"]
    assert supervisor.path.read_text() == "original"


def test_reject_unsafe_checkout(repo):
    s, request, run = repo
    assert not update.inspect(s.root, False)["can_update"]
    with pytest.raises(update.UpdateError, match="版本"):
        update.preflight(s.root, "f" * 40)
    (s.root / "item").write_text("local change")
    with pytest.raises(update.UpdateError, match="改动"):
        update.preflight(s.root, request["to"])
    run(s.root, "commit", "-am", "local")
    with pytest.raises(update.UpdateError, match="快进"):
        update.preflight(s.root, request["to"])
    run(s.root, "branch", "-m", "other")
    with pytest.raises(update.UpdateError, match="main"):
        update.preflight(s.root, request["to"])


def test_supervisor_restarts_real_child(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    data = tmp_path / "data"
    data.mkdir()
    script = tmp_path / "rag_service.py"
    script.write_text(
        """
import os, json, pathlib
from http.server import BaseHTTPRequestHandler, HTTPServer
control=pathlib.Path("data/control.json")
nonce=os.environ["RAG_SUPERVISOR"]
if not pathlib.Path("restarted").exists():
    pathlib.Path("restarted").touch()
    control.write_text(json.dumps(dict(action="restart",models=dict(embedding="a"),port=PORT,nonce=nonce)))
else:
    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers["X-Rag-Supervisor"]==nonce
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(instance=nonce,loaded=True,models=dict(embedding="a"))).encode())
    HTTPServer(("127.0.0.1",PORT),Health).handle_request()
""".replace("PORT", str(port))
    )
    supervisor = update.Supervisor(tmp_path, tmp_path / "config.yaml", data)
    assert supervisor.run() == 0
    assert update.read(data / "update.json")["phase"] == "done"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no catchable termination signal")
def test_stopping_the_supervisor_stops_the_service(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "config.yaml"
    config.write_text(f"server: {{port: {port}}}\n")

    def listening():
        with socket.socket() as sock:
            return sock.connect_ex(("127.0.0.1", port)) == 0

    def wait(state):
        deadline = time.monotonic() + 20
        while listening() is not state and time.monotonic() < deadline:
            time.sleep(0.1)
        return listening() is state

    process = subprocess.Popen(
        [sys.executable, str(ROOT / "supervisor.py")],
        cwd=ROOT,
        env=os.environ | {"RAG_CONFIG": str(config)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert wait(True)
        process.terminate()
        process.wait(25)
        assert wait(False)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(25)


def test_commit_without_a_message(repo):
    supervisor, _, run = repo
    source = supervisor.root.parent / "source"
    run(source, "commit", "--allow-empty", "--allow-empty-message", "-m", "")
    status = update.inspect(supervisor.root, True, True)
    assert status["can_update"] and [c["subject"] for c in status["commits"]] == [
        "（无说明）",
        "second",
    ]


@pytest.mark.parametrize("body", ["[]", "null", '{"instance": 1}', "{"])
def test_unusable_health_answer_leads_to_a_rollback(repo, monkeypatch, body):
    supervisor, request, _ = repo
    answers = [body, None]
    monkeypatch.setattr(update, "install", lambda root, proxy_mode: None)
    launch = []

    class Child:
        def poll(self):
            # The service of the new version ends after a few answers.
            launch[-1] += 1
            return 1 if launch[-1] > 2 else None

    class Opener:
        def open(self, probe, timeout):
            text = answers[len(launch) - 1]
            if text is None:
                text = json.dumps({"instance": "n", "loaded": True, "models": {"embedding": "a"}})
            return io.BytesIO(text.encode())

    def start():
        launch.append(0)
        supervisor.nonce, supervisor.child = "n", Child()

    monkeypatch.setattr(supervisor, "launch", start)
    monkeypatch.setattr(update.urllib.request, "build_opener", lambda *a: Opener())
    supervisor.apply(request | {"port": 1})
    assert update.read(supervisor.data / "update.json")["phase"] == "rolled_back"
    assert (supervisor.root / "item").read_text() == "one" and len(launch) == 2


def test_interrupted_update_is_undone_at_the_next_start(repo, monkeypatch):
    supervisor, request, _ = repo

    def stopped(root, proxy_mode):
        assert proxy_mode == "auto"  # Pending requests from older supervisors lack the mode.
        supervisor.path.write_text("half migrated")
        raise SystemExit

    monkeypatch.setattr(update, "install", stopped)
    with pytest.raises(SystemExit):
        supervisor.apply(request)
    assert (supervisor.root / "item").read_text() == "two"

    pending = update.unfinished(supervisor.root)
    assert pending["config"] == str(supervisor.path.resolve())
    again = update.Supervisor(supervisor.root, supervisor.path, supervisor.data)
    checked = []

    class Child:
        returncode = 0

        def wait(self):
            return 0

        def poll(self):
            return 0

    def check(payload):
        checked.append(payload)
        again.nonce, again.child = "n", Child()

    monkeypatch.setattr(update, "install", lambda root, proxy_mode: None)
    monkeypatch.setattr(again, "check", check)
    assert again.run() == 0
    assert checked == [request] and (again.root / "item").read_text() == "one"
    assert again.path.read_text() == "original"
    assert update.read(again.data / "update.json")["phase"] == "rolled_back"
    assert not update.unfinished(again.root)


def test_setup_code_can_be_printed_to_a_narrow_encoding(tmp_path):
    config = tmp_path / "config.yaml"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config.write_text(f"server: {{port: {sock.getsockname()[1]}}}\n")
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "rag_service.py")],
        cwd=ROOT,
        env=os.environ | {"RAG_CONFIG": str(config), "PYTHONIOENCODING": "ascii:strict"},
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert "管理员一次性设置码" in process.stdout.readline().decode("utf-8")
        assert process.poll() is None
    finally:
        process.terminate()
        process.communicate(timeout=25)
