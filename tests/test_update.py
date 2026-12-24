"""Only disposable repositories are ever mutated by update tests."""

import io
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from rag import update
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
    data = tmp_path / "data"
    data.mkdir()
    path = tmp_path / "config.yaml"
    path.write_text("original")
    supervisor = update.Supervisor(checkout, path, data)
    request = {"from": status["commit"], "to": status["target_commit"], "models": {"embedding": "a"}}
    return supervisor, request, run


@pytest.mark.parametrize("fail", [None, "model", "install"])
def test_update_and_rollback(repo, monkeypatch, fail):
    supervisor, request, _ = repo
    installs = []
    checked = []

    def deps(root):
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
    monkeypatch.setattr(update, "install", lambda root: None)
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

    def stopped(root):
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

    monkeypatch.setattr(update, "install", lambda root: None)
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
