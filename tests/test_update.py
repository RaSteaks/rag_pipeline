"""Only disposable repositories are ever mutated by update tests."""

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from rag import mineru, proxy, update
from rag.config import ROOT


def isolate_git(env):
    env.setenv("GIT_CONFIG_NOSYSTEM", "1")
    env.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    # Git hooks can export paths that take precedence over cwd.
    for name in (
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
    ):
        env.delenv(name, raising=False)


def git_runner(tmp_path):
    def run(root, *args):
        assert root.resolve().is_relative_to(tmp_path)
        subprocess.run(
            ["git", "-c", "user.email=fixture@example.invalid", "-c", "user.name=fixture", *args],
            cwd=root,
            check=True,
            capture_output=True,
        )

    return run


@pytest.fixture(scope="module")
def git_history(tmp_path_factory):
    # Build and validate the initial history once. A relative URL keeps each
    # copy connected to its own remote when tests advance or rename branches.
    root = tmp_path_factory.mktemp("git-history")
    source = root / "source"
    checkout = root / "checkout"
    source.mkdir()
    run = git_runner(root)
    with pytest.MonkeyPatch.context() as env:
        isolate_git(env)
        run(source, "init", "-b", "main")
        (source / "item").write_text("one")
        run(source, "add", "item")
        run(source, "commit", "-m", "first")
        run(root, "clone", str(source), str(checkout))
        run(checkout, "remote", "set-url", "origin", "../source")
        (source / "item").write_text("two")
        run(source, "commit", "-am", "second")
        status = update.inspect(checkout, True, True)
    assert status["can_update"] and status["behind"] == 1 and status["files_changed"] == 1
    return root, status["commit"], status["target_commit"]


@pytest.fixture
def repo(tmp_path, git_history, monkeypatch):
    isolate_git(monkeypatch)
    root, current, target = git_history
    checkout = tmp_path / "checkout"
    # Copy Git metadata too. Never share a writable index, ref or object file.
    shutil.copytree(root / "source", tmp_path / "source")
    shutil.copytree(root / "checkout", checkout)
    data = tmp_path / "supervisor-data"
    data.mkdir()
    path = tmp_path / "supervisor-config.yaml"
    path.write_text("original")
    supervisor = update.Supervisor(checkout, path, data)
    request = {"from": current, "to": target, "models": {"embedding": "a"}}
    return supervisor, request, git_runner(tmp_path)


@pytest.fixture
def feature(repo):
    supervisor, _, run = repo
    root = supervisor.root
    source = root.parent / "source"
    run(root, "merge", "--ff-only", "origin/main")
    run(source, "switch", "-c", "feat/reader")
    run(root, "fetch", "origin")
    run(root, "switch", "--track", "origin/feat/reader")
    # Both cached refs still equal HEAD. Only the remote feature branch advances.
    (source / "item").write_text("three")
    run(source, "commit", "-am", "third")
    return supervisor, source, run


@pytest.mark.parametrize(
    "fetch,pull,rollback",
    [("fetch", "pull", False), ("fetch", "pull", True), ("check", "apply", False)],
)
def test_check_and_apply_follow_the_current_branch(
    admin, settings, feature, web_lifespan, monkeypatch, fetch, pull, rollback
):
    supervisor, source, run = feature
    root = supervisor.root
    # A developer's normal merge preference must not turn a fast-forward into
    # an uncommitted squash or let the supervisor report a false success.
    run(root, "config", "branch.feat/reader.mergeOptions", "--squash")
    local = update.git(root, "rev-parse", "HEAD")
    remote = update.git(source, "rev-parse", "HEAD")
    assert update.git(root, "rev-parse", "origin/feat/reader") == local != remote
    monkeypatch.setattr("rag.service.ROOT", root)
    admin.app.state.service.nonce = "test"
    base = "/api/v1/manager"
    status = admin.post(f"{base}/update/{fetch}").json()
    assert status["supervised"] and status["progress"]["phase"] == "done"
    assert status["branch"] == "feat/reader" and status["target"] == "origin/feat/reader"
    assert status["can_update"] and status["ahead"] == 0 and status["behind"] == 1
    assert status["target_commit"] == remote and status["commits"][0]["subject"] == "third"
    assert update.git(root, "rev-parse", "origin/feat/reader") == remote
    assert (
        update.git(root, "rev-parse", "HEAD") == update.git(root, "rev-parse", "origin/main") == local
    )
    assert (root / "item").read_text() == "two"
    overview = admin.get(base + "/overview").json()["update"]
    assert overview["behind"] == 1 and overview["target_commit"] == remote
    result = admin.post(
        f"{base}/update/{pull}",
        json={
            "expected_commit": remote,
            "checked_at": status["checked_at"],
            "password": "long-password",
        },
    )
    assert result.status_code == 202
    control = settings.data / "control.json"
    assert update.read(control)["action"] == "unload_models"
    assert admin.post(base + "/update/fetch").status_code == 409
    assert admin.get(base + "/update").json()["progress"]["phase"] == "unloading_models"
    web_lifespan.close()
    request = update.read(control)
    assert request["action"] == "apply"
    assert request["branch"] == "feat/reader" and request["target"] == status["target"]
    assert update.read(settings.data / "update.json")["phase"] == "stopping"

    def check(payload):
        if rollback and update.git(root, "rev-parse", "HEAD") == remote:
            raise update.UpdateError("启动失败")

    monkeypatch.setattr(supervisor, "check", check)
    monkeypatch.setattr(update, "install", lambda root, proxy_mode: None)
    supervisor.apply(request)
    state = update.read(supervisor.data / "update.json")
    assert state["phase"] == ("rolled_back" if rollback else "done")
    assert update.revision(root) == ("feat/reader", local if rollback else remote)
    assert (root / "item").read_text() == ("two" if rollback else "three")


def test_manual_fetch_does_not_require_a_clean_checkout_or_supervisor(
    admin, settings, feature, monkeypatch
):
    supervisor, source, _ = feature
    root = supervisor.root
    monkeypatch.setattr("rag.service.ROOT", root)
    api = "/api/v1/manager/update"
    (root / "item").write_text("local edits")
    result = admin.post(api + "/fetch").json()
    assert not result["supervised"] and not result["can_update"]
    assert result["progress"]["phase"] == "done" and "改动" in result["block_reason"]
    assert update.git(root, "rev-parse", "@{upstream}") == update.git(source, "rev-parse", "HEAD")
    body = {"password": "long-password", "expected_commit": result["target_commit"]}
    assert admin.post(api + "/pull", json=body).status_code == 409
    assert not (settings.data / "control.json").exists()
    assert (root / "item").read_text() == "local edits"


def test_interrupted_model_unload_keeps_original_checkout(
    admin, web_lifespan, settings, repo, monkeypatch
):
    supervisor, request, _ = repo
    service = admin.app.state.service
    service.nonce = "test"
    monkeypatch.setattr("rag.service.ROOT", supervisor.root)
    service.check_update()
    service.request("apply", request["to"])
    control = settings.data / "control.json"

    def failed_unload():
        assert update.read(control)["action"] == "unload_models"
        raise OSError("model did not exit")

    monkeypatch.setattr(service.models, "close", failed_unload)
    with pytest.raises(OSError, match="model did not exit"):
        web_lifespan.close()
    launched = []
    monkeypatch.setattr(supervisor, "launch", lambda: launched.append(update.revision(supervisor.root)))
    supervisor.apply(update.read(control))
    assert launched == [("main", request["from"])] and not update.unfinished(supervisor.root)
    state = update.read(supervisor.data / "update.json")
    assert state["phase"] == "failed" and "卸载未完成" in state["error"]


def test_interrupted_fetch_does_not_disable_the_next_fetch(admin, settings, feature, monkeypatch):
    supervisor, _, _ = feature
    monkeypatch.setattr("rag.service.ROOT", supervisor.root)
    api = "/api/v1/manager/update"
    update.progress(settings.data, "fetching", "interrupted", started_at=1)
    assert admin.get(api).json()["progress"]["phase"] == "idle"
    fetched = admin.post(api + "/fetch").json()
    assert fetched["progress"]["phase"] == "done" and fetched["behind"] == 1


@pytest.mark.parametrize("removed", [False, True])
def test_pull_rechecks_remote_and_replaces_stale_comparison(
    admin, settings, feature, monkeypatch, removed
):
    supervisor, source, run = feature
    root = supervisor.root
    monkeypatch.setattr("rag.service.ROOT", root)
    admin.app.state.service.nonce = "test"
    api = "/api/v1/manager/update"
    checked = admin.post(api + "/fetch").json()
    body = {"expected_commit": checked["target_commit"], "checked_at": checked["checked_at"]}
    if removed:
        run(source, "branch", "-m", "removed")
    else:
        run(source, "commit", "--allow-empty", "-m", "fourth")

    assert admin.post(api + "/pull", json=body | {"password": "wrong"}).status_code == 401
    assert admin.get(api).json()["checked_at"] == checked["checked_at"]
    assert admin.post(api + "/pull", json=body | {"password": "long-password"}).status_code == 409
    latest = admin.get(api).json()
    assert latest["checked_at"] != checked["checked_at"]
    assert latest["progress"]["phase"] == "failed" and latest["progress"]["error"]
    if removed:
        assert latest["target_commit"] is None and not latest["can_update"] and latest["block_reason"]
    else:
        assert latest["target_commit"] == update.git(source, "rev-parse", "HEAD")
        assert latest["behind"] == 2 and latest["commits"][0]["subject"] == "fourth"
    assert update.revision(root) == ("feat/reader", checked["commit"])
    assert not admin.app.state.service.stopping and not (settings.data / "control.json").exists()


def test_check_missing_upstream_does_not_reuse_cached_result(admin, feature, monkeypatch):
    supervisor, source, run = feature
    monkeypatch.setattr("rag.service.ROOT", supervisor.root)
    api = "/api/v1/manager"
    run(supervisor.root, "pull", "--ff-only")
    latest = admin.post(api + "/update/check").json()
    assert latest["behind"] == latest["ahead"] == 0
    assert latest["target_commit"] == latest["commit"]
    run(source, "branch", "-m", "removed")
    failed = admin.post(api + "/update/check").json()
    assert failed["checked_at"] and failed["progress"]["phase"] == "failed"
    assert not failed["can_update"] and failed["block_reason"]
    for report in (failed, admin.get(api + "/overview").json()["update"]):
        assert report["target_commit"] is report["behind"] is report["ahead"] is None


def test_unchecked_status_cannot_offer_a_cached_update(repo):
    supervisor, request, _ = repo
    result = update.inspect(supervisor.root, True)
    assert result["target"] == "origin/main" and result["commit"] == request["from"]
    assert result["checked_at"] is result["target_commit"] is None
    assert result["ahead"] is result["behind"] is None
    assert not result["can_update"] and not result["commits"]


@pytest.mark.parametrize("change", ["local_commit", "new_check", "no_check"])
def test_apply_rejects_an_outdated_confirmation(admin, settings, feature, monkeypatch, change):
    supervisor, source, run = feature
    root = supervisor.root
    run(source, "commit", "--allow-empty", "-m", "fourth")
    monkeypatch.setattr("rag.service.ROOT", root)
    service = admin.app.state.service
    service.nonce = "test"
    service.update = update.inspect(root, True)
    api = "/api/v1/manager/update"
    body = {"password": "long-password", "expected_commit": update.git(source, "rev-parse", "HEAD")}
    if change != "no_check":
        shown = admin.post(api + "/check").json()
        assert shown["can_update"] and shown["target_commit"] == body["expected_commit"]
        body["checked_at"] = shown["checked_at"]
        if change == "local_commit":
            # HEAD advanced independently but the same remote tip is still a fast-forward.
            run(root, "merge", "--ff-only", "origin/feat/reader^")
        else:
            # Another tab checked a different branch tracking the same remote commit.
            run(root, "branch", "-m", "release")
            latest = admin.post(api + "/check").json()
            assert latest["branch"] == "release" and latest["target_commit"] == shown["target_commit"]
    response = admin.post(api + "/apply", json=body)
    assert response.status_code == 409 and "重新检查" in response.text
    assert not service.stopping and not (settings.data / "control.json").exists()


def test_auto_scan_started_during_preflight_blocks_restart(admin, settings, repo, monkeypatch):
    supervisor, request, _ = repo
    monkeypatch.setattr("rag.service.ROOT", supervisor.root)
    service = admin.app.state.service
    service.nonce = "test"
    assert service.check_update()["can_update"]
    preflight = update.preflight

    def check_while_busy(*args, **kwargs):
        previous = preflight(*args, **kwargs)
        service.jobs.schedule_scan({service.watch.folders()[0]["id"]: False})
        return previous

    monkeypatch.setattr(update, "preflight", check_while_busy)
    with service.watch.lock:
        response = admin.post(
            "/api/v1/manager/update/apply",
            json={"expected_commit": request["to"], "password": "long-password"},
        )
        assert response.status_code == 409 and "任务" in response.text
        assert not service.stopping and not (settings.data / "control.json").exists()


def test_untracked_branch_checks_same_name_and_distinguishes_ahead_and_diverged(feature):
    supervisor, source, run = feature
    root = supervisor.root
    run(root, "branch", "--unset-upstream")
    status = update.inspect(root, True, fetch=True)
    assert status["target"] == "origin/feat/reader" and status["behind"] == 1
    run(root, "merge", "--ff-only", status["target_commit"])
    run(root, "commit", "--allow-empty", "-m", "local")
    ahead = update.inspect(root, True, fetch=True)
    assert ahead["ahead"] == 1 and ahead["behind"] == 0 and not ahead["can_update"]
    run(source, "commit", "--allow-empty", "-m", "remote")
    diverged = update.inspect(root, True, fetch=True)
    assert diverged["ahead"] == diverged["behind"] == 1 and not diverged["can_update"]
    assert "快进" in diverged["block_reason"]
    run(root, "switch", "--detach")
    detached = update.inspect(root, True, fetch=True)
    assert not detached["can_update"] and detached["target"] is None
    assert "HEAD" in detached["block_reason"]


def test_renamed_local_branch_tracks_remote_and_cannot_switch_during_apply(feature, monkeypatch):
    supervisor, _, run = feature
    root = supervisor.root
    run(root, "remote", "rename", "origin", "upstream")
    run(root, "branch", "-m", "release")
    status = update.inspect(root, True, fetch=True)
    assert status["target"] == "upstream/feat/reader" and status["can_update"]
    request = {
        "branch": "release",
        "target": status["target"],
        "from": status["commit"],
        "to": status["target_commit"],
    }
    run(root, "branch", "-m", "different")
    monkeypatch.setattr(supervisor, "launch", lambda: None)
    supervisor.apply(request)
    assert "分支" in update.read(supervisor.data / "update.json")["error"]
    assert update.revision(root) == ("different", status["commit"])


def test_check_refreshes_git_upstream_without_overwriting_another_fetch(feature):
    supervisor, source, run = feature
    root = supervisor.root
    run(root, "config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/mirror/*")
    run(root, "fetch", "origin")
    before = update.git(root, "rev-parse", "@{upstream}")
    fetch_head = (root / ".git" / "FETCH_HEAD").read_bytes()
    run(source, "commit", "--allow-empty", "-m", "after mirror")
    status = update.inspect(root, True, fetch=True)
    assert status["target"] == "origin/feat/reader" and status["can_update"]
    assert update.git(root, "rev-parse", "@{upstream}") == status["target_commit"] != before
    assert (root / ".git" / "FETCH_HEAD").read_bytes() == fetch_head
    assert update.preflight(root, status["target_commit"], status["commit"]) == status["commit"]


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
    assert service.check_update()["can_update"]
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
    with pytest.raises(update.UpdateError, match="分支"):
        update.preflight(s.root, request["to"], branch="main")


def test_update_and_rollback_report_each_startup_failure(repo, monkeypatch):
    supervisor, request, _ = repo
    monkeypatch.setattr(update, "install", lambda *args: None)
    monkeypatch.setattr(supervisor, "stop", lambda: None)

    def launch():
        supervisor.nonce = "this-instance"
        code = 23 if (supervisor.root / "item").read_text() == "one" else None
        supervisor.child = SimpleNamespace(poll=lambda: code)

    def health(probe, timeout):
        return io.BytesIO(
            json.dumps(
                {
                    "instance": supervisor.nonce,
                    "loaded": True,
                    "models": {},
                    "model_errors": {"embedding": "模型文件已移动或变更。"},
                }
            ).encode()
        )

    monkeypatch.setattr(supervisor, "launch", launch)
    monkeypatch.setattr(update.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=health))
    supervisor.apply(request | {"port": 1})
    state = update.read(supervisor.data / "update.json")
    assert state["phase"] == "failed"
    assert "Embedding" in state["error"] and "模型文件已移动" in state["error"]
    assert "回滚未完成" in state["log"][-1] and "退出码 23" in state["log"][-1]
    assert update.git(supervisor.root, "rev-parse", "HEAD") == request["from"]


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


@pytest.mark.parametrize("stuck", [False, True])
def test_health_deadline_advances_once_per_loading_model(tmp_path, monkeypatch, stuck):
    supervisor = update.Supervisor(tmp_path, tmp_path / "config.yaml", tmp_path)
    supervisor.nonce = "new"
    supervisor.child = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(supervisor, "launch", lambda: None)
    elapsed = 0

    def tick(_):
        nonlocal elapsed
        elapsed += 200

    models = {"embedding": "a", "reranker": "b"}

    def health(probe, timeout):
        slot = "embedding" if stuck or elapsed == 0 else "reranker"
        state = {"instance": "new", "loading_model": slot, "loaded": elapsed >= 400, "models": models}
        return io.BytesIO(json.dumps(state).encode())

    monkeypatch.setattr(
        update, "time", SimpleNamespace(time=time.time, monotonic=lambda: elapsed, sleep=tick)
    )
    monkeypatch.setattr(update.urllib.request, "build_opener", lambda *_: SimpleNamespace(open=health))
    if stuck:
        with pytest.raises(update.UpdateError, match="服务已响应.*Embedding.*超时"):
            supervisor.check({"port": 1, "models": models})
    else:
        supervisor.check({"port": 1, "models": models})
    log = update.read(tmp_path / "update.json")["log"]
    assert log.count("正在加载 Embedding 模型") == 1
    assert ("正在加载 Reranker 模型" in log) == (not stuck)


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
    # Both the service and HTTP replies are simulated. Advance only the
    # supervisor's clock while preserving the real retry and rollback logic.
    delays = []
    monkeypatch.setattr(
        update,
        "time",
        SimpleNamespace(time=time.time, monotonic=lambda: sum(delays), sleep=delays.append),
    )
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
    assert len(delays) == 2 and all(delay > 0 for delay in delays)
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
