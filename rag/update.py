"""Supervisor protocol and fast-forward-only updates. Keep recovery independent of app imports."""

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit

from .proxy import download_environment


class UpdateError(Exception):
    pass


def write(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False)
    os.replace(out.name, path)


def read(path):
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def git(root, *args, proxy_mode=None):
    options = []
    env = os.environ.copy()
    if proxy_mode is not None:
        try:
            remote = urlsplit(git(root, "remote", "get-url", "origin"))
        except ValueError as exc:
            raise UpdateError("无法解析 origin 地址，请检查 Git 远端设置。") from exc
        if remote.scheme in ("http", "https"):
            env = download_environment(proxy_mode, host=remote.hostname)
            # A remote-specific override wins over saved Git proxies, including URL-specific ones.
            # Keep any proxy credentials in the child's environment, never on the command line.
            if proxy_mode == "tun":
                options = ["-c", "remote.origin.proxy="]
            elif proxy_mode == "system":
                key = remote.scheme + "_proxy"
                if not env.get(key):
                    raise UpdateError(
                        "没有检测到系统代理，请开启系统代理，或在使用 TUN 时选择 TUN 模式。"
                    )
                options = ["--config-env=remote.origin.proxy=" + key]
    env["GIT_TERMINAL_PROMPT"] = "0"
    result = subprocess.run(
        ["git", *options, *args],
        cwd=root,
        capture_output=True,
        timeout=120,
        check=False,
        env=env,
    )
    if result.returncode:
        if proxy_mode is not None:
            # Git diagnostics can contain authenticated URLs. Only expose a classified error.
            error = result.stderr.lower()
            if b"proxy" in error or b"407" in error:
                raise UpdateError(
                    "无法通过代理连接远端，请检查代理地址、端口和认证，或切换下载代理模式。"
                )
            if b"ssl" in error or b"certificate" in error:
                raise UpdateError("远端证书或 TLS 连接失败，请检查代理和系统证书。")
            if any(s in error for s in (b"resolve host", b"connect", b"timed out", b"network")):
                raise UpdateError("无法连接 Git 远端，请检查 DNS、网络和下载代理模式。")
        raise UpdateError("Git 操作失败，请检查仓库、网络和 origin/main 权限。")
    return result.stdout.decode("utf-8", "replace").strip()


def revision(root):
    try:
        return git(root, "branch", "--show-current"), git(root, "rev-parse", "HEAD")
    except (OSError, UpdateError, subprocess.TimeoutExpired):
        return None, None


def inspect(root, supervised, fetch=False, proxy_mode="auto"):
    branch, commit = revision(root)
    result = {
        "branch": branch,
        "commit": commit,
        "target": "origin/main",
        "target_commit": None,
        "behind": None,
        "commits": [],
        "files_changed": None,
        "checked_at": time.time() if fetch else None,
        "can_update": False,
        "block_reason": None,
    }
    try:
        if not commit:
            raise UpdateError("当前目录不是 Git 仓库，请使用完整克隆。")
        if fetch:
            git(
                root,
                "fetch",
                "--no-tags",
                "origin",
                "main:refs/remotes/origin/main",
                proxy_mode=proxy_mode,
            )
        target = git(root, "rev-parse", "refs/remotes/origin/main")
        result["target_commit"] = target
        result["behind"] = int(git(root, "rev-list", "--count", "HEAD.." + target))
        result["files_changed"] = len(git(root, "diff", "--name-only", "HEAD", target).splitlines())
        for line in git(
            root, "log", "-30", "--format=%H%x09%at%x09%an%x09%s", "HEAD.." + target
        ).splitlines():
            # A commit may have an empty subject or author. git() trims the last tab.
            sha, stamp, author, subject = (line.split("\t", 3) + ["", "", ""])[:4]
            result["commits"].append(
                {
                    "commit": sha,
                    "subject": subject or "（无说明）",
                    "author": author,
                    "at": float(stamp) if stamp.isdigit() else None,
                }
            )
        if branch != "main":
            raise UpdateError("请切换到 main 分支后再更新。")
        if git(root, "status", "--porcelain"):
            raise UpdateError("工作区有未提交的改动，请先处理后再更新。")
        if git(root, "merge-base", "HEAD", target) != commit:
            raise UpdateError("本地提交与 origin/main 不一致，无法快进，请手动处理。")
        if target == commit:
            raise UpdateError("已是最新版本。")
        result["can_update"] = True
    except subprocess.TimeoutExpired:
        result["block_reason"] = "Git 操作超时，请检查网络和下载代理模式后重试。"
    except (UpdateError, OSError) as exc:
        result["block_reason"] = (
            str(exc) if isinstance(exc, UpdateError) else "检查失败，请确认 Git 已安装且网络可用。"
        )
    if not supervised and (not fetch or result["target_commit"]):
        result.update(can_update=False, block_reason="请使用 python supervisor.py 启动服务后再更新。")
    return result


def marker(root):
    """Where an unfinished update is recorded. It must be readable without the application."""
    try:
        return (root / git(root, "rev-parse", "--git-path", "rag-update.json")).resolve()
    except (OSError, UpdateError, subprocess.TimeoutExpired):
        return None


def unfinished(root):
    path = marker(root)
    return read(path) if path else {}


def idle():
    return {
        "phase": "idle",
        "from": None,
        "to": None,
        "error": None,
        "started_at": None,
        "finished_at": None,
        "log": [],
    }


def progress(data, phase, message, **changes):
    path = data / "update.json"
    state = idle() | read(path)
    if "started_at" in changes:
        state = idle()
    state.update(phase=phase, **changes)
    state["log"].append(message)
    if phase in ("failed", "rolled_back", "done"):
        state["finished_at"] = time.time()
    write(path, state)


def preflight(root, expected, previous=None, proxy_mode="auto"):
    result = inspect(root, True, fetch=previous is None, proxy_mode=proxy_mode)
    if not result["can_update"]:
        raise UpdateError(result["block_reason"])
    if result["target_commit"] != expected or previous and result["commit"] != previous:
        raise UpdateError("版本已经变化，请重新检查更新。")
    return result["commit"]


def install(root, proxy_mode):
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "."]
    if shutil.which("uv"):
        command = ["uv", "pip", "install", "--python", sys.executable, "."]
    subprocess.run(
        command,
        cwd=root,
        env=download_environment(proxy_mode),
        check=True,
        timeout=900,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class Supervisor:
    def __init__(self, root, path, data):
        self.root = root
        self.path = path
        self.data = data
        self.control = data / "control.json"
        self.child = None
        self.nonce = None

    def launch(self):
        self.nonce = secrets.token_hex(32)
        self.control.unlink(missing_ok=True)
        # Windows can only ask a process group to stop. Terminating it outright
        # would skip the cleanup and leave the model processes running.
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
        self.child = subprocess.Popen(
            [sys.executable, str(self.root / "rag_service.py")],
            **group,
            cwd=self.root,
            env=os.environ | {"RAG_SUPERVISOR": self.nonce, "RAG_CONFIG": str(self.path)},
        )

    def check(self, request):
        progress(self.data, "restarting", "正在启动服务")
        self.launch()
        progress(self.data, "checking_models", "正在检查服务及已选择的模型")
        deadline = time.monotonic() + 300
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{request['port']}/health"
        probe = urllib.request.Request(url, headers={"X-Rag-Supervisor": self.nonce})
        while time.monotonic() < deadline and self.child.poll() is None:
            try:
                with opener.open(probe, timeout=2) as response:
                    health = json.load(response)
                if not isinstance(health, dict):
                    raise TypeError
                if health.get("instance") == self.nonce and health.get("loaded"):
                    models = health.get("models")
                    for role, id in request["models"].items():
                        if not isinstance(models, dict) or models.get(role) != id:
                            raise UpdateError("更新后模型未能重新加载。")
                    return
            except (OSError, ValueError, TypeError):
                pass
            time.sleep(0.4)
        raise UpdateError("服务健康检查失败，请检查端口和启动日志。")

    def stop(self):
        if not self.child or self.child.poll() is not None:
            return
        try:
            if os.name == "nt":
                self.child.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                self.child.terminate()
            forced = False
        except OSError:
            self.child.terminate()
            forced = True
        try:
            self.child.wait(20)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
            forced = True
        if forced:
            # Models started by a service that did not get to clean up.
            subprocess.run(
                [sys.executable, "-m", "rag.llama", str(self.data)],
                cwd=self.root,
                timeout=60,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def begin(self, request):
        """Survives a power cut or a stopped supervisor halfway through the update."""
        shutil.copy2(self.path, self.data / "config.before-update.yaml")
        path = marker(self.root)
        if not path:
            raise UpdateError("无法记录更新状态，请检查 Git 仓库。")
        write(
            path,
            {"request": request, "config": str(self.path.resolve()), "data": str(self.data.resolve())},
        )

    def finish(self):
        path = marker(self.root)
        if path:
            path.unlink(missing_ok=True)

    def apply(self, request):
        previous = request["from"]
        target = request["to"]
        try:
            preflight(self.root, target, previous)
            self.begin(request)
        except (OSError, UpdateError, subprocess.SubprocessError) as exc:
            error = str(exc) if isinstance(exc, UpdateError) else "更新前检查失败，请检查磁盘和 Git。"
            progress(self.data, "failed", error, error=error)
            self.launch()
            return
        try:
            progress(self.data, "updating", "正在快进到已确认提交", **{"from": previous, "to": target})
            git(self.root, "merge", "--ff-only", target)
            progress(self.data, "dependencies", "正在安装依赖")
            install(self.root, request.get("download_proxy", "auto"))
            self.check(request)
            self.finish()
            progress(self.data, "done", "更新完成，服务和模型已就绪")
        except Exception as exc:  # noqa: BLE001
            self.stop()
            self.rollback(
                request, str(exc) if isinstance(exc, UpdateError) else "依赖安装或服务启动失败。"
            )

    def rollback(self, request, error):
        """Leaves a running service in every case. A failed rollback is tried again at the next start."""
        previous = request["from"]
        try:
            head = git(self.root, "rev-parse", "HEAD")
            if (
                head not in (previous, request["to"])
                or git(self.root, "branch", "--show-current") != "main"
            ):
                # Somebody repaired the checkout by hand. Do not touch it again.
                self.finish()
                raise UpdateError("工作区已发生变化。")
            progress(self.data, "updating", "正在恢复原版本", error=error)
            # --keep refuses to overwrite local edits made during the update.
            git(self.root, "reset", "--keep", previous)
            backup = self.data / "config.before-update.yaml"
            if backup.is_file():
                shutil.copy2(backup, self.path)
            install(self.root, request.get("download_proxy", "auto"))
            self.check(request)
            self.finish()
            progress(self.data, "rolled_back", "已恢复原提交、配置、依赖和服务。", error=error)
        except Exception:  # noqa: BLE001
            if not self.child or self.child.poll() is not None:
                self.launch()
            progress(self.data, "failed", "回滚未完成，请检查工作区和依赖并手动恢复。", error=error)

    def run(self):
        try:
            interrupted = unfinished(self.root).get("request")
            if interrupted:
                self.rollback(interrupted, "上次更新中途停止。")
            else:
                self.launch()
            while True:
                code = self.child.wait()
                request = read(self.control)
                if request.get("nonce") != self.nonce:
                    return code
                if request["action"] == "apply":
                    self.apply(request)
                else:
                    try:
                        self.check(request)
                        progress(self.data, "done", "服务已重启")
                    except UpdateError as exc:
                        progress(self.data, "failed", str(exc), error=str(exc))
                        if self.child.poll() is not None:
                            return self.child.returncode
        finally:
            self.stop()
