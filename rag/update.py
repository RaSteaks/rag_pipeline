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
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .proxy import download_environment

MODEL_LABELS = {"embedding": "Embedding", "reranker": "Reranker", "candidate": "候选 Embedding"}


class UpdateError(Exception):
    def __init__(self, message, *, status=None):
        super().__init__(message)
        # A rejected pull can still have fetched a newer tip, or lost the
        # upstream. Let the manager replace its old comparison in either case.
        self.status = status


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


def git(root, *args, proxy_mode=None, remote_name="origin"):
    options = []
    env = os.environ.copy()
    if proxy_mode is not None:
        try:
            remote = urlsplit(git(root, "remote", "get-url", remote_name))
        except ValueError as exc:
            raise UpdateError("无法解析仓库地址，请检查 Git 远端设置。") from exc
        if remote.scheme in ("http", "https"):
            env = download_environment(proxy_mode, host=remote.hostname)
            # A remote-specific override wins over saved Git proxies, including URL-specific ones.
            # Keep any proxy credentials in the child's environment, never on the command line.
            if proxy_mode == "tun":
                options = ["-c", f"remote.{remote_name}.proxy="]
            elif proxy_mode == "system":
                key = remote.scheme + "_proxy"
                if not env.get(key):
                    raise UpdateError(
                        "没有检测到系统代理，请开启系统代理，或在使用 TUN 时选择 TUN 模式。"
                    )
                options = [f"--config-env=remote.{remote_name}.proxy={key}"]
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
            if b"couldn't find remote ref" in error:
                raise UpdateError("远端不存在要检查的分支，请确认该分支已推送或重新设置上游。")
            if b"proxy" in error or b"407" in error:
                raise UpdateError(
                    "无法通过代理连接远端，请检查代理地址、端口和认证，或切换下载代理模式。"
                )
            if b"ssl" in error or b"certificate" in error:
                raise UpdateError("远端证书或 TLS 连接失败，请检查代理和系统证书。")
            if any(s in error for s in (b"resolve host", b"connect", b"timed out", b"network")):
                raise UpdateError("无法连接 Git 远端，请检查 DNS、网络和下载代理模式。")
        raise UpdateError("Git 操作失败，请检查仓库、网络和远端分支权限。")
    return result.stdout.decode("utf-8", "replace").strip()


def revision(root):
    try:
        return git(root, "branch", "--show-current"), git(root, "rev-parse", "HEAD")
    except (OSError, UpdateError, subprocess.TimeoutExpired):
        return None, None


def upstream(root, branch):
    if not branch:
        raise UpdateError("当前处于分离 HEAD 状态，请先切换到要更新的分支。")
    # Resolve the configured source even when a single-branch clone has no cached tracking ref.
    remote = git(root, "config", "--default", "origin", "--get", f"branch.{branch}.remote")
    ref = git(root, "config", "--default", f"refs/heads/{branch}", "--get", f"branch.{branch}.merge")
    if remote.startswith("-") or remote not in git(root, "remote").splitlines():
        raise UpdateError("未找到当前分支的远端仓库，请检查 Git 上游设置。")
    if not ref.startswith("refs/heads/") or ref == "refs/heads/HEAD":
        raise UpdateError("上游必须是远端分支，请检查 Git 上游设置。")
    git(root, "check-ref-format", ref)
    return remote, ref


def inspect(root, supervised, fetch=False, proxy_mode="auto", *, cached=False):
    branch, commit = revision(root)
    result = {
        "branch": branch,
        "commit": commit,
        "target": None,
        "target_commit": None,
        "ahead": None,
        "behind": None,
        "commits": [],
        "files_changed": None,
        "checked_at": time.time() if fetch else None,
        "can_update": False,
        "block_reason": None if supervised else "请使用 python supervisor.py 启动服务后再更新。",
    }
    try:
        if not commit:
            raise UpdateError("当前目录不是 Git 仓库，请使用完整克隆。")
        remote, ref = upstream(root, branch)
        name = remote + "/" + ref.removeprefix("refs/heads/")
        result["target"] = name
        # Only the supervisor may reuse the tracking ref after the service
        # has fetched and confirmed it. Startup has no fresh comparison yet.
        if not fetch and not cached:
            return result
        # The remote's fetch refspec may map this branch to a different local
        # tracking name. Single-branch clones may have no mapping at all.
        tracking = git(root, "for-each-ref", "--format=%(upstream)", "refs/heads/" + branch)
        if not tracking:
            tracking = "refs/remotes/" + name
        if not tracking.startswith("refs/remotes/"):
            raise UpdateError("上游没有映射到远端跟踪引用，请检查 Git 远端设置。")
        if fetch:
            # Refresh only the remote-tracking ref, even after a force push. HEAD stays
            # untouched until the administrator confirms a fast-forward to this exact commit.
            git(
                root,
                "fetch",
                "--no-tags",
                "--no-write-fetch-head",
                "--no-recurse-submodules",
                "--refmap=",
                "--",
                remote,
                f"+{ref}:{tracking}",
                proxy_mode=proxy_mode,
                remote_name=remote,
            )
        target = git(root, "rev-parse", "--verify", tracking + "^{commit}")
        ahead, behind = map(
            int, git(root, "rev-list", "--left-right", "--count", f"{commit}...{target}").split()
        )
        changed = len(git(root, "diff", "--name-only", commit, target).splitlines())
        commits = []
        for line in git(
            root, "log", "-30", "--format=%H%x09%at%x09%an%x09%s", f"{commit}..{target}"
        ).splitlines():
            # A commit may have an empty subject or author. git() trims the last tab.
            sha, stamp, author, subject = (line.split("\t", 3) + ["", "", ""])[:4]
            commits.append(
                {
                    "commit": sha,
                    "subject": subject or "（无说明）",
                    "author": author,
                    "at": float(stamp) if stamp.isdigit() else None,
                }
            )
        dirty = git(root, "status", "--porcelain")
        if revision(root) != (branch, commit):
            raise UpdateError("检查期间本地分支或提交已变化，请重新检查更新。")
        result.update(
            target_commit=target, ahead=ahead, behind=behind, files_changed=changed, commits=commits
        )
        if dirty:
            raise UpdateError("工作区有未提交的改动，请先处理后再更新。")
        if ahead:
            raise UpdateError(f"本地有 {ahead} 个提交不在 {name}，无法快进，请手动处理。")
        if target != commit:
            if git(root, "merge-base", commit, target) != commit:
                raise UpdateError(f"当前提交无法快进到 {name}，请手动处理。")
            result["can_update"] = supervised
    except subprocess.TimeoutExpired:
        result["block_reason"] = "Git 操作超时，请检查网络和下载代理模式后重试。"
    except (UpdateError, OSError) as exc:
        result["block_reason"] = (
            str(exc) if isinstance(exc, UpdateError) else "检查失败，请确认 Git 已安装且网络可用。"
        )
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


def preflight(root, expected, previous=None, proxy_mode="auto", *, branch=None, target=None):
    result = inspect(
        root, True, fetch=previous is None, proxy_mode=proxy_mode, cached=previous is not None
    )
    if (branch and result["branch"] != branch) or (target and result["target"] != target):
        raise UpdateError("分支或更新目标已变化，请重新检查更新。", status=result)
    if not result["can_update"]:
        raise UpdateError(result["block_reason"] or "已是最新版本。", status=result)
    if result["target_commit"] != expected or previous and result["commit"] != previous:
        raise UpdateError("版本已经变化，请重新检查更新。", status=result)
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
        progress(self.data, "checking_models", "正在等待服务按顺序加载模型")
        deadline = time.monotonic() + 300
        seen = set()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{request['port']}/health"
        probe = urllib.request.Request(url, headers={"X-Rag-Supervisor": self.nonce})
        unreachable = f"无法连接 {url}，请检查服务监听端口和启动日志。"
        failure = unreachable
        while time.monotonic() < deadline and self.child.poll() is None:
            try:
                with opener.open(probe, timeout=2) as response:
                    health = json.load(response)
                if not isinstance(health, dict):
                    raise TypeError
                if health.get("instance") != self.nonce:
                    failure = f"{url} 未返回本次启动的服务实例，请检查端口占用。"
                elif health.get("loaded"):
                    models = health.get("models")
                    for slot, model_id in request["models"].items():
                        if not isinstance(models, dict) or models.get(slot) != model_id:
                            label = MODEL_LABELS.get(slot, slot)
                            errors = health.get("model_errors")
                            detail = errors.get(slot) if isinstance(errors, dict) else None
                            raise UpdateError(f"重启后未能恢复 {label} 模型。{detail or ''}")
                    return
                else:
                    slot = health.get("loading_model")
                    label = MODEL_LABELS.get(slot, "已选择的")
                    failure = f"服务已响应，等待 {label} 模型就绪超时，请查看模型运行日志。"
                    if slot in MODEL_LABELS and slot not in seen:
                        # Give each successive load its own window. Polls of a stuck
                        # model must not keep extending the health check indefinitely.
                        seen.add(slot)
                        deadline = time.monotonic() + 300
                        progress(self.data, "checking_models", f"正在加载 {label} 模型")
            except urllib.error.HTTPError as exc:
                failure = f"{url} 返回 HTTP {exc.code}，请检查服务监听端口。"
                exc.close()
            except (ValueError, TypeError):
                failure = f"{url} 返回了无效的健康检查响应，请检查端口占用。"
            except OSError:
                failure = unreachable
            time.sleep(0.4)
        code = self.child.poll()
        if code is not None:
            raise UpdateError(f"服务子进程在就绪前退出（退出码 {code}），请查看服务启动日志。")
        raise UpdateError(failure)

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
            if request.get("action") == "unload_models":
                # The child exited before confirming that all its models were released.
                raise UpdateError("模型卸载未完成，已取消代码更新并重新启动原版本。")
            preflight(
                self.root,
                target,
                previous,
                branch=request.get("branch", "main"),
                target=request.get("target", "origin/main"),
            )
            self.begin(request)
        except (OSError, UpdateError, subprocess.SubprocessError) as exc:
            error = str(exc) if isinstance(exc, UpdateError) else "更新前检查失败，请检查磁盘和 Git。"
            progress(self.data, "failed", error, error=error)
            self.launch()
            return
        try:
            progress(self.data, "updating", "正在快进到已确认提交", **{"from": previous, "to": target})
            # A branch's mergeOptions can request a squash, which exits successfully
            # without advancing HEAD. Never install or report an unconfirmed checkout.
            git(self.root, "merge", "--ff-only", "--no-squash", target)
            if revision(self.root) != (request.get("branch", "main"), target):
                raise UpdateError("未能快进到已确认的分支和提交。")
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
            branch = git(self.root, "branch", "--show-current")
            if head not in (previous, request["to"]) or branch != request.get("branch", "main"):
                # Somebody repaired the checkout by hand. Do not touch it again.
                self.finish()
                raise UpdateError("工作区已发生变化。")
            progress(self.data, "updating", f"正在恢复原版本。{error}", error=error)
            # --keep refuses to overwrite local edits made during the update.
            git(self.root, "reset", "--keep", previous)
            backup = self.data / "config.before-update.yaml"
            if backup.is_file():
                shutil.copy2(backup, self.path)
            install(self.root, request.get("download_proxy", "auto"))
            self.check(request)
            self.finish()
            progress(self.data, "rolled_back", "已恢复原提交、配置、依赖和服务。", error=error)
        except Exception as exc:  # noqa: BLE001
            if not self.child or self.child.poll() is not None:
                self.launch()
            reason = str(exc) if isinstance(exc, UpdateError) else "请检查工作区、依赖和服务启动日志。"
            progress(self.data, "failed", f"回滚未完成。{reason}", error=error)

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
                if request["action"] in ("unload_models", "apply"):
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
