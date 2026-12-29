import os
import sqlite3
import threading
import time

from . import knowledge, mineru, update
from .auth import Auth, setup_code
from .catalog import Catalog
from .cleanup import FolderCleanup
from .config import ROOT, Problem
from .graph import Graph
from .indexing import Index
from .jobs import Cancelled, Jobs
from .legacy_indexes import LegacyIndexes
from .models import Models
from .scheduler import Scheduler
from .uploads import Uploads
from .watch import Watcher


class Service:
    def __init__(self, settings):
        self.settings = settings
        self.db = Catalog(settings.data)
        self.auth = Auth(settings, self.db)
        self.models = Models(settings, self.db)
        self.index = Index(settings, self.db, self.models)
        self.graph = Graph(self.db, self.index)
        self.watch = Watcher(settings, self.db, self.index)
        self.cleanup = FolderCleanup(self.index, self.watch.stop)
        self.legacy = LegacyIndexes(self.watch)
        self.jobs = Jobs(self.db, self.dispatch)
        self.started = time.time()
        self.loaded = False
        self.nonce = os.getenv("RAG_SUPERVISOR")
        self.update = update.inspect(ROOT, bool(self.nonce))
        # Git can move on disk while this process still has the old modules loaded.
        self.started_commit = self.update["commit"]
        self.control_lock = threading.Lock()
        self.stopping = False
        self.pending_update = None
        self.shutdown_at = None
        self.reason = None
        self.exit = None
        self.stop = self.models.stop
        self.scheduler = Scheduler(self)
        self.index.scheduler = self.scheduler
        self.uploads = Uploads(self)
        self.bootstrapped = None
        self.worker = threading.Thread(target=self.startup, name="models", daemon=True)

    def startup(self):
        self.models.restore()
        self.loaded = True
        if self.stop.is_set():
            return
        self.watch.thread.start()
        self.bootstrap()
        self.models.monitor(self.stop, self.bootstrap)

    def bootstrap(self):
        """Existing main users with a configured endpoint should not have to
        re-select it manually to build their first version."""
        model = self.models.use("embedding")
        if (
            not model
            or model is self.bootstrapped
            or self.db.active()
            or not self.settings.cfg.embedding.endpoint
        ):
            return
        self.bootstrapped = model
        try:
            with self.watch.lock:
                self.index.build(self.models.progress())
        except Cancelled:
            return
        except Exception:  # noqa: BLE001
            self.db.log("首次向量索引失败，请在管理页检查模型后重建。", "ERROR")

    def start(self):
        if not self.settings.cfg.access.password_hash:
            print("管理员一次性设置码", setup_code(self.settings), flush=True)
        self.uploads.worker.start()
        self.cleanup.worker.start()
        self.legacy.worker.start()
        self.worker.start()

    def close(self):
        self.watch.stop.set()
        self.jobs.stop()
        self.models.abort()
        self.scheduler.close()
        self.uploads.close()
        self.jobs.close()
        if self.worker.is_alive():
            self.worker.join()
        self.watch.close()
        self.cleanup.close()
        self.legacy.close()
        # Model clients may close and be restored while the service is live.
        # The lexical executor must outlive them but stop before SQLite closes.
        self.models.inference.close()
        try:
            self.models.close()
        finally:
            self.db.close()
        if self.pending_update is not None:
            # Only a clean shutdown may hand Git to the supervisor. abort() signals the
            # processes, while close() above waits for them and closes external sessions.
            update.progress(self.settings.data, "stopping", "模型已卸载，正在停止服务")
            update.write(self.settings.data / "control.json", self.pending_update | {"action": "apply"})

    def folders_changed(self, changed):
        self.cleanup.wake.set()
        self.legacy.wake.set()
        if not changed:
            return None
        try:
            if self.stopping or self.stop.is_set():
                raise Problem("服务正在停止。")
            return self.jobs.schedule_scan(changed)
        except (Problem, sqlite3.Error) as exc:
            # The YAML and folder rows are already committed.
            detail = str(exc) if isinstance(exc, Problem) else type(exc).__name__
            self.db.log_background(f"文件夹已保存，未能启动自动扫描。{detail}", "WARNING")
            self.watch.request_scan()
            return None

    def dispatch(self, job, kind, **kwargs):
        if kind == "knowledge_backfill":
            return knowledge.backfill(self, job)
        if kind == "model_load":
            return self.models.load(job, **kwargs)
        if kind in ("index_activate", "index_build"):
            return self.index.build(job, **kwargs)
        if kind == "engine_install":
            return mineru.install(self.settings.data, job, self.settings.cfg.download_proxy)
        if kind == "book":
            return self.watch.process_book(job, **kwargs)
        if kind == "ingest" or (kind == "scan" and "folder_ids" in kwargs):
            # A long scan must not prevent cancellation of a waiting file retry.
            job("等待当前扫描完成")
            while not self.watch.lock.acquire(timeout=0.1):
                job.check()
            try:
                if kind == "ingest":
                    job("处理文件")
                    doc = self.watch.document(kwargs["id"])
                    if kwargs.get("book") and doc["book_id"]:
                        return self.watch.process_book(job, doc["book_id"], False, doc["doc_id"])
                    return {"chunks": self.index.ingest(doc, job, kwargs["force"])}
                ids = self.jobs.claim_scan(job)
                job("扫描文件夹")
                return self.watch.scan(job, automatic=True, folder_ids=ids)
            finally:
                self.watch.lock.release()
        return self.watch.scan(job, **kwargs)

    def check_update(self):
        if not self.control_lock.acquire(False):
            raise Problem("服务正在处理其他操作，请稍后重试。", 409)
        try:
            if self.stopping:
                raise Problem("服务正在停止，请稍后重试。", 409)
            update.progress(self.settings.data, "fetching", "正在获取远端提交", started_at=time.time())
            self.update = update.inspect(ROOT, bool(self.nonce), True, self.settings.cfg.download_proxy)
            error = self.update["block_reason"] if not self.update["target_commit"] else None
            update.progress(
                self.settings.data,
                "failed" if error else "done",
                error or "已获取远端提交",
                error=error,
            )
            return self.update_status()
        finally:
            self.control_lock.release()

    def update_status(self):
        progress = update.read(self.settings.data / "update.json") or update.idle()
        # Fetch runs entirely in this process. Unlike an update handed to the
        # supervisor, a fetch left over from a previous process cannot resume.
        if progress.get("phase") == "fetching" and not self.control_lock.locked():
            progress = update.idle()
        return self.update | {
            "started_commit": self.started_commit,
            "supervised": bool(self.nonce),
            "download_proxy": self.settings.cfg.download_proxy,
            "progress": progress,
        }

    def require_idle(self, force):
        # The background scan resumes after a restart. Explicit work does not.
        scanning = self.watch.sync_state["running"] and not self.watch.automatic
        if self.stopping or not force and (self.jobs.live or scanning):
            raise Problem("有任务正在运行，请等待完成后重试。", 409)

    def request(self, action, expected=None, force=False, reason=None, *, checked_at=None):
        if action != "shutdown" and not self.nonce:
            raise Problem("请使用 python supervisor.py 启动服务。", 409)
        if not self.control_lock.acquire(False):
            raise Problem("服务正在处理其他操作。", 409)
        try:
            self.require_idle(force)
            if action != "shutdown":
                previous = None
                mode = self.settings.cfg.download_proxy
                branch, target = self.update["branch"], self.update["target"]
                applying = action == "apply"
                if applying:
                    # Different branches can point to the same target commit. Bind
                    # the manager's confirmation to the check that opened its dialog.
                    if (
                        not self.update["can_update"]
                        or expected != self.update["target_commit"]
                        or (checked_at is not None and checked_at != self.update["checked_at"])
                    ):
                        raise Problem("更新信息已失效，请重新检查更新。", 409)
                    try:
                        previous = update.preflight(
                            ROOT, expected, proxy_mode=mode, branch=branch, target=target
                        )
                    except update.UpdateError as exc:
                        if exc.status is not None:
                            self.update = exc.status
                            update.progress(
                                self.settings.data,
                                "failed",
                                str(exc),
                                started_at=self.update["checked_at"],
                                error=str(exc),
                            )
                        raise Problem(str(exc), 409) from None
                    if previous != self.update["commit"]:
                        self.update = update.inspect(ROOT, True)
                        raise Problem("本地提交已变化，请重新检查更新。", 409)
                    # Fetching can take minutes, during which new jobs can start.
                    self.require_idle(force)
                request = {
                    "nonce": self.nonce,
                    "action": "unload_models" if applying else action,
                    "from": previous,
                    "to": expected,
                    "branch": branch,
                    "target": target,
                    # After a power cut the supervisor can rediscover the proxy without storing credentials.
                    "download_proxy": mode,
                    "port": self.settings.cfg.server.port,
                    "models": self.models.expected(),
                }
                update.progress(
                    self.settings.data,
                    "unloading_models" if applying else "stopping",
                    "正在卸载使用中的模型" if applying else "正在停止服务",
                    started_at=time.time(),
                    **{"from": previous, "to": expected},
                )
                update.write(self.settings.data / "control.json", request)
                if applying:
                    self.pending_update = request
            self.stopping = True
            self.shutdown_at = time.time()
            self.reason = reason or action
            if self.exit:
                self.exit()
            return {"status": "shutting_down"}
        finally:
            self.control_lock.release()
