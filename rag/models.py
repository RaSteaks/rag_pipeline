import json
import os
import struct
import subprocess
import threading
import time
from pathlib import Path

from . import placement
from .catalog import encode
from .config import Problem
from .inference import Inference
from .jobs import Cancelled, Progress
from .llama import Client, cleanup, digest, find_server, gguf, memory_status, server_process_options

ROLES = ("embedding", "reranker")


def external(role, endpoint, model):
    return {
        "role": role,
        "runtime": "external",
        "name": model,
        "endpoint": endpoint,
        "model_id": digest([endpoint, model]),
    }


class Models:
    def __init__(self, settings, db):
        self.settings = settings
        self.db = db
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.clients = {}
        self.inference = Inference()
        self.pending = {}
        self.starting = None
        self.errors = {}
        # Selected models that are down. The monitor keeps trying to bring them back.
        self.wanted = {}
        self.failures = {}
        self.paused = False
        self.files = {}
        self.circuit = {"failures": 0, "until": 0.0}
        self.applied = {role: self.options(role) for role in ROLES}
        cleanup(settings.data)

    def progress(self):
        """Background work that ends when the service stops."""
        return Progress(self.db, stop=self.stop)

    def options(self, role):
        cfg = getattr(self.settings.cfg, role)
        return [
            cfg.endpoint,
            cfg.model,
            cfg.enabled,
            cfg.api_key,
            cfg.max_in_flight,
            cfg.batch_tokenize,
        ]

    def outdated(self):
        """The configuration file names other models than the running ones."""
        return any(self.applied[role] != self.options(role) for role in ROLES)

    def silent(self):
        """Embedding is off on purpose. New files get keyword search only for now."""
        return self.paused or not self.settings.cfg.embedding.enabled

    def use(self, role):
        """The model that may receive text right now."""
        if self.paused or not getattr(self.settings.cfg, role).enabled:
            return None
        client = self.clients.get(role)
        return client if client and self.alive(client) else None

    def for_build(self):
        # An unavailable candidate must not silently select the current model.
        if not self.settings.cfg.embedding.enabled:
            return None
        candidate = self.clients.get("candidate")
        if candidate:
            return candidate if self.alive(candidate) else None
        return self.use("embedding")

    def alive(self, client):
        return not client.down and (not client.process or client.process.poll() is None)

    def available(self):
        items = []
        for directory in self.settings.cfg.models.directories:
            try:
                root = Path(directory).expanduser()
            except RuntimeError:  # Unknown home directory, keep other model folders available.
                continue
            if not os.path.isdir(root):
                continue
            for path in root.glob("**/*.gguf"):
                try:
                    path = path.resolve()
                    stat = path.stat()
                    key = (path, stat.st_size, stat.st_mtime_ns)
                    if key not in self.files:
                        self.files[key] = gguf(path)
                    items.append(self.files[key])
                except (OSError, ValueError, struct.error):
                    continue
        return items

    def placement(self, model_id, device, reserve_mb, cpu_moe):
        memory = memory_status(self.settings)
        if not model_id:
            return memory | {"plan": None}
        item = next((m for m in self.available() if m["model_id"] == model_id), None)
        if not item:
            raise Problem("未找到该 GGUF，请刷新模型目录。", 404)
        try:
            info = gguf(Path(item["path"]), weights=True)
        except (OSError, ValueError, struct.error):
            raise Problem("无法读取模型的权重信息，请检查 GGUF 文件。", 409) from None
        if info["model_id"] != model_id:
            raise Problem("模型文件已更新，请重新选择。", 409)
        return memory | {
            "plan": placement.plan(info, memory, device=device, reserve_mb=reserve_mb, cpu_moe=cpu_moe)
        }

    def select(self, role, model_id, options):
        for item in self.available():
            if item["model_id"] == model_id:
                layers = options.get("n_gpu_layers", -1)
                if layers != -1 and options.get("gpu_reserve_mb") is not None:
                    raise Problem("只有自动分配可以设置预留显存。")
                if layers == 0 and options.get("gpu_device"):
                    raise Problem("仅使用 CPU 时不能指定 GPU 设备。")
                cpu_moe = options.get("n_cpu_moe", 0)
                if cpu_moe:
                    if not item["is_moe"]:
                        raise Problem("只有 MoE 模型可以单独设置专家权重。")
                    if layers == 0:
                        raise Problem("仅使用 CPU 时全部权重已在系统内存中，无需设置专家层数。")
                    if item["n_layer"] and cpu_moe > item["n_layer"]:
                        raise Problem(f"专家层数不能超过模型的 {item['n_layer']} 层。")
                return (
                    item
                    | {
                        "runtime": "managed",
                        "role": role,
                        "n_ctx": min(item["n_ctx_train"] or 2048, 2048),
                        "parallel": 1,
                        "n_gpu_layers": -1,
                        "n_cpu_moe": 0,
                    }
                    | options
                )
        raise Problem("未找到该 GGUF，请刷新模型目录。", 404)

    def state(self, slot):
        client = self.clients.get(slot)
        spec = self.pending.get(slot) or (client.spec if client else {})
        state = "ready" if client else "not_selected"
        error = self.errors.get(slot, (None, None))[1]
        if slot in ROLES and not getattr(self.settings.cfg, slot).enabled:
            state = "disabled"
        elif client and not self.alive(client):
            state = "failed"
            error = client.down or "模型进程已退出，正在重新启动。"
        if slot == "embedding" and self.paused:
            state = "stopped"
        if slot in self.pending:
            state = "loading"
        if slot in self.errors and state not in ("disabled", "loading") and not client:
            state = "failed"
            spec = self.errors[slot][0]
        return {
            "state": state,
            "model_id": spec.get("model_id"),
            "name": spec.get("name"),
            "runtime": spec.get("runtime", "managed"),
            "error": error,
            "profile": client.profile if client else None,
        }

    def describe(self):
        path = find_server(self.settings)
        version = None
        if path:
            try:
                proc = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    timeout=4,
                    check=False,
                    **server_process_options(path),
                )
                if proc.returncode == 0:
                    output = (proc.stdout or proc.stderr).decode(errors="replace").strip()
                    version = output[:512] or None
            except (OSError, subprocess.TimeoutExpired):
                version = None
        candidate = None
        if "candidate" in self.clients or "candidate" in self.pending or "candidate" in self.errors:
            job = self.db.one(
                "SELECT job_id FROM jobs WHERE kind IN ('model_load','index_build') AND state='running' ORDER BY created_at DESC"
            )
            candidate = {"model": self.state("candidate"), "job_id": job["job_id"] if job else None}
        return {
            "llama_server": {
                "configured_path": self.settings.cfg.models.llama_server_path,
                "found": bool(path),
                "path": path,
                "version": version,
            },
            "directories": self.settings.cfg.models.directories,
            "items": self.available(),
            "embedding": self.state("embedding"),
            "reranker": self.state("reranker"),
            "candidate": candidate,
        }

    def record(self, db, slot, client):
        # Remember what the configuration said, to notice a later edit of the file.
        role = client.spec["role"]
        spec = client.spec | {"config": self.options(role)[:2]}
        if slot == "candidate" and self.paused:
            # A restart between selection and build must not load both models.
            spec["save_memory"] = True
        db.execute(
            "INSERT OR REPLACE INTO profiles VALUES(?,?,?)",
            (
                slot,
                encode(spec),
                encode(client.profile),
            ),
        )

    def swap(self, slot, client):
        """Retire retries together with their slot. Close the old process outside the catalog lock."""
        old = self.clients.pop(slot, None)
        if slot == "reranker":
            self.inference.scores.clear()
        elif slot == "embedding":
            self.inference.vectors.clear()
            self.inference.candidates.clear()
        if client:
            self.clients[slot] = client
        self.errors.pop(slot, None)
        self.wanted.pop(slot, None)
        self.failures.pop(slot, None)
        return old

    def replace(self, slot, client):
        old = self.swap(slot, client)
        if old and old != client:
            old.close()

    def enable(self, role, value):
        cfg = getattr(self.settings.cfg, role)
        if cfg.enabled != value:
            self.settings.save(**{role: cfg.model_dump() | {"enabled": value}})
        self.applied[role] = self.options(role)

    def drop(self, slot):
        with self.lock:
            if slot == "reranker":
                self.enable(slot, False)
            self.db.write("DELETE FROM profiles WHERE role=?", (slot,))
            self.replace(slot, None)
            if slot == "candidate" and self.paused:
                self.resume("embedding")

    def resume(self, role):
        """A failed low-memory switch leaves the published index and reranker profile intact."""
        if role == "embedding":
            self.paused = False
        if self.stop.is_set() or not getattr(self.settings.cfg, role).enabled or role in self.clients:
            return
        row = (
            self.db.active()
            if role == "embedding"
            else self.db.one("SELECT spec FROM profiles WHERE role='reranker'")
        )
        if not row:
            return
        spec = json.loads(row["spec"])
        spec.pop("config", None)
        try:
            self.load(self.progress(), spec, role)
        except Problem:
            self.wanted[role] = spec
            self.db.log("旧模型暂时无法恢复，稍后将自动重试。", "WARNING")

    def place(self, spec, slot=None):
        """Vectors of different models do not mix. Another model waits for its own index."""
        role = spec["role"]
        if role != "embedding":
            return role
        active = self.db.active()
        if slot == "candidate" or not active:
            return slot or "candidate"
        same = json.loads(active["spec"])["model_id"] == spec["model_id"]
        return "embedding" if same else "candidate"

    def load(self, job, spec=None, slot=None, strategy="keep_search"):
        with self.lock:
            job.check()
            if spec is None:
                # Read late. Another model may have been selected while this waited.
                row = self.db.one("SELECT spec FROM profiles WHERE role=?", (slot,), True)
                spec = json.loads(row["spec"])
                spec.pop("config", None)
            role = spec["role"]
            active = self.db.active()
            selected = slot is None
            slot = self.place(spec, slot)
            if not selected and not getattr(self.settings.cfg, role).enabled:
                raise Problem("模型已停用。", 409)
            if role == "embedding" and self.paused and (selected or slot == "embedding"):
                raise Problem("请先完成或放弃当前的模型更换。", 409)
            release = (
                selected
                and strategy == "save_memory"
                and (role == "reranker" or active is not None)
                and role in self.clients
            )
            if (
                release
                and role == "embedding"
                and ("candidate" in self.clients or "candidate" in self.wanted)
            ):
                raise Problem("请先放弃当前候选模型再使用节省显存模式。", 409)
            self.pending[slot] = spec
            self.errors.pop(slot, None)
            candidate = self.starting = Client(self.settings, spec)
            try:
                job("加载模型")
                if release:
                    # Wait for the old process to exit before allocating the new one.
                    if role == "embedding":
                        self.paused = True
                    self.replace(role, None)
                candidate.launch(job)
                job.check()
                if (
                    slot == "embedding"
                    and active
                    and (
                        candidate.profile["n_embd"] != active["dimension"]
                        or candidate.profile["max_input_tokens"] < active["target_tokens"]
                    )
                ):
                    if not selected:
                        raise Problem("向量维度或上下文与当前索引不符，请重新选择模型。", 409)
                    self.pending.pop(slot, None)
                    slot = "candidate"
                if selected:
                    self.enable(role, True)
                with self.db.transaction() as db:
                    self.record(db, slot, candidate)
                    if slot == "embedding" and active:
                        # Process placement can change without rebuilding the stored input format.
                        previous = json.loads(active["spec"])
                        fields = dict(spec)
                        for key in ("document_prefix", "chunk_version"):
                            if key in previous:
                                fields[key] = previous[key]
                            else:
                                fields.pop(key, None)
                        db.execute("UPDATE versions SET spec=? WHERE state='active'", (encode(fields),))
                    if selected and slot == "embedding":
                        db.execute("DELETE FROM profiles WHERE role='candidate'")
                self.replace(slot, candidate)
                if role == "reranker":
                    self.circuit = {"failures": 0, "until": 0.0}
                if selected and slot == "embedding":
                    self.paused = False
                    self.replace("candidate", None)
                self.pending.pop(slot, None)
                return self.state(slot)
            except Exception as exc:
                candidate.close()
                if release:
                    self.resume(role)
                if isinstance(exc, Cancelled) or job.stop.is_set():
                    raise Cancelled from exc
                self.errors[slot] = (
                    spec,
                    str(exc) if isinstance(exc, Problem) else "模型启动失败，请检查日志。",
                )
                if isinstance(exc, Problem):
                    raise
                raise Problem(self.errors[slot][1], 503) from exc
            finally:
                self.starting = None
                self.pending.pop(slot, None)

    def choose(self):
        """What should run according to the last explicit choice, in the page or in the file."""
        chosen = {}
        stale = []
        for row in self.db.rows("SELECT * FROM profiles"):
            slot, spec = row["role"], json.loads(row["spec"])
            role = spec["role"]
            now = self.options(role)[:2]
            before = spec.pop("config", now)
            # The file was edited after this model was selected: it names another
            # service, or no longer names the one in use.
            if before != now and (now[0] or spec.get("endpoint") == before[0]):
                stale.append(slot)
            elif getattr(self.settings.cfg, role).enabled:
                chosen[slot] = spec
        for role in ROLES:
            endpoint, model, enabled = self.options(role)[:3]
            if (
                enabled
                and endpoint
                and role not in chosen
                and not (role == "embedding" and "candidate" in chosen)
            ):
                spec = external(role, endpoint, model or role)
                chosen[self.place(spec, role)] = spec
        if chosen.get("candidate", {}).get("save_memory"):
            chosen.pop("embedding", None)
        return chosen, stale

    def ready_ids(self):
        # A health probe can run while the startup worker publishes the next client.
        return {slot: c.spec["model_id"] for slot, c in self.clients.copy().items() if self.alive(c)}

    def expected(self):
        """Running models that must come back after a restart."""
        running = self.ready_ids()
        return {
            slot: spec["model_id"]
            for slot, spec in self.choose()[0].items()
            if running.get(slot) == spec["model_id"]
        }

    def restore(self):
        self.applied = {role: self.options(role) for role in ROLES}
        chosen, stale = self.choose()
        for slot in stale:
            self.db.write("DELETE FROM profiles WHERE role=?", (slot,))
        # Restore the published search models before the candidate. Profile insertion
        # order changes when a selection is saved and must not decide GPU allocation.
        for slot in (*ROLES, "candidate"):
            if slot not in chosen:
                continue
            spec = chosen[slot]
            if slot == "candidate" and spec.pop("save_memory", False):
                self.paused = True
            try:
                self.load(self.progress(), spec, slot)
            except Cancelled:
                return
            except Problem as exc:
                self.wanted[slot] = spec
                self.db.log(f"恢复 {slot} 模型 {spec['name']} 失败。{exc} 稍后自动重试。", "ERROR")

    def tend(self):
        """Bring back models that crashed or could not be reached before."""
        for slot, client in list(self.clients.items()):
            if client.process and client.process.poll() is not None:
                self.replace(slot, None)
                self.wanted[slot] = client.spec
                self.errors[slot] = (client.spec, "模型进程已退出，正在重新启动。")
        for slot, spec in list(self.wanted.items()):
            if not getattr(self.settings.cfg, spec["role"]).enabled:
                continue
            now = time.monotonic()
            delay, until = self.failures.get(slot, (1, 0))
            if now < until:
                continue
            if now > until + 600:
                delay = 1
            self.failures[slot] = (min(delay * 2, 300), now + delay)
            try:
                self.load(self.progress(), spec, slot)
            except Problem:
                self.db.log("模型仍不可用，稍后自动重试。", "WARNING")

    def check_external(self):
        for client in list(self.clients.values()):
            if not client.process and getattr(self.settings.cfg, client.spec["role"]).enabled:
                offline = client.ping()["status"] == "offline"
                client.down = "外部模型无法连接，恢复后会自动继续使用。" if offline else None

    def monitor(self, stop, then=None):
        checked = time.monotonic()
        while not stop.wait(1):
            try:
                if self.lock.acquire(False):
                    try:
                        self.tend()
                    finally:
                        self.lock.release()
                if time.monotonic() - checked > 15:
                    self.check_external()
                    checked = time.monotonic()
                if then:
                    then()
            except Cancelled:
                return
            except Exception as exc:  # noqa: BLE001
                self.db.log(f"模型检查失败（{type(exc).__name__}），稍后重试。", "ERROR")

    def rerank_failed(self):
        cfg = self.settings.cfg.reranker
        self.circuit["failures"] += 1
        if self.circuit["failures"] >= cfg.circuit_breaker_failures:
            self.circuit["until"] = time.time() + cfg.circuit_breaker_cooldown_seconds
            self.db.log("重排连续失败，已暂停使用一段时间。", "WARNING")

    def abort(self):
        """Stop managed processes first, so that requests waiting for them fail at once."""
        self.stop.set()
        for client in [*self.clients.values(), self.starting]:
            if client and client.process:
                client.terminate()

    def close(self):
        self.inference.vectors.clear()
        self.inference.scores.clear()
        for client in self.clients.values():
            client.close()
        self.clients.clear()
