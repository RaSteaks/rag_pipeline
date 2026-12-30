"""GGUF metadata, private llama-server processes and checked HTTP inference."""

import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

from . import placement
from .budgets import StopQuery
from .catalog import encode, uid
from .config import Problem, atomic
from .inference import Slots

GPU_MEMORY_ERRORS = (
    b"out of memory",
    b"out of device memory",
    b"outofdevicememory",
    b"not enough vram",
    b"cudamalloc failed",
    b"failed to allocate buffer",
    b"failed to allocate cuda",
    b"failed to allocate metal",
    b"failed to allocate vulkan",
)
SERVER_NAMES = (
    ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server", "llama-server.exe")
)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()[:32]


def gguf(path, *, weights=False):
    # Skip tokenizer arrays and tensors without mapping multi-GB weights into memory.
    stat = path.stat()
    with path.open("rb") as stream:

        def number(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        def string(skip=False):
            n = number("Q")
            if n > stat.st_size - stream.tell():
                raise ValueError
            if skip:
                stream.seek(n, 1)
                return
            if n > 1048576:
                raise ValueError
            return stream.read(n).decode("utf-8", "replace")

        formats = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }
        if stream.read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError
        tensors = number("Q")
        fields = number("Q")
        if tensors > 1_000_000 or fields > 100_000:
            raise ValueError
        meta = {}
        for _ in range(fields):
            key = string()
            kind = number("I")
            if kind == 9:
                item, n = number("I"), number("Q")
                if n > 16_000_000:
                    raise ValueError
                if item == 8:
                    for _ in range(n):
                        string(True)
                elif item in formats:
                    stream.seek(n * struct.calcsize("<" + formats[item]), 1)
                else:
                    raise ValueError
            elif kind == 8:
                meta[key] = string()
            elif kind in formats:
                meta[key] = number(formats[kind])
            else:
                raise ValueError
        params = 0
        # Detailed placement is only needed for the selected model, never
        # for every file in a folder scan. Bound the optional offset table.
        offsets = [] if weights and tensors <= 100_000 else None
        for _ in range(tensors):
            tensor = string(skip=offsets is None)
            dims = number("I")
            if dims > 8:
                raise ValueError
            params += math.prod(number("Q") for _ in range(dims))
            if offsets is None:
                stream.seek(12, 1)
            else:
                stream.seek(4, 1)
                offsets.append((number("Q"), tensor[:128]))
        header_size = stream.tell()
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        arch = ""

    def count(key):
        value = meta.get(arch + "." + key)
        return value if type(value) is int and value > 0 else None

    experts = count("expert_count")
    pooling = {0: "none", 1: "mean", 2: "cls", 3: "last", 4: "rank"}.get(
        meta.get(arch + ".pooling_type")
    )
    name = path.stem
    hint = (name + " " + str(meta.get("general.name", ""))).lower()
    role = "other"
    if "rerank" in hint or pooling == "rank":
        role = "reranker"
    elif re.search(r"embed|bge|e5-|bert|nomic", hint) or pooling in {"mean", "cls", "last"}:
        role = "embedding"
    quant = re.search(r"(?:^|[-.])((?:I?Q\d|F16|BF16|F32)[_A-Z0-9]*)$", name.upper())
    info = {
        "model_id": digest([str(path), stat.st_size, stat.st_mtime_ns]),
        "name": name,
        "path": str(path),
        "size_bytes": stat.st_size,
        "role": role,
        "architecture": arch or None,
        "n_params": params,
        "n_ctx_train": count("context_length"),
        "n_embd": count("embedding_length"),
        "n_layer": count("block_count"),
        "n_expert": experts,
        "n_expert_used": count("expert_used_count"),
        "is_moe": bool(experts or "moe" in arch.lower()),
        "quantization": quant[1] if quant else None,
        "pooling": pooling,
    }
    alignment = meta.get("general.alignment", 32)
    if weights and meta.get("split.count", 1) != 1:
        # One shard cannot tell us the weight budget for the complete model.
        info["sharded"] = True
    elif (
        offsets
        and info["n_layer"]
        and info["n_layer"] < 1000
        and type(alignment) is int
        and 0 < alignment <= 65536
    ):
        start = header_size + (-header_size % alignment)
        info["block_sizes"] = placement.block_sizes(offsets, info["n_layer"], stat.st_size - start)
    return info


def find_server(settings):
    value = settings.cfg.models.llama_server_path.strip()
    if value:
        # Windows "Copy as path" includes quotes. An explicit location overrides PATH even if offline.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not value:
            return None
        try:
            path = settings.path.parent / Path(value).expanduser()
        except RuntimeError:  # Unknown home directory.
            return None
    else:
        found = shutil.which("llama-server")
        if not found:
            return None
        path = Path(found).absolute()

    # Invalid or unreadable settings must not prevent reopening the settings form.
    if os.path.isdir(path):
        # Check known release and CMake output locations without searching an arbitrary tree.
        subdirs = ("", "bin", "build/bin", "build/bin/Release", "bin/Release", "Release")
        candidates = (path / subdir / name for subdir in subdirs for name in SERVER_NAMES)
    elif path.name.lower() in SERVER_NAMES:
        candidates = (path,)
    else:
        # Windows may implicitly shell out for batch files.
        return None
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def server_process_options(server):
    # Release archives ship backends and shared libraries beside the executable.
    # Keep the search path local to the child, including during the version probe.
    directory = Path(server).resolve().parent
    key = {"win32": "PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(sys.platform, "LD_LIBRARY_PATH")
    env = os.environ.copy()
    env[key] = str(directory) + (os.pathsep + env[key] if env.get(key) else "")
    return {"cwd": directory, "env": env}


def memory_status(settings):
    """Probe the model host, not the computer running the browser."""
    server = find_server(settings)
    output = ""
    if server:
        try:
            probe = subprocess.run(
                [server, "--list-devices"],
                capture_output=True,
                timeout=4,
                check=False,
                **server_process_options(server),
            )
            if not probe.returncode:
                output = (probe.stdout + b"\n" + probe.stderr).decode("utf-8", "replace")
        except (OSError, subprocess.TimeoutExpired):
            # Older servers may not support enumeration. Leave manual and
            # built-in automatic loading available without inventing VRAM.
            pass
    return placement.memory_snapshot(output, installed=bool(server))


def cleanup(data):
    for file in data.glob("llama-*.pid"):
        try:
            record = json.loads(file.read_text("utf-8"))
            child = psutil.Process(record["pid"])
            args = record["args"]
            if (
                record["time"] == child.create_time()
                and args == child.cmdline()
                and record["alias"].startswith("rag-")
                and record["alias"] in args
                and Path(args[0]).name.lower() in SERVER_NAMES
                and not psutil.pid_exists(record["parent"])
            ):
                child.terminate()
                try:
                    child.wait(5)
                except psutil.TimeoutExpired:
                    child.kill()
            elif psutil.pid_exists(record["parent"]):
                continue
        except (psutil.NoSuchProcess, ValueError, KeyError, TypeError):
            pass
        except psutil.AccessDenied:
            continue
        file.unlink(missing_ok=True)


def prefix(name):
    key = name.lower()
    if "qwen3" in key and "embed" in key:
        return "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
    if "bge-" in key and "-en" in key:
        return "Represent this sentence for searching relevant passages: "
    if "bge-" in key and "-zh" in key:
        return "为这个句子生成表示以用于检索相关文章："
    if "e5-" in key:
        return "query: "
    return ""


def document_prefix(settings, name):
    configured = settings.cfg.embedding.document_prefix
    if configured is not None:
        return configured
    key = name.lower()
    return "passage: " if "e5-" in key and "instruct" not in key else ""


def ordered_rows(response, field, size, role):
    """Map provider output to the input order before results can enter shared caches."""
    rows = response.get(field) if isinstance(response, dict) else None
    if not isinstance(rows, list) or len(rows) != size:
        raise Problem(f"{role}返回的结果数量不完整，请检查模型。", 503)
    ordered = [None] * size
    for row in rows:
        index = row.get("index") if isinstance(row, dict) else None
        # JSON booleans also compare equal to integer indices in Python.
        if type(index) is not int or not 0 <= index < size or ordered[index] is not None:
            raise Problem(f"{role}返回的序号无效或重复，请检查模型。", 503)
        ordered[index] = row
    return ordered


def token_list(value):
    return isinstance(value, list) and all(type(token) is int for token in value)


class Client:
    def __init__(self, settings, spec):
        self.spec = spec
        self.settings = settings
        self.role = spec["role"]
        self.remote = getattr(settings.cfg, self.role)
        self.slots = Slots(spec.get("parallel", self.remote.max_in_flight), settings)
        self.batch_tokenize = self.remote.batch_tokenize
        self.name = spec["name"]
        self.model = self.name
        self.endpoint = spec.get("endpoint", "").removesuffix("/v1")
        self.process = None
        self.stopping = False
        self.pidfile = None
        self.profile = None
        self.byte_count = False
        self.down = None
        self.session = requests.Session()
        self.session.trust_env = False
        if (
            self.remote.api_key
            and self.endpoint
            and self.endpoint == self.remote.endpoint.removesuffix("/v1")
        ):
            self.session.headers["Authorization"] = "Bearer " + self.remote.api_key

    def launch(self, job):
        if self.spec["runtime"] != "managed":
            if self.ping()["status"] == "offline":
                raise Problem("无法连接外部模型，请检查服务地址和运行状态。", 503)
            job("检测模型")
            self.profile = self.probe(job)
            return self

        server = find_server(self.settings)
        if not server:
            raise Problem(
                "未找到可执行的 llama-server，请在模型设置中检查程序路径、安装目录和执行权限。"
            )
        path = Path(self.spec["path"])
        reserve = self.spec.get("gpu_reserve_mb")
        info = gguf(path, weights=reserve is not None) if path.is_file() else None
        if not info or info["model_id"] != self.spec["model_id"]:
            raise Problem("模型文件已移动或变更，请重新选择。")
        context = self.spec["n_ctx"]
        parallel = self.spec["parallel"]
        if context // parallel < 64:
            raise Problem("每个并发槽至少需要 64 tokens，请增大上下文或减少并发数。")

        # -1 lets llama.cpp fit as much as possible on the GPU. Older profiles used 99
        # as the default. Keep their first attempt, but let them recover from an OOM too.
        requested = self.spec.get("n_gpu_layers", -1)
        automatic = requested == -1 or (requested == 99 and "n_cpu_moe" not in self.spec)
        experts = self.spec.get("n_cpu_moe", 0)
        device = self.spec.get("gpu_device")
        first = requested
        if device or reserve is not None:
            # Reread free memory after any previous model was released. The
            # preview is advisory and can be stale after waiting in the queue.
            memory = memory_status(self.settings)
            estimate = placement.plan(
                info, memory, device=device, reserve_mb=reserve or 0, cpu_moe=experts
            )
            if automatic and reserve is not None and estimate["suggested_gpu_layers"] is not None:
                first = estimate["suggested_gpu_layers"]
                if len(memory["devices"]) > 1:
                    device = estimate["device"]
                job(f"按当前可用内存分配，GPU 最多加载 {first} 层")
        limits = [first]
        if automatic:
            # Some servers cannot auto-fit when expert tensor overrides are present.
            layers = min(info["n_layer"] or 0, 1000 if first == -1 else first)
            limits.extend(layers // divisor for divisor in (2, 4) if layers >= divisor)
            if first:
                limits.append(0)

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.endpoint = f"http://127.0.0.1:{port}"
        self.model = "rag-" + uid()
        data = self.settings.data
        self.pidfile = data / ("llama-" + self.model + ".pid")
        logfile = data / (self.role + ".log")
        if logfile.exists() and logfile.stat().st_size > 16 * 1024 * 1024:
            logfile = logfile.with_name(self.role + "-" + str(port) + ".log")
        base = [
            server,
            "--model",
            str(path),
            "--alias",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(context),
            "--parallel",
            str(parallel),
            "--batch-size",
            str(context),
            "--ubatch-size",
            str(context // parallel),
            "--reranking" if self.role == "reranker" else "--embedding",
        ]
        for limit in limits:
            job.check()
            args = [*base, "--gpu-layers", str(limit)]
            if limit == 0:
                args.extend(["--device", "none"])
            elif device:
                args.extend(["--device", device])
            if limit and experts == -1:
                args.append("--cpu-moe")
            elif limit and experts:
                args.extend(["--n-cpu-moe", str(experts)])
            if limit != first:
                retry = f"GPU 最多加载 {limit} 层" if limit else "仅使用 CPU"
                job(f"显存不足，重试加载（{retry}）")
                job.db.log(f"{self.name} 显存分配失败，改为{retry}。", "WARNING")
            with logfile.open("a+b") as log:
                start = log.tell()
                try:
                    self.start_server(job, args, log)
                    job("检测模型")
                    self.profile = self.probe(job)
                except Problem as exc:
                    job.check()
                    if self.stopping:
                        raise
                    # Check only this attempt. An old allocation error must not mask an
                    # invalid model, unsupported CLI option or unrelated probe failure.
                    log.seek(max(start, log.seek(0, os.SEEK_END) - 65536))
                    tail = log.read(65536).lower()
                    if experts and re.search(
                        rb"(invalid|unknown|unrecognized) (argument|option).*cpu-moe", tail
                    ):
                        raise Problem(
                            "请更新 llama.cpp 以支持 MoE 专家卸载，或让专家权重跟随模型层。", 503
                        ) from exc
                    if not any(marker in tail for marker in GPU_MEMORY_ERRORS):
                        raise
                    if not limit:
                        raise Problem("系统内存分配失败，请缩短上下文或释放内存后重试。", 503) from exc
                    if not automatic:
                        raise Problem(
                            "模型内存分配失败，请降低 GPU 层数或上下文长度，并检查系统可用内存。", 503
                        ) from exc
                    self.stop_server()
                    self.stopping = False
                    continue
                # Some builds include an output layer in this count. Keep the
                # runtime's own denominator separate from the GGUF block count.
                log.seek(start)
                offload = re.search(rb"offloaded (\d+)/(\d+) layers to GPU", log.read(65536))
            # Keep the requested policy in the saved spec so a later restart can use freed VRAM.
            self.profile.update(
                n_gpu_layers=requested,
                gpu_layer_limit=limit,
                gpu_layer_initial=first,
                gpu_device=self.spec.get("gpu_device"),
                gpu_device_used=device if limit else None,
                gpu_reserve_mb=reserve,
                offloaded_layers=int(offload[1]) if offload else None,
                offload_total=int(offload[2]) if offload else None,
                n_cpu_moe=experts,
                parallel=parallel,
                n_layer=info["n_layer"],
                is_moe=info["is_moe"],
                n_expert=info["n_expert"],
                n_expert_used=info["n_expert_used"],
            )
            return self

    def start_server(self, job, args, log):
        try:
            self.process = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                **server_process_options(args[0]),
            )
        except OSError as exc:
            raise Problem("无法启动 llama-server，请检查程序架构、执行权限和配套动态库。", 503) from exc
        try:
            created = psutil.Process(self.process.pid).create_time()
        except psutil.NoSuchProcess as exc:
            raise Problem("llama-server 启动后立即退出，请检查模型日志。", 503) from exc
        atomic(
            self.pidfile,
            encode(
                {
                    "pid": self.process.pid,
                    "time": created,
                    "args": args,
                    "alias": self.model,
                    "parent": os.getpid(),
                }
            ),
        )
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            job.check()
            if self.process.poll() is not None:
                raise Problem(
                    f"llama-server 已退出，请检查配套动态库、内存、GGUF 和 {Path(log.name).name}。", 503
                )
            try:
                if self.session.get(self.endpoint + "/health", timeout=1).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        raise Problem("模型加载超时，请降低上下文长度或检查显存。", 503)

    def ping(self, timeout=4):
        started = time.monotonic()
        result = {"status": "offline", "http_status": None, "latency_ms": None}
        try:
            response = self.session.get(
                self.endpoint + "/v1/models", timeout=timeout, allow_redirects=False
            )
        except requests.RequestException:
            return result
        # Not every compatible service lists its models, but it does answer.
        return {
            "status": "online"
            if response.ok
            else "offline"
            if response.status_code in (502, 503, 504)
            else "error",
            "http_status": response.status_code,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
        }

    def terminate(self):
        # Shutdown interrupts inference first and joins workers before close().
        # A second SIGTERM can interrupt the model's own shutdown handler.
        if self.process and self.process.poll() is None and not self.stopping:
            self.stopping = True
            self.process.terminate()

    def stop_server(self):
        if self.process:
            self.terminate()
            try:
                self.process.wait(8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.pidfile:
            self.pidfile.unlink(missing_ok=True)

    def close(self):
        self.stop_server()
        self.session.close()

    def post(self, path, payload):
        if self.stopping or (self.profile and not getattr(self.settings.cfg, self.role).enabled):
            raise Problem("模型已停用。", 409)
        try:
            response = self.session.post(
                self.endpoint + path,
                json=payload,
                timeout=self.remote.timeout_seconds,
                allow_redirects=False,
            )
            if not 200 <= response.status_code < 300:
                raise Problem(
                    f"模型请求失败（HTTP {response.status_code}），请检查模型和输入长度。", 503
                )
            return response.json()
        except (requests.RequestException, ValueError):
            raise Problem("无法连接模型或响应无效，请检查模型地址、权限和运行状态。", 503) from None

    def count(self, text):
        if self.byte_count:
            return len(text.encode("utf-8")) + 2
        with self.slots.acquire(self.role == "reranker"):
            data = self.post("/tokenize", {"content": text, "add_special": True})
        if not isinstance(data, dict) or not token_list(data.get("tokens")):
            raise Problem("分词结果无效，请检查模型。", 503)
        return len(data["tokens"])

    def count_many(self, texts, *, check=None):
        # An array is an opt-in extension. Single-input servers may interpret
        # an array as one mixed prompt, so never use a flat token list as counts.
        if self.batch_tokenize and not self.byte_count and len(texts) > 1:
            try:
                with self.slots.acquire(self.role == "reranker"):
                    if check:
                        check()
                    rows = self.post("/tokenize", {"content": texts, "add_special": True})["tokens"]
                if (
                    isinstance(rows, list)
                    and len(rows) == len(texts)
                    and all(token_list(r) for r in rows)
                ):
                    return list(map(len, rows))
            except StopQuery:
                raise
            except (KeyError, TypeError, Problem) as exc:
                if isinstance(exc, Problem) and exc.status == 409:
                    raise
            self.batch_tokenize = False
        counts = []
        for text in texts:
            if check:
                check()
            counts.append(self.count(text))
        return counts

    def embed(self, texts, query=False):
        if query:
            instruction = self.settings.cfg.embedding.query_prefix
            if instruction is None:
                instruction = prefix(self.name)
            texts = [instruction + text for text in texts]
        with self.slots.acquire(query):
            data = self.post("/v1/embeddings", {"model": self.model, "input": texts})
        rows = ordered_rows(data, "data", len(texts), "向量模型")
        dim = self.profile["n_embd"] if self.profile else None
        vectors = []
        for row in rows:
            vector = row.get("embedding")
            if (
                not isinstance(vector, list)
                or (dim is not None and len(vector) != dim)
                or not any(vector)
                or not all(type(x) in (float, int) and math.isfinite(x) for x in vector)
            ):
                raise Problem("向量缺失、维度不一致或数值异常，请检查模型。", 503)
            dim = len(vector)
            vectors.append(vector)
        return vectors

    def rank(self, query, texts):
        with self.slots.acquire(True):
            data = self.post("/v1/rerank", {"model": self.model, "query": query, "documents": texts})
        scores = {}
        for i, row in enumerate(ordered_rows(data, "results", len(texts), "重排模型")):
            value = row.get("relevance_score")
            try:
                score = float(value)
            except (ValueError, TypeError, OverflowError):
                raise Problem("重排分数无效，请检查重排模型。", 503) from None
            if isinstance(value, bool) or not math.isfinite(score):
                raise Problem("重排分数无效，请检查重排模型。", 503)
            scores[i] = score
        return scores

    def probe(self, job):
        started = time.monotonic()
        query = "What is the capital of France?"
        docs = ["Paris is the capital of France.", "A banana is a yellow fruit."]
        checks = []
        dim = self.spec.get("n_embd")
        if self.role == "embedding":
            instruction = document_prefix(self.settings, self.name)
            left, right = self.embed([instruction + doc for doc in docs])
            dim = len(left)
            vector = self.embed([query], True)[0]

            def similarity(v):
                return sum(a * b for a, b in zip(vector, v)) / (math.hypot(*vector) * math.hypot(*v))

            if len(vector) != dim or similarity(left) <= similarity(right):
                raise Problem("向量相似度测试未通过，请检查向量模型和查询前缀。")
            checks.append(
                {"name": "向量与相似度", "ok": True, "detail": f"{dim} 维，数值正常，相关文本更接近"}
            )
        else:
            scores = self.rank(query, docs)
            if scores[0] <= scores[1]:
                raise Problem("重排顺序测试未通过，请检查模型是否支持重排。")
            checks.append({"name": "重排顺序", "ok": True, "detail": "相关文本排名靠前"})
        try:
            self.count("a")
        except (Problem, KeyError):
            if self.spec["runtime"] == "managed":
                raise
            self.byte_count = True
            checks.append(
                {"name": "分词器", "ok": False, "detail": "接口无 /tokenize，按 UTF-8 字节保守计数。"}
            )
        ctx = self.spec.get("n_ctx")
        ceiling = min(
            (ctx or 4096) // self.spec.get("parallel", 1), self.spec.get("n_ctx_train") or 65536
        )
        # A successful request is the upper bound we advertise. Include separators and
        # special tokens by measuring the actual server input rather than assuming ctx.
        low, high, best = 1, ceiling, 0
        while low <= high:
            job.check()
            n = high if best == 0 and high == ceiling and low == 1 else (low + high) // 2
            sample = " a" * n
            size = self.count(sample)
            if size > ceiling:
                high = n - 1
                continue
            try:
                if self.role == "embedding":
                    self.embed([sample])
                else:
                    self.rank("test", [sample])
            except Problem:
                high = n - 1
            else:
                best = max(best, size)
                low = n + 1
                if ceiling - best < 8:
                    break
        if best < 16:
            raise Problem("可用上下文太短，请增加上下文或减少并发数。")
        checks.append({"name": "输入长度", "ok": True, "detail": f"实际请求通过 {best} tokens"})
        return {
            k: self.spec.get(k)
            for k in (
                "name",
                "runtime",
                "architecture",
                "n_ctx_train",
                "n_ctx",
                "n_params",
                "size_bytes",
                "quantization",
                "pooling",
            )
        } | {
            "max_input_tokens": best,
            "n_embd": dim,
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "checks": checks,
            "detected_at": time.time(),
        }


if __name__ == "__main__":
    # Used by the supervisor after a forced stop, which skips the normal cleanup.
    cleanup(Path(sys.argv[1]))
