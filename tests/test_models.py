import json
import os
import struct
import sys
import threading
import time

import psutil
import pytest

from rag import placement
from rag.catalog import encode
from rag.config import Problem
from rag.jobs import Cancelled, Progress
from rag.llama import Client, cleanup, find_server, gguf
from rag.models import external
from rag.retrieval import search


def test_query_prefix_and_embedding_validation(settings, monkeypatch):
    c = Client(settings, external("embedding", "http://localhost:1234", "Qwen3-Embedding"))
    payloads = []

    def request(path, payload):
        payloads.append(payload)
        return {"data": [{"index": 0, "embedding": [0.8, 0.5]}]}

    monkeypatch.setattr(c, "post", request)
    c.embed(["raw"])
    c.embed(["raw"], query=True)
    assert payloads[0]["input"] == ["raw"]
    assert payloads[1]["input"][0].startswith("Instruct: ")
    assert payloads[1]["input"][0].endswith("Query: raw")


def test_model_rows_are_reordered_only_after_validating_batch_ownership(settings, monkeypatch):
    client = Client(settings, external("embedding", "http://localhost:1234", "fixture"))
    responses = iter(
        [
            {"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]},
            {"data": [{"index": False, "embedding": [1, 0]}]},
            {"data": [{"index": 0, "embedding": [True, 0]}]},
            {"data": [{"index": 0, "embedding": None}]},
            {"tokens": "invalid"},
            {"results": [{"index": 0, "relevance_score": 0.2}, {"index": 0, "relevance_score": 0.8}]},
            {"results": [{"index": 0, "relevance_score": float("nan")}]},
        ]
    )
    monkeypatch.setattr(client, "post", lambda *_: next(responses))
    try:
        assert client.embed(["a", "b"]) == [[1, 0], [0, 1]]
        for _ in range(3):
            with pytest.raises(Problem) as error:
                client.embed(["a"])
            assert error.value.status == 503
        with pytest.raises(Problem, match="分词"):
            client.count("a")
        for _ in range(2):
            with pytest.raises(Problem, match="重排"):
                client.rank("question", ["a"])
    finally:
        client.close()


def test_server_paths(settings, tmp_path, monkeypatch):
    install = tmp_path / "工具 llama.cpp"
    server = install / "build" / "bin" / "Release" / "llama-server.exe"
    server.parent.mkdir(parents=True)
    server.touch(mode=0o700)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(settings.data)
    for value in (str(server), str(server.parent), install.name, f'"~/{install.name}"'):
        settings.save(models={"llama_server_path": value})
        assert find_server(settings) == str(server)


def test_server_auto_discovery_and_invalid_setting(admin, tmp_path, monkeypatch):
    server = tmp_path / ("llama-server.exe" if os.name == "nt" else "llama-server")
    server.touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    endpoint = "/api/v1/manager/models"
    auto = admin.get(endpoint).json()["llama_server"]
    assert auto["path"] == str(server) and auto["configured_path"] == ""
    invalid = tmp_path / "llama-server.cmd"
    invalid.touch(mode=0o700)
    saved = admin.put(endpoint + "/settings", json={"llama_server_path": str(invalid)})
    assert saved.status_code == 200
    info = admin.get(endpoint).json()["llama_server"]
    assert not info["found"] and info["path"] is None
    assert info["configured_path"] == str(invalid)


def test_bad_model_paths_do_not_block_settings_recovery(admin, tmp_path):
    endpoint = "/api/v1/manager/models"
    too_long = "x" * 1024
    model = tmp_path / "embedding.gguf"
    model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    paths = [too_long, "~unknown-rag-user-for-test/models", str(tmp_path)]
    saved = admin.put(
        endpoint + "/settings", json={"llama_server_path": too_long, "directories": paths}
    )
    assert saved.status_code == 200
    result = admin.get(endpoint).json()
    assert not result["llama_server"]["found"]
    assert result["llama_server"]["configured_path"] == too_long
    assert result["directories"] == paths and result["items"][0]["name"] == "embedding"


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX permissions and a shell script.")
def test_server_permission_and_failed_version_probe(service, tmp_path):
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\necho 'missing shared library' >&2\nexit 1\n")
    service.settings.save(models={"llama_server_path": str(server)})
    assert not service.models.describe()["llama_server"]["found"]
    server.chmod(0o700)
    info = service.models.describe()["llama_server"]
    assert info["found"] and info["version"] is None


def model_file(path, *, moe=False):
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode("ascii")

    arch = "qwen3moe" if moe else "bert"
    fields = {"block_count": 24, "context_length": 512}
    if moe:
        fields.update(expert_count=64, expert_used_count=8)
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 1 + len(fields))
    data += string("general.architecture") + struct.pack("<I", 8) + string(arch)
    for name, value in fields.items():
        data += string(arch + "." + name) + struct.pack("<II", 4, value)
    path.write_bytes(data)
    return gguf(path)["model_id"]


def test_model_memory_options_validated_before_queue(admin, settings, tmp_path):
    dense = model_file(tmp_path / "embedding-moe-in-name-only.gguf")
    sparse = model_file(tmp_path / "reranker.gguf", moe=True)
    settings.save(models={"directories": [str(tmp_path)], "llama_server_path": "missing"})
    api = "/api/v1/manager/models"
    items = {item["model_id"]: item for item in admin.get(api).json()["items"]}
    assert not items[dense]["is_moe"] and items[sparse]["is_moe"]
    assert items[sparse]["n_layer"] == 24
    assert items[sparse]["n_expert"] == 64 and items[sparse]["n_expert_used"] == 8
    for model_id, options in [
        (dense, {"n_cpu_moe": 1}),
        (sparse, {"n_cpu_moe": 25}),
        (sparse, {"n_cpu_moe": -2}),
        (sparse, {"n_cpu_moe": 3, "n_gpu_layers": 0}),
        (sparse, {"n_gpu_layers": -2}),
        (sparse, {"n_gpu_layers": 0, "gpu_device": "CUDA0"}),
        (dense, {"gpu_device": "--other-argument"}),
        (dense, {"gpu_reserve_mb": -1}),
        (dense, {"n_gpu_layers": 10, "gpu_reserve_mb": 128}),
    ]:
        result = admin.post(
            api + "/select", json={"role": "reranker", "model_id": model_id, "options": options}
        )
        assert result.status_code == 422
    assert admin.get("/api/v1/manager/jobs").json()["total"] == 0


def layered_model(path):
    """A tiny sparse GGUF. Block sizes differ and two MiB are shared input weights."""

    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    tensors = [
        ("token_embd.weight", 0),
        ("blk.0.attn.weight", 2),
        ("blk.1.attn.weight", 3),
        ("blk.2.attn.weight", 5),
        ("blk.3.attn.weight", 8),
        ("blk.3.ffn_down_exps.weight", 10),
        ("output.weight", 12),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3)
    header += string("general.architecture") + struct.pack("<I", 8) + string("qwen3moe")
    header += string("qwen3moe.block_count") + struct.pack("<II", 4, 4)
    header += string("qwen3moe.expert_count") + struct.pack("<II", 4, 8)
    for name, offset in reversed(tensors):
        header += string(name) + struct.pack("<IQIQ", 1, 256, 0, offset * 1048576)
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate((len(header) + 31) // 32 * 32 + 13 * 1048576)
    return gguf(path)["model_id"]


def test_model_placement_uses_weight_offsets_and_real_device_budget(admin, local_server, tmp_path):
    model = layered_model(tmp_path / "embedding.gguf")
    devices = local_server / "devices"
    devices.write_text(
        "BLAS: Accelerate (0 MiB, 0 MiB free)\nCUDA0: A (16 MiB, 8 MiB free)\nCUDA1: B (16 MiB, 5 MiB free)"
    )
    url = "/api/v1/manager/models/placement"
    args = {"model_id": model, "gpu_reserve_mb": 1}
    snapshot = admin.get(url, params=args).json()
    assert [d["id"] for d in snapshot["devices"]] == ["CUDA0", "CUDA1"]
    assert snapshot["ram"]["total_bytes"] > 0
    plan = snapshot["plan"]
    assert plan["basis"] == "tensors" and plan["device"] == "CUDA0"
    # The runtime counts one output layer in addition to the four GGUF blocks.
    assert plan["gpu_weight_bytes"] == [n * 1048576 for n in (0, 1, 5, 8, 10, 11)]
    assert plan["suggested_gpu_layers"] == 2
    gpu1 = admin.get(url, params=args | {"gpu_device": "CUDA1"}).json()["plan"]
    assert gpu1["suggested_gpu_layers"] == 1
    experts = admin.get(url, params=args | {"n_cpu_moe": -1}).json()["plan"]
    assert experts["suggested_gpu_layers"] == 3
    assert admin.get(url, params=args | {"gpu_device": "CUDA9"}).status_code == 409
    assert admin.get(url, params={"model_id": "missing"}).status_code == 404
    assert not (local_server / "launches.jsonl").exists()
    devices.unlink()
    unknown = admin.get(url, params=args).json()
    assert unknown["status"] == "unknown" and unknown["plan"]["suggested_gpu_layers"] is None


def test_apple_unified_budget_is_not_added_to_available_ram(monkeypatch):
    monkeypatch.setattr(placement.sys, "platform", "darwin")
    monkeypatch.setattr(placement.platform, "machine", lambda: "arm64")
    memory = placement.memory_snapshot(
        "MTL0: Apple GPU (99999999 MiB, 99999999 MiB free)", installed=True
    )
    assert memory["devices"][0]["shared"]
    assert memory["devices"][0]["available_bytes"] == memory["ram"]["available_bytes"]


def test_adaptive_deployment_rechecks_vram_and_preserves_the_policy(
    service, job, local_server, tmp_path
):
    model = layered_model(tmp_path / "reranker.gguf")
    models = service.models
    devices = local_server / "devices"
    devices.write_text("CUDA0: First (16 MiB, 16 MiB free)")
    assert models.placement(model, "CUDA0", 1, 0)["plan"]["suggested_gpu_layers"] == 5
    spec = models.select("reranker", model, {"gpu_device": "CUDA0", "gpu_reserve_mb": 1})
    devices.write_text("CUDA0: First (16 MiB, 8 MiB free)")
    (local_server / "capacity").write_text("1")
    loaded = models.load(job, spec)["profile"]
    assert loaded["gpu_layer_initial"] == 2 and loaded["gpu_layer_limit"] == 1
    assert loaded["offloaded_layers"] == 1 and loaded["offload_total"] == 5
    attempts = [json.loads(row) for row in (local_server / "launches.jsonl").read_text().splitlines()]
    assert [args[args.index("--gpu-layers") + 1] for args in attempts] == ["2", "1"]
    assert all(args[args.index("--device") + 1] == "CUDA0" for args in attempts)
    assert models.choose()[0]["reranker"]["n_gpu_layers"] == -1
    devices.write_text("CUDA0: First (16 MiB, 0 MiB free)")
    retry = models.load(job, slot="reranker")["profile"]
    assert retry["gpu_layer_limit"] == 0 and retry["gpu_reserve_mb"] == 1
    args = models.clients["reranker"].process.args
    assert args[args.index("--device") + 1] == "none"


@pytest.fixture
def local_server(settings, tmp_path):
    if os.name == "nt":
        pytest.skip("The fake binary uses a POSIX executable shebang.")
    install = tmp_path / "本地 llama.cpp"
    server = install / "build" / "bin" / "llama-server"
    server.parent.mkdir(parents=True)
    (server.parent / "version.txt").write_text("test build")
    server.write_text(
        f"#!{sys.executable}\n"
        + """
import json,sys
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
version = Path("version.txt").read_text()
if sys.argv[1:] == ["--version"]:
    print(version)
    sys.exit()
if sys.argv[1:] == ["--list-devices"]:
    if not Path("devices").is_file():
        sys.exit("unknown option")
    print("Available devices:")
    print(Path("devices").read_text())
    sys.exit()
args=sys.argv
def get(flag):
    return args[args.index(flag)+1]
with Path("launches.jsonl").open("a") as log:
    print(json.dumps(args),file=log)
if Path("broken").exists():
    sys.exit("invalid GGUF")
if Path("capacity").exists():
    limit = int(get("--gpu-layers"))
    if limit < 0 or limit > int(Path("capacity").read_text()):
        sys.exit("CUDA error: out of memory")
    print(f"offloaded {limit}/5 layers to GPU", flush=True)
assert get("--host")=="127.0.0.1"
assert int(get("--ubatch-size"))>=int(get("--ctx-size"))//int(get("--parallel"))
class Handler(BaseHTTPRequestHandler):
    def reply(self,data,code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.reply({"status":"ok"})
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path=="/tokenize":
            self.reply({"tokens":[1]*len(body["content"].split())})
        elif self.path=="/v1/rerank":
            self.reply({"results":[dict(index=i,relevance_score=1-i)
                                   for i,_ in enumerate(body["documents"])]})
        elif any(len(t.split())>95 for t in body["input"]):
            self.reply({},400)
        else:
            self.reply({"data":[dict(index=i,embedding=[0.,1.] if "banana" in t else [1.,0.])
                               for i,t in enumerate(body["input"])]})
HTTPServer((get("--host"),int(get("--port"))),Handler).serve_forever()
"""
    )
    server.chmod(0o700)
    settings.save(models={"llama_server_path": str(install), "directories": [str(tmp_path)]})
    return server.parent


def test_process_probe_restart_and_pid_guard(service, job, tmp_path, local_server):
    path = tmp_path / "embedding name.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    settings = service.settings
    assert service.models.describe()["llama_server"]["version"] == "test build"
    spec = service.models.select("embedding", gguf(path)["model_id"], {"parallel": 2, "n_ctx": 256})
    result = service.models.load(job, spec)
    assert result["state"] == "ready"
    assert 88 <= result["profile"]["max_input_tokens"] <= 95
    child = service.models.clients["candidate"].process
    fake = settings.data / "llama-wrong.pid"
    fake.write_text(
        encode(
            {
                "pid": child.pid,
                "time": psutil.Process(child.pid).create_time(),
                "parent": 2147483647,
                "args": [str(local_server / "llama-server"), "wrong"],
                "alias": "rag-wrong",
            }
        )
    )
    cleanup(settings.data)
    assert child.poll() is None
    child.kill()
    child.wait()
    stop = threading.Event()
    monitor = threading.Thread(target=service.models.monitor, args=(stop,))
    monitor.start()
    try:
        for _ in range(100):
            candidate = service.models.clients.get("candidate")
            if candidate and candidate.process.pid != child.pid:
                break
            time.sleep(0.05)
        assert candidate and candidate.process.pid != child.pid
        service.models.drop("candidate")
        assert candidate.process.poll() is not None
    finally:
        stop.set()
        monitor.join()


def test_models_are_released_and_restored_in_search_order(service, job, tmp_path, local_server):
    models = service.models
    published = model_file(tmp_path / "published.gguf")
    candidate = model_file(tmp_path / "candidate.gguf")
    # The same GGUF can occupy two roles. Select the reranker first so the saved
    # profile order differs from the required startup order.
    models.load(job, models.select("reranker", published, {}))
    models.load(job, models.select("embedding", published, {}))
    service.index.build(job, 64)
    models.load(job, models.select("embedding", candidate, {}))
    expected = {"embedding": published, "reranker": published, "candidate": candidate}
    assert models.expected() == expected
    processes = [client.process for client in models.clients.values()]
    reranker = models.clients["reranker"].process
    reranker.terminate()
    reranker.wait(5)
    assert models.expected() == {"embedding": published, "candidate": candidate}

    models.close()
    assert all(process.poll() is not None for process in processes)
    assert not list(service.settings.data.glob("llama-*.pid")) and not models.ready_ids()
    launches = local_server / "launches.jsonl"
    launches.write_text("")
    models.restore()
    args = [json.loads(line) for line in launches.read_text().splitlines()]
    assert [(row[row.index("--model") + 1], "--reranking" in row) for row in args] == [
        (str(tmp_path / "published.gguf"), False),
        (str(tmp_path / "published.gguf"), True),
        (str(tmp_path / "candidate.gguf"), False),
    ]
    assert models.expected() == expected


@pytest.mark.parametrize("role,slot", [("embedding", "candidate"), ("reranker", "reranker")])
def test_automatic_offload_retries_and_recovers_gpu(service, job, local_server, tmp_path, role, slot):
    models = service.models
    model_id = model_file(tmp_path / f"{role}.gguf", moe=True)
    spec = models.select(role, model_id, {"n_cpu_moe": 10})
    capacity = local_server / "capacity"
    capacity.write_text("8")
    profile = models.load(job, spec)["profile"]
    assert profile["n_gpu_layers"] == -1 and profile["gpu_layer_limit"] == 6
    assert profile["n_cpu_moe"] == 10 and profile["is_moe"]
    attempts = [json.loads(line) for line in (local_server / "launches.jsonl").read_text().splitlines()]
    assert [args[args.index("--gpu-layers") + 1] for args in attempts] == ["-1", "12", "6"]
    for args in attempts:
        assert args[args.index("--n-cpu-moe") + 1] == "10"
        assert ("--embedding" if role == "embedding" else "--reranking") in args
    assert len(list(service.settings.data.glob("llama-*.pid"))) == 1
    capacity.write_text("0")
    profile = models.load(job, slot=slot)["profile"]
    assert profile["gpu_layer_limit"] == 0
    args = models.clients[slot].process.args
    assert args[args.index("--device") + 1] == "none" and "--n-cpu-moe" not in args
    models.close()
    models.clients.clear()
    capacity.unlink()
    models.restore()
    restored = models.state(slot)["profile"]
    assert restored["gpu_layer_limit"] == -1 and restored["n_cpu_moe"] == 10


def test_manual_offload_and_unrelated_errors_do_not_retry(service, job, local_server, tmp_path):
    models = service.models
    model_id = model_file(tmp_path / "embedding.gguf", moe=True)
    spec = models.select("embedding", model_id, {"n_cpu_moe": -1, "n_gpu_layers": 8})
    models.load(job, spec)
    client = models.clients["candidate"]
    assert "--cpu-moe" in client.process.args and "--n-cpu-moe" not in client.process.args
    (local_server / "capacity").write_text("0")
    with pytest.raises(Problem, match="内存分配失败"):
        models.load(job, spec)
    # An OOM from the previous attempt is in the same log. It must not trigger CPU fallback.
    (local_server / "broken").touch()
    with pytest.raises(Problem, match="退出"):
        models.load(job, models.select("embedding", model_id, {}))
    assert len((local_server / "launches.jsonl").read_text().splitlines()) == 3
    assert models.clients["candidate"] is client and client.process.poll() is None


def test_legacy_profile_and_low_memory_reranker_restore(service, job, local_server, tmp_path):
    models = service.models
    model_id = model_file(tmp_path / "reranker.gguf", moe=True)
    spec = models.select("reranker", model_id, {"n_gpu_layers": 99})
    for key in ("n_cpu_moe", "n_layer", "is_moe", "n_expert", "n_expert_used"):
        spec.pop(key)
    (local_server / "capacity").write_text("12")
    profile = models.load(job, spec)["profile"]
    assert profile["gpu_layer_limit"] == 12 and profile["n_expert"] == 64
    old = models.clients["reranker"].process
    manual = models.select("reranker", model_id, {"n_gpu_layers": 20})
    with pytest.raises(Problem, match="内存分配失败"):
        models.load(job, manual, strategy="save_memory")
    assert old.poll() is not None
    assert models.use("reranker").profile["gpu_layer_limit"] == 12 and not models.paused
    new = models.select("reranker", model_id, {"n_gpu_layers": 6, "n_cpu_moe": 21})
    assert models.load(job, new, strategy="save_memory")["profile"]["n_cpu_moe"] == 21
    assert len(list(service.settings.data.glob("llama-*.pid"))) == 1


class Fake:
    """Stands in for a model process or service. Endpoints listed in `offline` cannot be reached."""

    def __init__(self, settings, spec):
        self.spec = spec
        self.name = spec["name"]
        self.endpoint = spec.get("endpoint", "")
        self.process = self.down = None
        self.profile = {"max_input_tokens": spec.get("n_ctx", 2048), "n_embd": 3, "latency_ms": 1}
        self.texts = []
        self.tokenized = []
        Fake.made.append(self)

    def launch(self, job):
        job.check()
        if self.endpoint in Fake.offline:
            raise Problem("无法连接外部模型。", 503)

    def ping(self, timeout=4):
        down = self.endpoint in Fake.offline
        return {"status": "offline" if down else "online", "http_status": None, "latency_ms": None}

    def count(self, text):
        self.tokenized.append(text)
        return len(text)

    def embed(self, texts, query=False):
        self.texts += texts
        return [[1.0, 0.5, 0.2] for _ in texts]

    def close(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    Fake.offline = set()
    Fake.made = []
    monkeypatch.setattr("rag.models.Client", Fake)
    monkeypatch.setattr("rag.indexing.Client", Fake)
    return Fake


def point(service, **changes):
    settings = service.settings
    settings.save(embedding=settings.cfg.embedding.model_dump() | changes)


def test_embedding_memory_change_keeps_index_and_new_policy(service, job, fake, tmp_path):
    models = service.models
    model_id = model_file(tmp_path / "embedding.gguf", moe=True)
    service.settings.save(models={"directories": [str(tmp_path)]})
    models.load(job, models.select("embedding", model_id, {}))
    version = service.index.build(job, 100)["version"]
    changed = models.select("embedding", model_id, {"n_gpu_layers": 16, "n_cpu_moe": 12})
    models.load(job, changed, strategy="save_memory")
    assert service.db.version() == version and "candidate" not in models.clients
    assert models.use("embedding").spec["n_gpu_layers"] == 16
    assert json.loads(service.db.active()["spec"])["n_cpu_moe"] == 12
    assert models.choose()[0]["embedding"]["n_cpu_moe"] == 12


def test_unreachable_model_is_retried(service, fake):
    point(service, endpoint="http://a", model="m")
    fake.offline = {"http://a"}
    service.models.restore()
    assert service.models.state("embedding")["state"] == "failed"
    log = service.db.one("SELECT message FROM logs WHERE level='ERROR' ORDER BY id DESC LIMIT 1")
    assert "embedding" in log["message"] and "无法连接外部模型" in log["message"]
    service.models.tend()
    fake.offline = set()
    service.models.tend()
    assert "embedding" not in service.models.clients, "waits before the next attempt"
    service.models.failures.clear()
    service.models.tend()
    assert service.models.state("embedding")["state"] == "ready" and not service.models.wanted
    # A connected service that goes away is reported, and used again once it is back.
    fake.offline = {"http://a"}
    service.models.check_external()
    assert service.models.state("embedding")["state"] == "failed"
    assert service.models.expected() == {}
    fake.offline = set()
    service.models.check_external()
    assert service.models.state("embedding")["state"] == "ready"
    assert set(service.models.expected()) == {"embedding"}


def test_edited_configuration_replaces_the_old_service(service, fake, books, job):
    point(service, endpoint="http://old", model="m")
    service.models.restore()
    service.bootstrap()
    (books / "a.txt").write_text("public")
    service.watch.scan(job)
    old = fake.made[0]
    assert old.texts and not service.models.outdated()
    old.texts.clear()

    # Disabled: neither documents nor questions leave, but files stay searchable.
    point(service, enabled=False)
    (books / "b.txt").write_text("private words")
    assert service.watch.scan(job)["indexed_files"] == 1
    assert search(service, "private", 5)["mode"] == "keyword"
    assert search(service, "private", 5)["count"] == 1 and not old.texts
    assert service.models.outdated()

    def restarted():
        service.models.clients.clear()
        service.models.restore()

    restarted()
    assert not service.models.clients

    # Another address in the file wins over the remembered one and needs its own index.
    point(service, enabled=True, endpoint="http://new")
    restarted()
    assert {slot: c.endpoint for slot, c in service.models.clients.items()} == {
        "candidate": "http://new"
    }
    assert not old.texts
    # Removed from the file.
    point(service, endpoint="")
    restarted()
    assert not service.models.clients


def test_queued_restart_uses_the_current_selection(service, fake, job):
    service.models.load(job, external("reranker", "http://one", "a"))
    service.models.load(job, external("reranker", "http://two", "b"))
    # The request only names the role, so it cannot bring an older selection back.
    service.models.load(job, slot="reranker")
    assert service.models.clients["reranker"].endpoint == "http://two"


def test_activating_old_version_honors_disabled_embedding(service, fake, books, job):
    models = service.models
    models.load(job, external("embedding", "http://first", "a"))
    first = service.index.build(job, 100)["version"]
    models.load(job, external("embedding", "http://second", "b"))
    current = service.index.build(job, 100)["version"]
    point(service, enabled=False)
    models.clients.clear()
    models.restore()
    (books / "new.txt").write_text("private")
    assert service.watch.scan(job)["indexed_files"] == 1
    with pytest.raises(Problem, match="已停用"):
        service.index.build(job, version=first)
    assert service.db.version() == current and len(fake.made) == 2
    assert all(not c.texts and not c.tokenized for c in fake.made)
    assert search(service, "private", 1)["count"] == 1


def test_disabling_embedding_stops_subsequent_batches(service, fake, books, job, monkeypatch):
    point(service, batch_size=1)
    (books / "a.txt").write_text("text " * 100)
    service.watch.scan(job)
    service.models.load(job, external("embedding", "http://new", "new"))
    model = service.models.clients["candidate"]
    embed = model.embed

    def disable_after_request(texts):
        result = embed(texts)
        point(service, enabled=False)
        return result

    monkeypatch.setattr(model, "embed", disable_after_request)
    with pytest.raises(Problem, match="已停用"):
        service.index.build(job, 50)
    assert len(model.texts) == 1 and service.db.version() == "keyword"
    assert service.db.count("documents", "status='ready'") == 1


def test_disabled_models_receive_no_status_or_background_probes(admin, fake, monkeypatch):
    service = admin.app.state.service
    models = service.models
    job = Progress(service.db)
    models.load(job, external("embedding", "http://first", "a"))
    service.index.build(job, 100)
    models.load(job, external("reranker", "http://second", "b"))
    service.settings.save(embedding={"enabled": False}, reranker={"enabled": False})
    monkeypatch.setattr(fake, "ping", lambda self: pytest.fail("contacted a disabled service"))
    models.check_external()
    status = admin.get("/status").json()
    assert status["embedding"]["status"] == status["reranker"]["status"] == "disabled"
    assert admin.post("/api/v1/manager/indexes/previous/activate").status_code == 409


def test_disabled_folders_skip_tokenization_build_and_repair(admin, fake, books, tmp_path):
    service = admin.app.state.service
    job = Progress(service.db)
    hidden = service.watch.folders()[0]["id"]
    (books / "private.txt").write_text("restricted")
    other = tmp_path / "other"
    other.mkdir()
    (other / "ok.txt").write_text("visible")
    service.watch.change(None, {"path": str(other)})
    assert service.watch.scan(job)["indexed_files"] == 2
    doc = service.db.one("SELECT doc_id FROM documents WHERE folder_id=?", (hidden,))
    service.watch.change(hidden, {"enabled": False})
    service.models.load(job, external("embedding", "http://new", "new"))
    model = service.models.clients["candidate"]
    assert service.index.plan()["documents"] == 1 and model.tokenized == ["visible"]
    preview = admin.post("/api/v1/manager/chunk-preview", json=doc)
    assert preview.status_code == 409
    service.index.build(job, 100)
    service.index.repair(job)
    assert service.index.plan()["estimated_chunks"] == 1
    assert len(model.texts) == 1 and "visible" in model.texts[0]
    assert not any("restricted" in text for text in model.texts + model.tokenized)
    # Enabling a folder also wakes the background repair worker. Serialize with it
    # just like Watcher.loop does so this assertion observes a completed repair.
    with service.watch.lock:
        service.watch.change(hidden, {"enabled": True})
        service.index.repair(job)
    assert any("restricted" in text for text in model.texts)
    assert service.index.plan()["estimated_chunks"] == 2
    assert search(service, "restricted", 1)["items"][0]["doc_id"] == doc["doc_id"]


def test_replaced_model_does_not_retry_over_a_new_candidate(service, fake, job):
    models = service.models
    models.load(job, external("embedding", "http://first", "a"))
    service.index.build(job, 100)
    models.clients.clear()
    fake.offline = {"http://first"}
    models.restore()
    models.tend()
    assert "embedding" in models.wanted and "embedding" in models.failures
    models.load(job, external("embedding", "http://second", "b"))
    service.index.build(job, 100)
    models.load(job, external("embedding", "http://third", "c"))
    fake.offline.clear()
    models.tend()
    assert models.clients["embedding"].name == "b" and models.clients["candidate"].name == "c"
    assert not models.wanted and not models.failures


def test_offline_models_are_skipped_until_the_next_healthy_probe(service, fake, job, books):
    (books / "a.txt").write_text("keyword")
    service.watch.scan(job)
    models = service.models
    models.load(job, external("embedding", "http://first", "a"))
    service.index.build(job, 100)
    embed = models.clients["embedding"]
    embed.texts.clear()
    models.load(job, external("reranker", "http://second", "b"))
    fake.offline = {"http://first", "http://second"}
    models.check_external()
    result = search(service, "keyword", 1)
    assert result["mode"] == "keyword" and result["count"] == 1
    assert not embed.texts and not models.clients["reranker"].tokenized
    fake.offline.clear()
    models.check_external()
    models.drop("reranker")
    assert search(service, "keyword", 1)["mode"] == "hybrid"
    assert embed.texts == ["keyword"]


@pytest.mark.parametrize("outcome", ["load_error", "cancel", "drop", "build_error", "success"])
def test_save_memory_never_needs_two_models(service, books, job, fake, monkeypatch, outcome):
    live = set()

    class Limited(fake):
        def launch(self, job):
            if live:
                raise Problem("no memory")
            live.add(self.name)
            if self.name == "new" and outcome == "cancel":
                raise Cancelled
            super().launch(job)

        def close(self):
            live.discard(self.name)

        def embed(self, texts, query=False):
            if self.name == "new" and outcome == "build_error":
                raise Problem("build failed")
            return super().embed(texts, query)

    monkeypatch.setattr("rag.models.Client", Limited)
    models = service.models
    (books / "doc.txt").write_text("content")
    service.watch.scan(job)
    original = {"role": "embedding", "runtime": "managed", "name": "old", "model_id": "old"}
    models.load(job, original)
    first = service.index.build(job, 100)["version"]
    new = original | {"name": "new", "model_id": "new"}
    if outcome == "load_error":
        fake.offline = {"unavailable"}
        with pytest.raises(Problem, match="无法连接"):
            models.load(job, new | {"endpoint": "unavailable"}, strategy="save_memory")
    elif outcome == "cancel":
        with pytest.raises(Cancelled):
            models.load(job, new, strategy="save_memory")
    else:
        models.load(job, new, strategy="save_memory")
        assert live == {"new"} and models.state("embedding")["state"] == "stopped"
        assert search(service, "content", 1)["mode"] == "keyword"
        assert service.index.plan()["ready"]
        if outcome == "drop":
            # Restart while waiting for confirmation, then abandon the change.
            models.close()
            models.clients.clear()
            models.paused = False
            models.restore()
            assert models.paused and live == {"new"}
            models.drop("candidate")
        elif outcome == "build_error":
            with pytest.raises(Problem, match="build failed"):
                service.index.build(job, 100)
        else:
            service.index.build(job, 100)
    expected = "new" if outcome == "success" else "old"
    assert live == {expected} and models.use("embedding").name == expected
    assert (service.db.version() == first) == (expected == "old")
    assert not models.paused and not models.wanted and "candidate" not in models.clients
    assert search(service, "content", 1)["mode"] == "hybrid"


def test_shutdown_waits_for_a_model_already_terminating(service):
    class SlowExit:
        signals = 0
        done = False

        def poll(self):
            return 0 if self.done else None

        def terminate(self):
            self.signals += 1

        def wait(self, timeout):
            assert self.signals == 1
            self.done = True

    client = Client(service.settings, {"role": "embedding", "name": "slow", "runtime": "managed"})
    client.process = SlowExit()
    service.models.clients["embedding"] = client
    service.models.abort()
    assert client.process.signals == 1 and not client.process.done
    service.models.close()
    assert client.process.done and client.process.signals == 1


def test_shutdown_interrupts_a_loading_model(service, tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("Needs an executable script.")
    server = tmp_path / "llama-server"
    server.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    server.chmod(0o700)
    path = tmp_path / "embed.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    service.settings.save(models={"llama_server_path": str(server), "directories": [str(tmp_path)]})
    spec = service.models.select("embedding", gguf(path)["model_id"], {})
    service.db.write("INSERT INTO profiles VALUES('embedding',?,'{}')", (encode(spec),))
    service.worker.start()
    for _ in range(200):
        client = service.models.starting
        if client and client.process and client.pidfile and client.pidfile.exists():
            break
        time.sleep(0.02)
    process = client.process
    started = time.monotonic()
    service.models.abort()
    service.worker.join(10)
    assert not service.worker.is_alive() and time.monotonic() - started < 8
    assert process.poll() is not None
    assert not list(service.settings.data.glob("llama-*.pid"))
