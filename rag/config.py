"""Configuration is migrated on read. Only explicit edits rewrite the source file."""

import hashlib
import ipaddress
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .forwarded import base_url
from .proxy import ProxyMode

ROOT = Path(__file__).resolve().parents[1]
MASK = "********"
SECRETS = {"api_key", "session_secret", "api_token", "password_hash", "password"}
TYPES = [
    ".md",
    ".pdf",
    ".docx",
    ".html",
    ".htm",
    ".txt",
    ".py",
    ".ipynb",
    ".json",
    ".yaml",
    ".yml",
    ".csv",
    ".srt",
    ".vtt",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".mov",
]


class Problem(Exception):
    def __init__(self, message, status=422, code=None, **details):
        super().__init__(message)
        self.details = details
        self.retry_after = details.get("retry_after", 60 if status == 429 else None)
        self.status = status
        self.code = code or {
            401: "login_required",
            403: "forbidden",
            404: "not_found",
            409: "conflict",
            413: "too_large",
            429: "too_many_attempts",
            503: "not_ready",
            507: "insufficient_storage",
        }.get(status, "invalid_request")


def real(path):
    """One spelling per directory. macOS resolves links but keeps the typed letter case."""
    path = Path(path).expanduser().resolve()
    if sys.platform != "darwin":
        return path
    import fcntl

    missing = []
    probe = path
    while probe != probe.parent:
        try:
            handle = os.open(probe, os.O_RDONLY)
        except FileNotFoundError:
            missing.append(probe.name)
            probe = probe.parent
            continue
        except OSError:
            break
        try:
            found = fcntl.fcntl(handle, 50, bytes(1024))  # F_GETPATH
        except OSError:
            break
        finally:
            os.close(handle)
        return Path(os.fsdecode(found.rstrip(b"\0"))).joinpath(*reversed(missing))
    return path


def within(path, parent):
    """Containment that also holds for directories that are offline right now."""
    if path.is_relative_to(parent):
        return True
    if sys.platform not in ("darwin", "win32") or path.exists() and parent.exists():
        return False
    return Path(str(path).casefold()).is_relative_to(Path(str(parent).casefold()))


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(text)
    try:
        os.replace(file.name, path)
    finally:
        Path(file.name).unlink(missing_ok=True)


def redact(value, original=None, *, restore=False):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            old = original.get(key, "") if isinstance(original, dict) else ""
            if str(key).lower() in SECRETS:
                result[key] = (old if item == MASK else item) if restore else MASK
            else:
                result[key] = redact(item, old, restore=restore)
        return result
    if isinstance(value, list):
        return [
            redact(
                v,
                original[i] if isinstance(original, list) and i < len(original) else None,
                restore=restore,
            )
            for i, v in enumerate(value)
        ]
    return value


class Options(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


AccessMode = Literal["local", "proxy", "public"]


class Access(Options):
    mode: AccessMode = "local"
    public_read: bool = False
    trusted_proxies: list[str] = []
    proxy_url: str = ""
    _proxy_url = field_validator("proxy_url")(base_url)
    username: str = "admin"
    password_hash: str = ""
    api_token: str = ""
    session_secret: str = ""

    @field_validator("trusted_proxies")
    @classmethod
    def networks(cls, values):
        for value in values:
            ipaddress.ip_network(value, strict=False)
        return values

    @model_validator(mode="after")
    def require_password(self):
        # The manager's ID list is a projection of the folder flags, never a YAML option.
        if self.model_extra:
            self.model_extra.pop("guest_folders", None)
        if self.mode != "local" and (not self.password_hash or self.password_hash == MASK):
            raise ValueError("请先在本机设置管理员密码。")
        return self


class Server(Options):
    port: int = Field(8900, ge=1, le=65535)
    host: str = "127.0.0.1"


def validate_endpoint(value):
    url = urlsplit(value)
    if value and (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.port == 0
    ):
        raise ValueError("请填写不含凭证的 HTTP 服务地址。")
    return value.rstrip("/")


class Remote(Options):
    enabled: bool = True
    model: str = ""
    endpoint: str = ""
    api_key: str = ""
    timeout_seconds: int = Field(60, ge=1, le=600)
    batch_size: int = Field(16, ge=1, le=256)
    max_candidates: int = Field(20, ge=1, le=500)
    query_prefix: str | None = None
    document_prefix: str | None = Field(None, max_length=512)
    batch_tokenize: bool = False
    max_in_flight: int = Field(2, ge=1, le=16)
    circuit_breaker_failures: int = Field(3, ge=1)
    circuit_breaker_cooldown_seconds: float = Field(60, ge=1)
    _validate_endpoint = field_validator("endpoint")(validate_endpoint)


class Models(Options):
    directories: list[str] = []
    llama_server_path: str = ""


QueueSize = Annotated[int, Field(ge=0, le=256)]
WaitMs = Annotated[int, Field(ge=1, le=60000)]
Weight = Annotated[int, Field(ge=1, le=100)]


class Scheduling(BaseModel, extra="forbid", frozen=True):
    concurrent: int = Field(4, ge=1, le=32)
    read_concurrent: int = Field(8, ge=1, le=32)
    per_minute: int = Field(600, ge=1, le=60000)
    queue_sizes: tuple[QueueSize, QueueSize, QueueSize] = (8, 16, 32)
    wait_ms: tuple[WaitMs, WaitMs, WaitMs] = (1000, 3000, 15000)
    weights: tuple[Weight, Weight, Weight, Weight] = (50, 30, 15, 5)
    read_queue: QueueSize = 16
    agent_queue: int = Field(8, ge=1, le=128)
    task_queue: int = Field(4, ge=1, le=64)
    task_concurrent: int = Field(2, ge=1, le=32)
    task_queries: int = Field(20, ge=1, le=500)
    task_bytes: int = Field(131072, ge=64, le=8388608)
    task_model_calls: int = Field(40, ge=1, le=1000)
    task_seconds: int = Field(300, ge=1, le=86400)
    repeat_limit: int = Field(3, ge=1, le=100)
    no_progress: int = Field(3, ge=1, le=100)
    batch_ms: int = Field(5, ge=0, le=50)
    auto_degrade: bool = True
    busy_percent: int = Field(50, ge=1, le=98)
    high_percent: int = Field(75, ge=2, le=99)
    overload_percent: int = Field(95, ge=3, le=100)
    recovery_seconds: int = Field(5, ge=1, le=120)

    @model_validator(mode="after")
    def ordered_thresholds(self):
        if not self.busy_percent < self.high_percent < self.overload_percent:
            raise ValueError("繁忙、高负载和过载阈值必须依次递增。")
        return self


class Retrieval(Options):
    vector_top_k: int = Field(30, ge=1, le=1000)
    bm25_top_k: int = Field(30, ge=1, le=1000)
    rrf_top_k: int = Field(20, ge=1, le=1000)
    final_top_k: int = Field(5, ge=1, le=50)
    rrf_k: int = Field(60, ge=1)
    max_chunks_per_doc: int = Field(2, ge=1, le=50)
    max_expansions: int = Field(3, ge=0, le=6)
    diversity: float = Field(0.25, ge=0, le=1)
    aliases: dict[str, list[str]] = Field(default_factory=dict, max_length=256)

    @field_validator("aliases")
    @classmethod
    def terminology(cls, groups):
        for name, values in groups.items():
            if len(values) > 12 or any(
                not v.strip() or len(v) > 80 or "\0" in v for v in (name, *values)
            ):
                raise ValueError("术语和别名须为 1 到 80 个字符，每组最多 12 个别名。")
        return groups


class Folder(Options):
    name: str = ""
    path: str = Field(min_length=1)
    book_mode: Literal["auto", "book", "files"] = "auto"
    enabled: bool = True
    guest_access: bool = False
    recursive: bool = True
    auto_index: bool = True
    weight: float = Field(1, gt=0, le=1000)
    # Omitted in older YAML files. Extra supported types, including project
    # configuration and code, must still be selected explicitly.
    file_types: list[str] = [".md", ".pdf", ".docx", ".html", ".txt"]

    @field_validator("file_types")
    @classmethod
    def extensions(cls, values):
        return ["." + v.lstrip(".").lower() for v in values] or TYPES


class Watch(Options):
    enabled: bool = True
    debounce_seconds: float = Field(1, ge=0, le=120)
    batch_interval_seconds: float = Field(5, gt=0, le=86400)


class Uploads(Options):
    max_mb: int = Field(512, ge=1, le=16384, strict=True)


class Exclude(Options):
    dirs: list[str] = [".git", ".venv", "venv", "__pycache__", "node_modules"]
    files: list[str] = ["~$*", "*.tmp", "*.lock"]

    @field_validator("dirs", "files")
    @classmethod
    def patterns(cls, values):
        # An empty pattern is an error in pathlib, not a pattern that matches nothing.
        return [v for v in values if v.strip()]


class Vision(Options):
    enabled: bool = False
    backend: Literal["local", "api", "server"] = "local"
    endpoint: str = "http://127.0.0.1:8082"
    model_path: str = ""
    dpi: int = Field(150, ge=10, le=600)
    max_pages_per_pdf: int = Field(50, ge=1)
    prompt: str = ""
    api_key: str = ""
    api_model: str = "openai/gpt-4o"
    api_base_url: str = "https://openrouter.ai/api/v1"
    _validate_url = field_validator("endpoint", "api_base_url")(validate_endpoint)


class Config(Options):
    server: Server = Server()
    access: Access = Access()
    models: Models = Models()
    embedding: Remote = Remote()
    reranker: Remote = Remote(timeout_seconds=20)
    retrieval: Retrieval = Retrieval()
    scheduling: Scheduling = Scheduling()
    knowledge_sources: list[Folder] = []
    indexes: dict = {}
    chunking: dict = {}
    exclude: Exclude = Exclude()
    watchdog: Watch = Watch()
    uploads: Uploads = Uploads()
    image_description: Vision = Vision()
    media_ocr_language: str = Field(
        "", max_length=64, pattern=r"^(?:[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*)?$"
    )
    deleted_retention_days: int = Field(3, ge=1, le=3650)
    download_proxy: ProxyMode = "auto"
    pdf_engine: Literal["auto", "pymupdf", "mineru"] = "auto"
    data_dir: str = "data"

    @model_validator(mode="after")
    def binding(self):
        # A same-host proxy needs public-mode authentication, but no LAN listener.
        self.server.host = "0.0.0.0" if self.access.mode == "public" else "127.0.0.1"
        roots = []
        for source in self.knowledge_sources:
            path = real(source.path)
            for other, name in roots:
                if within(path, other) or within(other, path):
                    raise Problem(f"目录与“{name}”重复或嵌套，请选择其他目录。", 409)
            source.name = source.name or path.name or str(path)
            source.path = str(path)
            roots.append((path, source.name))
        return self


def parse(text, previous=None):
    try:
        # Alias expansion is unnecessary for the web editor and can exhaust memory.
        if any(isinstance(e, yaml.AliasEvent) for e in yaml.parse(text, Loader=yaml.SafeLoader)):
            raise ValueError
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise TypeError
        if previous:
            data = redact(data, previous.model_dump(), restore=True)
        return Config.model_validate(data)
    except (TypeError, ValueError, RecursionError, yaml.YAMLError, OSError):
        raise Problem("配置格式或参数无效，请检查 YAML、目录、端口和公网模式的管理员密码。") from None


def dump(data):
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)


class Settings:
    def __init__(self, path=None):
        self.path = real(path or os.getenv("RAG_CONFIG") or ROOT / "config.yaml")
        self.lock = threading.RLock()
        if not self.path.exists():
            atomic(self.path, dump(Config().model_dump()))
        self._source = self.path.read_text("utf-8-sig")
        self.cfg = parse(self._source)
        self.data = self.path.parent / Path(self.cfg.data_dir).expanduser()
        self.data.mkdir(parents=True, exist_ok=True)
        self.data = real(self.data)
        self.port = self.cfg.server.port
        self.mode = self.cfg.access.mode

    def tag(self):
        """Identify the file that produced the live configuration, including comments."""
        return hashlib.sha256(self._source.encode()).hexdigest()[:16]

    def reload(self):
        with self.lock:
            source = self.path.read_text("utf-8-sig")
            cfg = parse(source)
            if cfg.data_dir != self.cfg.data_dir:
                raise Problem("修改数据目录后请重启。", 409)
            self.cfg = cfg
            self._source = source
            return cfg

    def save(self, **changes):
        with self.lock:
            try:
                cfg = Config.model_validate(self.cfg.model_dump() | changes)
            except ValidationError:
                raise Problem("设置无效，请检查参数及管理员密码。") from None
            # A local edit hasn't passed through the web editor's version check.
            # Never replace it (or its backup) with a stale in-memory snapshot.
            try:
                current = self.path.read_text("utf-8-sig")
            except (FileNotFoundError, UnicodeDecodeError):
                current = None
            if current != self._source:
                raise Problem("磁盘上的配置已改变，未保存。请检查文件并重载配置或重启服务。", 409)
            source = dump(cfg.model_dump())
            backup = self.path.with_name(self.path.name + ".bak")
            shutil.copy2(self.path, backup)
            atomic(self.path, source)
            self.cfg = cfg
            self._source = source
            return cfg


if __name__ == "__main__":
    import json

    try:
        settings = Settings()
    except Problem as error:
        raise SystemExit(str(error)) from None
    print(json.dumps([str(settings.path), str(settings.data)]))
