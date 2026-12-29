import socket
from contextlib import ExitStack
from pathlib import Path
from threading import Thread

import pytest
import uvicorn
from fastapi.testclient import TestClient

from rag.app import create_app
from rag.config import Settings
from rag.jobs import Progress
from rag.service import Service


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_SUPERVISOR", raising=False)
    monkeypatch.delenv("RAG_MCP_HTTP", raising=False)
    # Ordinary service fixtures must not depend on the developer's Git branch
    # or legacy indexes. Update tests point the service at their own clone.
    monkeypatch.setattr("rag.service.ROOT", tmp_path / "project")
    monkeypatch.setattr("rag.legacy_indexes.ROOT", tmp_path / "project")
    root = tmp_path / "books"
    root.mkdir()
    cfg = Settings(tmp_path / "config.yaml")
    cfg.save(
        knowledge_sources=[{"path": str(root)}], watchdog={"enabled": False, "debounce_seconds": 0}
    )
    return cfg


@pytest.fixture
def books(settings):
    return Path(settings.cfg.knowledge_sources[0].path)


@pytest.fixture
def service(settings):
    runtime = Service(settings)
    yield runtime
    runtime.close()


@pytest.fixture
def job(service):
    return Progress(service.db)


@pytest.fixture
def web_lifespan():
    with ExitStack() as lifespan:
        yield lifespan


@pytest.fixture
def web(settings, tmp_path, web_lifespan):
    for name in ("reader", "manager", "login"):
        (tmp_path / (name + ".html")).write_text(name + " {{ asset_version }} {{ asset('app.js') }}")
    app = create_app(settings, tmp_path)
    client = web_lifespan.enter_context(TestClient(app))
    client.headers.update({"X-Requested-With": "rag"})
    return client


@pytest.fixture
def admin(web, settings):
    code = (settings.data / "setup-code").read_text()
    result = web.post(
        "/api/v1/auth/setup",
        json={"username": "owner", "password": "long-password", "setup_code": code},
    )
    assert result.status_code == 200, result.text
    return web


@pytest.fixture
def endpoint(gateway, monkeypatch):
    config = uvicorn.Config(gateway, lifespan="on", log_config=None, proxy_headers=False, ws="none")
    server = uvicorn.Server(config)
    with socket.create_server(("127.0.0.1", 0)) as sock:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/kb"
        monkeypatch.setenv("RAG_BASE_URL", url + "/")
        monkeypatch.delenv("RAG_API_TOKEN", raising=False)
        monkeypatch.delenv("RAG_AGENT_TOKEN", raising=False)
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            yield url
        finally:
            server.should_exit = True
            thread.join(5)
            assert not thread.is_alive()
