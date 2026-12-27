import os
import subprocess

import pytest
import requests

from rag import dependencies, mineru, pdf
from rag.blocks import block
from rag.config import Vision

CHECK = "/api/v1/manager/dependencies/check"


def report(admin):
    response = admin.post(CHECK)
    assert response.status_code == 200, response.text
    return {row["id"]: row for row in response.json()["items"]}


def test_only_admin_can_check_dependencies(admin):
    token = admin.post("/api/v1/manager/api-token", json={"password": "long-password"}).json()["token"]
    admin.cookies.clear()
    assert admin.post(CHECK).status_code == 401
    assert admin.post(CHECK, headers={"Authorization": "Bearer " + token}).status_code == 403


def test_check_converts_isolated_samples_and_respects_engine(admin, settings, books, monkeypatch):
    def no_inference(*args):
        pytest.fail("must not invoke the configured OCR or vision backend")

    monkeypatch.setattr(mineru, "convert", no_inference)
    monkeypatch.setattr(pdf, "describe", no_inference)
    settings.save(
        pdf_engine="mineru",
        image_description={"enabled": True, "backend": "api", "api_key": "private-value"},
    )
    before = set(settings.data.iterdir())
    config = settings.path.read_bytes()
    result = admin.post(CHECK)
    assert result.status_code == 200 and "private-value" not in result.text
    assert result.json()["pdf_engine"] == "mineru"
    checks = {row["id"]: row for row in result.json()["items"]}
    for key in ("pdf", "docx", "html"):
        assert checks[key]["state"] == "ready" and checks[key]["version"]
    assert checks["mineru"]["state"] == "failed"
    assert checks["vision"]["state"] == "configured"
    assert settings.path.read_bytes() == config and set(settings.data.iterdir()) == before
    assert not list(books.iterdir())
    assert admin.get("/api/v1/manager/files").json()["total"] == 0
    settings.save(pdf_engine="auto", image_description={"enabled": False})
    checks = report(admin)
    assert checks["mineru"]["state"] == "missing" and checks["vision"]["state"] == "disabled"


def test_bad_pdf_output_does_not_hide_other_results(admin, monkeypatch):
    monkeypatch.setattr(pdf, "extract", lambda *args: [block("wrong text", page=1)])
    checks = report(admin)
    assert checks["pdf"]["state"] == "failed" and "Markdown" in checks["pdf"]["detail"]
    assert checks["html"]["state"] == checks["docx"]["state"] == "ready"


def test_busy_pdf_engine_is_retryable(admin):
    with pdf.PDF_LOCK:
        checks = report(admin)
        assert checks["pdf"]["state"] == "warning" and checks["docx"]["state"] == "ready"
    assert report(admin)["pdf"]["state"] == "ready"


@pytest.mark.skipif(os.name == "nt", reason="The fake CLI uses a POSIX executable shebang.")
def test_mineru_cli_and_local_model_checks_are_independent(admin, settings):
    program = mineru.program(settings.data)
    program.parent.mkdir(parents=True)
    program.write_text("""#!/bin/sh
case "$*" in
    "version --json") echo '{"mineru_version": "4.4.5"}' ;;
    "parse --help") echo '--pages --format --tier --ocr-mode' ;;
    "models verify --tier basic") test -f "$MINERU_HOME/complete" ;;
    *) exit 2 ;;
esac
""")
    assert report(admin)["mineru"]["state"] == "failed"
    assert not admin.get("/api/v1/manager/pdf").json()["items"][1]["installed"]
    program.chmod(0o700)
    selection = admin.get("/api/v1/manager/pdf").json()["items"][1]
    assert selection["installed"] and selection["version"] is None
    checks = report(admin)
    assert checks["mineru"]["version"] == "4.4.5" and checks["mineru"]["state"] == "warning"
    assert checks["mineru_models"]["state"] == "warning"
    home = settings.data / "mineru-home"
    home.mkdir()
    (home / "complete").touch()
    assert report(admin)["mineru_models"]["state"] == "ready"
    program.write_text("#!/bin/sh\necho private-error >&2\nexit 1\n")
    result = admin.post(CHECK)
    assert result.status_code == 200 and "private-error" not in result.text
    assert next(r for r in result.json()["items"] if r["id"] == "mineru")["state"] == "failed"


def test_mineru_timeout(settings, monkeypatch):
    def slow(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    program = mineru.program(settings.data)
    program.parent.mkdir(parents=True)
    program.touch()
    monkeypatch.setattr(subprocess, "run", slow)
    result = dependencies.mineru_checks(settings.data, "auto")
    assert result[0]["state"] == "failed" and "超时" in result[0]["detail"]


def test_vision_configurations_without_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(dependencies, "find_spec", lambda name: None)
    cfg = Vision(enabled=True, model_path=str(tmp_path / "model.gguf"))
    assert "llama-cpp-python" in dependencies.vision_check(cfg)["detail"]
    monkeypatch.setattr(dependencies, "find_spec", lambda name: object())
    assert dependencies.vision_check(cfg)["state"] == "failed"
    (tmp_path / "model.gguf").write_bytes(b"not a loadable model")
    assert dependencies.vision_check(cfg)["state"] == "configured"
    assert dependencies.vision_check(Vision(enabled=True, backend="api"))["state"] == "failed"


def test_vision_probe_uses_only_model_list(monkeypatch):
    cfg = Vision(enabled=True, backend="server", endpoint="http://localhost:8082")
    response = requests.Response()
    response._content_consumed = True
    response.status_code = 200
    response._content = b'{"data":[{"id":"vision"}]}'

    def get(url, *, timeout, allow_redirects, stream):
        assert (
            url == "http://localhost:8082/v1/models" and timeout > 0 and not allow_redirects and stream
        )
        return response

    monkeypatch.setattr(requests, "get", get)
    assert dependencies.vision_check(cfg)["state"] == "ready"
    response._content = b'{"data":[{}, {"id":42}]}'
    assert dependencies.vision_check(cfg)["state"] == "warning"
    response._content = b" " * (1024 * 1024 + 1)
    assert "MiB" in dependencies.vision_check(cfg)["detail"]
    response.status_code = 404
    assert dependencies.vision_check(cfg)["state"] == "warning"
    response.status_code = 503
    assert dependencies.vision_check(cfg)["state"] == "failed"

    def timeout(*args, **kwargs):
        raise requests.Timeout("private-error")

    monkeypatch.setattr(requests, "get", timeout)
    result = dependencies.vision_check(cfg)
    assert result["state"] == "failed" and "超时" in result["detail"]
    assert "private-error" not in result["detail"]
