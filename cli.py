#!/usr/bin/env python3
"""CLI entry point for RAG search, sync, and stats.

Usage:
  python cli.py search "query" [--top-k 5] [--debug]
  python cli.py sync [--source NAME] [--rebuild]
  python cli.py shutdown [--timeout 300] [--force]
  python cli.py stats
  python cli.py history [--limit 20] [--offset 0] [--keyword Q] [--id ID]
  python cli.py gen-token [--show] [--force]

=== API Token 自动配置（供 OpenClaw / 智能体参考） ============================

当 RAG Pipeline 开启认证后，直接调用 /search 会返回 401。
本 CLI 提供 `gen-token` 子命令，可自动生成一个 Bearer Token 并写入
config.yaml 的 auth.api_token 字段，无需人工编辑配置文件。

完整自动化流程（智能体可按以下步骤执行）：

  步骤 1 · 生成并写入 token（仅执行一次）
    python cli.py gen-token
    # 输出（JSON）：
    #   {
    #     "action": "generated",
    #     "token": "k7vX...随机43字符",
    #     "config_path": "/path/to/config.yaml",
    #     "next_step": "Restart the RAG service or run `python cli.py reload-config`...",
    #     "example": {
    #       "header": {"Authorization": "Bearer k7vX..."},
    #       "python": "import requests\nresp = requests.post(...)",
    #       "curl": "curl -X POST http://127.0.0.1:8900/search -H \"Authorization: Bearer k7vX...\" ..."
    #     }
    #   }
    # 加 --no-example 可省略 example 块（避免明文 token 写入日志）。
    # 智能体可直接解析 example.header 字段用于后续所有 API 调用。

  步骤 2 · 让 RAG 服务加载新 token（二选一）
    # 方式 A：服务未运行时直接启动
    python rag_service.py
    # 方式 B：服务已运行时热重载
    python cli.py reload-config
    # ⚠ 注意：若服务已启用密码登录(auth.enabled=true)且此前未配置 api_token，
    #         热重载会因服务仍要求旧 cookie 而返回 401。此时必须用方式 A 重启，
    #         或先用浏览器登录后通过管控台「重载配置」按钮触发。

  步骤 3 · 用 token 调用 /search
    import requests
    resp = requests.post(
        "http://127.0.0.1:8900/search",
        headers={"Authorization": "Bearer <上一步输出的 token>"},
        json={"query": "查询内容", "top_k": 5},
        timeout=60,
    )

  读取已配置的 token（不重新生成）：
    python cli.py gen-token --show

  强制重新生成（旧 token 立即失效）：
    python cli.py gen-token --force

注意：
  - token 等同于密码，config.yaml 已在 .gitignore 中，请勿提交。
  - gen-token 只修改 auth.api_token，不触碰 password_hash / enabled 等其它字段。
  - 若服务绑定 0.0.0.0 暴露网络，建议同时通过管控台设置登录密码。
"""
import sys
import json
import argparse
import secrets
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, write_config_with_backup
import yaml as _yaml


_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def _auth_headers() -> dict:
    """Return Authorization headers for the configured api_token, if any.

    All API-calling CLI commands inject these headers so they work after
    `gen-token` provisions a token. Empty dict when no token is set (the
    request then relies on auth being disabled server-side).
    """
    try:
        token = get_config().auth.api_token or ""
    except Exception:
        token = ""
    return {"Authorization": f"Bearer {token}"} if token else {}


def search(query: str, top_k: int = 5, debug: bool = False):
    """Search the knowledge base via API."""
    import requests
    config = get_config()
    url = f"http://{config.server.host}:{config.server.port}/search"
    try:
        resp = requests.post(url, json={"query": query, "top_k": top_k, "debug": debug}, headers=_auth_headers(), timeout=60)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": f"RAG service not running on {url}. Start: python rag_service.py"}
    except Exception as e:
        return {"error": str(e)}


def sync(source_name: str = None, rebuild: bool = False):
    """Trigger index synchronization."""
    import requests
    config = get_config()
    url = f"http://{config.server.host}:{config.server.port}/sync"
    try:
        payload = {}
        if source_name:
            payload["source_name"] = source_name
        if rebuild:
            payload["rebuild"] = True
        resp = requests.post(url, json=payload, headers=_auth_headers(), timeout=120)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "RAG service not running"}
    except Exception as e:
        return {"error": str(e)}


def stats():
    """Get index statistics."""
    import requests
    config = get_config()
    url = f"http://{config.server.host}:{config.server.port}/stats"
    try:
        resp = requests.get(url, headers=_auth_headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


def shutdown(wait_for_indexing: bool = True, timeout_seconds: int = 300, force: bool = False):
    """Safely stop the RAG service before an update."""
    import requests
    config = get_config()
    url = f"http://{config.server.host}:{config.server.port}/shutdown"
    try:
        resp = requests.post(
            url,
            json={
                "wait_for_indexing": wait_for_indexing,
                "timeout_seconds": timeout_seconds,
                "force": force,
                "reason": "update",
            },
            headers=_auth_headers(),
            timeout=timeout_seconds + 10,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"status": "stopped", "message": "RAG service is not running"}
    except Exception as e:
        return {"error": str(e)}


def history(limit: int = 20, offset: int = 0, keyword: str = None, record_id: int = None):
    """Query search history via API."""
    import requests
    config = get_config()
    base = f"http://{config.server.host}:{config.server.port}/history"
    headers = _auth_headers()
    try:
        if record_id is not None:
            resp = requests.get(f"{base}/{record_id}", headers=headers, timeout=15)
        else:
            params = {"limit": limit, "offset": offset}
            if keyword:
                params["keyword"] = keyword
            resp = requests.get(base, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "RAG service not running"}
    except Exception as e:
        return {"error": str(e)}


def gen_token(show: bool = False, force: bool = False, with_example: bool = True) -> dict:
    """Generate (or read) the auth.api_token and persist it to config.yaml.

    Agent workflow — call this once to provision a Bearer token, then use it
    in the `Authorization: Bearer <token>` header for every API request.

    Implementation note: the token line is patched in-place via regex so
    existing comments and formatting elsewhere in config.yaml are preserved.
    A full yaml.safe_dump would silently strip all comments.

    Args:
      show:        If True, only print the existing token without generating a new one.
      force:       If True, regenerate even when a token already exists (old token
                   immediately becomes invalid after the service reloads config).
      with_example: If True, include ready-to-use curl/python/header snippets
                   in the response (they contain the plaintext token; set False
                   when the output may be logged).

    Returns a dict with: token, config_path, action ("generated"|"kept"|"shown"),
    and (optionally) an example dict.
    """
    import re
    config_path = _CONFIG_PATH
    if not config_path.exists():
        from config import create_default_config
        create_default_config(config_path)

    raw = config_path.read_text(encoding="utf-8")
    data = _yaml.safe_load(raw) or {}
    if not isinstance(data, dict):
        return {"error": "config.yaml is not a mapping; refusing to modify"}

    auth = data.get("auth")
    if not isinstance(auth, dict):
        auth = {}
    existing = auth.get("api_token", "") or ""

    def _emit(token: str, action: str, **extra) -> dict:
        out = {"action": action, "token": token, "config_path": str(config_path)}
        out.update(extra)
        if with_example:
            out["example"] = _token_usage_example(token)
        return out

    if show:
        if not existing:
            return {"error": "No api_token configured. Run `python cli.py gen-token` first."}
        return _emit(existing, "shown")

    if existing and not force:
        return _emit(
            existing, "kept",
            message="token already exists; pass --force to regenerate (old token will be invalidated).",
        )

    new_token = secrets.token_urlsafe(32)

    # Patch only the `api_token:` line so comments/formatting elsewhere survive.
    # Matches an indented key under auth: (any quote style) and replaces its value.
    line_re = re.compile(r'(?m)^(\s*api_token\s*:\s*)(?:"[^"]*"|\'[^\']*\'|[^#\n]*)(\s*(?:#.*)?)$')
    if line_re.search(raw):
        new_text = line_re.sub(lambda m: f'{m.group(1)}"{new_token}"{m.group(2)}', raw)
    elif re.search(r'(?m)^\s*auth\s*:\s*(?:#.*)?$', raw):
        # auth: section exists but no api_token key — append it under auth.
        new_text = re.sub(
            r'(?m)^(\s*auth\s*:\s*(?:#.*)?\n)',
            lambda m: f'{m.group(1)}  api_token: "{new_token}"\n',
            raw,
            count=1,
        )
    else:
        # No auth section at all — append one at the end.
        new_text = raw.rstrip() + f"\n\nauth:\n  api_token: \"{new_token}\"\n"

    write_config_with_backup(config_path, new_text)

    return _emit(
        new_token, "generated",
        next_step="Restart the RAG service or run `python cli.py reload-config` so it picks up the new token.",
    )


def _token_usage_example(token: str) -> dict:
    """Return a ready-to-use example payload an agent can follow verbatim."""
    cfg = get_config()
    base = f"http://{cfg.server.host}:{cfg.server.port}"
    return {
        "curl": f'curl -X POST {base}/search -H "Authorization: Bearer {token}" -H "Content-Type: application/json" -d \'{{"query":"demo","top_k":5}}\'',
        "python": (
            "import requests\n"
            f'resp = requests.post("{base}/search",\n'
            f'    headers={{"Authorization": "Bearer {token}"}},\n'
            '    json={"query": "查询内容", "top_k": 5},\n'
            '    timeout=60,\n'
            ")\n"
            "print(resp.json())"
        ),
        "header": {"Authorization": f"Bearer {token}"},
    }


def reload_config_endpoint():
    """Trigger the running RAG service to hot-reload config.yaml (picks up new token)."""
    import requests
    config = get_config()
    url = f"http://{config.server.host}:{config.server.port}/reload-config"
    try:
        resp = requests.post(url, headers=_auth_headers(), timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "RAG service not running; start it with `python rag_service.py`"}
    except requests.exceptions.HTTPError as e:
        return {"error": f"reload-config failed: {e}", "hint": "If 401, the service may still hold the old token — restart it instead."}
    except Exception as e:
        return {"error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Search command
    search_cmd = subparsers.add_parser("search", help="Search the knowledge base")
    search_cmd.add_argument("query", help="Search query")
    search_cmd.add_argument("--top-k", type=int, default=5, help="Number of results")
    search_cmd.add_argument("--debug", action="store_true", help="Show debug info")

    # Sync command
    sync_cmd = subparsers.add_parser("sync", help="Synchronize index")
    sync_cmd.add_argument("--source", help="Rebuild specific source only")
    sync_cmd.add_argument("--rebuild", action="store_true", help="Full rebuild from scratch")

    # Stats command
    subparsers.add_parser("stats", help="Show index statistics")

    # Shutdown command
    shutdown_cmd = subparsers.add_parser("shutdown", help="Safely stop the RAG service")
    shutdown_cmd.add_argument("--timeout", type=int, default=300, help="Seconds to wait for indexing")
    shutdown_cmd.add_argument("--no-wait", action="store_true", help="Do not wait if indexing is active")
    shutdown_cmd.add_argument("--force", action="store_true", help="Stop even if indexing is active")

    # History command
    history_cmd = subparsers.add_parser("history", help="Query search history")
    history_cmd.add_argument("--limit", type=int, default=20, help="Number of records to list")
    history_cmd.add_argument("--offset", type=int, default=0, help="Pagination offset")
    history_cmd.add_argument("--keyword", type=str, default=None, help="Filter by query keyword")
    history_cmd.add_argument("--id", type=int, default=None, dest="record_id", help="Show full detail of a record id")

    # gen-token command (auto-provision a Bearer token for API clients)
    gentoken_cmd = subparsers.add_parser(
        "gen-token",
        help="Generate auth.api_token and write it into config.yaml (agent-friendly)",
    )
    gentoken_cmd.add_argument(
        "--show", action="store_true",
        help="Only print the existing token; do not generate a new one",
    )
    gentoken_cmd.add_argument(
        "--force", action="store_true",
        help="Regenerate even if a token already exists (old token is invalidated)",
    )
    gentoken_cmd.add_argument(
        "--no-example", action="store_true",
        help="Omit the example block (curl/python/header) from the output, "
             "useful when stdout is logged to avoid leaking the plaintext token",
    )

    # reload-config command (hot-reload running service to pick up new token)
    subparsers.add_parser(
        "reload-config",
        help="Ask the running RAG service to hot-reload config.yaml",
    )

    args = parser.parse_args()

    if args.command == "search":
        result = search(args.query, args.top_k, args.debug)
    elif args.command == "sync":
        result = sync(args.source, args.rebuild)
    elif args.command == "stats":
        result = stats()
    elif args.command == "shutdown":
        result = shutdown(
            wait_for_indexing=not args.no_wait,
            timeout_seconds=args.timeout,
            force=args.force,
        )
    elif args.command == "history":
        result = history(
            limit=args.limit,
            offset=args.offset,
            keyword=args.keyword,
            record_id=args.record_id,
        )
    elif args.command == "gen-token":
        result = gen_token(show=args.show, force=args.force, with_example=not args.no_example)
    elif args.command == "reload-config":
        result = reload_config_endpoint()
    else:
        parser.print_help()
        return

    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
