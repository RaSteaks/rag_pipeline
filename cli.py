"""Local administration and the original search/sync/stats/shutdown commands."""

import argparse
import getpass
import json
import os
import sys

import requests

from rag.auth import set_account, setup_code
from rag.config import Problem, Settings


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "context"):
        query = commands.add_parser(name)
        query.add_argument("query")
        query.add_argument("--top-k", type=int, default=5)
        query.add_argument("--folder-id")
        query.add_argument("--debug", action="store_true")
        if name == "context":
            query.add_argument("--max-tokens", type=int, default=4096)
            query.add_argument("--neighbors", type=int, choices=(0, 1, 2), default=1)
            query.add_argument("--no-parent", action="store_false", dest="include_parent")
            query.add_argument("--no-follow-links", action="store_false", dest="follow_links")
    sync = commands.add_parser("sync")
    sync.add_argument("--source", dest="source_name")
    sync.add_argument("--rebuild", action="store_true")
    commands.add_parser("stats")
    stop = commands.add_parser("shutdown")
    stop.add_argument("--timeout", type=int, default=300, dest="timeout_seconds")
    stop.add_argument("--no-wait", action="store_false", dest="wait_for_indexing")
    stop.add_argument("--force", action="store_true")
    commands.add_parser("setup-code")
    account = commands.add_parser("set-password")
    account.add_argument("--username")
    args = vars(parser.parse_args())
    command = args.pop("command")
    settings = Settings()
    if command == "setup-code":
        print(setup_code(settings))
        return
    if command == "set-password":
        password = getpass.getpass("新密码（至少 10 位） ")
        if password != getpass.getpass("再次输入密码 "):
            raise Problem("两次密码不一致。")
        set_account(settings, args["username"] or settings.cfg.access.username, password)
        print("密码已保存。服务运行中请重启以读取新配置。")
        return
    token = os.getenv("RAG_API_TOKEN")
    client = requests.Session()
    client.trust_env = False
    if token:
        client.headers["Authorization"] = "Bearer " + token
    endpoint = "api/v1/context" if command == "context" else command
    url = f"http://127.0.0.1:{settings.cfg.server.port}/{endpoint}"
    try:
        response = client.request(
            "GET" if command == "stats" else "POST",
            url,
            json=args or None,
            timeout=args.get("timeout_seconds", 110) + 10,
        )
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        if not response.ok:
            return 1
    except (requests.RequestException, ValueError) as exc:
        # Only a refused connection proves that nothing is running.
        if (
            command == "shutdown"
            and isinstance(exc, requests.ConnectionError)
            and not isinstance(exc, requests.Timeout)
        ):
            print(
                json.dumps(
                    {"status": "stopped", "message": "服务未运行或无法连接。"}, ensure_ascii=False
                )
            )
            return
        if isinstance(exc, requests.Timeout):
            raise Problem("服务没有及时响应，操作可能仍在进行，请稍后查看状态。") from None
        raise Problem("无法连接服务或响应无效，请检查启动状态和端口。") from None


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        raise SystemExit(main())
    except Problem as exc:
        raise SystemExit(str(exc)) from None
