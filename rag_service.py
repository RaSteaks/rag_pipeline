"""Standalone service entry point. Use supervisor.py for managed updates."""

import sys

import uvicorn

from rag.app import create_app


def main():
    # A redirected Windows console cannot encode Chinese, and the setup code is printed there.
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    app = create_app()
    service = app.state.service
    cfg = service.settings.cfg.server
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=cfg.host,
            port=cfg.port,
            proxy_headers=False,
            access_log=False,
            timeout_graceful_shutdown=5,
        )
    )

    def stop():
        server.should_exit = True

    service.exit = stop
    server.run()


if __name__ == "__main__":
    main()
