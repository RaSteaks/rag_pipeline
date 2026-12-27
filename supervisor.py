"""Recommended Windows/macOS entry point. Keep native dependencies out of the parent."""

import json
import signal
import subprocess
import sys
from pathlib import Path

from rag.update import Supervisor, unfinished


def terminate(number, frame):
    # The default action skips cleanup and would leave the service running alone.
    raise SystemExit(128 + number)


def main():
    signal.signal(signal.SIGTERM, terminate)
    root = Path(__file__).resolve().parent
    # An interrupted update may have left the dependencies unusable, so the
    # paths needed to undo it come from its own record.
    pending = unfinished(root)
    if pending.get("request"):
        return Supervisor(root, Path(pending["config"]), Path(pending["data"])).run()
    # Windows locks imported DLLs until process exit. Let a short-lived child
    # load PyYAML and Pydantic so the updater can replace them after shutdown.
    paths = subprocess.check_output([sys.executable, "-m", "rag.config"], cwd=root)
    config, data = json.loads(paths)
    return Supervisor(root, Path(config), Path(data)).run()


if __name__ == "__main__":
    raise SystemExit(main())
