"""Identify pre-migration indexes by their files, without opening either database."""

import json
import os
import re
import stat
import threading
import time
from pathlib import Path, PureWindowsPath

from .config import ROOT, real

DEFAULTS = {"chroma": "chromadb", "bm25": "bm25_index", "manifest": "index_manifest.json"}
MARKERS = {"chroma": "chroma.sqlite3", "bm25": "bm25_index.json"}
MAX_MANIFEST = 4 * 1024 * 1024


def is_manifest(path):
    # The old parser used the first 16 hex digits of SHA-256. A document with
    # the same name, including an empty JSON object, is not enough evidence.
    with path.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
        return False
    try:
        entries = json.loads(raw)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(entries, dict)
        and bool(entries)
        and all(
            (Path(name).is_absolute() or PureWindowsPath(name).is_absolute() or Path(name).suffix)
            and isinstance(digest, str)
            and re.fullmatch("[0-9a-fA-F]{16,64}", digest)
            for name, digest in entries.items()
        )
    )


def candidates(settings, indexes, roots):
    bases = {settings.path.parent, ROOT}
    for kind, name in DEFAULTS.items():
        for base in bases | roots:
            yield kind, base / name
        value = indexes.get(kind + "_path")
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            continue
        if os.name != "nt" and PureWindowsPath(value).drive:
            continue
        try:
            path = Path(value).expanduser()
        except RuntimeError:
            continue
        for base in bases:
            yield kind, base / path


def inspect(settings, indexes, roots, folder=None):
    seen = set()
    for kind, candidate in candidates(settings, indexes, roots):
        marker = candidate / MARKERS[kind] if kind in MARKERS else candidate
        # Regular scans only need to verify files they might otherwise ingest.
        if folder and marker.suffix.lower() not in folder["file_types"]:
            continue
        try:
            info = marker.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                continue
            path = real(candidate)
            if path in seen or path.is_relative_to(settings.data):
                continue
            if folder:
                # A configured parent may be an alias of a knowledge folder.
                # Compare the same canonical paths used by the directory walk.
                marker = real(marker) if kind in MARKERS else path
                if not marker.is_relative_to(folder["path"]):
                    continue
            if kind == "manifest" and (info.st_size > MAX_MANIFEST or not is_manifest(path)):
                continue
            seen.add(path)
            yield kind, path, marker, info
        except (OSError, RuntimeError, ValueError):
            # Offline volumes, inaccessible directories and broken links are not matches.
            continue


class LegacyIndexes:
    def __init__(self, watch):
        self.watch = watch
        self.result = {"checked_at": None, "items": []}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.wake.set()
        self.worker = threading.Thread(target=self.loop, name="legacy-indexes", daemon=True)

    def check(self):
        with self.lock:
            # Snapshot the configuration and folder ids together. Never hold
            # the edit lock during disk access, especially on network drives.
            with self.watch.edit:
                settings = self.watch.settings
                indexes = settings.cfg.indexes
                folders = self.watch.db.rows("SELECT id,name,path,enabled FROM folders")
            roots = {Path(f["path"]) for f in folders if f["enabled"]}
            items = []
            for kind, path, _, info in inspect(settings, indexes, roots):
                owner = next((f for f in folders if path.is_relative_to(f["path"])), None)
                items.append(
                    {
                        "kind": kind,
                        "path": str(path),
                        # Chroma also has per-collection data. Don't present the SQLite size as its total.
                        "size_bytes": None if kind == "chroma" else info.st_size,
                        "modified_at": info.st_mtime,
                        "folder": {"id": owner["id"], "name": owner["name"]} if owner else None,
                    }
                )
            items.sort(key=lambda item: item["path"])
            old = {item["path"] for item in self.result["items"]}
            if count := len({item["path"] for item in items} - old):
                self.watch.db.log_background(f"新发现 {count} 处旧版索引文件，新版不再使用。")
            self.result = {"checked_at": time.time(), "items": items}
            return self.result

    def loop(self):
        while self.wake.wait():
            self.wake.clear()
            if self.watch.stop.is_set():
                return
            self.check()

    def close(self):
        self.wake.set()
        if self.worker.is_alive():
            self.worker.join()
