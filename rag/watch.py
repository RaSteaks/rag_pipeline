"""Stable directory snapshots cover rename destinations and whole directory moves."""

import json
import os
import sys
import threading
import time
import unicodedata
from pathlib import Path

from .catalog import encode, uid
from .config import TYPES, Folder, Problem, real
from .indexing import change_time, signature
from .jobs import Cancelled, Progress
from .parsing import content_hash


def folder_dict(row):
    row["file_types"] = json.loads(row["file_types"])
    for field in ("enabled", "recursive", "auto_index"):
        row[field] = bool(row[field])
    return row


def excluded_directory(path, rules):
    # Legacy rules can name a sequence of directories at any depth, including
    # the source root itself. Bound both ends so "docs/private" permits "private2".
    directory = f"/{path.as_posix()}/"
    for rule in rules:
        key = rule.replace("\\", "/").strip("/")
        if key and f"/{key}/" in directory:
            return True
    return False


class Watcher:
    def __init__(self, settings, db, index):
        self.settings = settings
        self.db = db
        self.index = index
        # A scan can take hours. Folder edits use their own lock so that they
        # never wait for it. Foreign keys reject results for removed folders.
        self.lock = threading.RLock()
        self.edit = threading.RLock()
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True, name="watch")
        self.running = False
        self.last = None
        self.sync_state = {"running": False, "started_at": None, "mode": None, "error": None}
        self.activity = None
        self.automatic = False
        self.configure()

    def configure(self):
        with self.edit:
            sources = self.settings.cfg.knowledge_sources
            paths = {source.path for source in sources}
            for row in self.db.rows("SELECT id,path FROM folders"):
                path = str(real(row["path"]))
                if row["path"] not in paths and path in paths:
                    # The same directory under a corrected spelling.
                    self.db.write("UPDATE OR IGNORE folders SET path=? WHERE id=?", (path, row["id"]))
            for source in sources:
                self.db.write(
                    """INSERT INTO folders(id,path,name,enabled,recursive,auto_index,weight,file_types)
                  VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET name=excluded.name,enabled=excluded.enabled,
                  recursive=excluded.recursive,auto_index=excluded.auto_index,weight=excluded.weight,
                  file_types=excluded.file_types""",
                    (
                        uid(),
                        source.path,
                        source.name,
                        source.enabled,
                        source.recursive,
                        source.auto_index,
                        source.weight,
                        encode(source.file_types),
                    ),
                )
            for row in self.db.rows("SELECT id,path FROM folders"):
                if row["path"] not in paths:
                    for doc in self.db.rows(
                        "SELECT doc_id FROM documents WHERE folder_id=?", (row["id"],)
                    ):
                        self.index.purge(doc["doc_id"])
                    self.db.write("DELETE FROM folders WHERE id=?", (row["id"],))
            # A file that was taken out of scope is not a deleted file. Drop it now.
            for folder in self.folders():
                for doc in self.db.rows(
                    "SELECT doc_id,relative_path FROM documents WHERE folder_id=?", (folder["id"],)
                ):
                    if not self.wanted(folder, doc["relative_path"]):
                        self.index.purge(doc["doc_id"])
            self.wake.set()

    def wanted(self, folder, rel):
        """Whether the folder and exclusion settings cover this file, going by its name."""
        path = Path(folder["path"]) / rel
        own = self.settings.path
        exclude = self.settings.cfg.exclude
        parents = Path(rel).parts[:-1]
        return (
            path.suffix.lower() in TYPES
            and path.suffix.lower() in folder["file_types"]
            and (folder["recursive"] or not parents)
            and not excluded_directory(path.parent, exclude.dirs)
            and not path.is_relative_to(self.settings.data)
            and path != own
            and not (path.parent == own.parent and path.name.startswith(own.name + ".bak"))
            and not any(path.match(pattern) for pattern in exclude.files)
        )

    def folders(self, id=None):
        rows = self.db.rows(
            """SELECT f.*,count(d.doc_id) documents,coalesce(sum(d.status='failed'),0) failed,
             coalesce(sum(d.status='deleted'),0) deleted FROM folders f LEFT JOIN documents d ON d.folder_id=f.id
             WHERE (? IS NULL OR f.id=?) GROUP BY f.id ORDER BY f.name""",
            (id, id),
        )
        return [folder_dict(row) for row in rows]

    def change(self, id, changes):
        with self.edit, self.settings.lock:
            sources = list(self.settings.cfg.knowledge_sources)
            if id:
                row = self.db.one("SELECT path FROM folders WHERE id=?", (id,), True)
                source = next(s for s in sources if s.path == row["path"])
                sources.remove(source)
                if changes is not None:
                    changes = source.model_dump() | changes
            if changes is not None:
                source = Folder.model_validate(changes)
                sources.append(source)
            self.settings.save(knowledge_sources=sources)
            self.configure()
            if changes is None:
                return {"status": "ok"}
            path = self.settings.cfg.knowledge_sources[-1].path
            return next(f for f in self.folders() if f["path"] == path)

    def document(self, id):
        return self.db.one(
            """SELECT d.*,f.path root FROM documents d JOIN folders f ON d.folder_id=f.id
                     WHERE d.doc_id=?""",
            (id,),
            True,
        )

    def snapshot(self, folder):
        root = Path(folder["path"])
        cfg = self.settings.cfg
        if excluded_directory(root, cfg.exclude.dirs):
            return {}
        if root.is_relative_to(self.settings.data):
            raise OSError
        if not root.is_dir() or root.resolve() != root:
            raise OSError
        found = {}

        def fail(error):
            raise error

        for parent, dirs, files in os.walk(root, onerror=fail, followlinks=False):
            directory = Path(parent)
            dirs[:] = [
                name
                for name in dirs
                if folder["recursive"]
                and not excluded_directory(directory / name, cfg.exclude.dirs)
                and not (directory / name).is_symlink()
                and (directory / name).resolve() == directory / name
                and not (directory / name).is_relative_to(self.settings.data)
            ]
            for name in files:
                p = directory / name
                rel = str(p.relative_to(root))
                if sys.platform == "darwin":
                    # HFS+ can enumerate a newly uploaded NFC name in decomposed form.
                    # Keep the queued row's spelling only if both address the same file.
                    nfc = unicodedata.normalize("NFC", rel)
                    if nfc != rel and (root / nfc).is_file() and p.samefile(root / nfc):
                        rel = nfc
                if not self.wanted(folder, rel) or p.is_symlink() or p.resolve() != p:
                    continue
                if p.is_file():
                    found[rel] = signature(p)
        if not root.is_dir():
            raise OSError
        return found

    def scan(self, job, folder_id=None, source_name=None, rebuild=False, automatic=False):
        with self.lock:
            job.check()
            started = time.time()
            self.automatic = automatic
            mode = "full_rebuild" if rebuild else "full_sync"
            if source_name:
                # A legacy source-specific sync always reprocesses that source,
                # but /status and busy responses distinguish the caller's intent.
                mode = f"rebuild:{source_name}" if rebuild else f"sync_source:{source_name}"
                rebuild = True
            self.sync_state = {
                "running": True,
                "mode": mode,
                "started_at": started,
                "error": None,
            }
            result = {
                "status": "ok",
                "mode": "rebuild" if rebuild else "incremental",
                "source_name": source_name,
                "scanned_files": 0,
                "indexed_files": 0,
                "skipped_files": 0,
                "deleted_files": 0,
                "added_chunks": 0,
                "failed_files": 0,
            }
            try:
                folders = self.folders(folder_id)
                if source_name:
                    folders = [f for f in folders if f["name"] == source_name]
                if not folders and (folder_id or source_name):
                    raise Problem("未找到指定文件夹。", 404)
                for folder in folders:
                    if not folder["enabled"] or automatic and not folder["auto_index"]:
                        continue
                    id = folder["id"]
                    self.db.write("UPDATE folders SET status='scanning' WHERE id=?", (id,))
                    status = "ok"
                    try:
                        self.scan_folder(job, folder, result, rebuild, automatic)
                    except OSError:
                        status = "offline"
                        self.db.log("文件夹离线或无法完整读取，已保留索引。", "WARNING")
                    finally:
                        self.db.write(
                            "UPDATE folders SET status=?,last_scan_at=? WHERE id=?",
                            (status, time.time(), id),
                        )
                self.expire()
                result.update(
                    manifest_entries=self.db.count("documents", "revision IS NOT NULL"),
                    elapsed_seconds=round(time.time() - started, 3),
                )
                self.last = {"at": time.time(), "result": result}
                return result
            finally:
                self.activity = None
                self.sync_state.update(running=False, mode=None, started_at=None)

    def expire(self):
        now = time.time()
        for row in self.db.rows("SELECT doc_id FROM documents WHERE purge_at<=?", (now,)):
            # Save and manual purge use the same short edit lock. An upload
            # may have reclaimed this row since the expiry list was read.
            with self.edit:
                if self.db.count("documents", "doc_id=? AND purge_at<=?", (row["doc_id"], now)):
                    self.index.purge(row["doc_id"])

    def current_folder(self, id):
        """Read under the edit lock just before committing a scan result."""
        row = self.db.one("SELECT * FROM folders WHERE id=?", (id,))
        if not row or not row["enabled"] or self.automatic and not row["auto_index"]:
            return None
        return folder_dict(row)

    def follow_moves(self, folder, files, known):
        """Keep the document, its links and its index when a file only changed its path."""
        gone = {}
        for rel, row in known.items():
            if rel not in files and row["revision"] and row["signature"]:
                gone.setdefault((row["signature"], row["format"]), []).append(row)
        if not gone:
            return
        for rel, sig in files.items():
            path = Path(folder["path"]) / rel
            for row in gone.get((sig, path.suffix.lower()[1:]), []) if rel not in known else []:
                # Size and time can coincide for unpacked archives. Compare the content too.
                if row["content"] != content_hash(path):
                    continue
                old = row["relative_path"]
                title = path.stem if row["title"] == Path(old).stem else row["title"]
                # Hash outside the edit lock. A save can reclaim the old row or
                # a rule edit can exclude the new path while the hash is computed.
                with self.edit:
                    current = self.current_folder(folder["id"])
                    if not current:
                        return
                    if not self.db.count(
                        "documents", "doc_id=? AND deleted_at IS ?", (row["doc_id"], row["deleted_at"])
                    ):
                        continue
                    if self.wanted(current, rel):
                        self.db.write(
                            """UPDATE documents SET relative_path=?,title=?,status='ready',
                               deleted_at=NULL,purge_at=NULL WHERE doc_id=?""",
                            (rel, title, row["doc_id"]),
                        )
                        row.update(relative_path=rel, title=title, status="ready", deleted_at=None)
                        known[rel] = row
                    else:
                        self.index.purge(row["doc_id"])
                del known[old]
                gone[sig, row["format"]].remove(row)
                break

    def unchanged(self, folder, rel, row):
        """A replacement may preserve both size and modification time."""
        path = Path(folder["path"]) / rel
        try:
            changed = change_time(path)
            if changed is not None and row["changed"] == changed:
                return True
            if row["content"] != content_hash(path):
                return False
        except OSError:
            return False
        if changed is not None:
            self.db.write("UPDATE documents SET changed=? WHERE doc_id=?", (changed, row["doc_id"]))
        return True

    def scan_folder(self, job, folder, result, rebuild, automatic):
        id = folder["id"]
        files = self.snapshot(folder)
        # A save can finish during the walk. Its job owns the row until it has
        # passed the scan lock, even when the snapshot predates the new file.
        with self.db.lock:
            claimed = {
                json.loads(r["payload"])["id"]
                for r in self.db.rows(
                    "SELECT payload FROM jobs WHERE kind='ingest' AND state IN ('queued','running')"
                )
            }
            known = {
                r["relative_path"]: r
                for r in self.db.rows("SELECT * FROM documents WHERE folder_id=?", (id,))
            }
        result["scanned_files"] += len(files)
        for rel, row in list(known.items()):
            if row["doc_id"] in claimed:
                files.pop(rel, None)
                del known[rel]
                result["skipped_files"] += 1
        self.follow_moves(folder, files, known)
        pending = {}
        for rel, sig in files.items():
            row = known.get(rel)
            if row and not rebuild:
                job.check()
                if (
                    row["status"] == "ready"
                    and sig == row["signature"]
                    and self.unchanged(folder, rel, row)
                ):
                    result["skipped_files"] += 1
                    continue
                if automatic and row["retry_at"] > time.time():
                    result["skipped_files"] += 1
                    continue
            pending[rel] = sig
        # One shared quiet period per scan, not a sleep per file. Re-check after parsing too.
        if pending:
            if self.stop.wait(self.settings.cfg.watchdog.debounce_seconds):
                return
            job.check()
        now = time.time()
        for rel, row in known.items():
            if rel not in files and row["deleted_at"] is None:
                if not Path(folder["path"]).is_dir():
                    raise OSError
                with self.edit:
                    if not self.current_folder(id):
                        return
                    result["deleted_files"] += self.db.write(
                        "UPDATE documents SET status='deleted',deleted_at=?,purge_at=? WHERE doc_id=?",
                        (now, now + self.settings.cfg.deleted_retention_days * 86400, row["doc_id"]),
                    )
        for i, (rel, sig) in enumerate(pending.items()):
            if self.stop.is_set():
                return
            job("扫描文件", i, len(pending), rel)
            self.activity = {
                "folder": folder["name"],
                "done": i,
                "total": len(pending),
                "current": rel,
            }
            path = Path(folder["path"]) / rel
            if not path.is_file() or signature(path) != sig:
                result["skipped_files"] += 1
                self.wake.set()
                continue
            # Only the scope check and row claim need to exclude concurrent edits.
            with self.edit:
                current = self.current_folder(id)
                if not current:
                    return
                if not self.wanted(current, rel):
                    result["skipped_files"] += 1
                    continue
                # A save during the quiet period can claim this path even when
                # the replacement has the same size and modification time.
                row = known.get(rel)
                if row:
                    doc_id = row["doc_id"]
                    accepted = self.db.write(
                        """UPDATE documents SET deleted_at=NULL,purge_at=NULL
                           WHERE doc_id=? AND deleted_at IS ?""",
                        (doc_id, row["deleted_at"]),
                    )
                else:
                    doc_id = uid()
                    accepted = self.db.write(
                        """INSERT INTO documents(doc_id,folder_id,relative_path,title,format,added_at,updated_at,status)
                           VALUES(?,?,?,?,?,?,?,'queued') ON CONFLICT(folder_id,relative_path) DO NOTHING""",
                        (doc_id, id, rel, path.stem, path.suffix.lower()[1:], now, now),
                    )
            if not accepted:
                result["skipped_files"] += 1
                continue
            try:
                result["added_chunks"] += self.index.ingest(self.document(doc_id), job, rebuild)
                result["indexed_files"] += 1
            except Problem:
                result["failed_files"] += 1

    def loop(self):
        while not self.stop.is_set():
            self.wake.clear()
            cfg = self.settings.cfg.watchdog
            self.running = cfg.enabled
            job = Progress(self.db, stop=self.stop)
            try:
                with self.lock:
                    self.index.repair(job)
                    if cfg.enabled:
                        self.scan(job, automatic=True)
                    else:
                        self.expire()
            except Cancelled:
                break
            except Exception as exc:  # noqa: BLE001
                # This thread is the only one that notices new files. It must survive.
                detail = str(exc) if isinstance(exc, Problem) else type(exc).__name__
                self.db.log(f"自动扫描失败（{detail}），将在下一轮重试。", "ERROR")
            self.wake.wait(max(0.25, cfg.batch_interval_seconds))
        self.running = False

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread.is_alive():
            self.thread.join()
