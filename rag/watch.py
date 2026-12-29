"""Stable directory snapshots cover rename destinations and whole directory moves."""

import json
import os
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from . import book_views, books, legacy_indexes
from .catalog import encode, uid
from .config import TYPES, Folder, Problem, real
from .indexing import change_time, signature
from .jobs import Cancelled, Progress, active_ingests
from .parsing import content_hash


def folder_dict(row):
    row["file_types"] = json.loads(row["file_types"])
    for field in ("enabled", "guest_access", "recursive", "auto_index"):
        row[field] = bool(row[field])
    return row


def scope(folder):
    # Reader permissions change visibility, never the set of files to index.
    return (
        folder["enabled"],
        folder["auto_index"],
        folder["recursive"],
        frozenset(folder["file_types"]),
        folder["book_mode"],
    )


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
        # never wait for it. Publication rechecks membership in the transaction.
        self.lock = threading.RLock()
        self.edit = threading.RLock()
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.rescan = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True, name="watch")
        self.running = False
        self.last = None
        self.sync_state = {"running": False, "started_at": None, "mode": None, "error": None}
        self.activity = None
        self.automatic = False
        self.configured = None
        self.configure()

    def configure(self, notify=None):
        with self.edit:
            cfg = self.settings.cfg
            sources = cfg.knowledge_sources
            paths = {source.path for source in sources}
            previous = {}
            for row in self.db.rows("SELECT * FROM folders"):
                previous[row["id"]] = folder_dict(row)
                path = str(real(row["path"]))
                if row["path"] not in paths and path in paths:
                    # The same directory under a corrected spelling.
                    self.db.write("UPDATE OR IGNORE folders SET path=? WHERE id=?", (path, row["id"]))
            for source in sources:
                self.db.write(
                    """INSERT INTO folders(id,path,name,enabled,guest_access,recursive,auto_index,weight,file_types,book_mode)
                  VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET name=excluded.name,
                  enabled=excluded.enabled,guest_access=excluded.guest_access,
                  recursive=excluded.recursive,auto_index=excluded.auto_index,weight=excluded.weight,
                  file_types=excluded.file_types,book_mode=excluded.book_mode""",
                    (
                        uid(),
                        source.path,
                        source.name,
                        source.enabled,
                        source.guest_access,
                        source.recursive,
                        source.auto_index,
                        source.weight,
                        encode(source.file_types),
                        source.book_mode,
                    ),
                )
            # Detached rows are the durable cleanup queue. Hide them and free
            # their paths immediately, without waiting for vector publication.
            with self.db.transaction() as db:
                for row in self.db.rows("SELECT id,path FROM folders"):
                    if row["path"] not in paths:
                        db.execute(
                            """UPDATE documents SET folder_id=NULL,book_id=NULL,revision=NULL,
                               status='removed',deleted_at=?,purge_at=NULL WHERE folder_id=?""",
                            (time.time(), row["id"]),
                        )
                        db.execute("DELETE FROM folders WHERE id=?", (row["id"],))

            def rules(exclude):
                return {d.replace("\\", "/").strip("/") for d in exclude.dirs}, set(exclude.files)

            # Exclusions may have been edited on disk while the service was down.
            rules_changed = self.configured is None or rules(cfg.exclude) != rules(
                self.configured.exclude
            )
            changed = {}
            excluded = []
            reenabled = False
            for row in self.db.rows("SELECT * FROM folders"):
                folder = folder_dict(row)
                id = folder["id"]
                before = previous.get(id)
                if not rules_changed and before and scope(before) == scope(folder):
                    continue
                if before and not before["enabled"] and folder["enabled"]:
                    reenabled = True
                if folder["enabled"] and folder["auto_index"]:
                    changed[id] = before is None
                # A file that was taken out of scope is not a deleted file. Drop it now.
                for doc in self.db.rows(
                    "SELECT doc_id,relative_path FROM documents WHERE folder_id=?", (id,)
                ):
                    if not self.wanted(folder, doc["relative_path"]):
                        excluded.append(doc["doc_id"])
            if excluded:
                self.index.purge(excluded)
            if (
                self.configured is None
                or cfg.watchdog != self.configured.watchdog
                or (not notify and changed)
            ):
                self.request_scan()
            elif reenabled and self.db.active():
                # A rebuild may have skipped disabled folders. Restore vectors for
                # known documents, including manual folders, without a full scan.
                self.wake.set()
            self.configured = cfg
            if notify:
                return notify(changed)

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
        by_id = {row["id"]: folder_dict(row) | {"books": []} for row in rows}
        for book in book_views.summaries(self.db, id, manager=True):
            folder = by_id.get(book["folder"]["id"])
            if folder:
                folder["books"].append(
                    {
                        k: book[k]
                        for k in (
                            "book_id",
                            "title",
                            "whole_folder",
                            "relative_path",
                            "source",
                            "chapters",
                            "failed",
                            "skipped",
                        )
                    }
                )
        return list(by_id.values())

    def change(self, id, changes, notify=None):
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
            job_id = self.configure(notify)
            if changes is None:
                return {"status": "ok"}
            path = self.settings.cfg.knowledge_sources[-1].path
            folder = next(f for f in self.folders() if f["path"] == path)
            return folder | {"job_id": job_id}

    def document(self, id, *, reader=None):
        # Internal callers also work with disabled folders. Reader requests
        # always supply their identity so a hidden ID behaves like a missing ID.
        visible, params = reader.folders if reader is not None else ("1", ())
        return self.db.one(
            f"""SELECT d.*,f.path root,b.title book_title FROM documents d JOIN folders f ON d.folder_id=f.id
                     LEFT JOIN books b ON d.book_id=b.book_id
                     WHERE d.doc_id=? AND {visible}""",
            (id, *params),
            True,
        )

    def snapshot(self, folder):
        root = Path(folder["path"])
        cfg = self.settings.cfg
        if excluded_directory(root, cfg.exclude.dirs):
            return {}, set(), set()
        if root.is_relative_to(self.settings.data):
            raise OSError
        if not root.is_dir() or root.resolve() != root:
            raise OSError

        def relative(path):
            rel = str(path.relative_to(root))
            if sys.platform == "darwin":
                # Use the same spelling for uploaded files, legacy markers and the
                # walk, but only if NFC and the enumerated name address the same file.
                nfc = unicodedata.normalize("NFC", rel)
                if nfc != rel and (root / nfc).is_file() and path.samefile(root / nfc):
                    return nfc
            return rel

        # The background check may still be running when a new folder is scanned.
        ignored = {
            relative(marker)
            for _, _, marker, _ in legacy_indexes.inspect(self.settings, cfg.indexes, {root}, folder)
        }
        found = {}
        paths = set()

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
                rel = relative(p)
                if rel in ignored:
                    continue
                wanted = self.wanted(folder, rel)
                if not wanted and folder["book_mode"] == "files":
                    continue
                if p.is_symlink() or p.resolve() != p:
                    continue
                if p.is_file():
                    paths.add(Path(rel))
                    if wanted:
                        found[rel] = signature(p)
        if not root.is_dir():
            raise OSError
        return found, paths, ignored

    def selected_folders(self, ids):
        # An earlier folder can take hours. Check each folder just before its turn.
        for id in ids:
            with self.edit:
                folder = self.current_folder(id)
            if folder:
                yield folder

    def scan(
        self, job, folder_id=None, source_name=None, rebuild=False, automatic=False, folder_ids=None
    ):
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
                if folder_ids is None:
                    # The scanner only needs the rules, not the manager's document
                    # counts and chapter summaries for every folder on each poll.
                    rows = self.db.rows(
                        "SELECT * FROM folders WHERE ? IS NULL OR id=? ORDER BY name",
                        (folder_id, folder_id),
                    )
                    folders = [folder_dict(row) for row in rows]
                else:
                    folders = self.selected_folders(folder_ids)
                if source_name:
                    folders = [f for f in folders if f["name"] == source_name]
                if not folders and (folder_id or source_name):
                    raise Problem("未找到指定文件夹。", 404)
                for folder in folders:
                    job.check()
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
        # Reverse once so popping duplicate originals preserves catalogue order.
        gone = defaultdict(dict)
        for rel, row in reversed(known.items()):
            if rel not in files and row["revision"] and row["signature"]:
                group = gone[row["signature"], row["format"]]
                group.setdefault(row["content"], []).append(row)
        if not gone:
            return
        for rel, sig in files.items():
            if rel in known:
                continue
            path = Path(folder["path"]) / rel
            candidates = gone.get((sig, path.suffix.lower()[1:]))
            if not candidates:
                continue
            # Archive entries often share size and mtime. Read once per new path.
            # Capture the marker before hashing so a concurrent edit still
            # triggers the unchanged-file check below.
            changed = change_time(path)
            content = content_hash(path)
            matches = candidates.get(content)
            while matches:
                row = matches.pop()
                if not matches:
                    del candidates[content]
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
                            """UPDATE documents SET relative_path=?,title=?,changed=?,status='ready',
                               deleted_at=NULL,purge_at=NULL WHERE doc_id=?""",
                            (rel, title, changed, row["doc_id"]),
                        )
                        row.update(
                            relative_path=rel,
                            title=title,
                            changed=changed,
                            status="ready",
                            deleted_at=None,
                        )
                        known[rel] = row
                    else:
                        self.index.purge(row["doc_id"])
                del known[old]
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
        exclude = self.settings.cfg.exclude
        files, paths, ignored = self.snapshot(folder)
        previous = {
            Path(b["relative_path"]): b
            for b in self.db.rows(
                """SELECT b.*, (SELECT count(*) FROM documents WHERE book_id=b.book_id) members
                   FROM books b WHERE folder_id=?""",
                (id,),
            )
        }

        def info(path):
            marker = change_time(path)
            return books.page_info(
                path, signature(path), marker if marker is not None else content_hash(path)
            )

        found, omitted = books.discover(folder, paths, files, previous, info, self.db.log)
        for base, book in previous.items():
            if folder["book_mode"] != "files" and not (Path(folder["path"]) / base).exists():
                found[base] = book
        removed = {rel: files.pop(rel) for rel in omitted & files.keys()}
        # A save can finish during the walk. Its job owns the row until it has
        # passed the scan lock, even when the snapshot predates the new file.
        with self.db.lock:
            claimed = active_ingests(self.db)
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
        # An out-of-scope file is still on disk and cannot be the source of a move.
        # A previously indexed manifest is out of scope, not a missing document
        # whose old contents should remain searchable during the grace period.
        excluded = {rel: known.pop(rel) for rel in (omitted | ignored) & known.keys()}
        # An editor may truncate an existing chapter before writing its new
        # contents. Apply the quiet period before treating it as an empty page.
        blank = [rel for rel in excluded if rel in removed and excluded[rel]["book_id"]]
        if blank:
            if self.stop.wait(self.settings.cfg.watchdog.debounce_seconds):
                return
            job.check()
            if any(signature(Path(folder["path"]) / rel) != removed[rel] for rel in blank):
                self.request_scan()
                return
        self.follow_moves(folder, files, known)
        if found or previous or excluded:
            with self.edit:
                current = self.current_folder(id)
                if (
                    not current
                    or self.settings.cfg.exclude != exclude
                    or any(current[k] != folder[k] for k in ("book_mode", "recursive", "file_types"))
                ):
                    return
                if excluded:
                    self.index.purge([doc["doc_id"] for doc in excluded.values()])
                with self.db.transaction() as db:
                    books.publish(db, id, found, known, files, time.time())
                known = {
                    r["relative_path"]: r
                    for r in self.db.rows(
                        """SELECT d.*,b.title book_title FROM documents d LEFT JOIN books b ON d.book_id=b.book_id
                           WHERE d.folder_id=?""",
                        (id,),
                    )
                    if r["doc_id"] not in claimed
                    and (r["relative_path"] in files or r["relative_path"] in known)
                }
        pending = {}
        for rel, sig in files.items():
            row = known.get(rel)
            if row and not rebuild:
                job.check()
                if (
                    row["status"] == "ready"
                    and row["prefix"]
                    == (encode([row["book_title"], row["title"]]) if row["book_id"] else None)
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
        if pending and not blank:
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
                self.request_scan()
                continue
            # Only the scope check and row claim need to exclude concurrent edits.
            with self.edit:
                current = self.current_folder(id)
                if not current:
                    return
                if current["book_mode"] != folder["book_mode"] or not self.wanted(current, rel):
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
                added = self.index.ingest(self.document(doc_id), job, rebuild)
                result["added_chunks"] += added
                result["indexed_files" if added else "skipped_files"] += 1
            except Problem:
                result["failed_files"] += 1

    def process_book(self, job, book_id, force, upload=None):
        with self.lock:
            docs = self.db.rows(
                """SELECT d.*,f.path root,b.title book_title FROM documents d
                   JOIN folders f ON f.id=d.folder_id JOIN books b ON b.book_id=d.book_id
                   WHERE d.book_id=? AND d.deleted_at IS NULL ORDER BY d.book_position""",
                (book_id,),
            )
            chunks = failed = 0
            for i, doc in enumerate(docs):
                if (
                    not force
                    and doc["doc_id"] != upload
                    and (
                        doc["prefix"] == encode([doc["book_title"], doc["title"]])
                        or upload
                        and doc["status"] != "ready"
                    )
                ):
                    continue
                job("处理书的章节", i, len(docs), doc["relative_path"])
                try:
                    chunks += self.index.ingest(doc, job, force)
                except Problem:
                    failed += 1
            if failed:
                raise Problem(f"有 {failed} 个页面处理失败，请检查文件或模型。")
            return {"chunks": chunks}

    def request_scan(self):
        self.rescan.set()
        self.wake.set()

    def loop(self):
        next_scan = 0
        while not self.stop.is_set():
            self.wake.clear()
            cfg = self.settings.cfg.watchdog
            # A repair-only wake must neither trigger nor postpone the periodic scan.
            due = time.monotonic() >= next_scan or cfg.enabled != self.running
            if self.rescan.is_set():
                self.rescan.clear()
                due = True
            self.running = cfg.enabled
            job = Progress(self.db, stop=self.stop)
            try:
                with self.lock:
                    self.index.repair(job)
                    if due and cfg.enabled:
                        self.scan(job, automatic=True)
                    elif due:
                        self.expire()
            except Cancelled:
                break
            except Exception as exc:  # noqa: BLE001
                # This thread is the only one that notices new files. It must survive.
                detail = str(exc) if isinstance(exc, Problem) else type(exc).__name__
                self.db.log_background(f"自动扫描失败（{detail}），将在下一轮重试。", "ERROR")
            if due:
                next_scan = time.monotonic() + max(0.25, cfg.batch_interval_seconds)
            self.wake.wait(next_scan - time.monotonic())
        self.running = False

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread.is_alive():
            self.thread.join()
