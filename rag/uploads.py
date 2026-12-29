"""Private, expiring uploads. Only a confirmed save can add a file to a watched folder."""

import hashlib
import os
import re
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from . import books
from .catalog import uid
from .config import TYPES, Problem
from .upload_files import (
    MIB,
    check_space,
    conflict,
    directory,
    filename,
    name_key,
    prepared,
    storage_errors,
    validate_content,
)

LIFETIME = 3600
MAX_FILES = 32
ID = re.compile("[0-9a-f]{48}")
BOOK_NOTICE = "请把文件直接放进书的正文目录，再更新目录文件并扫描。"


def has_contents(folder):
    return any(b["whole_folder"] and b["source"] for b in folder["books"])


class Uploads:
    def __init__(self, service):
        self.service = service
        self.db = service.db
        self.root = service.settings.data / "uploads"
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.lock = threading.Lock()
        self.pending = {}
        self.busy = set()
        self.worker = threading.Thread(target=self.loop, name="uploads", daemon=True)
        self.cleanup(startup=True)

    @property
    def limit(self):
        return self.service.settings.cfg.uploads.max_mb * MIB

    def check_root(self):
        if self.root.is_symlink() or self.root.resolve() != self.root:
            raise Problem("暂存目录路径已改变，请检查服务数据目录。", 409)

    def cleanup(self, startup=False):
        with self.lock:
            self.check_root()
            for row in self.db.rows(
                "SELECT upload_id FROM uploads WHERE created_at<=?", (time.time() - LIFETIME,)
            ):
                key = row["upload_id"]
                if key not in self.busy and ID.fullmatch(key):
                    self.remove(key)
            if startup:
                # A killed process may have written bytes but never published metadata.
                saved = {r["upload_id"] for r in self.db.rows("SELECT upload_id FROM uploads")}
                for path in self.root.iterdir():
                    if ID.fullmatch(path.name) and path.name not in saved:
                        path.unlink(missing_ok=True)

    def loop(self):
        while not self.service.stop.wait(60):
            try:
                self.cleanup()
            except (OSError, Problem):
                self.db.log("无法清理过期上传文件，请检查暂存目录权限。", "WARNING")

    def close(self):
        if self.worker.is_alive():
            self.worker.join()
        with self.lock:
            for key, (_, file) in self.pending.items():
                file.close()
                (self.root / key).unlink(missing_ok=True)
            self.pending.clear()

    def options(self):
        folders = []
        for f in self.service.watch.folders():
            if not f["enabled"]:
                continue
            reason = None
            root = Path(f["path"])
            try:
                with storage_errors():
                    if has_contents(f):
                        raise Problem(BOOK_NOTICE)
                    directory(root)
                    if root.is_relative_to(self.service.settings.data):
                        raise Problem("不能写入服务数据目录。")
            except (Problem, RuntimeError) as exc:
                reason = str(exc) if isinstance(exc, Problem) else "文件夹路径不可用。"
            folders.append(
                {
                    "id": f["id"],
                    "name": f["name"],
                    "file_types": [
                        t
                        for t in f["file_types"]
                        if t in TYPES and (f["book_mode"] != "book" or t == ".md")
                    ],
                    "writable": reason is None,
                    "reason": reason,
                }
            )
        return {"folders": folders, "types": TYPES, "max_bytes": self.limit}

    def begin(self, key, limit, length):
        self.cleanup()
        with self.lock:
            if self.service.stopping or self.service.stop.is_set():
                raise Problem("服务正在停止，请稍后重试。", 503)
            total = self.db.one("SELECT count(*) n,coalesce(sum(size),0) bytes FROM uploads")
            # Only streams without Content-Length can still grow to the full limit.
            reservation = limit if length is None else length
            reserved = sum(size for size, _ in self.pending.values())
            projected = total["bytes"] + reserved + reservation
            if total["n"] + len(self.pending) >= MAX_FILES or projected > max(2048 * MIB, 2 * limit):
                raise Problem("暂存区已满，请先保存或取消其他上传。", 507)
            check_space(self.root, length or 0)
            file = (self.root / key).open("xb")
            self.pending[key] = (reservation, file)
            return file

    async def receive(self, request, name):
        name = filename(name)
        if (
            request.headers.get("content-type", "").partition(";")[0].strip().lower()
            != "application/octet-stream"
        ):
            raise Problem("请按原始文件字节上传。", 415)
        limit = self.limit
        declared = request.headers.get("content-length")
        length = None
        if declared is not None:
            if not re.fullmatch("[0-9]+", declared):
                raise Problem("上传长度无效。")
            try:
                length = int(declared)
            except ValueError:
                raise Problem("上传长度无效。") from None
        too_large = Problem(f"文件超过 {limit // MIB} MiB 的上传上限。", 413)
        if length is not None and length > limit:
            raise too_large
        key = secrets.token_hex(24)
        digest = hashlib.sha256()
        size = 0
        checked = length or 0
        with storage_errors():
            file = await run_in_threadpool(self.begin, key, limit, length)
            try:
                with file:
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > limit:
                            raise too_large
                        if length is not None and size > length:
                            raise Problem("上传长度不符，请重新上传。")
                        if self.service.stop.is_set() or self.service.stopping:
                            raise Problem("服务正在停止，请稍后重试。", 503)
                        if size > checked:
                            # Chunked transfers have no reliable declared length.
                            await run_in_threadpool(check_space, self.root, len(chunk))
                            checked = size + 4 * MIB
                        if chunk:
                            digest.update(chunk)
                            await run_in_threadpool(file.write, chunk)
                if not size:
                    raise Problem("不能上传空文件。")
                if length is not None and size != length:
                    raise Problem("上传长度不符，请重新上传。")
                await run_in_threadpool(validate_content, self.root / key, name)
                return await run_in_threadpool(self.finish, key, name, size, digest.hexdigest())
            except ClientDisconnect:
                raise Problem("上传已中断，请重新上传。", 400) from None
            finally:
                with self.lock:
                    if self.pending.pop(key, None):
                        (self.root / key).unlink(missing_ok=True)

    def finish(self, key, name, size, content):
        # A restored or failed document can still carry the previous revision's
        # hash. Check ready sources outside the lock in case a mount is slow.
        duplicate = None
        for doc in self.db.rows(
            """SELECT d.doc_id,d.title,d.relative_path,f.id,f.name,f.path
               FROM documents d JOIN folders f ON d.folder_id=f.id
               WHERE d.content=? AND d.deleted_at IS NULL AND d.status='ready'
               ORDER BY d.updated_at DESC""",
            (content,),
        ):
            try:
                if not (Path(doc["path"]) / doc["relative_path"]).is_file():
                    continue
            except OSError:
                continue  # An inaccessible source must not block an unrelated upload.
            duplicate = {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "folder": {"id": doc["id"], "name": doc["name"]},
            }
            break
        with self.lock:
            if self.service.stop.is_set() or self.service.stopping:
                raise Problem("服务正在停止，请稍后重试。", 503)
            self.db.write(
                "INSERT INTO uploads VALUES(?,?,?,?,?)", (key, name, size, content, time.time())
            )
            self.pending.pop(key)
        return {
            "upload_id": key,
            "name": name,
            "size": size,
            "format": Path(name).suffix.lower()[1:],
            "duplicate": duplicate,
        }

    def remove(self, key):
        (self.root / key).unlink(missing_ok=True)
        self.db.write("DELETE FROM uploads WHERE upload_id=?", (key,))

    @contextmanager
    def claim(self, key):
        if not ID.fullmatch(key):
            raise Problem("上传编号无效。")
        with storage_errors():
            with self.lock:
                self.check_root()
                if key in self.busy:
                    raise Problem("正在处理该文件，请稍后重试。", 409)
                row = self.db.one("SELECT * FROM uploads WHERE upload_id=?", (key,))
                path = self.root / key
                if (
                    not row
                    or row["created_at"] <= time.time() - LIFETIME
                    or not path.is_file()
                    or path.resolve() != path
                ):
                    if row:
                        self.remove(key)
                    raise Problem("暂存文件不存在或已过期，请重新上传。", 404)
                self.busy.add(key)
            try:
                yield row, path
            finally:
                with self.lock:
                    self.busy.remove(key)

    def discard(self, key):
        with self.claim(key):
            self.remove(key)
        return {"status": "ok"}

    def target(self, folder_id, name):
        folders = self.service.watch.folders(folder_id)
        if not folders or not folders[0]["enabled"]:
            raise Problem("文件夹不存在或已停用，请重新选择。", 409)
        folder = folders[0]
        if has_contents(folder):
            raise Problem(BOOK_NOTICE, 409)
        if folder["book_mode"] == "book" and Path(name).suffix.lower() != ".md":
            raise Problem("这本书只收录 Markdown 文件。")
        if Path(name).suffix.lower() not in folder["file_types"]:
            raise Problem("该文件夹不收录此文件类型，请选择其他文件夹。")
        if not self.service.watch.wanted(folder, name):
            raise Problem("文件名命中排除规则，无法入库，请改名或调整排除设置。")
        root = Path(folder["path"])
        directory(root)
        names = os.listdir(root)
        # Only a retained row can be reused. A file restored on disk before the
        # next scan still wins, including case and Unicode spelling variants.
        retained = None
        for doc in self.db.rows(
            "SELECT doc_id,relative_path,deleted_at FROM documents WHERE folder_id=?", (folder_id,)
        ):
            rel = doc["relative_path"]
            if doc["deleted_at"] is None:
                names.append(rel)
            elif name_key(rel) == name.casefold() and (not retained or rel == name):
                retained = doc["doc_id"]
        conflict(name, names)
        return root, retained, folder["book_mode"]

    def save(self, key, folder_id, name):
        with self.claim(key) as (row, source):
            name = filename(name) if name is not None else row["name"]
            path = Path(name)
            if path.suffix.lower() != Path(row["name"]).suffix.lower():
                raise Problem("重命名时请保留原文件的扩展名。")

            def complete(db, doc_id):
                db.execute("DELETE FROM uploads WHERE upload_id=?", (key,))

            result = self.publish_document(source, row, folder_id, name, complete)
            try:
                source.unlink(missing_ok=True)
            except OSError:
                # The document and its job are already visible. Startup will retry cleanup.
                self.db.log("暂存副本清理失败，服务重启时会重新清理。", "WARNING")
            return result

    def publish_document(self, source, row, folder_id, name, on_publish):
        """Commit the source, caller state and ingest job in the same publication."""
        s = self.service
        path = Path(name)
        root, _, mode = self.target(folder_id, name)
        if mode == "book":
            heading, readable = books.page_info(source, row["size"], row["content"])
            if not readable or name in books.CONTENTS:
                raise Problem("请上传带有正文的 Markdown 章节。")
        with prepared(source, root, row, s.stop) as publish:

            def prepare(db):
                now = time.time()
                if retained:
                    # Keep the published revision (including search results) and
                    # slot until ingest can atomically replace the old content.
                    changed = db.execute(
                        """UPDATE documents SET relative_path=?,updated_at=?,status='queued',
                           deleted_at=NULL,purge_at=NULL,error=NULL,retries=0,retry_at=0
                           WHERE doc_id=? AND deleted_at IS NOT NULL""",
                        (name, now, doc_id),
                    )
                    if not changed.rowcount:
                        raise Problem("文档已改变，请重新保存。", 409)
                else:
                    db.execute(
                        """INSERT INTO documents(doc_id,folder_id,relative_path,title,format,added_at,updated_at,status)
                           VALUES(?,?,?,?,?,?,?,'queued')""",
                        (doc_id, folder_id, name, path.stem, path.suffix.lower()[1:], now, now),
                    )
                if mode == "book":
                    books.add_upload(db, folder_id, root, name, heading, now)
                on_publish(db, doc_id)
                publish(name)

            # Copying may take a while. Recheck the current folder rules at
            # publication, but never queue the HTTP request behind a scan.
            with s.watch.edit, s.control_lock:
                if s.stopping or s.stop.is_set():
                    raise Problem("服务正在停止，请稍后重试。", 503)
                current, retained, current_mode = self.target(folder_id, name)
                if current != root or current_mode != mode:
                    raise Problem("文件夹已改变，请重新选择。", 409)
                doc_id = retained or uid()
                job = s.jobs.submit(
                    "ingest",
                    "上传文件入库",
                    prepare=prepare,
                    id=doc_id,
                    force=False,
                    book=mode == "book",
                )
        return {"doc_id": doc_id, "relative_path": name, **job}
