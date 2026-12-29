"""Validate uploaded bytes, then publish a complete file without replacing a source."""

import codecs
import errno
import hashlib
import io
import os
import re
import shutil
import sys
import unicodedata
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from .catalog import uid
from .config import TYPES, Problem

RESERVED = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", re.IGNORECASE)
MIB = 1024 * 1024


def filename(name):
    name = unicodedata.normalize("NFC", name)
    if (
        not name.strip()
        or name.startswith(".")
        or ".." in name
        or name.endswith((".", " "))
        or any(c in '<>:"/\\|?*' or unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in name)
        or RESERVED.fullmatch(name.split(".")[0].rstrip())
        or len(name.encode()) > 255
        or len(unicodedata.normalize("NFD", name).encode()) > 255
    ):
        raise Problem("文件名无效，请去掉路径、特殊字符、保留名称或过长的文字。")
    if Path(name).suffix.lower() not in TYPES:
        raise Problem("暂不支持该文件类型。")
    return name


def name_key(name):
    # Compare canonical spellings even on case-sensitive disks and when a Mac
    # returns a decomposed spelling for a filename sent by a browser.
    return unicodedata.normalize("NFC", name).casefold()


def conflict(name, names):
    taken = {name_key(n) for n in names}
    if name.casefold() not in taken:
        return
    path = Path(name)
    stem = path.stem
    number = 2
    while True:
        tail = f" ({number}){path.suffix}"
        while len(unicodedata.normalize("NFD", stem + tail).encode()) > 255:
            stem = stem[:-1]
        suggestion = stem + tail
        if suggestion.casefold() not in taken:
            raise Problem(
                "文件夹内已有同名文件，请改名后保存。", 409, "file_exists", suggested_name=suggestion
            )
        number += 1


class WordArchive(io.FileIO):
    """ZipFile reads the entire central directory before we can inspect its entries."""

    def read(self, size=-1):
        if size > 8 * MIB:
            raise Problem("Word 文档内部的文件目录过大，请精简文档后重试。")
        return super().read(size)


def validate_content(path, name):
    ext = Path(name).suffix.lower()
    if ext in (".mp4", ".mov"):
        with path.open("rb") as file:
            if file.read(12)[4:8] not in (b"ftyp", b"moov", b"mdat", b"wide"):
                raise Problem("视频容器无效。")
        return
    if ext in (".png", ".jpg", ".jpeg"):
        from .media import picture

        picture(path, ext)
        return
    if ext == ".docx":
        try:
            with (
                WordArchive(path) as file,
                zipfile.ZipFile(file) as book,
                book.open("word/document.xml") as body,
            ):
                if body.read(1):
                    return
        except (KeyError, zipfile.BadZipFile, RuntimeError, ValueError, EOFError, zlib.error):
            pass
        raise Problem("文件不是有效的 Word 文档，请检查文件内容。")
    with path.open("rb") as file:
        head = file.read(65536)
        if ext == ".pdf":
            if not head.startswith(b"%PDF"):
                raise Problem("文件缺少 PDF 标识，请检查文件内容。")
            return
        encodings = (
            ("utf-16",) if head.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "gb18030")
        )
        for encoding in encodings:
            decoder = codecs.getincrementaldecoder(encoding)()
            file.seek(0)
            try:
                # Keep split multibyte characters between reads. A null or binary
                # control byte is not a text document even if it decodes as UTF-8.
                while buf := file.read(65536):
                    if re.search(r"[\x00-\x08\x0e-\x1f\x7f]", decoder.decode(buf)):
                        raise Problem("文件包含二进制内容，请上传文本文件。")
                decoder.decode(b"", final=True)
                return
            except UnicodeError:
                continue
    raise Problem("无法识别文字编码，请将文件转换为 UTF-8 后重试。")


def check_space(root, size):
    if shutil.disk_usage(root).free < size + 8 * MIB:
        raise Problem("磁盘空间不足，请释放空间后重试。", 507)


@contextmanager
def storage_errors():
    try:
        yield
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)) or getattr(
            exc, "winerror", None
        ) in (39, 112):
            raise Problem("磁盘空间不足，请释放空间后重试。", 507) from exc
        raise Problem("无法读写文件，请检查路径、权限和磁盘状态。", 409) from exc


def directory(root, expected=None):
    if not root.is_dir() or root.is_symlink() or root.resolve() != root:
        raise Problem("文件夹离线或路径已改变，请检查后重试。", 409)
    stat = root.stat()
    if expected and not os.path.samestat(expected, stat):
        raise Problem("文件夹已移动，请重新选择。", 409)
    if not os.access(root, os.W_OK | os.X_OK):
        raise Problem("文件夹不可写，请检查权限。", 403)
    return stat


def publish(temp, dest, fd):
    if os.name == "nt":
        # Unlike POSIX rename, MoveFile on Windows fails if the destination exists.
        os.rename(temp, dest)
        return
    try:
        os.link(temp, dest, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV, errno.EINVAL):
            raise
        # exFAT and some network mounts do not support hard links. A plain
        # POSIX rename could overwrite a file created after the name check.
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            rename, exclusive = libc.renameatx_np, 4  # RENAME_EXCL
        elif hasattr(libc, "renameat2"):
            rename, exclusive = libc.renameat2, 1  # RENAME_NOREPLACE
        else:
            raise
        if rename(fd, os.fsencode(temp), fd, os.fsencode(dest), exclusive) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code)) from exc


@contextmanager
def prepared(source, root, upload, stop):
    """Copy outside the watcher and catalog locks. Only the last name change needs serialization."""
    original = directory(root)
    check_space(root, upload["size"])
    temp = f".rag-{uid()}.tmp"
    fd = None
    if os.name == "nt":
        temp = root / temp
    else:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    created = None
    published = None

    def remove_copy(path):
        # A concurrent replacement belongs to the user, even on rollback.
        try:
            if os.path.samestat(created, os.stat(path, dir_fd=fd, follow_symlinks=False)):
                os.unlink(path, dir_fd=fd)
        except FileNotFoundError:
            pass  # Exclusive rename consumes the temporary name.

    try:
        if fd is not None and not os.path.samestat(original, os.fstat(fd)):
            raise Problem("文件夹路径已改变，请重新选择。", 409)
        handle = os.open(
            temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666, dir_fd=fd
        )
        with os.fdopen(handle, "wb") as output:
            created = os.fstat(handle)
            digest = hashlib.sha256()
            with source.open("rb") as file:
                while buf := file.read(MIB):
                    if stop.is_set():
                        raise Problem("服务正在停止，请稍后重试。", 503)
                    digest.update(buf)
                    output.write(buf)
            if digest.hexdigest() != upload["content"]:
                raise Problem("暂存文件已改变，请重新上传。", 409)

        def commit(name):
            nonlocal published
            directory(root, original)
            if not os.path.samestat(created, os.stat(temp, dir_fd=fd, follow_symlinks=False)):
                raise Problem("临时文件已改变，请重新上传。", 409)
            dest = root / name if fd is None else name
            try:
                publish(temp, dest, fd)
            except FileExistsError:
                conflict(name, [name, *os.listdir(root)])
            published = dest
            remove_copy(temp)

        yield commit
    except BaseException:
        # The file can be visible just before job submission or SQLite commit fails.
        if published is not None:
            remove_copy(published)
        raise
    finally:
        try:
            if created and published is None:
                remove_copy(temp)
        finally:
            if fd is not None:
                os.close(fd)
