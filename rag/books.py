"""Build a book's reading order strictly from files admitted by the directory walk."""

import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote

import yaml

from .blocks import decode, markdown
from .catalog import encode, uid
from .config import Problem
from .llama import digest

MAX_BYTES = 1024 * 1024
MAX_DEPTH = 32
CONTENTS = ("mkdocs.yml", "mkdocs.yaml", "book.toml", "SUMMARY.md", "_sidebar.md")
INDEX = ("index.md", "readme.md")


class NavLoader(yaml.SafeLoader):
    # Check before constructing containers. Aliases can expand into cycles or huge trees.
    depth = 0

    def compose_node(self, parent, index):
        self.depth += 1
        if self.depth > MAX_DEPTH or self.check_event(yaml.AliasEvent):
            raise ValueError
        node = super().compose_node(parent, index)
        self.depth -= 1
        return node


# Ignore MkDocs plugin tags, including !!python/name, without importing anything.
NavLoader.add_constructor(None, lambda loader, node: None)


def read(path):
    if path.is_symlink() or path.resolve(strict=True) != path:
        raise ValueError
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError
    return raw.decode("utf-8-sig")


def relative(value):
    name = unquote(value.split("#")[0].split("?")[0]).replace("\\", "/")
    if (
        not name
        or ":" in name
        or "\0" in name
        or PureWindowsPath(name).anchor
        or ".." in Path(name).parts
    ):
        return None
    return Path(unicodedata.normalize("NFC", name))


def label(value):
    if value is None:
        return ""
    if not isinstance(value, (str, int, float)) or "\0" in str(value):
        raise ValueError
    text = str(value).strip()
    text.encode("utf8")  # SQLite cannot store unpaired surrogates from escaped YAML or JSON.
    return text


def navigation(items, depth=0):
    if not isinstance(items, list):
        raise TypeError
    for item in items:
        if isinstance(item, str):
            yield "", relative(item), depth
        elif isinstance(item, dict):
            for title, dest in item.items():
                if isinstance(dest, list):
                    yield label(title), None, depth
                    yield from navigation(dest, depth + 1)
                elif isinstance(dest, str):
                    path = relative(dest)
                    if path:
                        yield label(title), path, depth
                else:
                    raise TypeError
        else:
            raise TypeError


def summary(text):
    indents = []
    heading = 0
    for line in text.expandtabs(4).splitlines():
        line = line.rstrip()
        if not line or line.startswith(("<!--", "---")):
            continue
        if title := re.fullmatch(r"#{1,6}\s+(.+)", line):
            # A leading '# Summary' is a document heading, later headings are parts.
            if title[1].casefold() not in ("summary", "table of contents", "目录"):
                yield title[1], None, 0
                heading = 1
            indents.clear()
            continue
        match = re.fullmatch(r"(\s*)(?:(?:[-*+]|\d+\.)\s+)?(.+)", line)
        indent = len(match[1])
        while indents and indents[-1] >= indent:
            indents.pop()
        depth = len(indents) + heading
        if depth >= MAX_DEPTH:
            raise ValueError
        indents.append(indent)
        title = match[2].strip()
        if link := re.match(r"\[([^]]*)\]\((.*?)\)", title):
            dest = re.split(r"""\s+['"]""", link[2])[0].strip("<>")
            path = relative(dest)
            if path or dest in ("", "#"):
                yield link[1], path, depth
        elif "[" in title:
            raise ValueError
        elif line.lstrip().startswith(("-", "+", "*")):
            yield title, None, depth


def mdbook(text):
    try:
        import tomllib
    except ImportError:
        # Python 3.10 has no tomllib. Only [book]'s quoted src and title are needed.
        fields = {}
        section = ""
        for line in text.splitlines():
            if line.startswith("["):
                section = line.strip()
            elif section == "[book]" and re.match(r"\s*(title|src)\s*=", line):
                key, value = line.split("=", 1)
                fields[key.strip()] = yaml.load(value, Loader=NavLoader)
        return fields
    data = tomllib.loads(text)
    return data.get("book", data)


def check_depth(value, depth=0):
    if depth > MAX_DEPTH:
        raise ValueError
    if isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            check_depth(item, depth + 1)


def manifest(root, base, name, paths):
    if name is None:
        return base, "", None, None
    path = base / name
    text = read(root / path)
    if name.startswith("mkdocs."):
        data = yaml.load(text, Loader=NavLoader)
        if not isinstance(data, dict):
            raise ValueError
        body = relative(data.get("docs_dir", "docs"))
        if body is None:
            raise ValueError
        nav = list(navigation(data["nav"])) if data.get("nav") is not None else None
        return base / body, label(data.get("site_name")), name, nav
    title = ""
    body = base
    if name == "book.toml":
        data = mdbook(text)
        check_depth(data)
        src = relative(data.get("src", "src"))
        if src is None:
            raise ValueError
        body = base / src
        name = "SUMMARY.md"
        if body / name not in paths:
            return None
        title = label(data.get("title"))
        text = read(root / body / name)
    elif base / "book.json" in paths:
        data = json.loads(read(root / base / "book.json"))
        check_depth(data)
        title = label(data.get("title"))
    nav = list(summary(text))
    if not nav and not re.search(r"\[[^]]*\]\(", text):
        raise ValueError
    return body, title, name, nav


def natural(path):
    parts = re.split(r"(\d+)", path.as_posix().casefold())
    return [int(s) if i % 2 else s for i, s in enumerate(parts)], path.as_posix()


@lru_cache(maxsize=4096)
def page_info(path, signature, change_marker):
    if path.is_symlink() or path.resolve(strict=True) != path:
        raise OSError
    heading = None
    body = False
    for block in markdown(decode(path.read_bytes())):
        if block["level"] == 1 and not heading:
            heading = block["markdown"].lstrip("#").strip()
        if block["type"] not in ("image", "heading") and block["markdown"].strip():
            body = True
        if heading and body:
            break
    return heading, body


def layout(body, pages, nav, source):
    # Only keys from the walk can be selected. No manifest value is opened as a file.
    names = {Path(unicodedata.normalize("NFC", str(p.relative_to(body)))): p for p in pages}
    home = next(
        (p for name in INDEX for p in pages if p.parent == body and p.name.lower() == name), None
    )
    order = []
    seen = set()

    def add(path, title, depth, kind):
        if path in seen:
            return
        seen.add(path)
        order.append(
            {
                "path": str(path),
                "title": title or pages[path] or path.stem,
                "depth": depth,
                "kind": "index" if path == home else kind,
            }
        )

    for title, dest, depth in nav or ():
        if dest is None and title:
            order.append({"path": None, "title": title, "depth": depth, "kind": "chapter"})
        elif dest in names:
            add(names[dest], title, depth, "chapter")
    if home and home not in seen:
        add(home, "", 0, "index")
        order.insert(0, order.pop())
    if source and source.startswith("mkdocs.") and nav is None:
        # MkDocs uses alphabetical order, with each directory's index first.
        ordered = sorted(
            pages, key=lambda p: (["" if s.lower() in INDEX else s.casefold() for s in p.parts], str(p))
        )
        groups = set()
        for path in ordered:
            parents = path.relative_to(body).parts[:-1]
            for i, part in enumerate(parents):
                group = parents[: i + 1]
                if group not in groups:
                    groups.add(group)
                    order.append({"path": None, "title": part, "kind": "chapter", "depth": i})
            add(path, "", len(parents), "chapter")
    else:
        for path in sorted(pages, key=natural):
            add(path, "", 0, "extra" if nav is not None else "chapter")
    return order, pages.get(home)


def discover(folder, paths, files, previous, info, log):
    """Return the books and paths to omit from ordinary file ingestion."""
    if folder["book_mode"] == "files" or ".md" not in folder["file_types"]:
        return {}, set()
    root = Path(folder["path"])
    forced = folder["book_mode"] == "book"
    candidates = {Path(".")} if forced else {p.parent for p in paths if p.name in CONTENTS}
    if not candidates:
        return {}, set()
    # Group by ancestor once. A nested manifest still gets a chance if the
    # outer one is invalid or has too few pages to be a book.
    if candidates == {Path(".")}:
        contents = {Path("."): paths}
    else:
        contents = {base: set() for base in candidates}
        for path in paths:
            for parent in path.parents:
                if parent in contents:
                    contents[parent].add(path)
    books = {}
    omitted = set()
    for base in sorted(candidates, key=lambda p: (len(p.parts), str(p))):
        if any(parent in books for parent in base.parents):
            continue
        old = previous.get(base)
        name = next((n for n in CONTENTS if base / n in paths), None)
        inside = contents[base]
        try:
            data = manifest(root, base, name, paths)
            if not data:
                if not forced:
                    continue
                data = (base, "", None, None)
            body, title, source, nav = data
        except (
            ValueError,
            TypeError,
            AttributeError,
            OSError,
            OverflowError,
            RecursionError,
            yaml.YAMLError,
        ):
            message = "已保留上次的目录。" if old else "本次按单个文件收录。"
            log(f"无法读取书的目录文件 {base / name}，{message}", "WARNING")
            if old:
                books[base] = old
                keep = {p["path"] for p in json.loads(old["layout"])}
                omitted.update(str(p) for p in inside if str(p) not in keep)
            continue
        markdown = [
            p
            for p in inside
            if p.is_relative_to(body)
            and p.suffix.lower() == ".md"
            and p.name not in CONTENTS
            and str(p) in files
        ]
        # Keep an existing book while missing pages are within the retention period.
        if len(markdown) < 2 and (not old or old["members"] < 2):
            continue
        pages = {}
        index_titles = {}
        for path in markdown:
            heading, readable = info(root / path)
            if path.parent == body and path.name.lower() in INDEX and heading:
                index_titles[path.name.lower()] = heading
            if readable:
                pages[path] = heading
        if not pages and not old:
            omitted.update(str(p) for p in inside)
            continue
        order, _ = layout(body, pages, nav, source)
        automatic = title or next(
            (index_titles[n] for n in INDEX if n in index_titles), (root / base).name
        )
        books[base] = {
            "book_id": digest([folder["id"], base.as_posix()]),
            "relative_path": "" if base == Path(".") else str(base),
            "source": source,
            "auto_title": automatic,
            "layout": encode(order),
            "skipped": len(inside) - len(pages),
        }
        omitted.update(str(p) for p in inside - pages.keys())
    return books, omitted


def publish(db, folder_id, books, known, files, now):
    """Publish membership and order together, before slow per-document indexing."""
    desired = {}
    absent = defaultdict(list)
    for rel, doc in known.items():
        if doc["book_id"] and rel not in files:
            absent[doc["book_id"]].append(doc)
    for book in books.values():
        pages = json.loads(book["layout"])
        key = book["book_id"]
        # Keep missing chapters addressable until the existing expiry job removes them.
        present = {p["path"] for p in pages}
        missing = [d for d in absent[key] if d["relative_path"] not in present]
        if missing:
            old = db.execute("SELECT layout FROM books WHERE book_id=?", (key,)).fetchone()
            retained = {p["path"]: p for p in json.loads(old["layout"])}
            for doc in sorted(missing, key=lambda d: d["book_position"]):
                pages.insert(doc["book_position"], retained[doc["relative_path"]])
            book = book | {"layout": encode(pages)}
        db.execute(
            """INSERT INTO books(book_id,folder_id,relative_path,source,title,auto_title,layout,skipped,added_at,updated_at)
               VALUES(:book_id,:folder_id,:relative_path,:source,:auto_title,:auto_title,:layout,:skipped,:now,:now)
               ON CONFLICT(book_id) DO UPDATE SET source=excluded.source,auto_title=excluded.auto_title,
               title=coalesce(books.custom_title,excluded.auto_title),layout=excluded.layout,skipped=excluded.skipped,
               updated_at=CASE WHEN books.layout<>excluded.layout OR books.auto_title<>excluded.auto_title
                 OR books.source IS NOT excluded.source THEN excluded.updated_at ELSE books.updated_at END
               WHERE books.layout<>excluded.layout OR books.auto_title<>excluded.auto_title
                 OR books.source IS NOT excluded.source OR books.skipped<>excluded.skipped""",
            book | {"folder_id": folder_id, "now": now},
        )
        for i, page in enumerate(pages):
            rel = page["path"]
            if rel:
                desired[rel] = (key, i, page["title"])
                if rel in files and rel not in known:
                    db.execute(
                        """INSERT INTO documents(doc_id,folder_id,relative_path,title,format,added_at,updated_at,
                           status,book_id,book_position) VALUES(?,?,?,?,'md',?,?,'queued',?,?)
                           ON CONFLICT(folder_id,relative_path) DO NOTHING""",
                        (uid(), folder_id, rel, page["title"], now, now, key, i),
                    )
    changes = []
    for rel, doc in known.items():
        if doc["book_id"] or rel in desired:
            target = desired.get(rel, (None, None, Path(rel).stem))
            if target != (doc["book_id"], doc["book_position"], doc["title"]):
                changes.append((*target, doc["doc_id"]))
    db.executemany(
        "UPDATE documents SET book_id=?,book_position=?,title=?,slot=NULL WHERE doc_id=?", changes
    )
    db.execute(
        """DELETE FROM books WHERE folder_id=? AND NOT EXISTS
           (SELECT 1 FROM documents WHERE book_id=books.book_id)""",
        (folder_id,),
    )


def add_upload(db, folder_id, root, name, heading, now):
    # In a manually scanned folder, include only already known pages and the
    # confirmed upload. Never import other changes on disk as a side effect.
    known = {
        row["relative_path"]: row
        for row in db.execute(
            """SELECT d.*, (SELECT title FROM sections WHERE doc_id=d.doc_id
               AND level=1 AND NOT synthetic ORDER BY position LIMIT 1) heading
               FROM documents d WHERE folder_id=? AND format='md'""",
            (folder_id,),
        )
    }
    if len(known) < 2:
        return
    pages = {Path(rel): row["heading"] for rel, row in known.items()}
    pages[Path(name)] = heading
    base = Path(".")
    order, home = layout(base, pages, None, None)
    key = digest([folder_id, "."])
    current = db.execute("SELECT skipped,source FROM books WHERE book_id=?", (key,)).fetchone()
    if current and current["source"]:
        raise Problem("书的目录已改变，请重新选择文件夹。", 409)
    book = {
        "book_id": key,
        "relative_path": "",
        "source": None,
        "auto_title": home or root.name,
        "layout": encode(order),
        "skipped": current["skipped"] if current else 0,
    }
    publish(db, folder_id, {base: book}, known, known, now)
