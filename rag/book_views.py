"""Read book summaries and optional pages in batches, including retained chapters."""

import json
from collections import defaultdict

from .access import FULL_READER
from .config import Problem


def reference(row):
    if row["book_id"]:
        return {"book_id": row["book_id"], "title": row["book_title"]}


def summaries(
    db,
    folder=None,
    *,
    book_id=None,
    manager=False,
    reader=FULL_READER,
    pages=False,
    entries=False,
    q="",
):
    visible, params = ("1", ()) if manager else reader.folders
    where = f""" FROM books b JOIN folders f ON b.folder_id=f.id
                WHERE {visible} AND (? IS NULL OR f.id=?) AND (? IS NULL OR b.book_id=?)"""
    args = (*params, folder, folder, book_id, book_id)
    by_book = defaultdict(dict)
    with db.lock:
        books = db.rows("SELECT b.*,f.name" + where + " ORDER BY b.relative_path", args)
        if not books:
            return []
        sql = """SELECT d.book_id,d.doc_id,d.title,d.relative_path,d.status,d.updated_at,
                 d.revision IS NOT NULL readable,
                 (SELECT count(*) FROM sections s WHERE s.doc_id=d.doc_id) sections"""
        if pages:
            sql += """,(SELECT coalesce(sum(size),0) FROM sections s
                       WHERE s.doc_id=d.doc_id AND s.parent_id IS NULL) size"""
        if manager and entries:
            sql += ",(SELECT count(*) FROM chunks c WHERE c.doc_id=d.doc_id AND c.version=?) chunks"
            args = (db.version(), *args)
        rows = db.rows(
            sql + " FROM documents d WHERE d.book_id IN (SELECT b.book_id" + where + ")", args
        )
    for doc in rows:
        by_book[doc["book_id"]][doc["relative_path"]] = doc
    result = []
    query = q.casefold()
    for b in books:
        docs = by_book[b["book_id"]]
        if not docs:
            continue
        book = {key: b[key] for key in ("book_id", "title", "relative_path", "source", "added_at")}
        book.update(
            folder={"id": b["folder_id"], "name": b["name"]},
            whole_folder=not b["relative_path"],
            updated_at=max(b["updated_at"], max(d["updated_at"] for d in docs.values())),
            sections=sum(d["sections"] for d in docs.values()),
            chapters=0,
            failed=0,
        )
        states = {d["status"] for d in docs.values()}
        status = "ready"
        if states - {"ready", "failed", "deleted"}:
            status = "processing"
        elif states == {"failed"} and not any(d["readable"] for d in docs.values()):
            status = "failed"
        book["status"] = status
        if pages:
            book["pages"] = []
        matches = []
        for item in json.loads(b["layout"]):
            doc = docs.get(item["path"])
            if item["path"] and not doc:
                continue
            if doc and item["kind"] == "chapter":
                book["chapters"] += 1
                book["failed"] += doc["status"] == "failed"
            if (
                query
                and doc
                and len(matches) < 3
                and (query in doc["title"].casefold() or query in doc["relative_path"].casefold())
            ):
                matches.append({"doc_id": doc["doc_id"], "title": doc["title"]})
            if pages:
                state = doc and doc["status"]
                if state and state not in ("ready", "failed", "deleted"):
                    state = "processing"
                book["pages"].append(
                    {
                        "doc_id": doc and doc["doc_id"],
                        "status": state,
                        "title": item["title"],
                        "depth": item["depth"],
                        "kind": item["kind"],
                        "sections": doc["sections"] if doc else 0,
                        "size": doc["size"] if doc else 0,
                    }
                )
        if query and query not in b["title"].casefold() and not matches:
            continue
        if entries:
            book["kind"] = "book"
            if manager:
                for key in ("whole_folder", "source", "sections", "added_at"):
                    del book[key]
                book["chunks"] = sum(d["chunks"] for d in docs.values())
            else:
                book["matches"] = matches
        elif pages and not book_id:
            book["slot"] = b["slot"]
        elif manager and not book_id:
            book["skipped"] = b["skipped"]
        result.append(book)
    return result


def detail(db, book_id, manager=False, *, reader=FULL_READER):
    books = summaries(db, book_id=book_id, pages=not manager, manager=manager, reader=reader)
    if not books:
        raise Problem("找不到这本书。", 404)
    return books[0]


def folders(db, books, today=None, *, reader=FULL_READER):
    visible, params = reader.folders
    rows = db.rows(
        f"""SELECT f.id,f.name,count(d.doc_id) documents,
           coalesce(sum(d.added_at>=?),0) added_today,max(d.updated_at) updated_at
           FROM folders f LEFT JOIN documents d ON d.folder_id=f.id AND d.book_id IS NULL
           WHERE {visible} GROUP BY f.id ORDER BY f.name""",
        (today, *params),
    )
    by_id = {f["id"]: f for f in rows}
    for row in rows:
        row.update(books=0, book=None)
        if today is None:
            del row["added_today"], row["updated_at"]
    for book in books:
        row = by_id[book["folder"]["id"]]
        row["books"] += 1
        if book["whole_folder"]:
            row["book"] = {key: book[key] for key in ("book_id", "title", "chapters")}
        if today is not None:
            row["added_today"] += book["added_at"] >= today
            row["updated_at"] = max(row["updated_at"] or 0, book["updated_at"])
    return rows
