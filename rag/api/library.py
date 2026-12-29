import datetime
import html
import json
import re
from pathlib import Path
from typing import Annotated, Literal

import pymupdf
from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import Field, field_validator
from starlette.concurrency import run_in_threadpool

from .. import audit, book_views, markdown_links
from ..access import FULL_READER
from ..config import Problem
from ..context import build_context
from ..contracts import ChunkIDs, ContextOptions, Filters
from ..indexing import change_time, signature
from ..media import PICTURES, picture_preview
from ..parsing import content_hash
from ..pdf import PDF_LOCK, render
from ..retrieval import search

Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0)]
DOC = "/api/v1/library/documents"
DETAIL = DOC + "/{doc_id}"
SECTION = DETAIL + "/sections/{section_id}"


class Search(Filters):
    query: str = Field(min_length=1, max_length=1024)
    top_k: int = Field(10, ge=1, le=50)
    folder_id: str | None = None
    debug: bool = False

    @field_validator("query")
    @classmethod
    def nonempty(cls, v):
        if not v.strip():
            raise ValueError
        return v


class ContextRequest(ContextOptions, Search):
    snapshot: bool = False
    previous_chunk_ids: ChunkIDs = Field(default_factory=list)
    top_k: int = Field(5, ge=1, le=20)
    max_tokens: int = Field(4096, ge=64, le=32768)
    neighbors: int = Field(1, ge=0, le=2)
    include_parent: bool = True
    follow_links: bool = True


def documents(
    db,
    folder=None,
    q="",
    sort="recent",
    limit=50,
    offset=0,
    doc_id=None,
    manager=False,
    status=None,
    book=None,
    books=None,
    reader=FULL_READER,
):
    # Agent listings expose a readable document ID for each book chapter.
    grouped = doc_id is None and status is None and book is None and reader.agent_id is None
    if books is None:
        books = (
            book_views.summaries(db, folder, manager=manager, reader=reader, entries=True, q=q)
            if grouped
            else []
        )
    # Emit only active filters so SQLite can seek directly by document, book
    # or folder, and an empty search does not lowercase every path and title.
    visible, params = reader.folders
    filters = [] if manager else [visible]
    args = [] if manager else list(params)
    for column, value in (
        ("book_id", book),
        ("folder_id", folder),
        ("doc_id", doc_id),
        ("status", status),
    ):
        if value is not None:
            filters.append(f"d.{column}=?")
            args.append(value)
    if q:
        filters.append("(instr(lower(d.relative_path),lower(?)) OR instr(lower(d.title),lower(?)))")
        args.extend((q, q))
    if grouped:
        filters.append("d.book_id IS NULL")
    where = " FROM documents d JOIN folders f ON d.folder_id=f.id WHERE " + " AND ".join(filters)
    order = "d.title COLLATE NOCASE" if sort == "title" else "d.updated_at DESC"
    if book:
        order = "d.book_position"
    order = f" ORDER BY {order},d.doc_id"
    # Each book can shift the chronological page by at most one place. Keep
    # the full prefix for titles: SQLite NOCASE and Python lower differ on Unicode.
    overlap = min(offset, len(books))
    if books and sort == "title":
        overlap = offset
    bounds = (limit + overlap, offset - overlap)
    # Sort narrow keys first. Count sections and chunks only for the page we read.
    sql = f"""WITH page AS (SELECT d.rowid rid{where}{order} LIMIT ? OFFSET ?)
        SELECT d.doc_id,d.title,d.format,d.relative_path,d.pages,d.added_at,d.updated_at,d.status,
        d.book_id,b.title book_title,d.deleted_at,d.purge_at,f.name,f.id,
        (SELECT count(*) FROM sections s WHERE s.doc_id=d.doc_id) sections"""
    if manager:
        sql += ",d.engine,d.error,(SELECT count(*) FROM chunks c WHERE c.doc_id=d.doc_id AND c.version=?) chunks"
    rows = db.rows(
        sql
        + """ FROM page JOIN documents d ON d.rowid=page.rid JOIN folders f ON d.folder_id=f.id
            LEFT JOIN books b ON b.book_id=d.book_id"""
        + order,
        [*args, *bounds] + ([db.version()] if manager else []),
    )
    total = (
        len(rows)
        if not offset and len(rows) < limit
        else db.one("SELECT count(*) n" + where, args)["n"]
    )
    for row in rows:
        row["folder"] = {"id": row.pop("id"), "name": row.pop("name")}
        row.update(kind="document", book=book_views.reference(row))
        del row["book_id"], row["book_title"]
        if not manager and row["status"] not in ("ready", "deleted", "failed"):
            row["status"] = "processing"
    if books:
        rows.extend(books)
        rows.sort(key=lambda r: r["title"].lower() if sort == "title" else -r["updated_at"])
        rows = rows[overlap : overlap + limit]
    return {"items": rows, "total": len(books) + total}


def display(text, kind, fmt):
    """Markdown for the reader. Stored text stays exactly as it was in the source."""
    if kind == "code" and not text.startswith(("```", "~~~")):
        # The fence must be longer than any run of backticks inside the code.
        fence = "`" * max(3, 1 + max(map(len, re.findall("`+", text)), default=0))
        return f"{fence}\n{text}\n{fence}"
    # Authored Markdown may contain markup. In every other format angle brackets
    # are literal characters, except the line breaks we generate inside cells.
    if fmt in ("md", "ipynb") or kind in ("code", "formula", "image"):
        return text
    text = html.escape(text, quote=False)
    if kind == "list":
        text = re.sub(r"^[•▪●]\s*", "- ", text)
    return text.replace("&lt;br&gt;", "<br>") if kind == "table" else text


def original(doc):
    root = Path(doc["root"])
    file = root / doc["relative_path"]
    if (
        doc["deleted_at"]
        or not file.is_relative_to(root)
        or file.resolve() != file
        or not file.is_file()
    ):
        return None
    return file


def verify_page_source(file, doc):
    # The reader may still have the last published text while a replacement is
    # waiting for a manual scan. Check the content if the change marker is uncertain.
    changed = change_time(file)
    if signature(file) != doc["signature"] or (
        (changed is None or changed != doc["changed"]) and content_hash(file) != doc["content"]
    ):
        raise Problem("文件内容已更新，请重新扫描。", 409)


def router(s):
    api = APIRouter()
    db = s.db

    def get(doc_id, request):
        return s.watch.document(doc_id, reader=request.state.reader)

    @api.get("/api/v1/library/home")
    def home(request: Request):
        reader = request.state.reader
        visible, params = reader.folders
        today = datetime.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with db.lock:
            books = book_views.summaries(db, entries=True, reader=reader)
            folders = book_views.folders(db, books, today, reader=reader)
            # Folder discovery is available even to a context-only token.
            recent = (
                [] if reader.agent_id else documents(db, limit=8, books=books, reader=reader)["items"]
            )
            if reader.agent_id:
                for folder in folders:
                    folder.pop("book", None)
            totals = db.one(
                f"""SELECT count(*) FILTER(WHERE d.book_id IS NULL) documents,
                coalesce(sum((SELECT count(*) FROM sections s WHERE s.doc_id=d.doc_id)),0) sections,
                coalesce(sum((SELECT count(*) FROM chunks c WHERE c.doc_id=d.doc_id AND version=?)),0) chunks
                FROM documents d JOIN folders f ON f.id=d.folder_id
                WHERE {visible}""",
                (db.version(), *params),
            )
        return {
            "folders": folders,
            "recent": recent,
            "totals": totals | {"books": len(books)},
            "index_ready": bool(db.active()),
        }

    @api.get("/api/v1/library/graph")
    def graph(request: Request):
        return JSONResponse(s.graph.snapshot(guest=request.state.reader.guest))

    @api.get("/api/v1/library/books/{book_id}")
    def book(book_id: str, request: Request):
        return book_views.detail(db, book_id, reader=request.state.reader)

    @api.get(DOC)
    def listing(
        request: Request,
        folder: str | None = None,
        q: str = "",
        sort: Literal["title", "recent"] = "recent",
        limit: Limit = 50,
        offset: Offset = 0,
    ):
        return documents(db, folder, q, sort, limit, offset, reader=request.state.reader)

    @api.get(DETAIL)
    def detail(doc_id: str, request: Request):
        with db.lock:
            doc = get(doc_id, request)
            summary = documents(db, doc_id=doc_id, reader=request.state.reader)["items"][0]
        outline = db.rows(
            """SELECT section_id,title,level,parent_id,page_start,page_end,synthetic,size
                          FROM sections WHERE doc_id=? ORDER BY position""",
            (doc_id,),
        )
        for row in outline:
            row["synthetic"] = bool(row["synthetic"])
        return summary | {
            "outline": outline,
            "has_page_images": bool(doc["pages"]),
            # Downloads need a login. Do not offer a link that only leads to an error.
            "has_original": request.state.role == "admin" and bool(original(doc)),
        }

    @api.get(SECTION)
    def section(doc_id: str, section_id: str, request: Request):
        doc = get(doc_id, request)
        if request.state.agent_call:
            request.state.agent_call.details["sources"] = [{"doc_id": doc_id, "section_id": section_id}]
        prefix = request.state.connection.prefix
        row = db.one(
            """SELECT section_id,title,path,page_start,page_end,synthetic,position FROM sections
                      WHERE doc_id=? AND section_id=?""",
            (doc_id, section_id),
            True,
        )
        position = row.pop("position")
        row["path"] = json.loads(row["path"])
        row["synthetic"] = bool(row["synthetic"])
        blocks = db.rows(
            """SELECT b.block_id,b.type,b.markdown,b.page,m.attributes FROM blocks b
               LEFT JOIN block_meta m ON m.block_id=b.block_id WHERE b.section_id=? ORDER BY b.position""",
            (section_id,),
        )
        links = {}
        for c in db.rows(
            """SELECT chunk_id,block_ids,page_start FROM chunks
               WHERE version=? AND section_id=? ORDER BY position""",
            (db.version(), section_id),
        ):
            for id in json.loads(c["block_ids"]):
                links.setdefault(id, {})[c["chunk_id"]] = c["page_start"]
        for b in blocks:
            pages = links.get(b["block_id"], {})
            b["chunk_ids"] = list(pages)
            attrs = b.pop("attributes")
            if b["type"] == "table" and attrs:
                row_pages = json.loads(attrs).get("row_pages")
                if row_pages and row_pages[0] != row_pages[-1]:
                    b.update(row_pages=row_pages, chunk_pages=pages)
            b["markdown"] = display(b["markdown"], b["type"], doc["format"])
            if b["type"] == "image" and doc["format"] != "md":
                b["markdown"] = b["markdown"].replace("](assets/", f"]({prefix}{DOC}/{doc_id}/assets/")
        if doc["format"] == "md":
            markdown_links.rewrite(db, doc, blocks, reader=request.state.reader, prefix=prefix)
        row["blocks"] = blocks
        for name, delta in (("prev", -1), ("next", 1)):
            row[name] = db.one(
                """SELECT s.section_id,s.title,d.doc_id,d.title doc_title FROM sections s
                   JOIN documents d ON d.doc_id=s.doc_id WHERE d.doc_id=? AND s.position=?""",
                (doc_id, position + delta),
            )
            if not row[name] and doc["book_id"]:
                op, order = ("<", "DESC") if delta < 0 else (">", "ASC")
                row[name] = db.one(
                    f"""SELECT s.section_id,s.title,d.doc_id,d.title doc_title FROM documents d
                        JOIN sections s ON d.doc_id=s.doc_id WHERE d.book_id=? AND d.folder_id=? AND d.book_position {op} ?
                        ORDER BY d.book_position {order},s.position {order} LIMIT 1""",
                    (doc["book_id"], doc["folder_id"], doc["book_position"]),
                )
        return row

    @api.get(SECTION + "/related")
    async def related(doc_id: str, section_id: str, request: Request, limit: Limit = 5):
        body = Search(query=section_id, top_k=min(50, limit * 3))
        result = await s.scheduler.run(
            request,
            body,
            lambda work: related_items(doc_id, section_id, request, body.top_k, work),
            cacheable=False,
        )
        # Different page sizes can share the capped candidate search. Slice
        # only the per-caller result, never the shared collection.
        return result | {"items": result["items"][:limit]}

    def related_items(doc_id, section_id, request, top_k, work):
        get(doc_id, request)
        row = db.one(
            "SELECT title FROM sections WHERE doc_id=? AND section_id=?", (doc_id, section_id), True
        )
        items = {}
        if db.active() and s.models.use("embedding"):
            result = search(
                s,
                row["title"][:500],
                top_k,
                record=False,
                reader=request.state.reader,
                call=work,
            )
            if result["mode"] != "hybrid":
                return {"items": []}
            for r in result["items"]:
                if r["section_id"] != section_id:
                    items.setdefault(
                        r["section_id"],
                        {
                            k: r[k]
                            for k in (
                                "doc_id",
                                "doc_title",
                                "section_id",
                                "title",
                                "page_start",
                                "book",
                            )
                        },
                    )
        return {"items": list(items.values())}

    @api.get(DETAIL + "/pages/{n}")
    def page(doc_id: str, n: int, request: Request, width: int = Query(1000, ge=200, le=2000)):
        doc = get(doc_id, request)
        if not doc["pages"] or not 1 <= n <= doc["pages"]:
            raise Problem("找不到该页。", 404)
        file = original(doc)
        if not file:
            raise Problem("原文件不可用，请查看已解析正文。", 404)
        try:
            verify_page_source(file, doc)
            with PDF_LOCK, pymupdf.open(file) as book:
                if len(book) < n:
                    raise Problem("文件内容已更新，请重新扫描。", 409)
                image = render(book[n - 1], width)
            # The path can change while waiting for the PDF lock or rendering the image.
            verify_page_source(file, doc)
        except OSError:
            raise Problem("原文件不可用，请查看已解析正文。", 404) from None
        return Response(image, media_type="image/png")

    @api.get(DETAIL + "/assets/{name}")
    def asset(doc_id: str, name: str, request: Request):
        doc = get(doc_id, request)
        if not doc["cache"] or not re.fullmatch(r"page-\d+-\d+\.(?:png|jpg|jpeg|webp)", name):
            raise Problem("图片不存在。", 404)
        path = s.settings.data / "parsed" / doc["cache"] / "assets" / name
        if not path.is_file() or path.resolve() != path:
            raise Problem("图片不存在。", 404)
        if "." + doc["format"] in PICTURES:
            return Response(picture_preview(path), media_type="image/png")
        return FileResponse(path)

    @api.get(DETAIL + "/media/{name}")
    def media(doc_id: str, name: str, request: Request):
        path, mime = markdown_links.media(db, get(doc_id, request), name)
        # Direct navigation to an SVG must not give it the application's origin.
        return FileResponse(
            path,
            media_type=mime,
            headers={
                "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'",
            },
        )

    @api.get(DETAIL + "/original")
    def download(doc_id: str, request: Request):
        file = original(get(doc_id, request))
        if not file:
            raise Problem("找不到原始文件。", 404)
        return FileResponse(file, filename=file.name, media_type="application/octet-stream")

    @api.post("/api/v1/search")
    async def query(body: Search, request: Request):
        def execute(work):
            return search(
                s,
                body.query,
                body.top_k,
                body.folder_id,
                debug=body.debug,
                reader=work.reader,
                filters=body,
                call=work,
            )

        return await s.scheduler.run(request, body, execute, cost=8 if body.top_k <= 10 else 12)

    @api.post("/api/v1/context")
    async def context(body: ContextRequest, request: Request):
        def execute(work):
            capped = (
                body.model_copy(update={"max_tokens": work.reservation}) if work.reservation else body
            )
            return build_context(
                s, capped, reader=work.reader, prefix=request.state.connection.prefix, call=work
            )

        if (
            body.snapshot
            and request.state.role != "admin"
            and "knowledge.audit" not in request.state.reader.permissions
        ):
            raise Problem("保存快照需要审计权限。", 403)
        result = await s.scheduler.run(
            request,
            body,
            execute,
            cost=15 if body.follow_links else 12,
            cacheable=not body.snapshot and not body.workspace_id,
        )
        if body.snapshot:
            result["snapshot_id"] = await run_in_threadpool(audit.capture, s, request, body, result)
        return result

    return api
