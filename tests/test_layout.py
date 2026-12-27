"""Small synthetic layouts exercise typography, continuation and merged cells."""

import json
import os

import pymupdf
import pytest

from rag.chunking import chunk
from rag.parsing import parse_file
from rag.retrieval import search


def ruled(page, xs, ys, skip=None):
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line(((skip or {}).get(y, xs[0]), y), (xs[-1], y))


def test_leaders_bookmarks_and_running_chapter_headers(service, job, books):
    path = books / "book.pdf"
    with pymupdf.open() as book:
        cover = book.new_page()
        cover.insert_text((50, 170), "Current Title", fontsize=25)
        book.set_metadata({"title": "obsolete"})
        toc = book.new_page()
        toc.insert_text((50, 140), "Index overview", fontsize=18)
        for i in range(3):
            toc.insert_text((50, 180 + i * 20), f"NavigationOnly{i}.........................{i + 3}")
        for i in range(3):
            page = book.new_page()
            page.insert_text((430, 24), f"Header{i}", fontsize=8)
            page.insert_text((460, 88), str(i + 1), fontsize=48)
            page.insert_text((50, 140), "Sample Heading", fontsize=21)
            page.insert_text((50, 180), "Body text for this section. " * 3)
            page.insert_text((50, 820), "Repeated footer", fontsize=8)
        book.set_toc(
            [[1, "Index overview", 2]] + [[1, f"{i + 1} Sample Heading", i + 3] for i in range(3)]
        )
        book.save(path)
    assert service.watch.scan(job)["indexed_files"] == 1
    doc = service.db.one("SELECT * FROM documents")
    assert doc["title"] == "Current Title"
    outline = service.index.outline(doc["doc_id"])
    assert [(s["title"], s["page_start"]) for s in outline if not s["synthetic"]] == [
        ("Index overview", 2),
        ("1 Sample Heading", 3),
        ("2 Sample Heading", 4),
        ("3 Sample Heading", 5),
    ]
    indexed = " ".join(r["text"] for r in service.db.rows("SELECT text FROM chunks"))
    assert "NavigationOnly" not in indexed and "Index overview" not in indexed
    assert "Header" not in indexed and "Repeated footer" not in indexed
    assert indexed.count("Body text") == 9


def continued_table(path):
    with pymupdf.open() as book:
        page = book.new_page()
        page.insert_text((50, 75), "1 Development", fontsize=17, fontname="hebo")
        page.insert_text((50, 105), "1.1 Timeline", fontsize=12, fontname="hebo")
        ruled(page, [50, 140, 400, 550], [150, 180, 820])
        for x, heading in [(55, "Revision"), (145, "Notes"), (405, "State")]:
            page.insert_text((x, 170), heading)
        page.insert_text((55, 200), "7.2.6")
        page.insert_text((405, 200), "resolved")
        for i in range(20):
            x = 160 if i % 2 == 0 else 190
            page.draw_circle((x - 9, 219 + i * 20), 1.5)
            page.insert_text((x, 222 + i * 20), f"Detailed description of item {i}.")
        page = book.new_page()
        ruled(page, [50, 140, 400, 550], [-70, 100, 150])
        page.insert_text((145, 80), "end of previous version")
        page.insert_text((55, 122), "7.2.5")
        page.insert_text((145, 122), "another version")
        book.save(path)


def test_table_continuation_and_version_context(books, settings, job):
    path = books / "release.pdf"
    continued_table(path)
    _, key, _, _, outline = parse_file(path, settings, job)
    topics = [s for s in outline if not s["synthetic"]]
    assert [s["level"] for s in topics] == [1, 2]
    tables = [b for b in topics[-1]["blocks"] if b["type"] == "table"]
    assert len(tables) == 1
    rows = tables[0]["markdown"].splitlines()
    assert "end of previous version" in rows[2] and "7.2.5" in rows[3]
    assert "　• " in rows[2]
    chunks = chunk(outline, len, 210)
    parts = [c for c in chunks if "Detailed" in c["text"]]
    assert len(parts) >= 3
    assert all("Revision" in c["text"] and "7.2.6" in c["text"] and c["tokens"] <= 210 for c in parts)
    assert [c["page_start"] for c in chunks if "7.2.5" in c["text"]] == [2]
    # At this limit the table header itself needs a separate chunk.
    small = chunk(outline, len, 48)
    assert all(c["tokens"] <= 48 for c in small)
    assert [c["page_start"] for c in small if "7.2.5" in c["text"]] == [2]
    audit = json.loads((settings.data / "parsed" / key / "pages.json").read_text())
    assert all(abs(r["raw"] - r["extracted"]) <= 3 for r in audit)


def test_table_hit_links_to_the_physical_page(web, books):
    continued_table(books / "release.pdf")
    assert web.post("/sync").json()["indexed_files"] == 1
    # Even the larger keyword-only chunks need separate hits for pages of the same table.
    for revision, page in (("7.2.5", 2), ("7.2.6", 1)):
        hit = web.post("/api/v1/search", json={"query": revision}).json()["items"][0]
        assert revision in hit["snippet"] and hit["page_start"] == page
        url = f"/api/v1/library/documents/{hit['doc_id']}/sections/{hit['section_id']}"
        blocks = web.get(url).json()["blocks"]
        table = next(b for b in blocks if b["type"] == "table")
        assert hit["chunk_id"] in table["chunk_ids"]
        assert table["chunk_pages"][hit["chunk_id"]] == page
        assert table["row_pages"] == [1, 1, 2]


def test_preview_refuses_unpublished_replacement(admin, books):
    path = books / "manual.pdf"

    def save(text):
        with pymupdf.open() as book:
            book.new_page().insert_text((60, 150), text)
            # Random PDF trailer IDs can serialize to different lengths. This
            # test needs identical sizes so only a content check catches the edit.
            path.write_bytes(book.tobytes(no_new_id=True))

    folder = admin.get("/api/v1/manager/folders").json()["items"][0]
    assert (
        admin.patch("/api/v1/manager/folders/" + folder["id"], json={"auto_index": False}).status_code
        == 200
    )
    save("Version A")
    assert admin.post("/sync").json()["indexed_files"] == 1
    doc = admin.get("/api/v1/library/home").json()["recent"][0]
    url = f"/api/v1/library/documents/{doc['doc_id']}/pages/1"
    assert (
        admin.patch(
            "/api/v1/manager/settings",
            json={
                "access": {"mode": "public", "public_read": True, "guest_folders": [folder["id"]]},
                "password": "long-password",
            },
        ).status_code
        == 200
    )
    admin.cookies.clear()
    session = admin.get("/api/v1/auth/session").json()
    assert session["role"] == "anonymous" and session["guest"]
    published = admin.get(url)
    assert published.status_code == 200 and published.headers["content-type"] == "image/png"
    before = path.stat()
    save("Version B")
    assert path.stat().st_size == before.st_size
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert admin.get(url).status_code == 409
    assert (
        admin.post(
            "/api/v1/auth/login", json={"username": "owner", "password": "long-password"}
        ).status_code
        == 200
    )
    assert admin.post("/sync").json()["indexed_files"] == 1
    refreshed = admin.get(url)
    assert refreshed.status_code == 200 and refreshed.content != published.content
    path.unlink()
    assert admin.get(url).status_code == 404


def test_merged_cells_literals_footnotes_and_caption(books, service, job):
    with pymupdf.open() as book:
        page = book.new_page()
        page.insert_text((50, 65), "Table 2: Attributes")
        ruled(page, [50, 150, 290, 430], [78, 115, 152, 190], {152: 290})
        for x, text in [(54, "Profile"), (154, "Codec"), (294, "Limit")]:
            page.insert_text((x, 100), text)
        page.insert_text((54, 137), "12")
        page.insert_text((154, 137), "demo.06")
        page.insert_text((294, 137), "08")
        page.insert_text((294, 174), "17")
        page.insert_text((306, 170), "[b]", fontsize=7)
        page.insert_text((50, 205), "[b] Retain this note.", fontsize=8)
        page.insert_text((50, 240), "ptr->test_field = 42;", fontname="cour")
        page.insert_text((50, 280), "See <tag> and compare x > y.")
        book.save(books / "reference.pdf")
    service.watch.scan(job)
    row = service.db.one("SELECT * FROM blocks WHERE type='table'", required=True)
    assert "Table 2: Attributes" in row["markdown"]
    assert row["markdown"].count("| 12 | demo.06 |") == 2
    assert "| 17 [b]" in row["markdown"]
    assert service.db.count("blocks", "section_id=? AND markdown LIKE '%Retain%'", (row["section_id"],))
    assert service.db.count("blocks", "type='code' AND markdown LIKE '%ptr->test_field%'")
    assert search(service, "demo.06", 2)["count"] > 0
    assert service.db.count("keywords", "keywords MATCH ?", ('"demo.06"',))


def test_typography_margin_caption_and_horizontal_rules(books, service, job):
    with pymupdf.open() as fig:
        fig.new_page().insert_text((60, 90), "Chart")
        png = fig[0].get_pixmap().tobytes()
    with pymupdf.open() as book:
        page = book.new_page()
        page.insert_text((230, 60), "Chapter", fontsize=21)
        page.insert_text((230, 110), "Modes", fontsize=15)
        page.insert_text((350, 110), "Future release", fontsize=9)
        page.insert_image((45, 110, 178, 230), stream=png)
        page.insert_text((50, 241), "Figure caption", fontsize=8)
        for i in range(2):
            y = 160 + 240 * i
            page.insert_text((230, y), f"Mode {i}", fontsize=10, fontname="hebo")
            page.insert_text((230, y + 20), "An example with descriptive text. " * 2, fontsize=10)
            page.insert_text((230, y + 34), "Main column continues uninterrupted.", fontsize=10)
            for j in range(4):
                page.draw_line((230, y + 50 + j * 24), (560, y + 50 + j * 24))
            for j in range(3):
                page.insert_text((236, y + 66 + j * 24), f"Key {j}", fontname="hebo", fontsize=8)
                page.insert_text((390, y + 66 + j * 24), "Value", fontsize=8)
        book.save(books / "modes.pdf")
    service.watch.scan(job)
    outline = service.index.outline(service.db.one("SELECT doc_id FROM documents")["doc_id"])
    modes = [s for s in outline if s["title"].startswith("Mode ")]
    assert len(modes) == 2
    for mode in modes:
        assert mode["path"] == ["Chapter", "Modes", mode["title"]]
        assert any(b["type"] == "table" and "Key 2" in b["markdown"] for b in mode["blocks"])
        assert all(mode["title"] in c["text"] for c in chunk([mode], len, 150))
    assert service.db.count("blocks", "type='image' AND markdown LIKE '%Figure caption%'") == 1


@pytest.mark.parametrize("numbered", [False, True])
def test_picture_only_cover_does_not_reject_the_book(service, job, books, numbered):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80))
    pix.set_rect(pix.irect, (40, 60, 90))
    with pymupdf.open() as book:
        cover = book.new_page()
        cover.insert_image(cover.rect, stream=pix.tobytes("png"))
        if numbered:
            cover.insert_text((250, 820), "1", fontsize=8)
        for n in range(3):
            page = book.new_page()
            page.insert_text((60, 150), f"Chapter {n}", fontsize=22)
            page.insert_text((60, 200), "Searchable body text.")
        book.save(books / "novel.pdf")
    assert service.watch.scan(job)["failed_files"] == 0
    row = service.db.one("SELECT * FROM documents")
    assert row["status"] == "ready"
    assert "第 1 页没有文字层" in row["error"]
    first = service.index.outline(row["doc_id"])[0]["blocks"][0]
    assert (first["type"], first["page"]) == ("image", 1)


def test_headers_and_numbers_are_not_a_text_layer(service, job, books):
    with pymupdf.open() as book:
        first = book.new_page()
        first.insert_text((60, 150), "The only searchable page")
        scan = first.get_pixmap().tobytes("png")
        for n in range(2, 5):
            page = book.new_page()
            page.insert_image(page.rect, stream=scan)
            page.insert_text((60, 28), "Report", fontsize=8)
            page.insert_text((250, 820), str(n), fontsize=8)
        book.save(books / "scan.pdf")
    assert service.watch.scan(job)["failed_files"] == 1
    row = service.db.one("SELECT * FROM documents")
    assert "第 2 页" in row["error"] and "OCR" in row["error"] and not row["revision"]


def test_paragraphs_follow_the_leading_of_the_document(service, job, books):
    """Same font size, loose and tight leading: only the larger gap separates paragraphs."""
    for name, step in (("tight", 12), ("loose", 19)):
        with pymupdf.open() as book:
            page = book.new_page()
            y = 100
            for para in "AB":
                for n in range(4):
                    page.insert_text((60, y), f"{para}{n} words on a wrapped line", fontsize=10)
                    y += step
                y += step * 0.5
            page.insert_text((60, y), "1. item starts here", fontsize=10)
            page.insert_text((72, y + step), "and wraps here", fontsize=10)
            book.save(books / f"{name}.pdf")
    service.watch.scan(job)
    for doc in service.db.rows("SELECT * FROM documents"):
        blocks = [b for s in service.index.outline(doc["doc_id"]) for b in s["blocks"]]
        assert [b["type"] for b in blocks] == ["paragraph", "paragraph", "list"], doc["title"]
        assert blocks[0]["markdown"].count("words") == blocks[1]["markdown"].count("words") == 4
        assert blocks[2]["markdown"] == "1. item starts here and wraps here"


def test_detached_bullet_glyphs_join_their_item(service, job, books):
    with pymupdf.open() as book:
        page = book.new_page()
        for i, y in enumerate((100, 130)):
            page.insert_text((60, y), "\u2022", fontsize=10, fontname="china-s")
            page.insert_text((74, y), f"Item {i} text", fontsize=10)
            page.insert_text((74, y + 12), "wrapped", fontsize=10)
        book.save(books / "bullets.pdf")
    service.watch.scan(job)
    doc = service.db.one("SELECT * FROM documents")
    blocks = [b for s in service.index.outline(doc["doc_id"]) for b in s["blocks"]]
    assert [b["markdown"] for b in blocks] == ["• Item 0 text wrapped", "• Item 1 text wrapped"]
