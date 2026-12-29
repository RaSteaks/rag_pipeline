import pytest
from test_index import Model

from rag import graph
from rag.config import Problem
from rag.graph import alike, attachments, place

WORDS = ("camera", "display", "audio")


class Topics(Model):
    """The vector of a text says which of the words it contains."""

    def embed(self, texts, query=False):
        self.calls = getattr(self, "calls", 0) + 1
        return [[1.0, *(4.0 * (w in t) for w in WORDS)] for t in texts]


@pytest.fixture
def library(books, service, job):
    for name, word in (
        ("a", "camera"),
        ("b", "camera"),
        ("c", "display"),
        ("d", "display"),
        ("e", "audio"),
    ):
        (books / f"{name}.txt").write_text(f"{word} text {name}")
    service.watch.scan(job)
    service.models.clients["candidate"] = Topics(dim=4)
    service.index.build(job, 80)
    return service


def titles(service, links):
    names = {n["doc_id"]: n["title"] for n in service.graph.nodes()}
    return {frozenset((names[a], names[b])) for a, b, _, _ in links}


def links_for(service, **kwargs):
    graph = service.graph.snapshot(**kwargs)
    return graph["links"], graph["links_complete"]


def test_links_join_similar_documents_and_follow_changes(library, books, job):
    links, complete = links_for(library)
    assert complete and titles(library, links) == {frozenset("ab"), frozenset("cd")}
    (books / "b.txt").write_text("audio now")
    (books / "d.txt").unlink()
    library.watch.scan(job)
    library.index.purge(next(n["doc_id"] for n in library.graph.nodes() if n["title"] == "d"))
    links, _ = links_for(library)
    assert titles(library, links) == {frozenset("be")}
    assert set(library.graph.vectors) == {d["doc_id"] for d in library.graph.nodes()}


def test_links_are_read_in_parts(library):
    assert links_for(library, budget=-1) == ([], False)
    assert links_for(library)[1]


def test_vector_batches_resume_and_match_reordered_ids(library, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    graph = library.graph
    rows = graph.nodes()
    version = library.db.version()
    collection = library.index.collection(version)
    get = collection.get
    calls = []

    def reordered(ids, include):
        calls.append(ids)
        result = get(ids=ids, include=include)
        return {key: result[key][::-1] for key in ("ids", "embeddings")}

    monkeypatch.setattr(library.index, "collection", lambda version: collection)
    monkeypatch.setattr(collection, "get", reordered)
    monkeypatch.setattr("rag.graph.VECTOR_BATCH", 2)
    monkeypatch.setattr("rag.graph.time", SimpleNamespace(monotonic=lambda: len(calls)))
    assert not graph.load(rows, version, 0.5)
    assert len(graph.vectors) == 2
    assert graph.load(rows, version, 10)
    assert list(map(len, calls)) == [2, 2, 1]
    assert len({key for batch in calls for key in batch}) == 5
    for row in rows:
        vector = graph.vectors[row["doc_id"]][1]
        assert np.argmax(vector) == {"a": 1, "b": 1, "c": 2, "d": 2, "e": 3}[row["title"]]


def test_missing_sample_only_invalidates_its_document(library, job):
    graph = library.graph
    version = library.db.version()
    missing = library.db.one("SELECT doc_id,chunk_id FROM chunks LIMIT 1")
    library.index.collection(version).delete(ids=[missing["chunk_id"]])
    library.index.suspect = False
    rows = graph.nodes()
    assert graph.load(rows, version, 10)
    assert set(graph.vectors) == {d["doc_id"] for d in rows} - {missing["doc_id"]}
    assert library.index.suspect
    library.index.repair(job)
    assert graph.load(rows, version, 10)
    assert graph.vectors[missing["doc_id"]][1] is not None


def test_long_document_samples_span_the_published_revision(books, service, job):
    import numpy as np

    # With 97 chunks the stride is three. The last sample matters, and no
    # intervening display text should contribute to the document direction.
    words = ["camera", "display", "display"] * 32 + ["audio"]
    (books / "many.md").write_text("\n\n".join(f"# Part {i}\n\n{word}" for i, word in enumerate(words)))
    service.watch.scan(job)
    service.models.clients["candidate"] = Topics(dim=4)
    service.index.build(job, 80)
    (doc,) = service.graph.snapshot()["documents"]
    vector = service.graph.vectors[doc["doc_id"]][1]
    expected = np.array([33, 128, 0, 4])
    np.testing.assert_allclose(vector, expected / np.linalg.norm(expected), rtol=1e-6)


def test_links_are_optional(library, monkeypatch):
    def broken(*args):
        raise ValueError

    monkeypatch.setattr(library.index, "collection", broken)
    assert links_for(library) == ([], True)


def test_unrelated_and_few_documents_have_no_links():
    import numpy as np

    assert alike([np.ones(3), np.ones(3)]) == []
    assert alike([np.ones(3)] * 5) == []
    assert alike(list(np.eye(6))) == []


def test_graph_duplicate_vectors_tie_by_document_order_without_self_links():
    vectors = [[1.0, 0.0]] * 5 + [[0.0, 1.0]]
    assert [(i, j) for i, j, _ in alike(vectors)] == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def test_graph_attachment_order_respects_fixed_slots_and_disconnected_roots():
    import numpy as np

    # Nodes 3 and 4 are fixed. The first one wins a tie, then a stronger
    # connection to the new node takes precedence over either fixed node.
    matrix = np.array([[0, 1, 0], [1, 0, 0], [0.9, 0.1, 0], [0.4, 0, 0.9], [0.4, 0, -0.9]], "f")
    assert attachments(matrix, 3) == [(1, 3), (2, 1), (0, -1)]
    # The whole folder may exceed the home page's 2,000-node display limit.
    large = np.zeros((2001, 2), "f")
    large[0] = large[-1] = [1, 0]
    order = attachments(large, 2000)
    assert order[0] == (0, 2000)
    assert order[1:] == [(i, -1) for i in range(1, 2000)]


@pytest.mark.parametrize(("size", "pending", "width"), [(24, 24, 255), (114, 45, 384)])
def test_duplicate_anchors_do_not_depend_on_matrix_budget(monkeypatch, size, pending, width):
    import numpy as np

    vectors = graph.centered(np.random.default_rng(0).normal(size=(size, width)))
    vectors[1::4] = vectors[0]
    full = attachments(vectors, pending)
    monkeypatch.setattr(graph, "MAX_LAYOUT_SCORES", 0)
    streamed = attachments(vectors, pending)
    assert full == streamed
    # Each copy still occupies a slot. Prefer an existing identical vector
    # when available, otherwise attach copies to the first new document.
    if pending == size:
        assert full[:3] == [(0, -1), (1, 0), (5, 0)]
    else:
        assert full[:3] == [(0, 45), (1, 45), (5, 45)]


def test_graph_api_ring_and_folders(admin, books):
    many = "\n\n".join(f"# Part {i}\n\ntext {i}" for i in range(25))
    (books / "many.md").write_text(many)
    (books / "titled.md").write_text(
        "# Book\n\nintro\n\n## One\n\ntext\n\n### Deep\n\ntext\n\n## Two\n\ntext"
    )
    (books / "plain.txt").write_text("only text")
    service = admin.app.state.service
    from rag.jobs import Progress

    service.watch.scan(Progress(service.db))
    data = admin.get("/api/v1/library/graph").json()
    docs = {d["title"]: d for d in data["documents"]}
    assert docs["many"]["ring"] == docs["plain"]["ring"] == []
    assert docs["titled"]["ring"] == [8, 4] and "chapters" not in docs["titled"]
    outline = admin.get("/api/v1/library/documents/" + docs["titled"]["doc_id"]).json()["outline"]
    assert [s["size"] for s in outline] == [17, 8, 4, 4]
    assert data["folders"][0]["documents"] == 3
    assert sorted(d["slot"] for d in docs.values()) == [0, 1, 2]
    assert admin.post("/api/v1/manager/graph/arrange").json() == {"documents": 3}
    assert data["total"] == 3 and data["links"] == data["topics"] == [] and data["links_complete"]
    assert docs["plain"]["added_at"] == service.watch.document(docs["plain"]["doc_id"])["added_at"]
    service.db.write("UPDATE folders SET enabled=0")
    data = admin.get("/api/v1/library/graph").json()
    assert data["documents"] == data["folders"] == [] and data["total"] == 0


def test_spiral_distance_and_degree():
    from collections import Counter

    import numpy as np

    rng = np.random.default_rng(15)
    topics = rng.normal(size=(25, 128))
    vectors = {i: topics[i % 25] + rng.normal(size=128) * 0.3 for i in range(250)}
    rows = [{"doc_id": i, "content": str(i), "relative_path": str(i), "slot": None} for i in vectors]
    links = alike(list(vectors.values()))
    assert max(Counter(i for a, b, _ in links for i in (a, b)).values()) == 3
    slots = place(rows.copy(), vectors)
    assert slots == place(rows[::-1], vectors)
    assert len(set(slots.values())) == len(rows)

    def distance(order):
        points = np.sqrt(order + 4) * np.exp(2.399963j * order)
        return np.mean([abs(points[a] - points[b]) for a, b, _ in links])

    order = np.array([slots[i] for i in vectors])
    assert distance(order) < distance(rng.permutation(order)) * 0.5


def test_fixed_slots_concurrent_requests_and_arrange(library, books, job):
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor

    def positions(_=None):
        return {d["doc_id"]: d["slot"] for d in library.graph.snapshot()["documents"]}

    assert all(d["slot"] is None for d in library.graph.snapshot(-1)["documents"])
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(positions, range(10)))
    before = results[0]
    assert all(order == before for order in results)
    assert len(set(before.values())) == len(before)
    with pytest.raises(sqlite3.IntegrityError):
        library.db.write("UPDATE documents SET slot=0")
    library.db.write("UPDATE documents SET updated_at=-updated_at")
    assert library.graph.arrange() == {"documents": 5}
    assert positions() == before
    (books / "a.txt").rename(books / "new.txt")
    (books / "e.txt").write_text("display instead")
    (books / "extra.txt").write_text("display now")
    library.watch.scan(job)
    after = positions()
    assert before.items() <= after.items() and len(after) == 6
    library.index.build(job, 90)
    assert positions() == after


def test_incremental_slot_nearest_and_first_free():
    import numpy as np

    rows = [
        {"doc_id": i, "slot": slot, "content": str(i), "relative_path": str(i)}
        for i, slot in enumerate([0, 1, 2, 3, 4, None])
    ]
    vectors = dict(enumerate(np.eye(5)))
    vectors[5] = vectors[1]
    points = np.sqrt(np.arange(12) + 4) * np.exp(2.399963j * np.arange(12))
    assert place(rows, vectors) == {5: int(np.argmin(abs(points[5:] - points[1]))) + 5}
    rows[2]["slot"] = 6
    assert place(rows, {}) == {5: 2}


def test_previous_catalog_backfills_once(settings):
    import sqlite3

    from rag.catalog import SCHEMA, Catalog

    db = sqlite3.connect(settings.data / "catalog.sqlite")
    db.executescript("""
        CREATE TABLE documents(doc_id TEXT PRIMARY KEY,folder_id TEXT,status TEXT,revision TEXT);
        CREATE TABLE sections(section_id TEXT PRIMARY KEY,doc_id TEXT,position INTEGER,parent_id TEXT);
    """)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO folders(id) VALUES('f')")
    db.execute("INSERT INTO documents(doc_id,folder_id,revision) VALUES('d','f','v')")
    for i, (parent, text) in enumerate([(None, "开头"), (None, "一"), ("1", "🌱")]):
        db.execute(
            "INSERT INTO sections(section_id,doc_id,position,parent_id) VALUES(?,'d',?,?)",
            (str(i), i, parent),
        )
        db.execute("INSERT INTO blocks VALUES(?,?,0,'paragraph',?,NULL)", (str(i), str(i), text))
    db.commit()
    db.close()
    catalog = Catalog(settings.data)
    assert catalog.one("SELECT ring,slot FROM documents") == {"ring": "[2, 2]", "slot": None}
    assert [r["size"] for r in catalog.rows("SELECT size FROM sections ORDER BY position")] == [2, 2, 1]
    catalog.write("UPDATE blocks SET markdown='changed'")
    catalog.close()
    catalog = Catalog(settings.data)
    assert catalog.one("SELECT ring FROM documents")["ring"] == "[2, 2]"
    catalog.close()


def test_graph_recent_limit_counts_and_purge(service):
    folder = service.watch.folders()[0]["id"]
    with service.db.transaction() as db:
        db.executemany(
            """INSERT INTO documents(doc_id,relative_path,folder_id,status,updated_at)
               VALUES(?,?,?,'ready',?)""",
            ((str(i), str(i), folder, i) for i in range(2001)),
        )
    snapshot = service.graph.snapshot()
    assert snapshot["total"] == snapshot["folders"][0]["documents"] == 2001
    assert len(snapshot["documents"]) == 2000 and snapshot["documents"][-1]["doc_id"] == "1"
    service.index.purge("0")
    service.db.write(
        "INSERT INTO documents(doc_id,relative_path,folder_id,status,updated_at) VALUES('n','new',?,'ready',3000)",
        (folder,),
    )
    assert service.graph.snapshot()["documents"][0]["slot"] == 0


def test_ring_boundaries_and_reingest(books, service, job):
    path = books / "parts.md"
    path.write_text("# Only\n\n## Child\n\ntext\n\n### nested\n\nmore", encoding="utf-8")
    service.watch.scan(job)
    doc = service.graph.snapshot()["documents"][0]
    assert doc["ring"] == []
    path.write_text("\n\n".join(f"# {i}\n\n" + "字" * i for i in range(1, 25)), encoding="utf-8")
    service.watch.scan(job)
    updated = service.graph.snapshot()["documents"][0]
    assert updated["ring"] == list(range(1, 25))
    assert updated["slot"] == doc["slot"]


def test_document_without_text_gets_a_place(library, books, job):
    before = {row["slot"] for row in library.graph.snapshot()["documents"]}
    (books / "contents.md").write_text("only navigation")
    library.watch.scan(job)
    doc = next(d for d in library.graph.nodes() if d["title"] == "contents")
    library.db.write("DELETE FROM chunks WHERE doc_id=?", (doc["doc_id"],))
    snapshot = library.graph.snapshot()
    slots = [d["slot"] for d in snapshot["documents"]]
    assert None not in slots and len(set(slots)) == 6
    assert set(slots) - before == {min(set(range(6)) - before)}
    assert doc["doc_id"] not in {i for a, b, _, _ in snapshot["links"] for i in (a, b)}
    assert library.graph.arrange() == {"documents": 6}


def test_saved_places_do_not_wait_for_vectors(library):
    before = {d["doc_id"]: d["slot"] for d in library.graph.snapshot()["documents"]}
    key = next(iter(before))
    library.db.write("UPDATE documents SET status='embedding' WHERE doc_id=?", (key,))
    library.graph.vectors.clear()
    cold = library.graph.snapshot(-1)
    assert not cold["links_complete"]
    assert {d["doc_id"]: d["slot"] for d in cold["documents"]} == before
    library.graph.arrange()
    assert library.watch.document(key)["slot"] == before[key]


@pytest.mark.parametrize("deferred", [True, False], ids=["deferred", "partial-chroma"])
def test_missing_embeddings_are_not_blank_documents(library, books, job, deferred):
    library.models.paused = deferred
    (books / "new.txt").write_text("camera text " * 30)
    library.watch.scan(job)
    library.models.paused = False
    key = library.db.one("SELECT doc_id FROM documents WHERE title='new'")["doc_id"]
    if not deferred:
        chunks = library.db.rows("SELECT chunk_id FROM chunks WHERE doc_id=? ORDER BY position", (key,))
        assert len(chunks) > 1
        library.index.collection(library.db.version()).delete(ids=[chunks[0]["chunk_id"]])
    library.index.suspect = False
    library.graph.snapshot()
    assert library.watch.document(key)["slot"] is None
    with pytest.raises(Problem) as error:
        library.graph.arrange()
    assert error.value.status == 503
    library.index.repair(job)
    graph = library.graph.snapshot()
    assert library.watch.document(key)["slot"] is not None
    assert key in {i for a, b, _, _ in graph["links"] for i in (a, b)}
    assert library.graph.arrange() == {"documents": 6}


# Small real documents exercise parsing, Chroma reads, book aggregation and the
# published revision boundary. Only the external embedding model is replaced.
PAPERS = {
    "传递函数": [
        "ITU-R BT.2100 PQ 峰值亮度",
        "SMPTE ST 2084 PQ 峰值亮度",
        "ITU-R BT.2100 HLG 系统伽马",
        "HDR10+ PQ 动态元数据",
        "SMPTE ST 2086 HDR10+ 母版显示器",
    ],
    "色貌模型": [
        "CIECAM02 观察条件",
        "CAM16 观察条件",
        "CAM16 色相组成",
        "CIECAM02 色彩适应",
        "Oklab 感知均匀性",
    ],
    "视频量化": [
        "H.265 HEVC 量化参数",
        "H.265 HEVC 量化矩阵",
        "AV1 量化参数",
        "AV1 量化矩阵",
        "AV1 量化步长",
    ],
    "色适应": ["Bradford 白点", "Bradford 变换矩阵", "CAT16 白点", "CAT16 变换矩阵"],
    "对比敏感度": ["Barten 视觉模型", "Barten 空间频率", "CSF 空间频率", "CSF 可见阈值"],
    "相机曲线": ["ARRI LogC4 编码", "ARRI LogC4 曝光", "Sony S-Log3 编码", "Sony S-Log3 曝光"],
    "色域转换": ["ITU-R BT.709 原色", "ITU-R BT.2020 原色", "BT.709 白点", "BT.2020 白点"],
}


class PaperModel(Model):
    def embed(self, texts, query=False):
        return [[1.0, *(4.0 * (w in t) for w in PAPERS)] for t in texts]


@pytest.fixture
def papers(books, service, job):
    for subject, titles in PAPERS.items():
        for title in titles:
            (books / (title + ".md")).write_text(
                f"# 第 1 章 {subject}\n\n{title}，PDF。\n\n## 附录\n\n{subject}，PDF。"
            )
    service.watch.scan(job)
    service.models.clients["candidate"] = PaperModel(dim=len(PAPERS) + 1)
    service.index.build(job, 128)
    return service


def test_graph_paper_regions_and_literal_terms(papers):
    import cmath

    graph = papers.graph.snapshot()
    assert graph["links_complete"]
    docs = {d["doc_id"]: d for d in graph["documents"]}
    assert all(d["added_at"] > 0 for d in docs.values())
    assert {t["name"] for t in graph["topics"]} == set(PAPERS)
    assigned = set()
    for topic in graph["topics"]:
        assert 4 <= len(topic["doc_ids"])
        assert not assigned.intersection(topic["doc_ids"])
        assigned.update(topic["doc_ids"])
        points = []
        for key in topic["doc_ids"]:
            assert docs[key]["folder_id"] == topic["folder_id"]
            assert docs[key]["title"] in PAPERS[topic["name"]]
            slot = docs[key]["slot"]
            points.append(cmath.rect((slot + 4) ** 0.5, slot * 2.399963))
        connected = [points.pop()]
        while points:
            near = [p for p in points if any(abs(p - q) < 4 for q in connected)]
            assert near, "a gap splits the region"
            connected.extend(near)
            points = [p for p in points if p not in near]

    text = {
        r["doc_id"]: r["text"]
        for r in papers.db.rows("SELECT doc_id,group_concat(text) text FROM chunks GROUP BY doc_id")
    }
    for a, b, score, terms in graph["links"]:
        assert score > 0 and len(terms) <= 3
        assert "PDF" not in terms and not {"H.265", "HEVC"} <= set(terms)
        assert all(len(w) <= 16 and w in text[a] and w in text[b] for w in terms)
    assert any("AV1" in link[3] for link in graph["links"])


def test_graph_topics_survive_restart_edits_and_small_membership_changes(papers, books, job):
    from rag.catalog import Catalog
    from rag.graph import Graph

    graph = papers.graph.snapshot()
    before = graph["topics"]
    assert before
    reopened = Catalog(papers.settings.data)
    try:
        fresh = Graph(reopened, papers.index)
        assert fresh.snapshot(-1)["topics"] == []
        assert fresh.snapshot()["topics"] == before
    finally:
        reopened.close()
    group = next(t for t in before if t["name"] == "传递函数")
    (books / "PQ 亮度编码.md").write_text("# 传递函数\n\nPQ 峰值亮度")
    (books / (PAPERS["色貌模型"][0] + ".md")).write_text("# 色适应\n\n白点")
    papers.watch.scan(job)
    added = papers.graph.snapshot()
    key = next(d["doc_id"] for d in added["documents"] if d["title"] == "PQ 亮度编码")
    assert added["topics"] == [
        t | {"doc_ids": [*t["doc_ids"], key]} if t == group else t for t in before
    ]
    papers.index.purge(key)
    assert papers.graph.snapshot()["topics"] == before
    papers.graph.arrange()
    after = papers.graph.snapshot()["topics"]
    assert after and not {t["topic_id"] for t in before} & {t["topic_id"] for t in after}


def test_graph_book_threshold_and_guest_evidence(books, service, job, tmp_path):
    import json

    private = tmp_path / "private"
    private.mkdir()
    public = service.watch.folders()[0]["id"]
    service.watch.change(public, {"guest_access": True})
    hidden = service.watch.change(None, {"path": str(private)})["id"]
    for root in (books, private):
        for i in range(12):
            if i == 11 and root == books:
                continue
            word = WORDS[i % 3]
            extra = "CONFIDENTIAL PQ" if root == private else ""
            if root == books and word == "audio":
                extra = "PQ"
            label = f"私有{word}" if root == private else word
            (root / f"{label} {i}.md").write_text(f"# {label}\n\n{word} {extra}")
    service.watch.scan(job)
    service.models.clients["candidate"] = Topics(dim=4)
    service.index.build(job, 120)
    assert service.graph.snapshot(guest=True)["topics"] == []
    book = books / "notes"
    book.mkdir()
    (book / "SUMMARY.md").write_text("* [audio](one.md)\n* [audio](two.md)")
    (book / "one.md").write_text("audio PQ")
    (book / "two.md").write_text("audio")
    service.watch.scan(job)
    full = service.graph.snapshot()
    assert {t["folder_id"] for t in full["topics"]} == {public, hidden}
    assert "CONFIDENTIAL" in json.dumps(full["links"])
    graph = service.graph.snapshot(guest=True)
    (book,) = graph["books"]
    assert book["added_at"] > 0
    visible = {d["doc_id"] for d in graph["documents"]} | {book["book_id"]}
    assert len(visible) == 12
    assert all(t["folder_id"] == public for t in graph["topics"])
    assert {i for t in graph["topics"] for i in t["doc_ids"]} == visible
    assert all({a, b} <= visible for a, b, _, _ in graph["links"])
    assert any(book["book_id"] in (a, b) and "PQ" in terms for a, b, _, terms in graph["links"])
    assert "CONFIDENTIAL" not in json.dumps(graph) and hidden not in json.dumps(graph)
    service.watch.change(public, {"guest_access": False})
    guest = service.graph.snapshot(guest=True)
    assert guest["links"] == guest["topics"] == []


def test_graph_term_batches_resume_without_blocking_readers(library, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from rag import graph_terms

    graph = library.graph
    original = graph_terms.read_terms
    started, resume = Event(), Event()
    batches = []

    def read(*args):
        batches.append(args[2])
        if len(batches) == 1:
            started.set()
            assert resume.wait(5)
        return original(*args)

    monkeypatch.setattr(graph_terms, "read_terms", read)
    monkeypatch.setattr("rag.graph.TERM_BATCH", 2)
    monkeypatch.setattr("rag.graph.time", SimpleNamespace(monotonic=lambda: len(batches)))
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(graph.snapshot, 0.5)
        assert started.wait(5)
        try:
            assert not graph.lock.locked()
            partial = graph.snapshot()
            assert len(partial["documents"]) == 5
            assert not partial["links_complete"] and not partial["topics"]
        finally:
            resume.set()
        assert not pending.result()["links_complete"]
        assert len(batches) == 1
    assert graph.snapshot(5)["links_complete"]
    assert graph.snapshot()["links_complete"]
    assert [len(b) for b in batches] == [2, 2, 1]


def test_graph_only_explains_shared_spellings(library, books, job):
    for name, body in (
        ("a", "camera HDR10+ BT.2100 H.265 HEVC PRIVATE 2025 PDF"),
        ("b", "camera HDR10+ BT.2100 H.265 HEVC 2025 PDF"),
        ("c", "display HEVC 2025 PDF"),
        ("d", "display H.265 2025 PDF"),
        ("e", "audio 2025 PDF"),
    ):
        (books / f"{name}.txt").write_text(body)
    library.watch.scan(job)
    snapshot = library.graph.snapshot()
    labels = {d["doc_id"]: d["title"] for d in snapshot["documents"]}
    terms = {frozenset((labels[a], labels[b])): t for a, b, _, t in snapshot["links"]}
    assert terms[frozenset("ab")] == ["BT.2100", "HDR10+"]
    assert terms[frozenset("cd")] == []


def test_graph_regions_exclude_remote_matches_and_rebuild_below_three(papers):
    # Same direction as the four central papers, but on the opposite side of
    # a large gap left by purged documents. Do this before the first snapshot.
    papers.db.write("UPDATE documents SET slot=300 WHERE title=?", (PAPERS["传递函数"][-1],))
    rows = papers.db.rows("SELECT doc_id,title FROM documents WHERE slot=300")
    remote = rows[0]["doc_id"]
    with papers.db.transaction() as db:
        db.executemany(
            "UPDATE documents SET slot=? WHERE title=?", zip((0, 3, 5, 8), PAPERS["传递函数"])
        )
    before = papers.graph.snapshot()["topics"]
    target = next(t for t in before if t["name"] == "传递函数")
    assert len(target["doc_ids"]) == 4 and remote not in target["doc_ids"]
    first, second, *_ = target["doc_ids"]
    papers.index.purge(first)
    assert papers.graph.snapshot()["topics"] == [t for t in before if t != target]
    papers.index.purge(second)
    rebuilt = papers.graph.snapshot()["topics"]
    assert rebuilt and not {t["topic_id"] for t in before} & {t["topic_id"] for t in rebuilt}


def test_graph_name_uses_subject_over_byline_and_boilerplate():
    from rag.graph_terms import Vocabulary, names

    vocabulary = Vocabulary({})
    titles = [
        "Barten 的对比敏感度函数",
        "对比敏感度和空间频率",
        "CSF Barten 模型",
        "Barten 视觉系统的对比敏感度",
    ]
    terms = {i: {} for i in range(12)}
    for i, title in enumerate(titles):
        vocabulary.collect(terms[i], title, 2)
        vocabulary.collect(terms[i], "视觉科学\n作者：王小明\n2024\n第 2 章\nIntroduction\n参考文献", 1)
    assert list(names([list(range(4))], terms, terms, vocabulary, "视觉科学")) == [
        ("对比敏感度", [0, 1, 2, 3])
    ]
