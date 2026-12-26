import pytest
from test_index import Model

from rag.config import Problem
from rag.graph import alike, place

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
    return {frozenset((names[a], names[b])) for a, b, _ in links}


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
    assert data["total"] == 3 and data["links"] == [] and data["links_complete"]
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
    assert doc["doc_id"] not in {i for a, b, _ in snapshot["links"] for i in (a, b)}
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
    assert key in {i for a, b, _ in graph["links"] for i in (a, b)}
    assert library.graph.arrange() == {"documents": 6}
