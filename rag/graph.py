"""Persistent spiral positions and content links for the library home page."""

import json
import math
import threading
import time
from collections import defaultdict

from . import book_views
from .config import Problem

DOCUMENTS = 2000
SAMPLES = 48
SAMPLE_DOCUMENTS = 128
VECTOR_BATCH = 192
NEIGHBOURS = 3
ALIKE = 0.2


def centered(vectors):
    """Remove the direction shared by nearly all embeddings before comparing them."""
    import numpy as np

    m = np.stack(vectors).astype("float32", copy=False)
    m -= m.mean(0)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-4)


def alike(vectors):
    """Keep the strongest edges, respecting the degree limit at BOTH ends."""
    import numpy as np

    if len(vectors) < 3:
        return []
    m = centered(vectors)
    candidates = {}
    # Keep only a strip of the similarity matrix, even for a full library.
    for start in range(0, len(m), 128):
        scores = m[start : start + 128] @ m.T
        for i, row in enumerate(scores, start):
            row[i] = -1
            for j in np.argpartition(row, -NEIGHBOURS)[-NEIGHBOURS:]:
                if row[j] >= ALIKE:
                    candidates[min(i, int(j)), max(i, int(j))] = float(row[j])
    degree = [0] * len(m)
    pairs = []
    for (i, j), score in sorted(candidates.items(), key=lambda item: (-item[1], item[0])):
        if degree[i] < NEIGHBOURS and degree[j] < NEIGHBOURS:
            degree[i] += 1
            degree[j] += 1
            pairs.append((i, j, round(score, 3)))
    return pairs


def place(rows, vectors):
    """Grow a maximum-similarity tree outwards from already fixed documents.

    At each step attach the strongest remaining neighbour to the nearest vacant
    spiral point. Content order breaks ties and seeds each disconnected group.
    """
    import numpy as np

    rows.sort(key=lambda r: (r["content"] or "", r["relative_path"]))
    slots = {r["doc_id"]: r["slot"] for r in rows if r["slot"] is not None}
    free = sorted(set(range(math.ceil(len(rows) * 1.25) + 4)) - set(slots.values()))
    pending = [r["doc_id"] for r in rows if r["slot"] is None and r["doc_id"] in vectors]
    # Without text there is nothing to compare, such as a file of headings only.
    blank = [r["doc_id"] for r in rows if r["slot"] is None and r["doc_id"] not in vectors]
    if not pending:
        return dict(zip(blank, free))
    existing = [i for i in slots if i in vectors]
    m = centered([vectors[i] for i in pending + existing])
    points = np.arange(max(free[-1], max(slots.values(), default=0)) + 1)
    xy = np.sqrt(points + 4) * np.exp(2.399963j * points)
    vacant = np.full(len(xy), False)
    vacant[free] = True
    best = np.full(len(pending), -1.0)
    near = np.zeros(len(pending), dtype=int)
    for start in range(len(pending), len(m), 128):
        scores = m[: len(pending)] @ m[start : start + 128].T
        closest = scores.argmax(axis=1)
        score = scores.max(axis=1)
        improved = score > best
        near[improved] = closest[improved] + start
        best[improved] = score[improved]
    assigned = [None] * len(pending) + [slots[i] for i in existing]
    for _ in pending:
        i = int(best.argmax())
        if best[i] >= ALIKE:
            distances = np.abs(xy - xy[assigned[near[i]]])
            distances[~vacant] = np.inf
            slot = int(distances.argmin())
        else:
            i = int(np.argmax(best > -np.inf))
            slot = int(vacant.argmax())
        assigned[i] = slot
        vacant[slot] = False
        best[i] = -np.inf
        scores = np.einsum("ij,j->i", m[: len(pending)], m[i])
        improved = (best != -np.inf) & (scores > best)
        near[improved] = i
        best[improved] = scores[improved]
    return dict(zip(pending, assigned)) | dict(zip(blank, np.flatnonzero(vacant).tolist()))


class Graph:
    def __init__(self, db, index):
        self.db = db
        self.index = index
        self.lock = threading.Lock()
        self.vectors = {}
        self.links = {}

    def nodes(self, all_folders=False):
        return self.db.rows(
            """SELECT d.doc_id,d.title,d.format,d.pages,d.status,d.purge_at,d.folder_id,
            d.revision,d.content,d.relative_path,d.slot,d.ring,d.book_id,
            EXISTS(SELECT 1 FROM chunks c WHERE c.doc_id=d.doc_id AND
                   c.version=(SELECT version FROM versions WHERE state='active')) has_chunks,
            (SELECT count(*) FROM sections s WHERE s.doc_id=d.doc_id) sections
            FROM documents d JOIN folders f ON f.id=d.folder_id WHERE f.enabled=1 OR ?
            ORDER BY d.updated_at DESC,d.doc_id""",
            (all_folders,),
        )

    def sample_batches(self, version, documents):
        """Sample each revision at the same stride as a single-document read."""
        # Materialize one count per revision. CROSS JOIN keeps this small list
        # outside the indexed lookup instead of scanning a whole version per batch.
        values = ",".join(["(?,?)"] * len(documents))
        args = [value for pair in documents for value in pair]
        rows = self.db.rows(
            f"""WITH wanted(doc_id,revision) AS (VALUES {values}),
                steps AS MATERIALIZED (
                  SELECT w.*,(SELECT (count(*)+?-1)/? FROM chunks c WHERE c.version=?
                    AND c.doc_id=w.doc_id AND c.revision=w.revision) step FROM wanted w)
                SELECT c.doc_id,c.chunk_id FROM steps s CROSS JOIN chunks c
                WHERE c.version=? AND c.doc_id=s.doc_id AND c.revision=s.revision
                  AND c.position % s.step=0 ORDER BY c.doc_id,c.position""",
            [*args, SAMPLES, SAMPLES, version, version],
        )
        samples = {key: [] for key, _ in documents}
        for row in rows:
            ids = samples[row["doc_id"]]
            if len(ids) < SAMPLES:
                ids.append(row["chunk_id"])
        # Bound the embedding response separately from the much smaller ID list.
        # Keep each document intact so a timeout never publishes a partial mean.
        batch = {}
        size = 0
        for key, ids in samples.items():
            if not ids:
                continue
            if size + len(ids) > VECTOR_BATCH:
                yield batch
                batch = {}
                size = 0
            batch[key] = ids
            size += len(ids)
        if batch:
            yield batch

    def read_vectors(self, collection, batch, current):
        import numpy as np

        ids = [chunk for group in batch.values() for chunk in group]
        result = collection.get(ids=ids, include=["embeddings"])
        found = result["embeddings"]
        if found is None or len(found) != len(result["ids"]):
            self.index.suspect = True
            return
        # Chroma can reorder results or omit missing IDs. Only the affected
        # document should wait for repair, even when its neighbours are complete.
        by_id = dict(zip(result["ids"], found))
        for key, group in batch.items():
            if any(chunk not in by_id for chunk in group):
                self.index.suspect = True
                continue
            mean = np.asarray([by_id[chunk] for chunk in group], dtype="float32").mean(0)
            self.vectors[key] = (current[key], mean / max(float(np.linalg.norm(mean)), 1e-9))

    def load(self, rows, version, budget, *, visible=None):
        """The graph lock protects the cache. Never hold the catalog lock while reading Chroma."""
        from chromadb.errors import ChromaError

        current = {
            d["doc_id"]: (version, d["revision"])
            for d in rows
            if d["revision"] or d["status"] == "ready"
        }
        # A deferred chunk still has text. Repair can add embeddings without
        # changing the document revision, so only the catalogue can confirm blanks.
        self.vectors = {
            k: v for k, v in self.vectors.items() if current.get(k) == v[0] and v[1] is not None
        }
        pending = []
        for doc in rows:
            # Prune against the whole catalogue above, but spend this request's
            # vector budget only on the folders it can actually display.
            if visible is not None and doc["folder_id"] not in visible:
                continue
            key = doc["doc_id"]
            if key in current and not doc["has_chunks"]:
                self.vectors[key] = (current[key], None)
            if key in current and key not in self.vectors:
                pending.append((key, doc["revision"]))
        deadline = time.monotonic() + budget
        collection = None
        try:
            for start in range(0, len(pending), SAMPLE_DOCUMENTS):
                if time.monotonic() > deadline:
                    return False
                documents = pending[start : start + SAMPLE_DOCUMENTS]
                for batch in self.sample_batches(version, documents):
                    if collection is None:
                        collection = self.index.collection(version)
                    elif time.monotonic() > deadline:
                        return False
                    self.read_vectors(collection, batch, current)
        except (ChromaError, Problem, OSError, RuntimeError, ValueError, TypeError):
            # The links are optional. The nodes and reader work without them.
            return True
        return True

    def group(self, rows, books, version):
        """Average normalized document vectors so long chapters carry no extra weight."""
        nodes = []
        chapters = defaultdict(list)
        for doc in rows:
            key = doc.pop("book_id")
            if key:
                chapters[key].append(doc)
            else:
                nodes.append(doc)
        for book in books:
            key = book["book_id"]
            members = sorted(chapters[key], key=lambda d: d["doc_id"])
            ids = [d["doc_id"] for d in members if d["revision"] or d["status"] == "ready"]
            if version and all(i in self.vectors for i in ids):
                vectors = [self.vectors[i][1] for i in ids if self.vectors[i][1] is not None]
                mean = None
                if vectors:
                    import numpy as np

                    mean = np.mean(vectors, axis=0)
                    mean /= max(float(np.linalg.norm(mean)), 1e-9)
                self.vectors[key] = (tuple((i, self.vectors[i][0]) for i in ids), mean)
            nodes.append(
                {
                    "doc_id": key,
                    "folder_id": book["folder"]["id"],
                    "book": book,
                    "status": book["status"],
                    "slot": book["slot"],
                    "relative_path": book["relative_path"],
                    "revision": bool(ids),
                    "content": min((d["content"] or "" for d in members), default=""),
                }
            )
        return nodes

    def positions(self, rows, version, complete, reset=False):
        groups = defaultdict(list)
        for row in rows:
            if reset and row["status"] in ("ready", "deleted"):
                row["slot"] = None
            groups[row["folder_id"]].append(row)
        changes = []
        for group in groups.values():
            usable = {}
            if version:
                usable = {
                    d["doc_id"]: self.vectors[d["doc_id"]][1]
                    for d in group
                    if self.vectors.get(d["doc_id"], (0, None))[1] is not None
                }
            # Do not let the timing of successive cold-cache requests decide the first arrangement.
            if not complete and any(d["revision"] and d["doc_id"] not in self.vectors for d in group):
                continue
            eligible = [
                d
                for d in group
                if d["slot"] is not None
                or (
                    d["status"] in ("ready", "deleted") and (not version or d["doc_id"] in self.vectors)
                )
            ]
            if not any(d["slot"] is None for d in eligible):
                continue
            new = place(eligible, usable)
            for d in eligible:
                if d["doc_id"] in new:
                    d["slot"] = new[d["doc_id"]]
                    if "book" in d:
                        d["book"]["slot"] = d["slot"]
                    changes.append(d)
        if changes:
            with self.db.transaction() as db:
                for table, key in (("documents", "doc_id"), ("books", "book_id")):
                    items = [d for d in changes if ("book" in d) == (table == "books")]
                    if reset:
                        # Keep occupied slots of documents still being processed.
                        db.executemany(f"UPDATE {table} SET slot=NULL WHERE {key}=:doc_id", items)
                    standalone = " AND book_id IS NULL" if table == "documents" else ""
                    db.executemany(
                        f"""UPDATE {table} SET slot=:slot WHERE {key}=:doc_id AND folder_id=:folder_id
                           AND slot IS NULL"""
                        + standalone,
                        items,
                    )
        return len(changes)

    def arrange(self):
        with self.lock:
            with self.db.lock:
                rows = self.nodes(all_folders=True)
                books = book_views.summaries(self.db, manager=True, pages=True)
                active = self.db.active()
            version = active and active["version"]
            if version:
                self.load(rows, version, math.inf)
                if any(d["revision"] and d["doc_id"] not in self.vectors for d in rows):
                    raise Problem("文档向量尚不可用，请稍后再重新安排。", 503)
            nodes = self.group(rows, books, version)
            return {"documents": self.positions(nodes, version, True, reset=True)}

    def snapshot(self, budget=1.0, *, guest=False):
        with self.lock:
            with self.db.lock:
                rows = self.nodes()
                books = book_views.summaries(self.db, pages=True, guest=guest)
                folders = book_views.folders(self.db, books, guest=guest)
                active = self.db.active()
            version = active and active["version"]
            visible = {folder["id"] for folder in folders} if guest else None
            complete = not version or self.load(rows, version, budget, visible=visible)
            if visible is not None:
                # Keep whole folders for stable slots, then cap the visible documents.
                rows = [row for row in rows if row["folder_id"] in visible]
            rows = self.group(rows, books, version)
            self.positions(rows, version, complete)
            total = len(rows) - len(books)
            nodes = rows[: min(DOCUMENTS, total)]
            usable = []
            for row in nodes + rows[total:]:
                key = row["doc_id"]
                if version and self.vectors.get(key, (0, None))[1] is not None:
                    usable.append(key)
                if "book" in row:
                    continue
                if row["status"] not in ("ready", "deleted", "failed"):
                    row["status"] = "processing"
                row["ring"] = json.loads(row["ring"] or "[]")
                for field in ("revision", "content", "relative_path", "has_chunks"):
                    del row[field]
            known = [(i, self.vectors[i][0]) for i in usable]
            previous, links = self.links.get(guest, (None, None))
            if known != previous:
                pairs = alike([self.vectors[i][1] for i in usable])
                links = [[usable[a], usable[b], score] for a, b, score in pairs]
                self.links[guest] = known, links
            return {
                "folders": folders,
                "documents": nodes,
                "books": books,
                "total": total,
                "links": links,
                "links_complete": complete,
            }
