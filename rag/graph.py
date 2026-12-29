"""Persistent spiral positions and content links for the library home page."""

import json
import math
import threading
import time
from collections import defaultdict

from . import book_views, graph_terms, graph_topics, native
from .access import Reader
from .config import Problem
from .graph_topics import ALIKE, centered, spiral

DOCUMENTS = 2000
SAMPLES = 48
SAMPLE_DOCUMENTS = 128
VECTOR_BATCH = 192
NEIGHBOURS = 3
TERM_BATCH = 24
MAX_LAYOUT_SCORES = 4_000_000  # 16 MB of float32 similarities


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
        rows = np.arange(len(scores))
        scores[rows, rows + start] = -1
        # Three batched maxima avoid an index array for every row. The first
        # column wins ties, keeping duplicate vectors deterministic.
        for _ in range(NEIGHBOURS):
            nearest = scores.argmax(axis=1)
            values = scores[rows, nearest]
            scores[rows, nearest] = -1
            for offset in np.flatnonzero(values >= ALIKE).tolist():
                i, j = start + offset, int(nearest[offset])
                candidates[min(i, j), max(i, j)] = float(values[offset])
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
    xy = spiral(points)
    vacant = np.full(len(xy), False)
    vacant[free] = True
    assigned = [None] * len(pending) + [slots[i] for i in existing]
    for i, parent in attachments(m, len(pending)):
        if parent >= 0:
            distances = np.abs(xy - xy[assigned[parent]])
            distances[~vacant] = np.inf
            slot = int(distances.argmin())
        else:
            slot = int(vacant.argmax())
        assigned[i] = slot
        vacant[slot] = False
    return dict(zip(pending, assigned)) | dict(zip(blank, np.flatnonzero(vacant).tolist()))


def duplicate_vectors(m, count):
    """Keep all new documents as targets but only one anchor per identical vector."""
    import numpy as np

    copies = {}
    redundant = set()
    seen = {}
    # Usually all first coordinates differ. Hash only possible duplicates and
    # compare the actual rows before sharing scores, without copying the matrix.
    _, groups, sizes = np.unique(m[:, 0], return_inverse=True, return_counts=True)
    for i in np.flatnonzero(sizes[groups] > 1).tolist():
        key = hash(m[i].tobytes())
        first = seen.setdefault(key, i)
        if i == first or not np.array_equal(m[first], m[i]):
            continue
        if i < count:
            copies[i] = first
        if first < count <= i:
            # A fixed document is available before any of the new ones.
            redundant.add(first)
            seen[key] = i
        else:
            redundant.add(i)
    return copies, redundant


def attachments(m, count):
    """The first count rows are new, the remaining rows already have fixed slots."""
    import numpy as np

    copies, redundant = duplicate_vectors(m, count)
    # One BLAS call replaces a matrix-vector product per new document. Limit
    # the float32 scratch matrix to 16 MB even for an uncapped folder rebuild.
    pending = m[:count]
    matrix = pending @ m.T if count * len(m) <= MAX_LAYOUT_SCORES else None
    if matrix is not None:
        # GEMM and GEMV may round equal dot products differently. Use the same
        # target scores for each copy and never replace an identical anchor.
        for copy, first in copies.items():
            matrix[:, copy] = matrix[:, first]
            matrix[copy, count:] = matrix[first, count:]
        for i in redundant:
            if i < count:
                matrix[i, :count] = -1
            else:
                matrix[:, i] = -1
        if native.core:
            return native.core.attachments(matrix, ALIKE)
    best = np.full(count, -1.0)
    near = np.zeros(count, dtype=int)
    for start in range(count, len(m), 128):
        if matrix is not None:
            scores = matrix[:, start : start + 128]
        else:
            scores = pending @ m[start : start + 128].T
            for i in range(start, start + scores.shape[1]):
                if i in redundant:
                    scores[:, i - start] = -1
        closest = scores.argmax(axis=1)
        score = scores.max(axis=1)
        improved = score > best
        near[improved] = closest[improved] + start
        best[improved] = score[improved]
    if copies and matrix is None:
        targets, originals = list(copies), list(copies.values())
        best[targets] = best[originals]
        near[targets] = near[originals]
    # For large folders reuse one BLAS output vector for every new edge.
    row = np.empty(count, dtype=pending.dtype) if matrix is None else None
    order = []
    for step in range(count):
        i = int(best.argmax())
        if best[i] >= ALIKE:
            order.append((i, int(near[i])))
        else:
            i = int(np.argmax(best > -np.inf))
            order.append((i, -1))
        if step + 1 == count:
            break
        best[i] = -np.inf
        if i in redundant:
            continue
        scores = matrix[i, :count] if matrix is not None else np.matmul(pending, m[i], out=row)
        if copies and matrix is None:
            scores[targets] = scores[originals]
        improved = (best != -np.inf) & (scores > best)
        near[improved] = i
        best[improved] = scores[improved]
    return order


class Graph:
    def __init__(self, db, index):
        self.db = db
        self.index = index
        self.lock = threading.Lock()
        self.vectors = {}
        self.links = {}
        self.layout_lock = threading.Lock()
        self.details = {}
        self.terms = {}
        self.vocabulary = None

    def nodes(self, all_folders=False):
        return self.db.rows(
            """SELECT d.doc_id,d.title,d.format,d.pages,d.status,d.purge_at,d.folder_id,d.added_at,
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

    def group(self, rows, books, cache):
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
            if cache is not None and all(i in cache for i in ids):
                vectors = [cache[i][1] for i in ids if cache[i][1] is not None]
                mean = None
                if vectors:
                    import numpy as np

                    mean = np.mean(vectors, axis=0)
                    mean /= max(float(np.linalg.norm(mean)), 1e-9)
                cache[key] = (tuple((i, cache[i][0]) for i in ids), mean)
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

    def positions(self, rows, cache, complete, reset=False):
        groups = defaultdict(list)
        for row in rows:
            if reset and row["status"] in ("ready", "deleted"):
                row["slot"] = None
            groups[row["folder_id"]].append(row)
        changes = []
        for group in groups.values():
            usable = {}
            if cache is not None:
                usable = {
                    d["doc_id"]: cache[d["doc_id"]][1]
                    for d in group
                    if cache.get(d["doc_id"], (0, None))[1] is not None
                }
            # Do not let the timing of successive cold-cache requests decide the first arrangement.
            if not complete and any(d["revision"] and d["doc_id"] not in cache for d in group):
                continue
            eligible = [
                d
                for d in group
                if d["slot"] is not None
                or (d["status"] in ("ready", "deleted") and (cache is None or d["doc_id"] in cache))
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
        if changes or reset:
            with self.db.transaction() as db:
                if reset:
                    # Rebuild regions from the new slots on the next budgeted snapshot.
                    db.execute("DELETE FROM graph_topics")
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
        with self.layout_lock, self.lock:
            with self.db.lock:
                rows = self.nodes(all_folders=True)
                books = book_views.summaries(self.db, manager=True, pages=True)
                active = self.db.active()
            version = active and active["version"]
            if version:
                self.load(rows, version, math.inf)
                if any(d["revision"] and d["doc_id"] not in self.vectors for d in rows):
                    raise Problem("文档向量尚不可用，请稍后再重新安排。", 503)
            cache = self.vectors if version else None
            nodes = self.group(rows, books, cache)
            count = self.positions(nodes, cache, True, reset=True)
            self.details.clear()
            return {"documents": count}

    def annotate(self, sources, nodes, folders, version, vectors, links, ready, deadline):
        """Do the text work in small batches outside both graph and catalogue locks."""
        aliases = self.index.settings.cfg.retrieval.aliases
        if self.vocabulary is None or self.vocabulary.aliases != aliases:
            self.vocabulary = graph_terms.Vocabulary(aliases)
            self.terms.clear()
        pending = [
            (key, revision)
            for key, revision, title, owner in sources
            if owner in vectors and (version, revision, title) != self.terms.get(key, (None,))[0]
        ]
        for start in range(0, len(pending), TERM_BATCH):
            if time.monotonic() > deadline:
                return
            batch = pending[start : start + TERM_BATCH]
            found = graph_terms.read_terms(self.db, version, batch, self.vocabulary)
            for key, revision in batch:
                if key not in found:
                    # Publication overtook this snapshot. Retry with the new revisions.
                    return
                self.terms[key] = ((version, revision, found[key][0]), found[key][1])

        words = {key: {} for key in vectors}
        for key, _, _, owner in sources:
            if owner not in words:
                continue
            if owner == key:
                words[key] = self.terms[key][1]
                continue
            for term, rank in self.terms[key][1].items():
                words[owner][term] = max(words[owner].get(term, 0), rank)
        groups = defaultdict(dict)
        for node in nodes:
            key = node["doc_id"]
            if "book" in node:
                self.vocabulary.collect(words[key], node["book"]["title"], graph_terms.TITLE)
            if node["slot"] is not None:
                groups[node["folder_id"]][key] = node["slot"]
        topics = []
        if ready:
            for folder, slots in groups.items():
                if len(slots) >= 12:
                    topics.extend(
                        graph_topics.update(
                            self.db, folder, folders[folder], slots, vectors, words, self.vocabulary
                        )
                    )
        return graph_terms.explain(links, words, self.vocabulary), topics

    def snapshot(self, budget=1.0, *, guest=False):
        # Let simultaneous opens share a quick first layout. During a large
        # placement or extraction, other readers get the saved slots and poll.
        worker = self.layout_lock.acquire(timeout=0.025)
        try:
            return self._snapshot(budget, guest, worker)
        finally:
            if worker:
                self.layout_lock.release()

    def _snapshot(self, budget, guest, worker):
        deadline = time.monotonic() + budget
        with self.db.lock:
            rows = self.nodes()
            reader = Reader(guest=guest)
            books = book_views.summaries(self.db, pages=True, reader=reader)
            folders = book_views.folders(self.db, books, reader=reader)
            active = self.db.active()
        version = active and active["version"]
        visible = {folder["id"] for folder in folders} if guest else None
        cache = None
        complete = worker
        if worker and version:
            # Suggestions also read the vector cache. Snapshot the references
            # here so placement and all pairwise work can run without its lock.
            with self.lock:
                complete = self.load(rows, version, min(budget, 0.2), visible=visible)
                cache = self.vectors.copy()
        if visible is not None:
            # Keep whole folders for stable slots, then cap the visible documents.
            rows = [row for row in rows if row["folder_id"] in visible]
        sources = [
            (d["doc_id"], d["revision"], d["title"], d["book_id"] or d["doc_id"])
            for d in rows
            if d["revision"]
        ]
        rows = self.group(rows, books, cache)
        if worker:
            self.positions(rows, cache, complete)
        total = len(rows) - len(books)
        nodes = rows[: min(DOCUMENTS, total)]
        for row in nodes:
            if row["status"] not in ("ready", "deleted", "failed"):
                row["status"] = "processing"
            row["ring"] = json.loads(row["ring"] or "[]")
            for field in ("revision", "content", "relative_path", "has_chunks"):
                del row[field]
        result = {
            "folders": folders,
            "documents": nodes,
            "books": books,
            "total": total,
            "links": [],
            "topics": [],
            "links_complete": complete,
        }
        if not cache:
            return result
        usable = [d for d in nodes + rows[total:] if cache.get(d["doc_id"], (0, None))[1] is not None]
        keys = [d["doc_id"] for d in usable]
        if not keys:
            return result
        known = [(i, cache[i][0]) for i in keys]
        previous, links = self.links.get(guest, (None, None))
        if known != previous:
            pairs = alike([cache[i][1] for i in keys])
            links = [(keys[a], keys[b], score) for a, b, score in pairs]
            self.links[guest] = known, links
        # Missing Chroma samples can end a read without exhausting its budget.
        # Do not replace saved regions with a partial set during repair.
        ready = all(key in cache for key, *_ in sources)
        titles = {f["id"]: f["name"] for f in folders}
        layout = [(d["folder_id"], d["slot"]) for d in usable]
        stamp = (
            known,
            sources,
            layout,
            titles,
            [b["title"] for b in books],
            ready,
            self.index.settings.cfg.retrieval.aliases,
        )
        if complete and guest in self.details and self.details[guest][0] == stamp:
            _, result["links"], result["topics"] = self.details[guest]
            return result
        if complete:
            vectors = {i: cache[i][1] for i in keys}
            self.terms = {i: value for i, value in self.terms.items() if i in cache}
            details = self.annotate(sources, usable, titles, version, vectors, links, ready, deadline)
            if details is not None:
                result["links"], result["topics"] = details
                self.details[guest] = (stamp, *details)
                return result
        result["links"] = [[*link, []] for link in links]
        result["links_complete"] = False
        return result
