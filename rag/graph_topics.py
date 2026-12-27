"""Stable, folder-local regions of the library spiral."""

import json

from .catalog import encode, uid
from .graph_terms import names

ALIKE = 0.2
# The usual nearest-neighbour spacing on this spiral is about 1.7. Allow a
# second ring of neighbours across small gaps, never a shortcut across the disc.
REACH = 3.6


def spiral(slots):
    import numpy as np

    return np.sqrt(slots + 4) * np.exp(2.399963j * slots)


def centered(vectors):
    """Remove the direction shared by nearly all embeddings before comparing them."""
    import numpy as np

    m = np.stack(vectors).astype("float32", copy=False)
    m -= m.mean(0)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-4)


def regions(ids, points, matrix):
    """Merge strongest local neighbours first, checking both regions at every join."""
    import numpy as np

    edges = []
    for i, point in enumerate(points):
        near = np.flatnonzero(abs(points[i + 1 :] - point) <= REACH) + i + 1
        scores = matrix[near] @ matrix[i]
        for j in np.flatnonzero(scores >= ALIKE):
            edges.append((-float(scores[j]), i, int(near[j])))
    owner = list(range(len(ids)))
    groups = {i: [i] for i in owner}
    means = matrix.copy()
    for _, i, j in sorted(edges):
        a, b = owner[i], owner[j]
        # A single ambiguous paper should not bridge two unrelated regions.
        if a == b or means[a] @ means[b] < ALIKE:
            continue
        if len(groups[a]) < len(groups[b]):
            a, b = b, a
        left, right = groups[a], groups.pop(b)
        means[a] = (means[a] * len(left) + means[b] * len(right)) / (len(left) + len(right))
        left.extend(right)
        for k in right:
            owner[k] = a
    for group in sorted(groups.values(), key=len, reverse=True):
        if len(group) >= 4:
            yield [ids[i] for i in sorted(group)]


def update(db, folder, title, slots, vectors, terms, vocabulary):
    """Persist the unassigned set too, so a sparse layout survives a restart unchanged."""
    import numpy as np

    ids = sorted(slots, key=slots.get)
    row = db.one("SELECT members,topics FROM graph_topics WHERE folder_id=?", (folder,))
    previous = set(json.loads(row["members"])) if row else set()
    topics = json.loads(row["topics"]) if row else []
    if previous != slots.keys():
        points = spiral(np.array([slots[i] for i in ids]))
        matrix = centered([vectors[i] for i in ids])
        indices = {key: i for i, key in enumerate(ids)}
        for topic in topics:
            topic["doc_ids"] = [i for i in topic["doc_ids"] if i in slots]
        rebuild = not row or any(len(t["doc_ids"]) < 3 for t in topics)
        if not rebuild:
            for i, key in enumerate(ids):
                if key in previous:
                    continue
                best = ALIKE
                target = None
                for topic in topics:
                    members = [indices[k] for k in topic["doc_ids"]]
                    if min(abs(points[members] - points[i])) > REACH:
                        continue
                    score = matrix[members].mean(0) @ matrix[i]
                    if score >= best:
                        best = score
                        target = topic
                if target:
                    target["doc_ids"].append(key)
            assigned = sum(len(t["doc_ids"]) for t in topics)
            rebuild = (len(ids) - assigned) * 4 > len(ids)
        if rebuild:
            topics = []
            groups = regions(ids, points, matrix)
            for name, members in names(groups, ids, terms, vocabulary, title):
                topics.append(
                    {"topic_id": uid(), "folder_id": folder, "name": name, "doc_ids": members}
                )
                if len(topics) == 8:
                    break
        # A folder can be detached while this snapshot is being computed.
        db.write(
            """INSERT INTO graph_topics(folder_id,members,topics)
               SELECT id,?,? FROM folders WHERE id=? ON CONFLICT(folder_id) DO UPDATE SET
               members=excluded.members,topics=excluded.topics""",
            (encode(ids), encode(topics), folder),
        )
    # Retain a three-member region for incremental joins without displaying it.
    return [t for t in topics if len(t["doc_ids"]) >= 4]
