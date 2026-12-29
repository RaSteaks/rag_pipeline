"""Revision dependencies for approved knowledge, including transitive invalidation."""

import json
import time
from datetime import date

from .catalog import encode, uid
from .config import Problem


def stale(db, day=None):
    day = day or date.today().isoformat()
    # Missing roots are retained by ID. Cascading both ends of a link would
    # silently restore trust when an upstream document is purged.
    rows = db.rows(
        """WITH RECURSIVE affected(owner,cause) AS (
      SELECT l.owner,l.source FROM knowledge_links l
      LEFT JOIN documents d ON d.doc_id=l.source LEFT JOIN folders f ON d.folder_id=f.id
      LEFT JOIN source_profiles p ON p.doc_id=l.source
      WHERE d.status IS NOT 'ready' OR coalesce(f.enabled,0)=0 OR d.deleted_at IS NOT NULL
         OR l.content IS NOT d.content OR l.stamp IS NOT p.stamp
         OR json_extract(p.profile,'$.status')='retired'
         OR json_extract(p.profile,'$.effective_until')<?
         OR json_extract(p.profile,'$.effective_from')>?
         OR EXISTS(SELECT 1 FROM source_replacements r JOIN source_profiles n ON r.doc_id=n.doc_id JOIN documents nd ON nd.doc_id=n.doc_id
               WHERE r.supersedes=l.source AND r.doc_id<>l.owner AND n.content=nd.content AND nd.deleted_at IS NULL AND nd.status='ready'
               AND json_extract(n.profile,'$.status')='approved'
               AND coalesce(json_extract(n.profile,'$.effective_from'),'0001-01-01')<=?
               AND coalesce(json_extract(n.profile,'$.effective_until'),'9999-12-31')>=?)
      UNION
      SELECT l.owner,a.cause FROM knowledge_links l JOIN affected a ON a.owner=l.source
      ) SELECT owner,cause FROM affected""",
        (day, day, day, day),
    )
    return {r["owner"]: r["cause"] for r in rows}


def bind(conn, owner, dependencies):
    conn.execute("DELETE FROM knowledge_links WHERE owner=?", (owner,))
    for source in set(dependencies):
        cycle = conn.execute(
            """WITH RECURSIVE ancestors(id) AS (
            SELECT ? UNION SELECT l.source FROM knowledge_links l JOIN ancestors a ON a.id=l.owner)
            SELECT 1 FROM ancestors WHERE id=?""",
            (source, owner),
        ).fetchone()
        if cycle:
            raise Problem("知识依赖不能形成循环。", 409)
        row = conn.execute(
            """SELECT d.content,p.stamp FROM documents d JOIN folders f ON f.id=d.folder_id
            LEFT JOIN source_profiles p ON d.doc_id=p.doc_id WHERE d.doc_id=? AND d.status='ready'
            AND f.enabled AND d.deleted_at IS NULL""",
            (source,),
        ).fetchone()
        if not row:
            raise Problem("所依赖的原文不可用，请重新核对。", 409)
        conn.execute(
            "INSERT INTO knowledge_links(owner,source,content,stamp) VALUES(?,?,?,?)",
            (owner, source, row["content"], row["stamp"]),
        )


def memory_evidence(conn, folder, keys):
    if not keys:
        return {}
    # Never copy private material to a different folder via a memory proposal.
    rows = conn.execute(
        """SELECT c.chunk_id,d.doc_id,d.content,p.stamp FROM chunks c
        JOIN documents d ON d.doc_id=c.doc_id LEFT JOIN source_profiles p ON p.doc_id=d.doc_id
        WHERE c.chunk_id IN (SELECT value FROM json_each(?)) AND d.folder_id=? AND d.status='ready'
        AND c.version=coalesce((SELECT version FROM versions WHERE state='active'),'keyword')""",
        (encode(keys), folder),
    ).fetchall()
    if len(rows) != len(set(keys)):
        raise Problem("引用已失效或不属于目标文件夹。", 409)
    return {row["doc_id"]: [row["content"], row["stamp"]] for row in rows}


def publish_memory(conn, note, doc_id, content, profile):
    meta = note["metadata"]
    sources = memory_evidence(conn, note["folder_id"], meta.get("evidence_chunk_ids", []))
    if sources != meta.get("dependencies", {}):
        raise Problem("提案依据已改变，请重新提交。", 409)
    bind(conn, doc_id, sources)
    data = profile.model_dump(mode="json")
    stamp = uid()
    conn.execute(
        """INSERT INTO source_profiles(doc_id,content,stamp,profile,supersedes)
        VALUES(?,?,?,?,?)""",
        (doc_id, content, stamp, encode(data), profile.supersedes),
    )
    conn.executemany(
        "INSERT INTO memory_merges(doc_id,supersedes) VALUES(?,?)",
        [(doc_id, source) for source in set(meta.get("merge_from", []))],
    )
    conn.execute(
        "INSERT INTO source_history(doc_id,stamp,revision,profile,created_at) VALUES(?,?,?,?,?)",
        (doc_id, stamp, None, encode(data), time.time()),
    )


def changes(db, limit=50):
    with db.lock:
        affected = stale(db)
        invalid = [{"doc_id": k, "cause": v} for k, v in affected.items()]
        rows = db.rows(
            """SELECT c.*,d.title,x.delta FROM knowledge_changes c
            LEFT JOIN documents d ON d.doc_id=c.doc_id LEFT JOIN knowledge_diffs x ON x.change_id=c.id
            ORDER BY c.id DESC LIMIT ?""",
            (limit,),
        )
        for row in rows:
            if row["delta"]:
                row["delta"] = json.loads(row["delta"])
    return {"items": rows, "review": invalid[:limit], "total_review": len(invalid)}


def fact_values(conn, doc_id, version):
    """Keep the diff independent of chunk boundaries and duplicate repeated headers."""
    rows = conn.execute(
        """SELECT DISTINCT json_array(i.term, json_extract(i.data,'$.project'),
        json_extract(i.data,'$.subject'),json_extract(i.data,'$.polarity'),
        json_extract(i.data,'$.value'),json_extract(i.data,'$.unit'))
        FROM knowledge_items i JOIN chunks c ON c.chunk_id=i.chunk_id
        WHERE c.doc_id=? AND c.version=? AND i.kind='fact' ORDER BY 1 LIMIT 257""",
        (doc_id, version),
    )
    return {row[0] for row in rows}


def changed_values(conn, doc_id, version, before):
    after = fact_values(conn, doc_id, version)
    if before == after:
        return
    diff = {
        "added": [json.loads(item) for item in sorted(after - before)[:64]],
        "removed": [json.loads(item) for item in sorted(before - after)[:64]],
        "limited": max(len(before), len(after)) > 256
        or max(len(after - before), len(before - after)) > 64,
    }
    conn.execute(
        """INSERT INTO knowledge_diffs(change_id,delta)
        SELECT id,? FROM knowledge_changes WHERE doc_id=? AND kind='revision' ORDER BY id DESC LIMIT 1""",
        (encode(diff), doc_id),
    )
