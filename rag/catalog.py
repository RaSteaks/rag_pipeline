"""SQLite is the publication boundary for both lexical and vector search."""

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager

from . import labels
from .config import Problem
from .events import Changes

# A single large document can hold the WAL write lock throughout its cascade.
WRITE_TIMEOUT_SECONDS = 60

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS folders(
 id TEXT PRIMARY KEY,path TEXT UNIQUE,name TEXT,enabled INTEGER,recursive INTEGER,auto_index INTEGER,
 weight REAL,file_types TEXT,status TEXT DEFAULT 'ok',last_scan_at REAL,book_mode TEXT DEFAULT 'auto',
 guest_access INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS graph_topics(
 folder_id TEXT PRIMARY KEY REFERENCES folders ON DELETE CASCADE, members TEXT, topics TEXT);
CREATE TABLE IF NOT EXISTS books(
 book_id TEXT PRIMARY KEY,folder_id TEXT REFERENCES folders ON DELETE CASCADE,relative_path TEXT,
 source TEXT,title TEXT,auto_title TEXT,custom_title TEXT,layout TEXT,skipped INTEGER,
 added_at REAL,updated_at REAL,slot INTEGER,UNIQUE(folder_id,relative_path),UNIQUE(folder_id,slot));
CREATE TABLE IF NOT EXISTS documents(
 doc_id TEXT PRIMARY KEY,folder_id TEXT REFERENCES folders ON DELETE CASCADE,relative_path TEXT,
 title TEXT,format TEXT,added_at REAL,updated_at REAL,status TEXT,error TEXT,engine TEXT,pages INTEGER,
 deleted_at REAL,purge_at REAL,signature TEXT,changed INTEGER,content TEXT,cache TEXT,revision TEXT,
 slot INTEGER,ring TEXT,book_id TEXT REFERENCES books ON DELETE SET NULL,book_position INTEGER,
 prefix TEXT,retries INTEGER DEFAULT 0,
 retry_at REAL DEFAULT 0, UNIQUE(folder_id,relative_path));
CREATE TABLE IF NOT EXISTS sections(
 section_id TEXT PRIMARY KEY,doc_id TEXT REFERENCES documents ON DELETE CASCADE,position INTEGER,
 title TEXT,level INTEGER,parent_id TEXT,path TEXT,page_start INTEGER,page_end INTEGER,synthetic INTEGER,
 size INTEGER);
CREATE INDEX IF NOT EXISTS outline ON sections(doc_id,position);
CREATE TABLE IF NOT EXISTS blocks(
 block_id TEXT PRIMARY KEY,section_id TEXT REFERENCES sections ON DELETE CASCADE,
 position INTEGER,type TEXT,markdown TEXT,page INTEGER);
CREATE TABLE IF NOT EXISTS block_meta(
 block_id TEXT PRIMARY KEY REFERENCES blocks ON DELETE CASCADE,attributes TEXT);
CREATE INDEX IF NOT EXISTS ordered_blocks ON blocks(section_id,position);
CREATE TABLE IF NOT EXISTS versions(
 version TEXT PRIMARY KEY,state TEXT,model_name TEXT,dimension INTEGER,target_tokens INTEGER,
 created_at REAL,activated_at REAL,spec TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON versions(state) WHERE state='active';
CREATE TABLE IF NOT EXISTS chunks(
 chunk_id TEXT PRIMARY KEY,version TEXT,doc_id TEXT REFERENCES documents ON DELETE CASCADE,
 revision TEXT,section_id TEXT,block_ids TEXT,page_start INTEGER,position INTEGER,text TEXT,body TEXT,tokens INTEGER);
CREATE INDEX IF NOT EXISTS catalogue ON chunks(version,doc_id,revision);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS links ON chunks(section_id,version);
CREATE VIRTUAL TABLE IF NOT EXISTS keywords USING fts5(terms,tokenize="unicode61 tokenchars '._>-'");
CREATE TRIGGER IF NOT EXISTS remove_terms AFTER DELETE ON chunks BEGIN
 DELETE FROM keywords WHERE rowid=old.rowid; END;
CREATE TABLE IF NOT EXISTS jobs(
 job_id TEXT PRIMARY KEY,kind TEXT,title TEXT,state TEXT,stage TEXT,done INTEGER DEFAULT 0,total INTEGER,
 current TEXT,error TEXT,result TEXT,created_at REAL,started_at REAL,finished_at REAL,payload TEXT);
CREATE TABLE IF NOT EXISTS profiles(role TEXT PRIMARY KEY,spec TEXT,profile TEXT);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,query TEXT,count INTEGER,latency_ms REAL,created_at REAL);
CREATE TABLE IF NOT EXISTS sessions(digest TEXT PRIMARY KEY,expires REAL,account TEXT);
CREATE TABLE IF NOT EXISTS agent_tokens(
 id TEXT PRIMARY KEY,name TEXT NOT NULL,digest TEXT UNIQUE NOT NULL,permissions TEXT NOT NULL,
 revision TEXT NOT NULL,created_at REAL NOT NULL,limits TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS agent_folders(
 token_id TEXT REFERENCES agent_tokens ON DELETE CASCADE,
 folder_id TEXT REFERENCES folders ON DELETE CASCADE,PRIMARY KEY(token_id,folder_id));
CREATE INDEX IF NOT EXISTS folder_grants ON agent_folders(folder_id);
CREATE TABLE IF NOT EXISTS agent_memories(
 id TEXT PRIMARY KEY, agent_id TEXT REFERENCES agent_tokens ON DELETE CASCADE,
 folder_id TEXT REFERENCES folders ON DELETE CASCADE,title TEXT NOT NULL,content TEXT,
 fingerprint TEXT NOT NULL,state TEXT NOT NULL,created_at REAL,reviewed_at REAL,doc_id TEXT,
 UNIQUE(agent_id,folder_id,fingerprint));
CREATE INDEX IF NOT EXISTS memory_queue ON agent_memories(state,created_at);
CREATE TABLE IF NOT EXISTS agent_calls(
 call_id TEXT PRIMARY KEY,agent_id TEXT,name TEXT,task_id TEXT,operation TEXT,created_at REAL,
 status INTEGER,latency_ms INTEGER,response_bytes INTEGER,model_calls INTEGER,
 query_hash TEXT,repeated INTEGER,details TEXT);
CREATE INDEX IF NOT EXISTS agent_queries ON agent_calls(agent_id,query_hash,created_at);
CREATE TABLE IF NOT EXISTS knowledge_gaps(
 history_id INTEGER PRIMARY KEY REFERENCES history(id) ON DELETE CASCADE,kind TEXT,fields TEXT,resolved INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS knowledge_snapshots(
 id TEXT PRIMARY KEY,agent_id TEXT,revision TEXT,task_id TEXT,created_at REAL,request TEXT,packet TEXT,models TEXT);
CREATE INDEX IF NOT EXISTS task_snapshots ON knowledge_snapshots(task_id,created_at);
CREATE TABLE IF NOT EXISTS snapshot_sources(
 snapshot_id TEXT REFERENCES knowledge_snapshots ON DELETE CASCADE,
 doc_id TEXT, revision TEXT, stamp TEXT, effective TEXT, PRIMARY KEY(snapshot_id,doc_id));
CREATE INDEX IF NOT EXISTS affected_snapshots ON snapshot_sources(doc_id);
CREATE TABLE IF NOT EXISTS knowledge_decisions(
 id TEXT PRIMARY KEY,snapshot_id TEXT REFERENCES knowledge_snapshots ON DELETE CASCADE,
 created_at REAL,actor TEXT,model TEXT,outcome TEXT,conclusion TEXT);
CREATE TABLE IF NOT EXISTS knowledge_workspaces(
 id TEXT PRIMARY KEY,name TEXT,goal TEXT,folder_id TEXT REFERENCES folders ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS workspace_members(
 workspace_id TEXT REFERENCES knowledge_workspaces ON DELETE CASCADE,
 agent_id TEXT REFERENCES agent_tokens ON DELETE CASCADE,PRIMARY KEY(workspace_id,agent_id));
CREATE TABLE IF NOT EXISTS workspace_pins(
 workspace_id TEXT REFERENCES knowledge_workspaces ON DELETE CASCADE,
 chunk_id TEXT REFERENCES chunks ON DELETE CASCADE,state TEXT,created_at REAL,PRIMARY KEY(workspace_id,chunk_id));
CREATE INDEX IF NOT EXISTS pinned_chunk ON workspace_pins(chunk_id);
CREATE TABLE IF NOT EXISTS knowledge_links(
 owner TEXT REFERENCES documents ON DELETE CASCADE,source TEXT,content TEXT,stamp TEXT,PRIMARY KEY(owner,source));
CREATE INDEX IF NOT EXISTS source_dependents ON knowledge_links(source);
CREATE TABLE IF NOT EXISTS knowledge_changes(
 id INTEGER PRIMARY KEY,doc_id TEXT,kind TEXT,previous TEXT,current TEXT,created_at REAL);
CREATE TABLE IF NOT EXISTS knowledge_diffs(
 change_id INTEGER PRIMARY KEY REFERENCES knowledge_changes(id) ON DELETE CASCADE,delta TEXT);
CREATE TABLE IF NOT EXISTS source_profiles(
 doc_id TEXT PRIMARY KEY REFERENCES documents ON DELETE CASCADE,content TEXT,stamp TEXT NOT NULL,
 profile TEXT NOT NULL,supersedes TEXT);
CREATE INDEX IF NOT EXISTS source_replaced ON source_profiles(supersedes);
CREATE TABLE IF NOT EXISTS memory_merges(
 doc_id TEXT REFERENCES source_profiles ON DELETE CASCADE, supersedes TEXT,
 PRIMARY KEY(doc_id,supersedes));
CREATE INDEX IF NOT EXISTS merged_memory ON memory_merges(supersedes);
CREATE VIEW IF NOT EXISTS source_replacements AS
 SELECT doc_id,supersedes FROM source_profiles WHERE supersedes IS NOT NULL
 UNION ALL SELECT doc_id,supersedes FROM memory_merges;
CREATE TABLE IF NOT EXISTS source_history(
 doc_id TEXT REFERENCES documents ON DELETE CASCADE,stamp TEXT PRIMARY KEY,revision TEXT,profile TEXT,created_at REAL);
CREATE INDEX IF NOT EXISTS source_edits ON source_history(doc_id,created_at);
CREATE TABLE IF NOT EXISTS knowledge_pending(
 chunk_id TEXT PRIMARY KEY REFERENCES chunks ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS knowledge_items(
 chunk_id TEXT REFERENCES chunks ON DELETE CASCADE,kind TEXT,term TEXT,data TEXT);
CREATE INDEX IF NOT EXISTS knowledge_chunk ON knowledge_items(chunk_id,kind);
CREATE INDEX IF NOT EXISTS knowledge_term ON knowledge_items(kind,term,chunk_id);
CREATE TABLE IF NOT EXISTS uploads(
 upload_id TEXT PRIMARY KEY,name TEXT,size INTEGER,content TEXT,created_at REAL);
CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY,ts REAL,level TEXT,logger TEXT,message TEXT);
"""


def uid():
    return uuid.uuid4().hex


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def section_ring(outline):
    """Fold body lengths up the preorder tree, preserving source order for the reader."""
    by_id = {s["section_id"]: s for s in outline}
    for s in reversed(outline):
        if s["parent_id"]:
            by_id[s["parent_id"]]["size"] += s["size"]
    roots = [s for s in outline if not s["parent_id"]]
    if len(roots) == 1:
        roots = [s for s in outline if s["parent_id"] == roots[0]["section_id"]]
    return [s["size"] for s in roots] if 2 <= len(roots) <= 24 else []


class Catalog:
    def __init__(self, data):
        self.lock = threading.RLock()
        self.path = data / "catalog.sqlite"
        self.conn = sqlite3.connect(self.path, timeout=WRITE_TIMEOUT_SECONDS, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        upgrade = not self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_pending'"
        ).fetchone()
        self.conn.executescript(SCHEMA)
        if upgrade:
            self.conn.execute("""INSERT OR IGNORE INTO knowledge_pending
              SELECT c.chunk_id FROM chunks c WHERE NOT EXISTS(SELECT 1 FROM knowledge_items i
              WHERE i.chunk_id=c.chunk_id AND i.kind='chunk')""")
        # CREATE TABLE IF NOT EXISTS leaves the tables of an earlier build as they were.
        if not any(
            row["name"] == "limits" for row in self.conn.execute("PRAGMA table_info(agent_tokens)")
        ):
            self.conn.execute("ALTER TABLE agent_tokens ADD COLUMN limits TEXT NOT NULL DEFAULT '{}'")
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(folders)")}
        if "book_mode" not in columns:
            self.conn.execute("ALTER TABLE folders ADD COLUMN book_mode TEXT DEFAULT 'auto'")
        if "guest_access" not in columns:
            self.conn.execute("ALTER TABLE folders ADD COLUMN guest_access INTEGER NOT NULL DEFAULT 0")
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(documents)")}
        for name, kind in (
            ("changed", "INTEGER"),
            ("content", "TEXT"),
            ("slot", "INTEGER"),
            ("ring", "TEXT"),
            ("book_id", "TEXT REFERENCES books ON DELETE SET NULL"),
            ("book_position", "INTEGER"),
            ("prefix", "TEXT"),
        ):
            if name not in columns:
                self.conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {kind}")
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS places ON documents(folder_id,slot)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS chapters ON documents(book_id,book_position)")
        if not any(row["name"] == "size" for row in self.conn.execute("PRAGMA table_info(sections)")):
            self.conn.execute("ALTER TABLE sections ADD COLUMN size INTEGER")
        if {"relative_path", "title"} <= columns:
            labels.install(self.conn)
        if not any(
            row["name"] == "metadata" for row in self.conn.execute("PRAGMA table_info(agent_memories)")
        ):
            self.conn.execute(
                "ALTER TABLE agent_memories ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'"
            )
        if not any(
            row["name"] == "effective"
            for row in self.conn.execute("PRAGMA table_info(snapshot_sources)")
        ):
            # Read the original judgement once on upgrade. Change feeds should
            # never need to parse hundreds of archived full-text packets.
            self.conn.executescript("""
                BEGIN;
                ALTER TABLE snapshot_sources ADD COLUMN effective TEXT;
                UPDATE snapshot_sources SET effective=json_extract(e.value,'$.source.effective')
                FROM knowledge_snapshots a, json_each(a.packet,'$.evidence') e
                WHERE snapshot_id=a.id AND doc_id=json_extract(e.value,'$.doc_id');
                COMMIT;
            """)
        self.knowledge_changed = Changes()
        self.conn.create_function("rag_knowledge_changed", 0, self.knowledge_changed.notify)
        self.conn.executescript("""
        CREATE TEMP TRIGGER source_revision AFTER UPDATE OF revision,deleted_at,folder_id ON documents
        WHEN OLD.revision IS NOT NULL AND (OLD.revision IS NOT NEW.revision OR OLD.deleted_at IS NOT NEW.deleted_at
             OR OLD.folder_id IS NOT NEW.folder_id)
        BEGIN
          INSERT INTO knowledge_changes(doc_id,kind,previous,current,created_at)
          VALUES(NEW.doc_id,CASE WHEN NEW.deleted_at IS NOT NULL OR NEW.folder_id IS NULL THEN 'removed'
                    ELSE 'revision' END,OLD.revision,NEW.revision,strftime('%s','now'));
        END;
        CREATE TEMP TRIGGER source_review AFTER INSERT ON source_history BEGIN
          INSERT INTO knowledge_changes(doc_id,kind,current,created_at)
          VALUES(NEW.doc_id,'profile',NEW.stamp,NEW.created_at);
        END;
        CREATE TEMP TRIGGER knowledge_notification AFTER INSERT ON knowledge_changes BEGIN
          DELETE FROM knowledge_changes WHERE id <= NEW.id-5000;
          SELECT rag_knowledge_changed();
        END;
        """)
        self.jobs_changed = Changes()
        self.conn.create_function("rag_jobs_changed", 0, self.jobs_changed.notify)
        # Observers read under db.lock, after the publishing transaction completes.
        for event in ("INSERT", "UPDATE", "DELETE"):
            self.conn.execute(
                f"CREATE TEMP TRIGGER jobs_{event} AFTER {event} ON jobs BEGIN SELECT rag_jobs_changed(); END"
            )
        self.search_generation = 0
        # The scheduler also caches complete decisions. A failed reparse can
        # change trust while leaving the last published chunks intact.
        # The background cleanup writer only sees already detached documents.
        self.conn.create_function("rag_changed", 0, self.search_changed)
        self.conn.executescript("""
        CREATE TEMP TRIGGER source_readiness AFTER UPDATE OF status ON documents
        WHEN (OLD.status IS 'ready') <> (NEW.status IS 'ready')
        BEGIN
          SELECT rag_changed();
          SELECT rag_knowledge_changed();
        END;
        CREATE TEMP TRIGGER source_visibility AFTER UPDATE OF enabled ON folders
        WHEN OLD.enabled IS NOT NEW.enabled BEGIN SELECT rag_knowledge_changed(); END;
        """)
        for table, events in (
            ("chunks", ("INSERT", "DELETE", "UPDATE OF revision")),
            ("documents", ("UPDATE OF folder_id,title,relative_path,book_id,deleted_at,purge_at",)),
            ("versions", ("INSERT", "DELETE", "UPDATE OF state")),
            ("source_profiles", ("INSERT", "UPDATE", "DELETE")),
            ("workspace_members", ("INSERT", "DELETE")),
            ("workspace_pins", ("INSERT", "UPDATE", "DELETE")),
            ("books", ("UPDATE OF title",)),
            ("folders", ("INSERT", "DELETE", "UPDATE OF enabled,guest_access,name,weight")),
        ):
            for event in events:
                name = f"changed_{table}_{event.split()[0]}"
                self.conn.execute(
                    f"CREATE TEMP TRIGGER {name} AFTER {event} ON {table} BEGIN SELECT rag_changed(); END"
                )
        # NULL is also the restart marker if a migration is interrupted midway.
        for doc in self.rows("SELECT doc_id FROM documents WHERE ring IS NULL"):
            outline = self.rows(
                """SELECT s.section_id,s.parent_id,coalesce((SELECT sum(length(b.markdown))
                   FROM blocks b WHERE b.section_id=s.section_id AND b.type<>'heading'),0) size
                   FROM sections s WHERE doc_id=? ORDER BY position""",
                (doc["doc_id"],),
            )
            ring = section_ring(outline)
            with self.transaction() as db:
                db.executemany("UPDATE sections SET size=:size WHERE section_id=:section_id", outline)
                db.execute("UPDATE documents SET ring=? WHERE doc_id=?", (encode(ring), doc["doc_id"]))
        self.write(
            "UPDATE jobs SET state='cancelled',finished_at=?,error='服务已重启，请重试任务。' WHERE state IN ('queued','running')",
            (time.time(),),
        )
        self.write("UPDATE versions SET state='failed' WHERE state='building'")
        self.write(
            "UPDATE documents SET status='queued' WHERE status IN ('parsing','chunking','embedding')"
        )
        # Interrupted retries must stay actionable even with automatic scans disabled.
        if {"retries", "error"} <= columns:
            self.write(
                """UPDATE documents SET status='failed',error='服务已重启，请重试文件。'
                   WHERE status='queued' AND retries>0"""
            )
        self.write("UPDATE folders SET status='ok' WHERE status='scanning'")

    def search_changed(self):
        # A rolled-back write can cause a harmless cache miss, never a stale hit.
        self.search_generation += 1

    @contextmanager
    def transaction(self):
        # Never hold this lock across model calls, parsing, or Chroma operations.
        with self.lock, self.conn:
            yield self.conn

    @contextmanager
    def cleanup_writer(self):
        # Detached rows are already invisible. A separate WAL writer lets readers
        # keep using the shared connection during cascades and checkpoints.
        with closing(sqlite3.connect(self.path, timeout=WRITE_TIMEOUT_SECONDS)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def write(self, sql, args=()):
        with self.transaction() as db:
            return db.execute(sql, args).rowcount

    def rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args)]

    def one(self, sql, args=(), required=False):
        with self.lock:
            row = self.conn.execute(sql, args).fetchone()
            if row is None and required:
                raise Problem("找不到该记录，请刷新后重试。", 404)
            return dict(row) if row else None

    def count(self, table, where="1", args=()):
        return self.one(f"SELECT count(*) n FROM {table} WHERE {where}", args)["n"]

    def active(self):
        return self.one("SELECT * FROM versions WHERE state='active'")

    def version(self):
        active = self.active()
        return active["version"] if active else "keyword"

    def log(self, message, level="INFO"):
        with self.transaction() as db:
            db.execute(
                "INSERT INTO logs(ts,level,logger,message) VALUES(?,?,'rag',?)",
                (time.time(), level, message),
            )
            db.execute("DELETE FROM logs WHERE id <= (SELECT max(id)-2000 FROM logs)")

    def log_background(self, message, level="INFO"):
        # A full disk can prevent both a background operation and its error log.
        # Keep the worker alive and report the failure through the process logger.
        try:
            self.log(message, level)
        except sqlite3.Error:
            logging.getLogger(__name__).warning("无法写入数据库日志。%s", message)

    def close(self):
        with self.lock:
            self.conn.close()
