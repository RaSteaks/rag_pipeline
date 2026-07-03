"""SQLite-backed search history store for the RAG Pipeline.

Persists every /search invocation (query, params, results, latency, errors)
in a single portable SQLite database file. Uses WAL mode so concurrent
reads do not block the writer. Writes are offloaded to a background worker
thread so the /search request path is never blocked by history recording.
All public methods degrade gracefully to no-ops when the database is
unavailable, so the search path never fails because of history recording.
"""
import datetime
import json
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from logger import setup_logger

log = setup_logger("rag")


class HistoryStore:
    """Thread-safe SQLite store for /search call history."""

    def __init__(self, db_path: str | Path):
        self._db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._enabled = False
        self._write_queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._writer_stop = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        try:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS search_history (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at    REAL NOT NULL,
                    query         TEXT NOT NULL,
                    top_k         INTEGER,
                    debug         INTEGER DEFAULT 0,
                    latency_ms    REAL,
                    status        TEXT NOT NULL,
                    result_count  INTEGER DEFAULT 0,
                    username      TEXT,
                    client_ip     TEXT,
                    payload_json  TEXT,
                    error_message TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_search_history_created_at "
                "ON search_history(created_at DESC)"
            )
            conn.commit()
            self._conn = conn
            self._enabled = True
            self._writer_thread = threading.Thread(
                target=self._writer_loop, name="history-writer", daemon=True
            )
            self._writer_thread.start()
            log.info(f"Search history store ready at {self._db_path}")
        except Exception as e:
            log.warning(f"History store disabled: {e}")
            self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _writer_loop(self):
        """Background writer: drain the queue and persist rows off the request path."""
        while True:
            item = self._write_queue.get()
            if item is None:
                self._write_queue.task_done()
                return
            try:
                with self._lock:
                    if self._conn is None:
                        continue
                    self._conn.execute(
                        """
                        INSERT INTO search_history
                            (created_at, query, top_k, debug, latency_ms,
                             status, result_count, username, client_ip,
                             payload_json, error_message)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        item,
                    )
                    self._conn.commit()
            except Exception as e:
                log.warning(f"Failed to record search history: {e}")
            finally:
                self._write_queue.task_done()

    def close(self):
        # Signal the writer to stop and drain pending writes.
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_stop.set()
            self._write_queue.put(None)
            self._write_queue.join()
            self._writer_thread.join(timeout=5)
            self._writer_thread = None
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self._enabled = False

    def record(
        self,
        query: str,
        top_k: Optional[int],
        debug: bool,
        latency_ms: Optional[float],
        status: str,
        result_count: int,
        username: Optional[str],
        client_ip: Optional[str],
        payload: Optional[Any] = None,
        error_message: Optional[str] = None,
    ) -> Optional[int]:
        """Enqueue one history row for asynchronous insertion.

        Returns None (the row id is not available synchronously); callers
        that need it should not rely on the return value. Never blocks the
        caller and never raises.
        """
        if not self._enabled or self._conn is None or self._writer_stop.is_set():
            return None
        payload_text = None
        if payload is not None:
            try:
                payload_text = json.dumps(payload, ensure_ascii=False)
            except Exception:
                payload_text = None
        row = (
            time.time(),
            query,
            top_k,
            1 if debug else 0,
            latency_ms,
            status,
            result_count,
            username,
            client_ip,
            payload_text,
            error_message,
        )
        try:
            self._write_queue.put(row)
        except Exception as e:
            log.warning(f"Failed to enqueue search history: {e}")
        return None

    def _drain_writes(self):
        """Wait for queued writes to finish before destructive operations."""
        if not self._enabled or self._conn is None:
            return
        if self._writer_thread is None or not self._writer_thread.is_alive():
            return
        if threading.current_thread() is self._writer_thread:
            return
        try:
            self._write_queue.join()
        except Exception as e:
            log.warning(f"Failed to drain search history writes: {e}")

    def _row_to_summary(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "query": row["query"],
            "top_k": row["top_k"],
            "debug": bool(row["debug"]),
            "latency_ms": row["latency_ms"],
            "status": row["status"],
            "result_count": row["result_count"],
            "username": row["username"],
            "client_ip": row["client_ip"],
        }

    def list_records(
        self,
        limit: int = 20,
        offset: int = 0,
        keyword: Optional[str] = None,
    ) -> dict:
        """Return {total, items} where items are lightweight summaries."""
        if not self._enabled or self._conn is None:
            return {"total": 0, "items": []}
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        where = ""
        params: list[Any] = []
        if keyword:
            escaped = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where = "WHERE query LIKE ? ESCAPE '\\'"
            params.append(f"%{escaped}%")
        try:
            with self._lock:
                cur = self._conn.execute(
                    f"SELECT COUNT(*) FROM search_history {where}", params
                )
                total = cur.fetchone()[0]
                cur = self._conn.execute(
                    f"""
                    SELECT id, created_at, query, top_k, debug, latency_ms,
                           status, result_count, username, client_ip
                    FROM search_history
                    {where}
                    ORDER BY created_at DESC, id DESC
                    LIMIT ? OFFSET ?
                    """,
                    [*params, limit, offset],
                )
                rows = cur.fetchall()
            items = [self._row_to_summary(r) for r in rows]
            return {"total": total, "items": items}
        except Exception as e:
            log.warning(f"Failed to list search history: {e}")
            return {"total": 0, "items": []}

    def get(self, record_id: int) -> Optional[dict]:
        """Return a full record including parsed payload, or None if not found."""
        if not self._enabled or self._conn is None:
            return None
        try:
            with self._lock:
                cur = self._conn.execute(
                    """
                    SELECT id, created_at, query, top_k, debug, latency_ms,
                           status, result_count, username, client_ip,
                           payload_json, error_message
                    FROM search_history WHERE id = ?
                    """,
                    (int(record_id),),
                )
                row = cur.fetchone()
            if row is None:
                return None
            payload = None
            if row["payload_json"]:
                try:
                    payload = json.loads(row["payload_json"])
                except Exception:
                    payload = None
            created_at = row["created_at"]
            return {
                "id": row["id"],
                "created_at": created_at,
                "created_at_iso": _iso_from_ts(created_at),
                "query": row["query"],
                "top_k": row["top_k"],
                "debug": bool(row["debug"]),
                "latency_ms": row["latency_ms"],
                "status": row["status"],
                "result_count": row["result_count"],
                "username": row["username"],
                "client_ip": row["client_ip"],
                "payload": payload,
                "error_message": row["error_message"],
            }
        except Exception as e:
            log.warning(f"Failed to get search history {record_id}: {e}")
            return None

    def delete(self, record_id: int) -> bool:
        if not self._enabled or self._conn is None:
            return False
        self._drain_writes()
        try:
            with self._lock:
                cur = self._conn.execute(
                    "DELETE FROM search_history WHERE id = ?", (int(record_id),)
                )
                self._conn.commit()
                return cur.rowcount > 0
        except Exception as e:
            log.warning(f"Failed to delete search history {record_id}: {e}")
            return False

    def clear_all(self) -> int:
        """Delete all rows. Returns the number of removed rows."""
        if not self._enabled or self._conn is None:
            return 0
        self._drain_writes()
        try:
            with self._lock:
                cur = self._conn.execute("DELETE FROM search_history")
                self._conn.commit()
                return cur.rowcount
        except Exception as e:
            log.warning(f"Failed to clear search history: {e}")
            return 0

    def count(self) -> int:
        if not self._enabled or self._conn is None:
            return 0
        try:
            with self._lock:
                cur = self._conn.execute("SELECT COUNT(*) FROM search_history")
                return int(cur.fetchone()[0])
        except Exception:
            return 0


def _iso_from_ts(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    try:
        return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).isoformat(timespec="seconds")
    except Exception:
        return None
