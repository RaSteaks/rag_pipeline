import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock

from .catalog import encode, uid
from .config import Problem


class Cancelled(Exception):
    pass


class Progress:
    def __init__(self, db, job_id=None, stop=None):
        self.db = db
        self.id = job_id
        self.stop = stop or Event()

    def check(self):
        if self.stop.is_set():
            raise Cancelled

    def __call__(self, stage, done=0, total=None, current=None):
        self.check()
        if self.id:
            self.db.write(
                "UPDATE jobs SET stage=?,done=?,total=?,current=? WHERE job_id=?",
                (stage, done, total, current, self.id),
            )


def present(row):
    row.pop("payload")
    row["cancellable"] = row["state"] in ("queued", "running")
    row["result"] = json.loads(row["result"]) if row["result"] else None
    return row


def active_ingests(db):
    active = {}
    for row in db.rows(
        "SELECT job_id,payload FROM jobs WHERE kind='ingest' AND state IN ('queued','running')"
    ):
        payload = json.loads(row["payload"])
        active[payload["id"]] = (row["job_id"], payload)
    return active


class Jobs:
    def __init__(self, db, dispatch):
        self.db = db
        self.dispatch = dispatch
        self.pool = ThreadPoolExecutor(4, "rag")
        self.lock = RLock()
        self.live = {}
        self.waiting_scan = None

    def schedule_scan(self, changed):
        title = "收录新增文件夹" if all(changed.values()) else "更新文件夹索引"
        with self.lock:
            waiting = self.live.get(self.waiting_scan)
            if not waiting or waiting.stop.is_set():
                self.waiting_scan = self.submit("scan", title, folder_ids=list(changed))["job_id"]
                return self.waiting_scan
            # Keep the merged list in the job itself so retry also covers later edits.
            row = self.db.one("SELECT title,payload FROM jobs WHERE job_id=?", (waiting.id,))
            payload = json.loads(row["payload"])
            payload["folder_ids"] = list(dict.fromkeys([*payload["folder_ids"], *changed]))
            if all(changed.values()):
                title = row["title"]
            self.db.write(
                "UPDATE jobs SET title=?,payload=? WHERE job_id=?", (title, encode(payload), waiting.id)
            )
            return waiting.id

    def claim_scan(self, job):
        # Seal the batch only once the scan lock is held. Later edits get a new job.
        with self.lock:
            if self.waiting_scan == job.id:
                self.waiting_scan = None
            row = self.db.one("SELECT payload FROM jobs WHERE job_id=?", (job.id,))
            return json.loads(row["payload"])["folder_ids"]

    def submit(self, kind, title, *, prepare=None, **kwargs):
        job = Progress(self.db, uid())
        with self.lock:
            if kind == "ingest" and prepare is None:
                current = active_ingests(self.db).get(kwargs["id"])
                if current:
                    job_id, payload = current
                    if payload != kwargs or self.live[job_id].stop.is_set():
                        raise Problem("正在处理该文件，请稍后重试。", 409)
                    return {"job_id": job_id}
            if len(self.live) >= 64:
                raise Problem("任务过多，请稍后再试。", 503)
            # Publish the document and job together, even when a scan delays the worker.
            with self.db.transaction() as db:
                db.execute(
                    "INSERT INTO jobs(job_id,kind,title,state,created_at,payload) VALUES(?,?,?,'queued',?,?)",
                    (job.id, kind, title, time.time(), encode(kwargs)),
                )
                if prepare:
                    prepare(db)
                elif kind == "ingest":
                    db.execute(
                        """UPDATE documents SET status='queued',error=NULL,updated_at=?,retry_at=0
                           WHERE doc_id=? AND status='failed' AND folder_id IS NOT NULL""",
                        (time.time(), kwargs["id"]),
                    )
                # The worker's first write waits for this transaction. If the
                # pool rejects the job, roll back the upload and its row too.
                try:
                    self.pool.submit(self.run, job, kind, kwargs)
                except RuntimeError as exc:
                    raise Problem("无法启动后台任务，请稍后重试。", 503) from exc
            self.live[job.id] = job
        return {"job_id": job.id}

    def run(self, job, kind, kwargs):
        if not self.db.write(
            "UPDATE jobs SET state='running',started_at=? WHERE job_id=?", (time.time(), job.id)
        ):
            return  # The transaction that submitted this job failed to commit.
        error = result = None
        try:
            job.check()
            result = encode(self.dispatch(job, kind, **kwargs))
            state = "succeeded"
        except Cancelled:
            state = "cancelled"
        except Exception as exc:
            state = "failed"
            error = (
                str(exc)
                if isinstance(exc, Problem)
                else f"任务失败（{type(exc).__name__}），请检查服务环境并重试。"
            )
            # Persist a safe summary, retaining the original exception on the worker future.
            raise
        finally:
            row = self.db.one("SELECT title,current FROM jobs WHERE job_id=?", (job.id,))
            self.db.log_background(
                " ".join(filter(None, (row["title"], row["current"])))
                + " "
                + (error or {"succeeded": "完成", "cancelled": "已取消"}.get(state, "失败")),
                "ERROR" if error else "INFO",
            )
            with self.db.transaction() as db:
                if kind == "ingest" and state != "succeeded":
                    # Cancellation and errors before parsing bypass Index.fail.
                    # Only recover retries, leaving new uploads and published results alone.
                    db.execute(
                        """UPDATE documents SET status='failed',error=?,updated_at=?
                           WHERE doc_id=? AND status='queued' AND retries>0""",
                        (error or "本次重试已取消。", time.time(), kwargs["id"]),
                    )
                db.execute(
                    "UPDATE jobs SET state=?,error=?,result=?,finished_at=? WHERE job_id=?",
                    (state, error, result, time.time(), job.id),
                )
            with self.lock:
                self.live.pop(job.id, None)

    def cancel(self, id):
        with self.lock:
            if id not in self.live:
                raise Problem("任务已结束，无法取消。", 409)
            self.live[id].stop.set()
        return {"status": "ok"}

    def retry(self, id):
        row = self.db.one("SELECT * FROM jobs WHERE job_id=?", (id,), True)
        if row["state"] not in ("failed", "cancelled"):
            raise Problem("只能重试失败或已取消的任务。", 409)
        return self.submit(row["kind"], row["title"], **json.loads(row["payload"]))

    def stop(self):
        with self.lock:
            for job in self.live.values():
                job.stop.set()

    def close(self):
        self.stop()
        self.pool.shutdown()
