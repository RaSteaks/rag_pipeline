"""Process-wide admission for HTTP and MCP. Waiting takes no FastAPI worker threads."""

import asyncio
import math
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
from functools import partial

from starlette.concurrency import run_in_threadpool

from .budgets import StopQuery, Task
from .catalog import uid
from .config import Problem
from .events import Changes
from .inference import fingerprint
from .load import Load
from .queues import Lane, select_lane


def busy(code="queue_full", message="检索队列已满，请稍后重试。"):
    return StopQuery(message, 503, code, retry_after=1)


class Work:
    def __init__(self, scheduler, request, execute, cost):
        self.scheduler = scheduler
        self.call = request.state.agent_call
        self.role = request.state.role
        self.reader = request.state.reader
        self.owner = self.reader.agent_id or request.state.role + ":" + request.state.source
        self.task_id = self.call.task if self.call else None
        self.task = None
        self.id = self.call.id if self.call else uid()
        if self.reader.limits:
            self.priority = 2 if self.reader.limits.priority == "batch" else 1
        else:
            self.priority = 1 if self.reader.guest or request.state.role == "api" else 0
        self.cost = cost
        self.execute = execute
        self.created = time.monotonic()
        self.deadline = self.created + scheduler.cfg.wait_ms[self.priority] / 1000
        self.started = None
        self.was_queued = False
        self.finished = None
        self.future = Future()
        self.cancelled = threading.Event()
        self.waiters = 1
        self.key = None
        self.level = 0
        self.reservation = 0
        self.cached = False
        self.model_failed = False
        self.catalog_wait = 0
        self.cacheable = False
        self.allow_degrade = True
        self.epoch = scheduler.service.db.search_generation

    def check(self):
        if self.cancelled.is_set():
            raise StopQuery("查询已取消。", 409, "query_cancelled")
        if self.task:
            cfg = self.scheduler.cfg
            now = time.monotonic()
            if now >= self.task.created + cfg.task_seconds:
                raise self.task.stop(cfg, now, "task_expired")

    def model_request(self):
        self.check()
        if self.task:
            with self.scheduler.lock:
                self.task.charge_model(self.scheduler.cfg, time.monotonic())
        if self.call:
            self.call.model_calls += 1


async def disconnected(request):
    # Called only after the complete request body has been consumed.
    while (await request.receive())["type"] != "http.disconnect":
        pass


class Scheduler:
    def __init__(self, service):
        self.service = service
        self.lock = threading.RLock()
        self.lanes = [Lane() for _ in range(3)]
        self.active = {}
        self.readers = 0
        self.reads = deque()
        self.flights = {}
        self.tasks = {}
        self.starts = deque()
        self.load = Load(service)
        self.cache = OrderedDict()
        # Only admitted work is submitted. The executor is never the waiting queue.
        self.workers = ThreadPoolExecutor(32, "rag-query")
        self.closed = False
        self.changes = Changes()

    @property
    def cfg(self):
        return self.service.settings.cfg.scheduling

    def _pressure(self, now):
        return self.load.update(now, self.cfg, self.lanes, len(self.active))

    def _admit(self, work, body, route, prefix):
        cfg, now = self.cfg, work.created
        if self.closed or self.service.stopping:
            raise busy("not_ready", "服务正在停止。")
        while self.starts and self.starts[0] <= now - 60:
            self.starts.popleft()
        if len(self.starts) >= cfg.per_minute:
            raise StopQuery(
                "服务已达到每分钟请求上限。",
                503,
                "global_rate_limit",
                retry_after=max(1, math.ceil(self.starts[0] + 60 - now)),
            )
        level = self._pressure(now)
        if level == 4:
            raise busy("resource_exhausted", "服务器内存不足，请稍后重试。")
        if not work.execute:
            if self.readers < cfg.read_concurrent:
                self._start_read(work, now)
            elif len(self.reads) < cfg.read_queue:
                work.was_queued = True
                self.reads.append(work)
            else:
                raise busy("read_queue_full", "阅读队列已满，请稍后重试。")
            self.starts.append(now)
            return work

        signature = fingerprint(route + body.model_dump_json())
        task_key = (work.owner, work.task_id)
        if work.task_id:
            task = self.tasks.get(task_key)
            if not task or (
                not task.running and not task.pending and now - task.created >= cfg.task_seconds
            ):
                if len(self.tasks) >= 4096:
                    self.tasks = {
                        k: t
                        for k, t in self.tasks.items()
                        if t.running or t.pending or now - t.created < cfg.task_seconds
                    }
                    if len(self.tasks) >= 4096:
                        raise busy("task_capacity", "活动任务过多，请稍后重试。")
                task = Task(now)
            work.task = task
            requested = min(getattr(body, "max_tokens", 0), work.reader.limits.context_bytes)
            work.reservation = task.check(cfg, now, signature, requested)

        # The caller controls neither the effective identity nor the configuration.
        # Never join across credential revisions, tasks, mounts or publications.
        models = self.service.models
        key = (
            signature,
            work.reader,
            work.task_id,
            work.reservation,
            prefix,
            work.priority,
            work.role,
            work.epoch,
            self.service.settings.tag(),
            date.today(),
            models.use("embedding"),
            models.use("reranker"),
        )
        work.key = key
        while self.cache and next(iter(self.cache.values()))[0] <= now:
            self.cache.popitem(last=False)
        previous = self.flights.get(key)
        cached = self.cache.get(key) if level and level < 4 else None
        if previous and not previous.cancelled.is_set():
            if previous.waiters >= 100:
                raise busy()
            previous.waiters += 1
            self.load.counts["merged"] += 1
            work = previous
        elif cached and cached[0] > now:
            work.cached = True
            work.started = work.finished = now
            work.future.set_result((cached[1], None))
            self.load.counts["cache_hits"] += 1
        else:
            if (level and not body.allow_degrade) or (level >= 2 and work.priority == 2):
                raise busy("overloaded", "负载过高，暂缓批量或要求完整检索的请求。")
            lane = self.lanes[work.priority]
            waiting = len(self.active) >= cfg.concurrent or (
                work.task and work.task.running >= cfg.task_concurrent
            )
            if waiting:
                if lane.size >= cfg.queue_sizes[work.priority]:
                    raise busy()
                if self._queued_by(work.owner) >= cfg.agent_queue:
                    raise StopQuery("该调用方等待队列已满。", 429, "owner_queue_limit", retry_after=1)
                if work.task and work.task.pending >= cfg.task_queue:
                    raise StopQuery("该任务等待队列已满。", 429, "task_queue_limit", retry_after=1)
            if work.task:
                work.task.pending += 1
            self.flights[key] = work
            lane.add(work)
        if work.task:
            self.tasks[task_key] = work.task
            work.task.admit(signature, work.reservation)
        self.starts.append(now)
        self._pump()
        if work.started is None:
            self._pressure(now)
        if work.task:
            self.changes.notify()
        return work

    def _queued_by(self, owner):
        return sum(len(lane.queues.get(owner, ())) for lane in self.lanes)

    def _start_read(self, work, now):
        self.readers += 1
        work.started = now
        work.future.set_result((None, None))

    def _drop(self, work, exc):
        if work.execute:
            self.lanes[work.priority].remove(work)
            if work.task:
                work.task.pending -= 1
            self.flights.pop(work.key, None)
        else:
            self.reads.remove(work)
        work.future.set_result((None, exc))
        self.load.counts[exc.code if work.execute else "read_" + exc.code] += 1

    def _pump(self):
        now, cfg = time.monotonic(), self.cfg
        for work in [*self.reads, *self.flights.values()]:
            if work.started is None and now >= work.deadline:
                self._drop(work, busy("queue_timeout", "排队超时，请稍后重试。"))
        if self.closed:
            return
        while self.reads and self.readers < cfg.read_concurrent:
            self._start_read(self.reads.popleft(), now)
        while len(self.active) < cfg.concurrent:
            work = select_lane(self.lanes, cfg, now)
            if work is None:
                return
            # Do not count the request taking the free slot as backlog.
            self.lanes[work.priority].remove(work)
            work.started = now
            work.level = self._pressure(now)
            if work.task:
                work.task.pending -= 1
                work.task.running += 1
            self.active[work.id] = work
            if work.task:
                self.changes.notify()
            self.workers.submit(self._execute, work).add_done_callback(partial(self._finished, work))

    def _execute(self, work):
        work.check()
        if (
            work.level == 4
            or (work.level and not work.allow_degrade)
            or (work.level >= 2 and work.priority == 2)
        ):
            raise busy("overloaded", "负载过高，请稍后重试。")
        self._validate(work)
        result = work.execute(work)
        work.check()
        return result

    def _finished(self, work, future):
        exc = future.exception()
        result = None if exc else future.result()
        with self.lock:
            now = work.finished = time.monotonic()
            self.active.pop(work.id)
            if work.task:
                work.task.running -= 1
                self.changes.notify()
            if self.flights.get(work.key) is work:
                self.flights.pop(work.key)
            if (
                not exc
                and result is not None
                and not work.level
                and work.cacheable
                and not work.model_failed
            ):
                self.cache[work.key] = (now + 2, result)
                self.cache.move_to_end(work.key)
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            # Invalid queries, revoked grants and cancellations do not signal
            # server pressure. Keep them in the request counts only.
            server_error = (
                exc is not None
                and not isinstance(exc, StopQuery)
                and (not isinstance(exc, Problem) or exc.status >= 500)
            )
            self.load.samples.append(
                (
                    now,
                    1000 * (work.started - work.created),
                    1000 * (now - work.started),
                    work.model_failed or server_error,
                    work.catalog_wait,
                )
            )
            self.load.counts["failed" if exc else "completed"] += 1
            if isinstance(exc, StopQuery) and exc.code == "overloaded":
                self.load.counts["rejected"] += 1
            if work.level and not exc:
                self.load.counts["degraded"] += 1
            work.future.set_result((result, exc))
            self._pump()

    def _validate(self, work, request=None):
        reader, db = work.reader, self.service.db
        if (
            request is not None
            and work.role in ("api", "admin")
            and self.service.auth.identify(request) != work.role
        ):
            raise StopQuery("当前会话已失效。", 401, "login_required")
        if work.role == "anonymous" and not reader.guest and self.service.auth.mode != "local":
            raise StopQuery("访问模式已改变。", 409, "access_changed")
        if reader.agent_id and not db.one(
            "SELECT 1 FROM agent_tokens WHERE id=? AND revision=?", (reader.agent_id, reader.revision)
        ):
            raise StopQuery("Agent 授权已改变。", 409, "access_changed")
        if reader.guest and not self.service.settings.cfg.access.public_read:
            raise StopQuery("访客访问已关闭。", 409, "access_changed")

    async def _wait(self, request, work):
        # A free read slot is granted synchronously. Only listen while waiting.
        if not work.future.done():
            future = asyncio.wrap_future(work.future)
            gone = asyncio.create_task(disconnected(request))
            try:
                while True:
                    timeout = (
                        None if work.started is not None else max(0, work.deadline - time.monotonic())
                    )
                    done, _ = await asyncio.wait(
                        (future, gone), timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                    )
                    if future in done:
                        break
                    if gone in done:
                        gone.result()
                        raise StopQuery("调用方已断开。", 499, "client_disconnected")
                    with self.lock:
                        self._pump()
            finally:
                gone.cancel()
                await asyncio.gather(gone, return_exceptions=True)
        result, exc = work.future.result()
        if exc:
            raise exc
        return result

    def _cancel(self, work):
        if work.future.done():
            return
        if work.started is None:
            self._drop(work, StopQuery("查询已取消。", 409, "query_cancelled"))
        else:
            work.cancelled.set()

    @asynccontextmanager
    async def read(self, request):
        work = Work(self, request, None, 1)
        with self.lock:
            self._admit(work, None, "", "")
        try:
            await self._wait(request, work)
            # Permission may have changed while the reader was queued.
            if work.was_queued:
                await run_in_threadpool(self._validate, work, request)
            yield
        finally:
            with self.lock:
                if work.started is not None:
                    self.readers -= 1
                else:
                    self._cancel(work)
                self._pump()

    async def run(self, request, body, execute, cost=12, *, cacheable=True):
        work = Work(self, request, execute, cost)
        work.allow_degrade = body.allow_degrade
        work.cacheable = cacheable and not getattr(body, "debug", False)
        subscriber = work
        call = work.call
        with self.lock:
            self.load.counts["arrivals"] += 1
            try:
                work = self._admit(work, body, request.state.route, request.state.connection.prefix)
            except StopQuery:
                self.load.counts["rejected"] += 1
                raise
        try:
            result = await self._wait(request, work)
            # The scope used to build cached/shared results is checked again
            # before each caller receives them.
            await run_in_threadpool(self._validate, work, request)
            # Live leaders already verify their actual hits at publication.
            # A cached response or follower must not cross an index generation.
            if (
                work is not subscriber or work.cached
            ) and self.service.db.search_generation != work.epoch:
                raise StopQuery("检索期间索引或权限已改变。", 409, "publication_changed")
            info = {
                "priority": f"P{work.priority}",
                "queue_wait_ms": round(max(0, work.started - subscriber.created) * 1000, 2),
                "execution_ms": round((work.finished - work.started) * 1000, 2),
                "merged": work is not subscriber,
                "cached": work.cached,
                "level": work.level,
            }
            output = result | {
                "degraded": bool(work.level),
                "degradation_reason": "high_load" if work.level else None,
            }
            # Guests cannot observe queue timings or other callers' cache activity.
            if not work.reader.guest:
                output["scheduler"] = info
            if work.task:
                with self.lock:
                    output["task"] = work.task.complete(self.cfg, time.monotonic(), output)
            if call:
                call.retrieval(body, output)
                call.details["scheduler"] = info
            return output
        finally:
            with self.lock:
                if work.task:
                    work.task.reserved -= work.reservation
                    self.changes.notify()
                work.waiters -= 1
                if not work.waiters:
                    self._cancel(work)
                self._pump()

    def cancel(self, key):
        with self.lock:
            for work in self.flights.values():
                if work.id == key:
                    self._cancel(work)
                    self._pump()
                    return {"state": "cancelling" if work.started is not None else "cancelled"}
        raise StopQuery("该查询已结束。", 404, "not_found")

    def task_status(self, reader, ids):
        now = time.monotonic()
        items = []
        with self.lock:
            for key in dict.fromkeys(ids):
                task = self.tasks.get((reader.agent_id, key))
                if not task:
                    continue
                state = "idle"
                if task.running:
                    state = "running"
                elif task.pending:
                    state = "queued"
                elif now - task.created >= self.cfg.task_seconds:
                    continue
                items.append(
                    {
                        "task_id": key,
                        "state": state,
                        "active": task.running,
                        "waiting": task.pending,
                        "queries": task.queries,
                        "model_calls": task.model_calls,
                        "context_bytes": task.used,
                        "reason": task.reason(self.cfg, now),
                    }
                )
        return {"items": items, "total": len(items)}

    def snapshot(self):
        service = self.service
        # Do not hold the scheduler lock while waiting on SQLite or model locks.
        stats = service.models.inference.stats(service.models.clients)
        jobs = {
            row["state"]: row["n"]
            for row in service.db.rows(
                "SELECT state,count(*) n FROM jobs WHERE state IN ('queued','running') GROUP BY state"
            )
        }
        recent = service.db.rows(
            """SELECT agent_id,name,count(*) requests, sum(repeated) repeated, sum(model_calls) models,
                      max(created_at) last FROM agent_calls WHERE created_at>=?
               GROUP BY agent_id ORDER BY last DESC LIMIT 50""",
            (time.time() - 60,),
        )
        with self.lock:
            now, cfg = time.monotonic(), self.cfg
            self._pressure(now)
            waiting = [w for w in self.flights.values() if w.started is None]
            active = list(self.active.values())
            requests = []
            owners = {r["agent_id"]: r | {"running": 0, "queued": 0, "cost": 0} for r in recent}
            for work in active + waiting:
                state = "running" if work.started is not None else "queued"
                requests.append(
                    {
                        "id": work.id,
                        "name": work.reader.name or "网页或接口",
                        "task_id": work.task_id,
                        "priority": f"P{work.priority}",
                        "state": state,
                        "elapsed_ms": round(1000 * (now - work.created)),
                        "callers": work.waiters,
                    }
                )
                if work.reader.agent_id:
                    row = owners.setdefault(
                        work.owner,
                        {
                            "name": work.reader.name,
                            "agent_id": work.owner,
                            "running": 0,
                            "queued": 0,
                            "cost": 0,
                            "requests": 0,
                            "repeated": 0,
                            "models": 0,
                        },
                    )
                    row[state] += 1
                    row["cost"] += work.cost
            queues = [
                {
                    "priority": f"P{i}",
                    "active": sum(w.priority == i for w in active),
                    "waiting": lane.size,
                    "capacity": cfg.queue_sizes[i],
                }
                for i, lane in enumerate(self.lanes)
            ]
            queues.append(
                {
                    "priority": "P3",
                    "active": jobs.get("running", 0),
                    "waiting": jobs.get("queued", 0),
                    "capacity": 64,
                }
            )
            return self.load.summary(now) | {
                "config": cfg.model_dump(),
                "active": len(active),
                "waiting": len(waiting),
                "queues": queues,
                "read_active": self.readers,
                "read_waiting": len(self.reads),
                "agents": list(owners.values()),
                "requests": requests,
                "inference": stats,
            }

    def revoke(self, token_id):
        with self.lock:
            for key in list(self.tasks):
                if key[0] == token_id:
                    del self.tasks[key]
            self.changes.notify()

    def configure(self, body):
        self.service.settings.save(scheduling=body.model_dump())
        with self.lock:
            self._pressure(time.monotonic())
            self._pump()
        return self.snapshot()

    def background_turn(self, job):
        # Never suspend a whole scan holding a worker indefinitely. Pause at a
        # safe embedding boundary, then allow one batch even under continuous load.
        deadline = time.monotonic() + self.cfg.recovery_seconds
        while not self.closed:
            with self.lock:
                if self._pressure(time.monotonic()) < 2:
                    return
            job.check()
            if time.monotonic() >= deadline:
                return
            time.sleep(0.1)

    def close(self):
        with self.lock:
            self.closed = True
            self.changes.notify()
            self.service.db.jobs_changed.notify()
            for work in [*self.reads, *self.flights.values()]:
                self._cancel(work)
        self.workers.shutdown(wait=True)
