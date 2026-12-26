"""Process-local inference limits, caches and bounded operational telemetry."""

import hashlib
import math
import threading
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from weakref import WeakValueDictionary

import psutil


class Slots:
    """Reserve the next available slot for a waiting interactive request."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.condition = threading.Condition()
        self.active = self.waiting = self.interactive = 0

    @contextmanager
    def acquire(self, priority=False):
        with self.condition:
            self.waiting += 1
            self.interactive += priority
            try:
                self.condition.wait_for(
                    lambda: self.active < self.capacity and (priority or not self.interactive)
                )
            finally:
                self.waiting -= 1
                self.interactive -= priority
            self.active += 1
        try:
            yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()


def fingerprint(text):
    return hashlib.sha256(text.encode()).digest()


class Cache:
    """Keys contain digests, never queries or document bodies. Do not cache errors."""

    def __init__(self, limit):
        self.limit = limit
        self.lock = threading.Lock()
        self.items = OrderedDict()
        self.loading = WeakValueDictionary()
        self.hits = self.misses = 0

    def get(self, key):
        with self.lock:
            if key not in self.items:
                self.misses += 1
                return None
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]

    def gate(self, key):
        # Coalesce simultaneous misses for the same scope. Requests keep
        # the lock alive only while computing or waiting for that key.
        with self.lock:
            return self.loading.setdefault(key, threading.Lock())

    def put(self, key, value):
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            if len(self.items) > self.limit:
                self.items.popitem(last=False)

    def clear(self):
        with self.lock:
            self.items.clear()

    def stats(self):
        with self.lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self.items)}


class Inference:
    def __init__(self):
        self.vectors = Cache(128)
        self.scores = Cache(1024)
        self.candidates = Cache(128)
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="retrieval")
        self.lock = threading.Lock()
        self.pending = {}
        self.filter_slot = threading.Lock()
        self.samples = deque(maxlen=512)
        self.counts = Counter()
        self.seconds = Counter()
        self.started = time.monotonic()
        self.process = psutil.Process()
        self.process.cpu_percent()

    def scoped_query(self, collection, group, vectors, where, limit):
        """Share one expensive Chroma metadata filter across up to six callers."""
        ticket = Future()
        with self.lock:
            ready, requests = self.pending.setdefault(group, (threading.Event(), []))
            leader = not requests
            requests.append((vectors, ticket))
            if len(requests) == 6:
                del self.pending[group]
                ready.set()
        if leader:
            # Native metadata filters contend for memory. While one is active,
            # the next same-scope callers can join the pending batch. This lock
            # never blocks tokenization, embedding, unfiltered queries or SQLite.
            with self.filter_slot:
                ready.wait(0.005)
                with self.lock:
                    if not ready.is_set():
                        del self.pending[group]
                try:
                    inputs = [v for query, _ in requests for v in query]
                    ids = collection.query(
                        query_embeddings=inputs, n_results=limit, where=where, include=[]
                    )["ids"]
                    if len(ids) != len(inputs):
                        raise ValueError("向量检索返回的查询数量不完整。")
                except Exception as exc:
                    # All waiters must wake, including on a collection replacement.
                    for _, future in requests:
                        future.set_exception(exc)
                    raise
                else:
                    offset = 0
                    for query, future in requests:
                        future.set_result(ids[offset : offset + len(query)])
                        offset += len(query)
                    self.record(filtered_batches=1, filtered_requests=len(requests))
        return ticket.result()

    def record(self, **counts):
        with self.lock:
            self.counts.update(counts)

    def observe(self, timings, mode, reranked):
        with self.lock:
            second = int(time.monotonic())
            self.seconds[second] += 1
            while self.seconds and next(iter(self.seconds)) <= second - 60:
                self.seconds.pop(next(iter(self.seconds)))
            self.samples.append(timings.copy())
            self.counts.update(searches=1, keyword=int(mode == "keyword"), reranked=int(reranked))

    def stats(self, clients):
        with self.lock:
            samples = list(self.samples)
            counts = dict(self.counts)
            now = time.monotonic()
            recent = sum(n for second, n in self.seconds.items() if second > int(now) - 60)
        stages = {}
        for key in sorted({k for item in samples for k in item}):
            values = sorted(item[key] for item in samples if key in item)
            stages[key] = {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}
        workers = {}
        for role, client in list(clients.items()):
            slots = getattr(client, "slots", None)
            if slots:
                workers[role] = {
                    "active": slots.active,
                    "waiting": slots.waiting,
                    "limit": slots.capacity,
                }
                if client.process and client.process.poll() is None:
                    try:
                        workers[role]["rss_bytes"] = (
                            psutil.Process(client.process.pid).memory_info().rss
                        )
                    except psutil.Error:
                        # Processes can exit while the supervisor replaces a model.
                        workers[role]["rss_bytes"] = None
        return {
            "counts": counts,
            "window": len(samples),
            "queries_per_second": round(recent / max(1, min(60, now - self.started)), 2),
            "stages_ms": stages,
            "query_vectors": self.vectors.stats(),
            "candidate_ids": self.candidates.stats(),
            "rerank_scores": self.scores.stats(),
            "workers": workers,
            "process": {
                "rss_bytes": self.process.memory_info().rss,
                "cpu_percent": self.process.cpu_percent(),
            },
        }

    def close(self):
        self.pool.shutdown(wait=True)
        self.candidates.clear()
