"""Short-window feedback with hysteresis. No sampling thread or new model requests."""

import math
import time
from collections import Counter, deque

import psutil


def percentiles(values):
    values = sorted(values)
    return {
        f"p{p}": round(values[math.ceil(len(values) * p / 100) - 1], 2) if values else 0
        for p in (50, 95, 99)
    }


class Load:
    def __init__(self, service):
        self.service = service
        self.started = time.monotonic()
        self.level = 0
        self.relief = None
        self.reasons = []
        self.samples = deque(maxlen=2048)
        self.counts = Counter()
        self.next_sample = 0
        self.memory = 0
        self.cpu = 0
        self.wait = percentiles([])
        self.errors = 0
        self.catalog_ms = 0
        self.next_gpu = 0
        self.probe = None
        self.gpu_percent = None

    def sample(self, now):
        if now < self.next_sample:
            return
        self.next_sample = now + 1
        self.memory = psutil.virtual_memory().percent
        self.cpu = psutil.cpu_percent()
        # Only poll an already running local model host, off the request thread.
        # Remote GPUs and unavailable counters are unknown, never reported as zero.
        local = any(
            getattr(client, "process", None) for client in self.service.models.clients.copy().values()
        )
        if self.probe is not None and self.probe.done():
            devices = self.probe.result()["devices"] if not self.probe.exception() else []
            self.gpu_percent = max(
                (
                    round(100 * (1 - d["available_bytes"] / d["total_bytes"]), 1)
                    for d in devices
                    if not d["shared"]
                ),
                default=None,
            )
            self.probe = None
        if not local:
            self.gpu_percent = None
        elif self.probe is None and now >= self.next_gpu and not self.service.scheduler.closed:
            from .llama import memory_status

            self.next_gpu = now + 30
            self.probe = self.service.scheduler.workers.submit(memory_status, self.service.settings)
        recent = [row for row in self.samples if now - row[0] <= 10]
        self.wait = percentiles(row[1] for row in recent)
        self.catalog_ms = percentiles(row[4] for row in recent)["p95"]
        self.errors = sum(row[3] for row in recent) / len(recent) if len(recent) >= 5 else 0

    def update(self, now, cfg, lanes, running):
        self.sample(now)
        queue = max(lane.size / max(1, cap) for lane, cap in zip(lanes, cfg.queue_sizes, strict=True))
        workers = [
            client.slots
            for client in self.service.models.clients.copy().values()
            if getattr(client, "slots", None)
        ]
        backlog = max((slot.waiting / slot.capacity for slot in workers), default=0)
        pressure = {"queue": queue, "models": min(1, backlog / 2), "failures": self.errors * 2}
        if running >= cfg.concurrent:
            pressure["wait"] = min(1, self.wait["p95"] / cfg.wait_ms[0])
            pressure["sqlite"] = min(1, self.catalog_ms / cfg.wait_ms[0])
            pressure["cpu"] = 0.8 if self.cpu >= 95 else 0
        if self.gpu_percent is not None and self.gpu_percent >= 96 and backlog:
            pressure["gpu"] = 0.95
        if self.memory >= 90:
            pressure["memory"] = 0.8
        value = max(pressure.values()) * 100
        level = sum(
            value >= threshold
            for threshold in (cfg.busy_percent, cfg.high_percent, cfg.overload_percent)
        )
        if self.memory >= 98:
            level = 4
        if not cfg.auto_degrade:
            self.level, self.reasons, self.relief = 0, [], None
        elif level >= self.level:
            self.relief = None
            self.level = level
            self.reasons = [name for name, v in pressure.items() if v * 100 >= cfg.busy_percent]
        else:
            if self.relief is None:
                self.relief = now
            if now - self.relief >= cfg.recovery_seconds:
                self.level = level
                self.reasons = [name for name, v in pressure.items() if v * 100 >= cfg.busy_percent]
                self.relief = None
        return self.level

    def summary(self, now):
        # One point per second with activity; don't fabricate rates over idle intervals.
        trend = {}
        for ts, wait, elapsed, _, _ in self.samples:
            if now - ts > 60:
                continue
            second = int(ts)
            point = trend.setdefault(
                second, {"age": int(now) - second, "count": 0, "wait": 0, "execution": 0}
            )
            point["count"] += 1
            point["wait"] += wait
            point["execution"] += elapsed
        for point in trend.values():
            for key in ("wait", "execution"):
                point[key] = round(point[key] / point["count"], 1)
        return {
            "level": self.level,
            "reasons": self.reasons,
            "qps": round(
                sum(now - row[0] <= 10 for row in self.samples) / max(1, min(10, now - self.started)), 2
            ),
            "gpu_percent": self.gpu_percent,
            "catalog_p95_ms": self.catalog_ms,
            "cpu_percent": self.cpu,
            "memory_percent": self.memory,
            "counts": dict(self.counts),
            "trend": list(trend.values()),
            "queue_ms": percentiles(row[1] for row in self.samples),
            "execution_ms": percentiles(row[2] for row in self.samples),
        }
