"""Short-lived budgets for a single Agent task. Mutations hold the scheduler lock."""

import math
from dataclasses import dataclass, field

from .config import Problem


class StopQuery(Problem):
    """Cancellation and quota failures must propagate past model fallback handlers."""


@dataclass
class Task:
    created: float
    queries: int = 0
    running: int = 0
    pending: int = 0
    model_calls: int = 0
    used: int = 0
    reserved: int = 0
    last: bytes | None = None
    repeats: int = 0
    unchanged: int = 0
    seen: set = field(default_factory=set)

    def reason(self, cfg, now):
        if now >= self.created + cfg.task_seconds:
            return "task_expired"
        if self.queries >= cfg.task_queries:
            return "task_query_limit"
        if self.used >= cfg.task_bytes:
            return "task_context_limit"
        if self.model_calls >= cfg.task_model_calls:
            return "task_model_limit"
        if self.unchanged >= cfg.no_progress:
            return "no_new_evidence"
        return None

    def stop(self, cfg, now, reason):
        return StopQuery(
            "任务配额已用完或检索没有新增证据，请结束本轮查询。",
            429,
            reason,
            should_stop=True,
            retry_after=max(1, math.ceil(self.created + cfg.task_seconds - now)),
        )

    def check(self, cfg, now, signature, requested):
        reason = self.reason(cfg, now)
        if self.last == signature and self.repeats >= cfg.repeat_limit:
            reason = reason or "repeat_limit"
        if reason:
            raise self.stop(cfg, now, reason)
        available = cfg.task_bytes - self.used - self.reserved
        if requested and available < 64:
            if self.reserved:
                raise StopQuery("任务的上下文额度已由其他请求占用。", 429, "task_busy", retry_after=1)
            raise self.stop(cfg, now, "task_context_limit")
        return min(requested, available)

    def admit(self, signature, reservation):
        self.queries += 1
        self.repeats = self.repeats + 1 if self.last == signature else 1
        self.last = signature
        self.reserved += reservation

    def charge_model(self, cfg, now):
        if now >= self.created + cfg.task_seconds:
            raise self.stop(cfg, now, "task_expired")
        if self.model_calls >= cfg.task_model_calls:
            raise self.stop(cfg, now, "task_model_limit")
        self.model_calls += 1

    def complete(self, cfg, now, result):
        self.used += result.get("budget", {}).get("used", 0)
        ids = {k for item in result.get("evidence", ()) for k in item["chunk_ids"]}
        ids.update(item["chunk_id"] for item in result.get("items", ()))
        added = len(ids - self.seen)
        self.seen.update(ids)
        self.unchanged = 0 if added else self.unchanged + 1
        reason = self.reason(cfg, now)
        if self.repeats >= cfg.repeat_limit:
            reason = reason or "repeat_limit"
        return {
            "new_evidence": added,
            "repeated_queries": self.repeats,
            "should_stop": bool(reason),
            "reason": reason,
            "queries": self.queries,
            "model_calls": self.model_calls,
            "context_bytes": self.used,
        }
