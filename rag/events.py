"""Coalescing status notifications. Slow subscribers keep one wake-up, not a backlog."""

import asyncio
import json
import threading
from contextlib import contextmanager
from datetime import date

from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from .config import Problem


class Changes:
    def __init__(self):
        self.lock = threading.Lock()
        self.listeners = {}
        self.version = 0

    def notify(self):
        with self.lock:
            self.version += 1
            for event, (loop, _) in self.listeners.items():
                if not event.is_set() and not loop.is_closed():
                    loop.call_soon_threadsafe(event.set)

    @contextmanager
    def subscribe(self, owner):
        event = asyncio.Event()
        with self.lock:
            if (
                len(self.listeners) >= 64
                or owner
                and sum(o == owner for _, o in self.listeners.values()) >= 2
            ):
                raise Problem("订阅连接过多，请稍后重试。", 429, "stream_limit", retry_after=5)
            self.listeners[event] = (asyncio.get_running_loop(), owner)
        try:
            yield event
        finally:
            with self.lock:
                del self.listeners[event]


def events(request, service, changes, snapshot, terminal=False):
    """Recheck credentials on both updates and heartbeats, before exposing data."""
    initial = request.state.reader
    role = request.state.role

    async def stream(event):
        previous = None
        version = None
        while not service.stopping and not service.stop.is_set():
            event.clear()
            try:
                current = await run_in_threadpool(service.auth.identify, request)
            except Problem:
                return
            if current != role or request.state.reader != initial:
                return
            # Source validity may change at midnight without a catalogue write.
            current_version = (changes.version, date.today())
            if version != current_version:
                version = current_version
                data = await run_in_threadpool(snapshot)
                # Unrelated jobs also signal the shared feed. Skip identical pages.
                if data != previous:
                    previous = data
                    yield (
                        "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"
                    )
                if terminal and not any(
                    item["state"] in ("queued", "running") for item in data["items"]
                ):
                    return
            try:
                await asyncio.wait_for(event.wait(), 15)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
            else:
                await asyncio.sleep(0.35)

    # Subscribe before the response starts so a capacity failure can still be
    # returned as HTTP 429. Closing on disconnect also frees the subscription.
    class Feed(StreamingResponse):
        async def __call__(self, scope, receive, send):
            with changes.subscribe(initial.agent_id) as event:
                self.body_iterator = stream(event)
                await super().__call__(scope, receive, send)

    return Feed(iter(()), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})
