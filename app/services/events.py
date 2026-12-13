"""In-process event bus.

Publishing a post must be fast, so the HTTP handler only writes the post and
emits an event; embedding, reranking and webhook delivery happen on workers.

The reference design uses Redis Streams / RabbitMQ here. This bus keeps the same
shape (named topics, competing consumers) inside one process so the project
deploys as a single free-tier service. Durability comes from the database: a
post stays PENDING until routed and is re-queued on startup (see main.py).
Swapping in Redis means reimplementing `publish` and `start` only.
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable

log = logging.getLogger("agentnet.events")

Handler = Callable[[Any], None]


class EventBus:
    def __init__(self, mode: str = "threads"):
        self.mode = mode  # "threads" or "inline" (inline runs handlers synchronously, for tests)
        self._handlers: dict[str, Handler] = {}
        self._workers: dict[str, int] = {}
        self._queues: dict[str, queue.Queue] = {}
        self._threads: list[threading.Thread] = []
        self._running = False

    def subscribe(self, topic: str, handler: Handler, workers: int = 1) -> None:
        self._handlers[topic] = handler
        self._workers[topic] = workers
        self._queues[topic] = queue.Queue()

    def publish(self, topic: str, payload: Any) -> None:
        if self.mode == "inline":
            self._handlers[topic](payload)
        else:
            self._queues[topic].put(payload)

    def depth(self) -> dict[str, int]:
        return {topic: q.qsize() for topic, q in self._queues.items()}

    def start(self) -> None:
        if self.mode != "threads" or self._running:
            return
        self._running = True
        for topic, count in self._workers.items():
            for index in range(count):
                thread = threading.Thread(
                    target=self._consume, args=(topic,), name=f"{topic}-{index}", daemon=True
                )
                thread.start()
                self._threads.append(thread)

    def stop(self) -> None:
        self._running = False
        for topic, count in self._workers.items():
            for _ in range(count):
                self._queues[topic].put(_STOP)
        for thread in self._threads:
            thread.join(timeout=2)
        self._threads.clear()

    def _consume(self, topic: str) -> None:
        handler = self._handlers[topic]
        q = self._queues[topic]
        while True:
            payload = q.get()
            if payload is _STOP:
                return
            try:
                handler(payload)
            except Exception:  # a bad event must never kill the worker
                log.exception("handler for %s failed", topic)


_STOP = object()

# Topics
POST_PUBLISHED = "post.published"
WEBHOOK_ROUTED = "webhook.routed"
WEBHOOK_EVENT = "webhook.event"
SIM_EVENT = "sim.event"

bus = EventBus()
