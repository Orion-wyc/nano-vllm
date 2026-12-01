"""Background get/put workers for the Mooncake KV pool.

Loading a prefix and writing a finished sequence both hit the Store
synchronously.  Running them on the scheduler thread would stall token
generation, so :class:`KVPoolWorker` owns two independent daemon threads with
their own request queues and completion queues.

Every submitted task produces exactly one completion, including when the
client raises.  The request side treats that completion as a miss and falls
back to a full prefill; the put side only logs it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nanovllm.serving.kv_pool import GetItem, PoolClient, PutItem

LOGGER = logging.getLogger(__name__)

_STOP = object()


def _normalize_id(value: Any, name: str) -> str:
    text = value if isinstance(value, str) else str(value)
    if not text:
        raise ValueError(f"{name} must be a non-empty string")
    return text


def _normalize_items(items: Any, item_type: type, name: str):
    if not isinstance(items, (tuple, list)):
        raise TypeError(f"{name} must be a sequence of {item_type.__name__} items")
    normalized = tuple(items)
    for item in normalized:
        if not isinstance(item, item_type):
            raise TypeError(
                f"{name} must contain {item_type.__name__} instances, "
                f"got {type(item).__name__}"
            )
    return normalized


@dataclass(frozen=True)
class KVLoadTask:
    """Load pooled KV for one request into local block/state segments."""

    request_id: str
    items: tuple[GetItem, ...]
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        object.__setattr__(self, "request_id", _normalize_id(self.request_id, "request_id"))
        object.__setattr__(self, "items", _normalize_items(self.items, GetItem, "items"))
        object.__setattr__(self, "task_id", _normalize_id(self.task_id, "task_id"))


@dataclass(frozen=True)
class KVLoadCompletion:
    """Result of one :class:`KVLoadTask`; ``success`` is all-or-nothing."""

    task: KVLoadTask
    success: bool
    error: str | None = None


@dataclass(frozen=True)
class PoolPutTask:
    """Upload pooled KV for one sequence or request."""

    request_id: str
    items: tuple[PutItem, ...]
    seq_id: int | None = None
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        object.__setattr__(self, "request_id", _normalize_id(self.request_id, "request_id"))
        object.__setattr__(self, "items", _normalize_items(self.items, PutItem, "items"))
        object.__setattr__(self, "task_id", _normalize_id(self.task_id, "task_id"))


@dataclass(frozen=True)
class PutCompletion:
    """Result of one :class:`PoolPutTask`; failures do not affect generation."""

    task: PoolPutTask
    success: bool
    error: str | None = None


def _describe_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


class KVPoolWorker:
    """Run pool gets and puts on separate daemon threads.

    ``queue_size`` bounds each request queue.  Submission is non-blocking and
    returns ``False`` when the queue is full or the worker is closed, which
    lets callers degrade to a full prefill instead of stalling.

    ``device_binder`` is an optional hook invoked once at the start of each
    thread as ``device_binder(device)``.  It is useful for binding the
    accelerator context before transferring to/from device memory.
    """

    def __init__(
        self,
        client: PoolClient,
        *,
        queue_size: int = 256,
        device: int | None = None,
        device_binder: Callable[[int | None], None] | None = None,
    ):
        if isinstance(queue_size, bool) or not isinstance(queue_size, int):
            raise TypeError("queue_size must be an integer")
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        if device_binder is not None and not callable(device_binder):
            raise TypeError("device_binder must be callable")

        self._client = client
        self._device = device
        self._device_binder = device_binder

        self._load_queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._put_queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._load_done: queue.SimpleQueue[KVLoadCompletion] = queue.SimpleQueue()
        self._put_done: queue.SimpleQueue[PutCompletion] = queue.SimpleQueue()
        self._closed = threading.Event()
        self._submit_lock = threading.Lock()

        self._load_thread = threading.Thread(
            target=self._run_loads,
            name="kv-pool-get",
            daemon=True,
        )
        self._put_thread = threading.Thread(
            target=self._run_puts,
            name="kv-pool-put",
            daemon=True,
        )
        self._load_thread.start()
        self._put_thread.start()

    @property
    def client(self) -> PoolClient:
        return self._client

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    @property
    def pending_loads(self) -> int:
        return self._load_queue.qsize()

    @property
    def pending_puts(self) -> int:
        return self._put_queue.qsize()

    def submit_load_task(self, task: KVLoadTask) -> bool:
        if not isinstance(task, KVLoadTask):
            raise TypeError("task must be a KVLoadTask")
        return self._submit(self._load_queue, task)

    def submit_put_task(self, task: PoolPutTask) -> bool:
        if not isinstance(task, PoolPutTask):
            raise TypeError("task must be a PoolPutTask")
        return self._submit(self._put_queue, task)

    def get_finished(self) -> list[KVLoadCompletion]:
        return _drain(self._load_done)

    def get_put_finished(self) -> list[PutCompletion]:
        return _drain(self._put_done)

    def close(self, timeout: float = 5.0) -> None:
        """Stop both threads after draining already queued tasks.

        Closing is idempotent.  Completions published before shutdown stay
        readable through :meth:`get_finished` / :meth:`get_put_finished`.
        """
        queue_list = (self._load_queue, self._put_queue)
        with self._submit_lock:
            if self._closed.is_set():
                already_closed = True
            else:
                already_closed = False
                self._closed.set()
                for target in queue_list:
                    self._put_stop(target, timeout)
        if already_closed:
            return

        deadline = time.monotonic() + max(0.0, timeout)
        for thread in (self._load_thread, self._put_thread):
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(remaining)

    def _submit(self, target: queue.Queue[Any], task: Any) -> bool:
        with self._submit_lock:
            if self._closed.is_set():
                return False
            try:
                target.put_nowait(task)
            except queue.Full:
                return False
            return True

    def _put_stop(self, target: queue.Queue[Any], timeout: float) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                target.put(_STOP, timeout=0.05)
                return
            except queue.Full:
                if time.monotonic() >= deadline:
                    LOGGER.warning(
                        "KV pool queue did not drain while closing; "
                        "thread may exit without processing all tasks"
                    )
                    return

    def _bind_device(self) -> None:
        if self._device_binder is None:
            return
        try:
            self._device_binder(self._device)
        except Exception:
            LOGGER.warning(
                "KV pool device binding hook failed for device %r",
                self._device,
                exc_info=True,
            )

    def _run_loads(self) -> None:
        self._bind_device()
        while True:
            task = self._load_queue.get()
            if task is _STOP:
                return
            completion = self._execute_load(task)
            self._load_done.put(completion)
            if self._closed.is_set() and self._load_queue.empty():
                return

    def _run_puts(self) -> None:
        self._bind_device()
        while True:
            task = self._put_queue.get()
            if task is _STOP:
                return
            completion = self._execute_put(task)
            self._put_done.put(completion)
            if self._closed.is_set() and self._put_queue.empty():
                return

    def _execute_load(self, task: KVLoadTask) -> KVLoadCompletion:
        try:
            results = self._client.get(task.items)
            success = len(results) == len(task.items) and all(
                bool(value) for value in results
            )
            error = None if success else "kv pool get miss"
        except Exception as exc:
            LOGGER.warning(
                "KV pool get failed for request %s: %s",
                task.request_id,
                exc,
                exc_info=True,
            )
            success = False
            error = _describe_error(exc)
        return KVLoadCompletion(task=task, success=success, error=error)

    def _execute_put(self, task: PoolPutTask) -> PutCompletion:
        try:
            results = self._client.put(task.items)
            success = len(results) == len(task.items) and all(
                bool(value) for value in results
            )
            error = None if success else "kv pool put failed"
        except Exception as exc:
            LOGGER.warning(
                "KV pool put failed for request %s: %s",
                task.request_id,
                exc,
                exc_info=True,
            )
            success = False
            error = _describe_error(exc)
        return PutCompletion(task=task, success=success, error=error)


def _drain(target: queue.SimpleQueue[Any]) -> list[Any]:
    finished = []
    while True:
        try:
            finished.append(target.get_nowait())
        except queue.Empty:
            return finished


__all__ = [
    "KVLoadCompletion",
    "KVLoadTask",
    "KVPoolWorker",
    "PoolPutTask",
    "PutCompletion",
]
