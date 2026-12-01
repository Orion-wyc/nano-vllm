"""Bookkeeping for asynchronous KV pool puts.

The scheduler submits finished sequences to the pool without waiting.  This
coordinator owns the per-task ledger, pins the sequences' blocks while the
upload is in flight, unpins them when the worker reports completion, and
releases every pin when a request terminates or the engine shuts down.

Put failures are deliberately non-fatal: they only unpin the sequence and are
reported through the optional ``on_put_complete`` hook.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from nanovllm.serving.kv_pool_worker import PoolPutTask, PutCompletion

LOGGER = logging.getLogger(__name__)


class PutConnector(Protocol):
    """Connector surface used by the coordinator.

    A connector knows the worker layout, so it turns a sequence into a
    :class:`PoolPutTask` and owns the actual submission/completion queues.
    """

    def build_put_task(self, seq: Any) -> PoolPutTask | None: ...

    def submit_put_task(self, task: PoolPutTask) -> bool: ...

    def get_put_finished(self) -> Sequence[PutCompletion]: ...


@dataclass
class _PutEntry:
    task: PoolPutTask
    seq: Any
    connector: Any
    event: Any | None
    done: bool = False


class KVPoolCoordinator:
    """Track put tasks, pins, and per-request completion events.

    ``block_manager`` may provide ``pin_blocks(seq)`` / ``unpin_blocks(seq)``.
    Explicit ``pin_callback`` / ``unpin_callback`` take precedence, which is
    what tests and engines with custom block bookkeeping should use.
    """

    def __init__(
        self,
        block_manager: Any | None = None,
        *,
        pin_callback: Callable[[Any], None] | None = None,
        unpin_callback: Callable[[Any], None] | None = None,
        on_put_complete: Callable[[PutCompletion], None] | None = None,
    ):
        for name, callback in (
            ("pin_callback", pin_callback),
            ("unpin_callback", unpin_callback),
            ("on_put_complete", on_put_complete),
        ):
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} must be callable")

        self._block_manager = block_manager
        self._pin_callback = pin_callback
        self._unpin_callback = unpin_callback
        self._on_put_complete = on_put_complete

        self._ledger: dict[str, _PutEntry] = {}
        self._events: dict[int, list[Any]] = {}
        self._connectors: dict[int, Any] = {}

    @property
    def pending_count(self) -> int:
        return len(self._ledger)

    @property
    def pending_tasks(self) -> tuple[PoolPutTask, ...]:
        return tuple(entry.task for entry in self._ledger.values())

    def pending_for_request(self, request_id: str) -> int:
        wanted = str(request_id)
        return sum(
            1 for entry in self._ledger.values() if entry.task.request_id == wanted
        )

    def submit_puts(
        self,
        seqs: Sequence[Any],
        connector: PutConnector,
        kv_write_done_event: Any | None = None,
    ) -> list[PoolPutTask]:
        """Submit puts for ``seqs`` and pin their blocks until completion.

        Returns the tasks accepted by the connector.  ``kv_write_done_event``
        is set when every accepted task carrying it has completed or been
        discarded.  If nothing is accepted and the event has no other pending
        tasks, it is set immediately so a caller waiting on it does not hang.
        """
        if connector is None:
            raise TypeError("connector must not be None")

        accepted: list[PoolPutTask] = []
        for seq in seqs:
            task = self._build_task(connector, seq)
            if task is None:
                continue
            if not isinstance(task, PoolPutTask):
                raise TypeError(
                    "connector.build_put_task must return a PoolPutTask or None"
                )
            if self.submit_task(seq, task, connector, kv_write_done_event):
                accepted.append(task)

        if (
            kv_write_done_event is not None
            and not accepted
            and not self._event_pending(kv_write_done_event)
        ):
            _set_event(kv_write_done_event)
        return accepted

    def submit_task(
        self,
        seq: Any,
        task: PoolPutTask,
        connector: PutConnector,
        kv_write_done_event: Any | None = None,
    ) -> bool:
        """Pin ``seq`` and submit one already-built put task.

        Used by callers that build several tasks for one sequence, such as the
        per-block state snapshots written when ``state_snapshots == "block"``.
        """
        if not isinstance(task, PoolPutTask):
            raise TypeError("task must be a PoolPutTask")
        if connector is None:
            raise TypeError("connector must not be None")
        if task.task_id in self._ledger:
            raise ValueError(f"duplicate put task id {task.task_id!r}")

        pinned = False
        submitted = False
        try:
            self._pin(seq)
            pinned = True
            submitted = bool(self._submit(connector, task))
        except Exception:
            LOGGER.warning(
                "KV pool put submission failed for request %s",
                task.request_id,
                exc_info=True,
            )
            submitted = False

        if not submitted:
            if pinned:
                self._safe_unpin(seq)
            return False

        self._ledger[task.task_id] = _PutEntry(
            task=task,
            seq=seq,
            connector=connector,
            event=kv_write_done_event,
        )
        self._connectors[id(connector)] = connector
        self._event_add(kv_write_done_event)
        return True

    def poll_puts(
        self, completions: Sequence[PutCompletion] | None = None
    ) -> list[PutCompletion]:
        """Consume completions and unpin their sequences exactly once."""
        if completions is None:
            completions = self._collect_completions()

        processed: list[PutCompletion] = []
        for completion in completions:
            task = getattr(completion, "task", None)
            if not isinstance(task, PoolPutTask):
                LOGGER.warning("ignoring malformed KV pool put completion")
                continue
            entry = self._ledger.get(task.task_id)
            if entry is None or entry.done:
                continue

            entry.done = True
            self._ledger.pop(task.task_id, None)
            self._safe_unpin(entry.seq)
            try:
                if self._on_put_complete is not None:
                    self._on_put_complete(completion)
            except Exception:
                LOGGER.warning(
                    "KV pool put completion hook failed for request %s",
                    task.request_id,
                    exc_info=True,
                )
            finally:
                self._event_release(entry.event)
            processed.append(completion)
        return processed

    def discard_request(self, request_id: str) -> int:
        """Drop every pending put for a terminal request and release its pins."""
        wanted = str(request_id)
        discarded = 0
        for task_id, entry in list(self._ledger.items()):
            if entry.task.request_id != wanted:
                continue
            entry.done = True
            self._ledger.pop(task_id, None)
            self._safe_unpin(entry.seq)
            self._event_release(entry.event)
            discarded += 1

        for connector in list(self._connectors.values()):
            discard = getattr(connector, "discard_request", None)
            if not callable(discard):
                continue
            try:
                discard(wanted)
            except Exception:
                LOGGER.warning(
                    "KV pool connector discard failed for request %s",
                    wanted,
                    exc_info=True,
                )
        return discarded

    def release_put_pins(self) -> int:
        """Unpin everything, set outstanding write-done events, clear state.

        Used during engine shutdown and as a last-resort cleanup path.
        """
        released = 0
        for task_id, entry in list(self._ledger.items()):
            entry.done = True
            self._ledger.pop(task_id, None)
            self._safe_unpin(entry.seq)
            self._event_release(entry.event)
            released += 1
        self._connectors.clear()
        return released

    def close(self) -> int:
        """Alias for :meth:`release_put_pins` used by engine teardown."""
        return self.release_put_pins()

    def _build_task(self, connector: Any, seq: Any) -> PoolPutTask | None:
        builder = getattr(connector, "build_put_task", None)
        if builder is None:
            builder = getattr(connector, "make_put_task", None)
        if not callable(builder):
            raise TypeError(
                "connector must provide build_put_task(seq) or make_put_task(seq)"
            )
        return builder(seq)

    def _submit(self, connector: Any, task: PoolPutTask) -> bool:
        submit = getattr(connector, "submit_put_task", None)
        if submit is None:
            submit = getattr(connector, "submit_task", None)
        if not callable(submit):
            raise TypeError(
                "connector must provide submit_put_task(task) or submit_task(task)"
            )
        return bool(submit(task))

    def _collect_completions(self) -> list[PutCompletion]:
        completions: list[PutCompletion] = []
        for connector in list(self._connectors.values()):
            getter = getattr(connector, "get_put_finished", None)
            if getter is None:
                getter = getattr(connector, "poll_puts", None)
            if not callable(getter):
                continue
            try:
                finished = getter()
            except Exception:
                LOGGER.warning(
                    "KV pool connector completion poll failed", exc_info=True
                )
                continue
            if finished:
                completions.extend(finished)
        return completions

    def _pin(self, seq: Any) -> None:
        if self._pin_callback is not None:
            self._pin_callback(seq)
            return
        pin = getattr(self._block_manager, "pin_blocks", None)
        if callable(pin):
            pin(seq)

    def _safe_unpin(self, seq: Any) -> None:
        try:
            self._unpin(seq)
        except Exception:
            LOGGER.warning("KV pool unpin failed", exc_info=True)

    def _unpin(self, seq: Any) -> None:
        if self._unpin_callback is not None:
            self._unpin_callback(seq)
            return
        unpin = getattr(self._block_manager, "unpin_blocks", None)
        if callable(unpin):
            unpin(seq)

    def _event_add(self, event: Any | None) -> None:
        if event is None:
            return
        key = id(event)
        ref = self._events.get(key)
        if ref is None:
            self._events[key] = [event, 1]
        else:
            ref[1] += 1

    def _event_pending(self, event: Any) -> bool:
        ref = self._events.get(id(event))
        return ref is not None and ref[1] > 0

    def _event_release(self, event: Any | None) -> None:
        if event is None:
            return
        key = id(event)
        ref = self._events.get(key)
        if ref is None:
            return
        ref[1] -= 1
        if ref[1] <= 0:
            self._events.pop(key, None)
            _set_event(event)


def _set_event(event: Any) -> None:
    setter = getattr(event, "set", None)
    if not callable(setter):
        return
    try:
        setter()
    except Exception:
        LOGGER.warning("KV pool write-done event set failed", exc_info=True)


__all__ = ["KVPoolCoordinator", "PutConnector"]
