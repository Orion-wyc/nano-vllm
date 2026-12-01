from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace

from nanovllm.serving.kv_pool import GetItem, PutItem
from nanovllm.serving.kv_pool_worker import (
    KVLoadTask,
    KVPoolWorker,
    PoolPutTask,
    PutCompletion,
)
from nanovllm.serving.pool_coordinator import KVPoolCoordinator


def load_task(request_id="r1", keys=("a",)):
    return KVLoadTask(
        request_id,
        tuple(GetItem(key, ((0x1000, 8),)) for key in keys),
    )


def put_task(request_id="r1", keys=("a",)):
    return PoolPutTask(
        request_id,
        tuple(PutItem(key, ((0x1000, 8),)) for key in keys),
    )


def wait_for(drain, count, timeout=3.0):
    deadline = time.monotonic() + timeout
    collected = []
    while time.monotonic() < deadline:
        collected.extend(drain())
        if len(collected) >= count:
            return collected
        time.sleep(0.005)
    raise AssertionError(f"expected {count} completions, got {len(collected)}")


class FakePoolClient:
    def __init__(self):
        self.get_results: dict[str, list[bool]] = {}
        self.put_results: dict[str, list[bool]] = {}
        self.get_exception: Exception | None = None
        self.put_exception: Exception | None = None
        self.get_calls: list[tuple[str, ...]] = []
        self.put_calls: list[tuple[str, ...]] = []

    def get(self, items):
        self.get_calls.append(tuple(item.key for item in items))
        if self.get_exception is not None:
            raise self.get_exception
        return self.get_results.pop(tuple(item.key for item in items), [True] * len(items))

    def put(self, items):
        self.put_calls.append(tuple(item.key for item in items))
        if self.put_exception is not None:
            raise self.put_exception
        return self.put_results.pop(tuple(item.key for item in items), [True] * len(items))


class BlockingClient:
    def __init__(self):
        self.get_started = threading.Event()
        self.get_release = threading.Event()
        self.put_started = threading.Event()
        self.put_release = threading.Event()

    def get(self, items):
        self.get_started.set()
        self.get_release.wait(3)
        return [True] * len(items)

    def put(self, items):
        self.put_started.set()
        self.put_release.wait(3)
        return [True] * len(items)


class WorkerLoadTests(unittest.TestCase):
    def test_load_completion_success_and_partial_miss(self):
        client = FakePoolClient()
        worker = KVPoolWorker(client)
        try:
            client.get_results[("a", "b")] = [True, False]
            first = load_task("r1", ("a", "b"))
            second = load_task("r2", ("c",))
            self.assertTrue(worker.submit_load_task(first))
            self.assertTrue(worker.submit_load_task(second))

            done = wait_for(worker.get_finished, 2)
        finally:
            worker.close()

        by_request = {completion.task.request_id: completion for completion in done}
        self.assertFalse(by_request["r1"].success)
        self.assertEqual(by_request["r1"].error, "kv pool get miss")
        self.assertTrue(by_request["r2"].success)
        self.assertIsNone(by_request["r2"].error)
        self.assertEqual(len(done), 2)

    def test_load_failure_is_published_once_and_thread_survives(self):
        client = FakePoolClient()
        client.get_exception = RuntimeError("boom")
        worker = KVPoolWorker(client)
        try:
            self.assertTrue(worker.submit_load_task(load_task()))
            done = wait_for(worker.get_finished, 1)
            self.assertFalse(done[0].success)
            self.assertIn("RuntimeError", done[0].error)
            self.assertIn("boom", done[0].error)
            self.assertEqual(worker.get_finished(), [])

            client.get_exception = None
            client.get_results[("b",)] = [True]
            self.assertTrue(worker.submit_load_task(load_task("r2", ("b",))))
            recovered = wait_for(worker.get_finished, 1)
            self.assertTrue(recovered[0].success)
        finally:
            worker.close()

    def test_get_queue_is_bounded_and_non_blocking(self):
        client = BlockingClient()
        worker = KVPoolWorker(client, queue_size=1)
        try:
            self.assertTrue(worker.submit_load_task(load_task("r1")))
            self.assertTrue(client.get_started.wait(2))
            self.assertTrue(worker.submit_load_task(load_task("r2")))
            self.assertFalse(worker.submit_load_task(load_task("r3")))
            client.get_release.set()
            done = wait_for(worker.get_finished, 2)
            self.assertEqual(
                sorted(completion.task.request_id for completion in done),
                ["r1", "r2"],
            )
        finally:
            client.get_release.set()
            worker.close()


class WorkerPutTests(unittest.TestCase):
    def test_put_completion_success_and_failure(self):
        client = FakePoolClient()
        worker = KVPoolWorker(client)
        try:
            client.put_results[("a",)] = [True]
            client.put_results[("b",)] = [False]
            self.assertTrue(worker.submit_put_task(put_task("r1", ("a",))))
            self.assertTrue(worker.submit_put_task(put_task("r2", ("b",))))
            done = wait_for(worker.get_put_finished, 2)
        finally:
            worker.close()

        by_request = {completion.task.request_id: completion for completion in done}
        self.assertTrue(by_request["r1"].success)
        self.assertFalse(by_request["r2"].success)
        self.assertEqual(by_request["r2"].error, "kv pool put failed")

    def test_put_exception_is_published_once(self):
        client = FakePoolClient()
        client.put_exception = RuntimeError("disk gone")
        worker = KVPoolWorker(client)
        try:
            self.assertTrue(worker.submit_put_task(put_task()))
            done = wait_for(worker.get_put_finished, 1)
            self.assertFalse(done[0].success)
            self.assertIn("disk gone", done[0].error)
            self.assertEqual(worker.get_put_finished(), [])
        finally:
            worker.close()

    def test_put_queue_is_bounded_and_non_blocking(self):
        client = BlockingClient()
        worker = KVPoolWorker(client, queue_size=1)
        try:
            self.assertTrue(worker.submit_put_task(put_task("r1")))
            self.assertTrue(client.put_started.wait(2))
            self.assertTrue(worker.submit_put_task(put_task("r2")))
            self.assertFalse(worker.submit_put_task(put_task("r3")))
            client.put_release.set()
            done = wait_for(worker.get_put_finished, 2)
            self.assertEqual(len(done), 2)
        finally:
            client.put_release.set()
            worker.close()


class WorkerLifecycleTests(unittest.TestCase):
    def test_close_is_idempotent_and_rejects_submissions(self):
        worker = KVPoolWorker(FakePoolClient())
        worker.close()
        worker.close()

        self.assertTrue(worker.closed)
        self.assertFalse(worker.submit_load_task(load_task()))
        self.assertFalse(worker.submit_put_task(put_task()))
        self.assertFalse(worker._load_thread.is_alive())
        self.assertFalse(worker._put_thread.is_alive())

    def test_device_binding_hook_runs_per_thread(self):
        devices = []
        lock = threading.Lock()

        def binder(device):
            with lock:
                devices.append(device)

        worker = KVPoolWorker(
            FakePoolClient(), device=3, device_binder=binder
        )
        try:
            deadline = time.monotonic() + 2
            while len(devices) < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(devices, [3, 3])
        finally:
            worker.close()

    def test_task_validation(self):
        worker = KVPoolWorker(FakePoolClient())
        try:
            with self.assertRaises(TypeError):
                worker.submit_load_task(put_task())
            with self.assertRaises(TypeError):
                worker.submit_put_task(load_task())
        finally:
            worker.close()


class FakeBlockManager:
    def __init__(self):
        self.pinned = []
        self.unpinned = []

    def pin_blocks(self, seq):
        self.pinned.append(seq)

    def unpin_blocks(self, seq):
        self.unpinned.append(seq)


class FakeConnector:
    def __init__(self):
        self.tasks: list[PoolPutTask] = []
        self.completions: list[PutCompletion] = []
        self.discarded: list[str] = []
        self.accept = True

    def build_put_task(self, seq):
        if getattr(seq, "skip", False):
            return None
        return PoolPutTask(
            request_id=str(seq.request_id),
            items=(PutItem(f"kv-{seq.seq_id}", ((0x1000, 16),)),),
            seq_id=seq.seq_id,
        )

    def submit_put_task(self, task):
        if not self.accept:
            return False
        self.tasks.append(task)
        return True

    def get_put_finished(self):
        finished = self.completions
        self.completions = []
        return finished

    def discard_request(self, request_id):
        self.discarded.append(str(request_id))


def seq(seq_id, request_id):
    return SimpleNamespace(seq_id=seq_id, request_id=request_id)


class CoordinatorSubmitTests(unittest.TestCase):
    def test_submit_pins_tracks_and_poll_unpins(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(blocks)
        event = threading.Event()
        request_seq = seq(1, "r1")

        tasks = coordinator.submit_puts([request_seq], connector, event)

        self.assertEqual(len(tasks), 1)
        self.assertEqual(coordinator.pending_count, 1)
        self.assertEqual(blocks.pinned, [request_seq])
        self.assertFalse(event.is_set())

        completion = PutCompletion(tasks[0], True)
        connector.completions = [completion]
        processed = coordinator.poll_puts()

        self.assertEqual(processed, [completion])
        self.assertEqual(coordinator.pending_count, 0)
        self.assertEqual(blocks.unpinned, [request_seq])
        self.assertTrue(event.is_set())
        self.assertEqual(connector.tasks, tasks)

    def test_failed_completion_still_unpins_and_notifies(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        seen = []
        coordinator = KVPoolCoordinator(
            blocks, on_put_complete=seen.append
        )
        event = threading.Event()

        task = coordinator.submit_puts([seq(1, "r1")], connector, event)[0]
        failure = PutCompletion(task, False, "put failed")
        connector.completions = [failure]
        processed = coordinator.poll_puts()

        self.assertEqual(processed, [failure])
        self.assertEqual(seen, [failure])
        self.assertEqual(blocks.unpinned, [blocks.pinned[0]])
        self.assertTrue(event.is_set())

    def test_submit_rejection_unpins_and_completes_event_immediately(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        connector.accept = False
        coordinator = KVPoolCoordinator(blocks)
        event = threading.Event()

        tasks = coordinator.submit_puts([seq(1, "r1")], connector, event)

        self.assertEqual(tasks, [])
        self.assertEqual(coordinator.pending_count, 0)
        self.assertEqual(len(blocks.pinned), 1)
        self.assertEqual(blocks.unpinned, blocks.pinned)
        self.assertTrue(event.is_set())

    def test_skipped_sequence_does_not_pin(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(blocks)
        event = threading.Event()
        skipped = seq(1, "r1")
        skipped.skip = True

        self.assertEqual(
            coordinator.submit_puts([skipped], connector, event), []
        )
        self.assertEqual(blocks.pinned, [])
        self.assertTrue(event.is_set())

    def test_pin_unpin_callbacks_override_block_manager(self):
        pinned = []
        unpinned = []
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(
            object(), pin_callback=pinned.append, unpin_callback=unpinned.append
        )
        request_seq = seq(1, "r1")

        task = coordinator.submit_puts([request_seq], connector)[0]
        connector.completions = [PutCompletion(task, True)]
        coordinator.poll_puts()

        self.assertEqual(pinned, [request_seq])
        self.assertEqual(unpinned, [request_seq])


class CoordinatorEventAndCleanupTests(unittest.TestCase):
    def test_event_waits_for_all_tasks_across_submissions(self):
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(FakeBlockManager())
        event = threading.Event()

        first = coordinator.submit_puts([seq(1, "r1")], connector, event)[0]
        second = coordinator.submit_puts([seq(2, "r1")], connector, event)[0]
        self.assertFalse(event.is_set())

        connector.completions = [PutCompletion(first, True)]
        coordinator.poll_puts()
        self.assertFalse(event.is_set())
        self.assertEqual(coordinator.pending_count, 1)

        connector.completions = [PutCompletion(second, True)]
        coordinator.poll_puts()
        self.assertTrue(event.is_set())
        self.assertEqual(coordinator.pending_count, 0)

    def test_empty_submission_does_not_complete_event_with_other_pending_tasks(self):
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(FakeBlockManager())
        event = threading.Event()

        task = coordinator.submit_puts([seq(1, "r1")], connector, event)[0]
        self.assertEqual(coordinator.submit_puts([], connector, event), [])
        self.assertFalse(event.is_set())

        connector.completions = [PutCompletion(task, True)]
        coordinator.poll_puts()
        self.assertTrue(event.is_set())

    def test_duplicate_completion_is_processed_exactly_once(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(blocks)
        task = coordinator.submit_puts([seq(1, "r1")], connector)[0]
        completion = PutCompletion(task, True)

        self.assertEqual(coordinator.poll_puts([completion, completion]), [completion])
        self.assertEqual(len(blocks.unpinned), 1)
        self.assertEqual(coordinator.poll_puts([completion]), [])

    def test_discard_request_cleans_only_terminal_request(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(blocks)
        event = threading.Event()
        first = seq(1, "r1")
        second = seq(2, "r1")
        other = seq(3, "r2")

        first_task = coordinator.submit_puts([first, second], connector, event)[0]
        other_task = coordinator.submit_puts([other], connector)[0]
        self.assertEqual(coordinator.pending_count, 3)

        discarded = coordinator.discard_request("r1")

        self.assertEqual(discarded, 2)
        self.assertEqual(coordinator.pending_count, 1)
        self.assertEqual(blocks.unpinned, [first, second])
        self.assertTrue(event.is_set())
        self.assertEqual(connector.discarded, ["r1"])

        connector.completions = [
            PutCompletion(first_task, True),
            PutCompletion(other_task, True),
        ]
        processed = coordinator.poll_puts()
        self.assertEqual(processed, [PutCompletion(other_task, True)])
        self.assertEqual(coordinator.pending_count, 0)

    def test_release_put_pins_on_close(self):
        blocks = FakeBlockManager()
        connector = FakeConnector()
        coordinator = KVPoolCoordinator(blocks)
        event = threading.Event()
        request_seqs = [seq(1, "r1"), seq(2, "r2")]

        tasks = coordinator.submit_puts(request_seqs, connector, event)
        self.assertEqual(len(tasks), 2)

        self.assertEqual(coordinator.release_put_pins(), 2)
        self.assertEqual(coordinator.pending_count, 0)
        self.assertEqual(blocks.unpinned, request_seqs)
        self.assertTrue(event.is_set())

        self.assertEqual(
            coordinator.poll_puts([PutCompletion(tasks[0], True)]), []
        )
        self.assertEqual(len(blocks.unpinned), 2)

    def test_duplicate_task_id_is_rejected_without_leaking_pin(self):
        blocks = FakeBlockManager()
        coordinator = KVPoolCoordinator(blocks)
        task = put_task("r1")

        class DuplicateConnector(FakeConnector):
            def build_put_task(self, request_seq):
                return task

        connector = DuplicateConnector()
        request_seq = seq(1, "r1")
        coordinator.submit_puts([request_seq], connector)

        with self.assertRaises(ValueError):
            coordinator.submit_puts([request_seq], connector)
        self.assertEqual(coordinator.pending_count, 1)
        self.assertEqual(len(blocks.pinned), 1)
        self.assertEqual(blocks.unpinned, [])


if __name__ == "__main__":
    unittest.main()
