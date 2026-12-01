from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int, max_num_seqs: int, enable_prefix_caching: bool = True):
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.num_blocks = num_blocks
        self.num_state_slots = max_num_seqs
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.free_state_slots: deque[int] = deque(range(max_num_seqs))
        self.used_state_slots: set[int] = set()
        # Pins protect a block while a pool put or TE pull reads from it. A
        # pinned block stays in ``used_block_ids`` even after its last
        # reference is dropped, so it is never handed out again.
        self.pin_counts: dict[int, int] = {}

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        if self.pin_counts.get(block_id, 0) > 0:
            # Keep the block reserved (still in ``used_block_ids``) until the
            # pool put or TE pull that pinned it has finished.
            return
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def _release_block(self, block_id: int) -> bool:
        """Drop one reference to ``block_id``; return True when it was freed."""
        if block_id not in self.used_block_ids:
            return False
        block = self.blocks[block_id]
        if block.ref_count <= 0:
            return False
        block.ref_count -= 1
        if block.ref_count > 0:
            return False
        self._deallocate_block(block_id)
        return block_id not in self.used_block_ids

    def _is_pinned(self, block_id: int) -> bool:
        return self.pin_counts.get(block_id, 0) > 0

    @staticmethod
    def _resolve_block_ids(target) -> list[int]:
        """Accept a Sequence, a single block id, or an iterable of ids."""
        if isinstance(target, Sequence):
            return [int(block_id) for block_id in target.block_table]
        if isinstance(target, int) and not isinstance(target, bool):
            return [target]
        return [int(block_id) for block_id in target]

    def _check_block_id(self, block_id: int) -> int:
        block_id = int(block_id)
        if not 0 <= block_id < self.num_blocks:
            raise ValueError(
                f"block_id must be in [0, {self.num_blocks}), got {block_id}"
            )
        return block_id

    def allocate_blocks(self, num_blocks: int) -> list[int]:
        """Reserve ``num_blocks`` free blocks and return their ids."""
        if isinstance(num_blocks, bool) or not isinstance(num_blocks, int):
            raise TypeError("num_blocks must be an integer")
        if num_blocks < 0:
            raise ValueError(f"num_blocks must be non-negative, got {num_blocks}")
        if len(self.free_block_ids) < num_blocks:
            raise ValueError(
                f"cannot allocate {num_blocks} blocks, "
                f"only {len(self.free_block_ids)} free"
            )
        return [self._allocate_block() for _ in range(num_blocks)]

    def attach_blocks(self, seq: Sequence, block_ids, state_slot: int | None = None):
        """Attach already-allocated blocks to ``seq``.

        The blocks keep a single reference. Prefix hashes are seeded when
        prefix caching is enabled so a later request can hit this prefix
        without recomputing it.
        """
        block_ids = [self._check_block_id(block_id) for block_id in block_ids]
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count = max(block.ref_count, 1)
            else:
                if block_id in self.free_block_ids:
                    self.free_block_ids.remove(block_id)
                block.reset()
                self.used_block_ids.add(block_id)
        seq.block_table = block_ids
        if state_slot is not None:
            self.attach_state_slot(seq, state_slot)
        elif seq.state_slot == -1:
            seq.state_slot = self.allocate_state_slot()
        if self.enable_prefix_caching:
            self._seed_prefix_hashes(seq, block_ids)

    def _seed_prefix_hashes(self, seq: Sequence, block_ids: list[int]):
        h = -1
        for index, block_id in enumerate(block_ids):
            if (index + 1) * self.block_size > seq.num_tokens:
                break
            token_ids = seq.block(index)
            h = self.compute_hash(token_ids, h)
            block = self.blocks[block_id]
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block_id

    def deallocate_blocks(self, block_ids):
        """Drop one reference per block, freeing those no longer referenced."""
        freed = []
        for block_id in self._resolve_block_ids(block_ids):
            block_id = self._check_block_id(block_id)
            if self._release_block(block_id):
                freed.append(block_id)
        return freed

    def pin_blocks(self, block_ids):
        """Prevent the given blocks (or a sequence's blocks) from being reused."""
        for block_id in self._resolve_block_ids(block_ids):
            block_id = self._check_block_id(block_id)
            if block_id not in self.used_block_ids:
                raise ValueError(f"cannot pin free block {block_id}")
            self.pin_counts[block_id] = self.pin_counts.get(block_id, 0) + 1

    def unpin_blocks(self, block_ids):
        """Release pins and free blocks whose last reference is already gone."""
        for block_id in self._resolve_block_ids(block_ids):
            block_id = self._check_block_id(block_id)
            count = self.pin_counts.get(block_id, 0)
            if count <= 0:
                continue
            if count == 1:
                self.pin_counts.pop(block_id, None)
            else:
                self.pin_counts[block_id] = count - 1
            if (
                block_id not in self.pin_counts
                and block_id in self.used_block_ids
                and self.blocks[block_id].ref_count == 0
            ):
                self._deallocate_block(block_id)

    def allocate_state_slot(self) -> int:
        if not self.free_state_slots:
            raise ValueError("no free state slots")
        slot = self.free_state_slots.popleft()
        self.used_state_slots.add(slot)
        return slot

    def attach_state_slot(self, seq: Sequence, state_slot: int):
        state_slot = int(state_slot)
        if not 0 <= state_slot < self.num_state_slots:
            raise ValueError(
                f"state_slot must be in [0, {self.num_state_slots}), "
                f"got {state_slot}"
            )
        if seq.state_slot == state_slot:
            self.used_state_slots.add(state_slot)
            return
        if seq.state_slot != -1:
            self.deallocate_state_slot(seq.state_slot)
        # The caller already reserved the slot (pool get / TE decode) or it is
        # still free; either way it becomes owned by ``seq`` from now on.
        if state_slot in self.free_state_slots:
            self.free_state_slots.remove(state_slot)
        self.used_state_slots.add(state_slot)
        seq.state_slot = state_slot

    def deallocate_state_slot(self, state_slot: int):
        if state_slot < 0 or state_slot not in self.used_state_slots:
            return
        self.used_state_slots.discard(state_slot)
        self.free_state_slots.append(state_slot)

    def can_allocate(self, seq: Sequence) -> int:
        if seq.state_slot == -1 and not self.free_state_slots:
            return -1
        if not self.enable_prefix_caching:
            if len(self.free_block_ids) < seq.num_blocks:
                return -1
            return 0
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if (
                block_id == -1
                or self._is_pinned(block_id)
                or self.blocks[block_id].token_ids != token_ids
            ):
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        if seq.state_slot == -1:
            seq.state_slot = self.allocate_state_slot()
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def import_sequence(self, seq: Sequence, num_blocks: int) -> list[int]:
        assert not seq.block_table
        block_ids = self.allocate_blocks(num_blocks)
        if seq.state_slot == -1:
            seq.state_slot = self.allocate_state_slot()
        seq.block_table = block_ids
        return block_ids

    def import_prefix_blocks(self, seq: Sequence, num_blocks: int) -> list[int]:
        assert not seq.block_table
        block_ids = self.allocate_blocks(num_blocks)
        self.attach_blocks(seq, block_ids)
        return block_ids

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            self._release_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()
        if seq.state_slot != -1:
            self.deallocate_state_slot(seq.state_slot)
            seq.state_slot = -1

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        if not self.enable_prefix_caching:
            return
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
