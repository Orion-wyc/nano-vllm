import atexit
from collections.abc import Mapping
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


def _prefix_field(prefix, name, default=None):
    if isinstance(prefix, Mapping):
        return prefix.get(name, default)
    return getattr(prefix, name, default)


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        runner = getattr(self, "model_runner", None)
        if runner is None:
            return
        runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        self._validate_request(prompt, sampling_params)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def _validate_request(self, prompt, sampling_params):
        if not prompt:
            raise ValueError("prompt must contain at least one token")
        if sampling_params.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if len(prompt) + sampling_params.max_tokens > self.config.max_model_len:
            raise ValueError("prompt length plus max_tokens exceeds max_model_len")
        if (len(prompt) + self.config.kvcache_block_size - 1) // self.config.kvcache_block_size > self.config.num_kvcache_blocks:
            raise ValueError("prompt exceeds available KV cache capacity")

    def step_updates(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        updates = [(seq.seq_id, list(seq.completion_token_ids), seq.is_finished) for seq in seqs]
        return updates, num_tokens

    def step(self):
        updates, num_tokens = self.step_updates()
        outputs = [(seq_id, token_ids) for seq_id, token_ids, finished in updates if finished]
        return outputs, num_tokens

    def abort_request(self, seq_id: int) -> bool:
        return self.scheduler.abort(seq_id)

    def has_work(self) -> bool:
        return not self.scheduler.is_finished()

    def _held_seqs(self) -> dict:
        held = getattr(self, "_held", None)
        if held is None:
            held = {}
            self._held = held
        return held

    def held_sequence(self, seq_id: int):
        """Return the sequence kept alive by ``hold_blocks``, if any."""
        return self._held_seqs().get(int(seq_id))

    def held_count(self) -> int:
        return len(self._held_seqs())

    def release_held(self, seq_id: int) -> bool:
        """Detach a held sequence and give its blocks and state slot back."""
        seq = self._held_seqs().pop(int(seq_id), None)
        if seq is None:
            return False
        self.scheduler.block_manager.deallocate(seq)
        return True

    def _hold_or_abort(self, seq: Sequence, hold_blocks: bool):
        if hold_blocks and not seq.is_finished:
            self.scheduler.detach(seq.seq_id)
            self._held_seqs()[seq.seq_id] = seq
        else:
            self.scheduler.abort(seq.seq_id)

    def prefill(self, prompt, sampling_params, hold_blocks: bool = False):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        self._validate_request(prompt, sampling_params)
        seq = Sequence(prompt, sampling_params)
        if hold_blocks:
            seq.ignore_eos = True
            seq.max_tokens = max(seq.max_tokens, seq.num_prompt_tokens + 2)
        self.scheduler.add(seq)
        while not seq.is_finished and seq.num_cached_tokens < seq.num_prompt_tokens:
            seqs, is_prefill = self.scheduler.schedule()
            assert is_prefill and len(seqs) == 1 and seqs[0] is seq
            token_ids = self.model_runner.call("run", seqs, True)
            self.scheduler.postprocess(seqs, token_ids, True)
        block_ids = list(seq.block_table)
        kv = self.model_runner.call("export_kv", block_ids) if block_ids else None
        state = self.model_runner.call("export_state", seq.state_slot) if seq.state_slot >= 0 else None
        result = {
            "seq_id": seq.seq_id,
            "token_ids": list(seq.token_ids),
            "prompt_token_ids": list(seq.token_ids[:seq.num_prompt_tokens]),
            "num_prompt_tokens": seq.num_prompt_tokens,
            "block_table": block_ids,
            "state_slot": seq.state_slot,
            "kv": kv,
            "state": state,
            "sampling_params": sampling_params,
            "finished": seq.is_finished,
            "held": hold_blocks and not seq.is_finished,
        }
        self._hold_or_abort(seq, hold_blocks)
        return result

    def prefill_with_prefix(
        self,
        prompt,
        sampling_params,
        prefix=None,
        on_block_complete=None,
        state_snapshot: bool = False,
        hold_blocks: bool = True,
        prefix_block_ids=None,
        kv_loaded: bool = False,
        prefix_state_slot: int | None = None,
    ):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        self._validate_request(prompt, sampling_params)
        seq = Sequence(prompt, sampling_params)
        block_size = self.config.kvcache_block_size
        block_manager = self.scheduler.block_manager
        prefix_blocks = 0
        prefix_tokens = 0
        if prefix_block_ids is not None:
            prefix_block_ids = [int(block_id) for block_id in prefix_block_ids]
            prefix_blocks = len(prefix_block_ids)
            if prefix is not None:
                declared = int(_prefix_field(prefix, "num_blocks", prefix_blocks))
                if declared != prefix_blocks:
                    raise ValueError(
                        "prefix num_blocks does not match prefix_block_ids"
                    )
        elif prefix is not None:
            prefix_blocks = int(_prefix_field(prefix, "num_blocks", 0))
        if prefix_blocks > 0:
            if prefix is not None:
                prefix_tokens = int(
                    _prefix_field(prefix, "num_tokens", prefix_blocks * block_size)
                )
            else:
                prefix_tokens = prefix_blocks * block_size
            if prefix_tokens != prefix_blocks * block_size:
                raise ValueError("prefix num_tokens must equal num_blocks * kvcache_block_size")
            if prefix_tokens >= len(prompt) + 1:
                raise ValueError("prefix must not be longer than the prompt")
            if prefix_block_ids is not None:
                slot = (
                    None
                    if prefix_state_slot is None or int(prefix_state_slot) < 0
                    else int(prefix_state_slot)
                )
                block_manager.attach_blocks(seq, prefix_block_ids, state_slot=slot)
            else:
                block_manager.import_prefix_blocks(seq, prefix_blocks)
            if not kv_loaded:
                block_tensors = _prefix_field(prefix, "block_tensors")
                if block_tensors:
                    self.model_runner.call("import_kv_blocks", list(seq.block_table), block_tensors)
                prefix_state = _prefix_field(prefix, "state")
                if prefix_state is not None:
                    self.model_runner.call("import_state", seq.state_slot, prefix_state)
            seq.num_cached_tokens = prefix_tokens
            if seq.num_cached_tokens >= len(prompt):
                seq.num_cached_tokens = len(prompt) - 1
            while len(seq.block_table) < seq.num_blocks:
                seq.block_table.append(block_manager._allocate_block())
        if hold_blocks:
            seq.ignore_eos = True
            seq.max_tokens = max(seq.max_tokens, seq.num_prompt_tokens + 2)
        seq.state_snapshot = None
        self.scheduler.add(seq)
        while not seq.is_finished and seq.num_cached_tokens < seq.num_prompt_tokens:
            seqs, is_prefill = self.scheduler.schedule()
            assert is_prefill and len(seqs) == 1 and seqs[0] is seq
            token_ids = self.model_runner.call("run", seqs, True)
            self.scheduler.postprocess(seqs, token_ids, True)
            if on_block_complete is not None and seq.num_cached_tokens % block_size == 0 and seq.num_cached_tokens < seq.num_prompt_tokens:
                if state_snapshot:
                    seq.state_snapshot = self.model_runner.call("export_state", seq.state_slot)
                on_block_complete(seq)
        block_ids = list(seq.block_table)
        kv = self.model_runner.call("export_kv", block_ids) if block_ids else None
        state = self.model_runner.call("export_state", seq.state_slot) if seq.state_slot >= 0 else None
        result = {
            "seq_id": seq.seq_id,
            "token_ids": list(seq.token_ids),
            "prompt_token_ids": list(seq.token_ids[:seq.num_prompt_tokens]),
            "num_prompt_tokens": seq.num_prompt_tokens,
            "block_table": block_ids,
            "state_slot": seq.state_slot,
            "kv": kv,
            "state": state,
            "sampling_params": sampling_params,
            "finished": seq.is_finished,
            "held": hold_blocks and not seq.is_finished,
            "prefix_blocks": prefix_blocks,
            "prefix_tokens": prefix_tokens,
        }
        self._hold_or_abort(seq, hold_blocks)
        return result

    def import_prefilled_blocks(
        self,
        token_ids,
        num_prompt_tokens: int,
        block_ids,
        state_slot: int | None,
        sampling_params: SamplingParams,
    ):
        """Attach already-filled blocks (and state) and resume decoding."""
        token_ids = list(token_ids)
        num_prompt_tokens = int(num_prompt_tokens)
        if num_prompt_tokens < 0 or num_prompt_tokens >= len(token_ids):
            raise ValueError(
                "num_prompt_tokens must leave at least one completion token: "
                f"{num_prompt_tokens} vs {len(token_ids)} token ids"
            )
        block_ids = [int(block_id) for block_id in block_ids]
        block_manager = self.scheduler.block_manager
        sp = sampling_params if sampling_params is not None else SamplingParams()
        seq = Sequence(token_ids, sp)
        seq.num_prompt_tokens = num_prompt_tokens
        slot = None if state_slot is None else int(state_slot)
        try:
            block_manager.attach_blocks(
                seq, block_ids, state_slot=slot if slot is not None and slot >= 0 else None
            )
            while len(seq.block_table) < seq.num_blocks:
                seq.block_table.append(block_manager.allocate_blocks(1)[0])
            seq.num_cached_tokens = num_prompt_tokens
            seq.num_scheduled_tokens = 0
            seq.is_prefill = True
            seq.status = SequenceStatus.WAITING
            self.scheduler.add(seq)
        except BaseException:
            block_manager.deallocate(seq)
            raise
        return seq.seq_id, list(seq.completion_token_ids)

    def import_prefilled(self, result):
        if result.get("finished"):
            if result.get("held") and result.get("seq_id") is not None:
                self.release_held(result["seq_id"])
            return None, list(result["token_ids"][result["num_prompt_tokens"]:])
        sp = result["sampling_params"]
        seq = Sequence(result["token_ids"], sp)
        seq.num_prompt_tokens = result["num_prompt_tokens"]
        seq.num_cached_tokens = result["num_prompt_tokens"]
        seq.num_scheduled_tokens = 0
        seq.is_prefill = True
        seq.status = SequenceStatus.WAITING
        block_ids = self.scheduler.block_manager.import_sequence(seq, len(result["block_table"]))
        self.model_runner.call("import_kv", block_ids, result["kv"])
        while len(seq.block_table) < seq.num_blocks:
            seq.block_table.append(self.scheduler.block_manager._allocate_block())
        if result.get("state") is not None:
            self.model_runner.call("import_state", seq.state_slot, result["state"])
        if result.get("held") and result.get("seq_id") is not None:
            # ``prefill_with_prefix`` kept the source blocks alive; the KV is
            # now copied into ``seq``'s own blocks, so the source is done.
            self.release_held(result["seq_id"])
        self.scheduler.add(seq)
        return seq.seq_id, list(seq.completion_token_ids)

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
