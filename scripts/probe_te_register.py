"""Probe Mooncake TransferEngine registration on Ascend device memory.

The P/D path registers a large KV tensor plus small recurrent-state tensors.
This probe reports which registration granularity Ascend HIXL accepts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch_npu  # noqa: F401 - registers the npu device


def align_down(value: int, align: int) -> int:
    return value // align * align


def align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def try_register(engine, label: str, ptr: int, size: int) -> None:
    ret = int(engine.register_memory(ptr, size))
    if ret == 0:
        engine.unregister_memory(ptr)
    print(f"{label}: ptr={ptr:#x} size={size} ret={ret}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", default=os.environ.get("MOONCAKE_CONFIG_PATH"))
    args = parser.parse_args()
    if not args.config:
        print("MOONCAKE_CONFIG_PATH or --config is required", file=sys.stderr)
        return 2

    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    torch.npu.set_device(args.device)

    from mooncake.engine import TransferEngine

    engine = TransferEngine()
    ret = int(
        engine.initialize(
            config["local_hostname"],
            config["metadata_server"],
            config.get("protocol", "ascend"),
            config.get("device_name", ""),
        )
    )
    print(f"initialize ret={ret}", flush=True)
    if ret != 0:
        return 1

    for nbytes in (36 * 1024, 1024 * 1024, 4 * 1024 * 1024, 32 * 1024 * 1024):
        tensor = torch.zeros(nbytes, dtype=torch.uint8, device=f"npu:{args.device}")
        ptr = int(tensor.data_ptr())
        print(f"alloc size={nbytes} ptr={ptr:#x} mod2m={ptr % (2 << 20)}", flush=True)
        try_register(engine, f"exact/{nbytes}", ptr, nbytes)
        for align in (512 << 10, 1 << 20, 2 << 20, 4 << 20):
            base = align_down(ptr, align)
            size = align_up(ptr + nbytes, align) - base
            if base == ptr and size == nbytes:
                continue
            try_register(engine, f"aligned{ align >> 20 }m/{nbytes}", base, size)
        del tensor

    padded = torch.zeros((4 << 20), dtype=torch.uint8, device=f"npu:{args.device}")
    print(f"padded ptr={int(padded.data_ptr()):#x}", flush=True)
    try_register(engine, "padded/4m", int(padded.data_ptr()), 4 << 20)

    # Mimic the model: several small state tensors allocated after a large KV
    # tensor. Report whether the enclosing aligned block is registrable.
    kv = torch.zeros((512 << 20), dtype=torch.uint8, device=f"npu:{args.device}")
    print(f"kv ptr={int(kv.data_ptr()):#x} size={kv.nbytes}", flush=True)
    try_register(engine, "kv/512m", int(kv.data_ptr()), int(kv.nbytes))
    keep = []
    for index in range(4):
        tensor = torch.zeros(36 * 1024, dtype=torch.uint8, device=f"npu:{args.device}")
        keep.append(tensor)
        ptr = int(tensor.data_ptr())
        print(
            f"small{index} ptr={ptr:#x} mod2m={ptr % (2 << 20)}",
            flush=True,
        )
        try_register(engine, f"small{index}/exact", ptr, int(tensor.nbytes))
        for align in (2 << 20, 4 << 20):
            base = align_down(ptr, align)
            size = align_up(ptr + int(tensor.nbytes), align) - base
            try_register(
                engine, f"small{index}/aligned{align >> 20}m", base, size
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
