"""Load test for the 2P A3 P/D deployment with pooled prefixes.

The script sends a mix of short unique prompts, medium prompts sharing a
1024-token prefix, and long prompts sharing a 2048-token prefix. All requests
stream, so it can report TTFT and TPOT in addition to end-to-end latency.
Prefix hit counters come from the router's ``GET /stats`` endpoint.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from transformers import AutoTokenizer

MEDIUM_PREFIX_TOKENS = 1024
LONG_PREFIX_TOKENS = 2048
SHORT_TOKENS = 96
SUFFIX_TOKENS = 128


@dataclass
class Result:
    family: str
    ok: bool
    ttft: float = 0.0
    tpot: float = 0.0
    total: float = 0.0
    tokens: int = 0
    finish_reason: str | None = None
    usage_seen: bool = False
    error: str | None = None


@dataclass
class Totals:
    lock: threading.Lock = field(default_factory=threading.Lock)
    results: list[Result] = field(default_factory=list)

    def add(self, result: Result) -> None:
        with self.lock:
            self.results.append(result)


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def fetch_stats(base_url: str) -> dict[str, int]:
    with urllib.request.urlopen(f"{base_url}/stats", timeout=30) as response:
        return json.load(response)


def build_token_pools(model: str):
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    base = (
        "The harbor was quiet at dawn and the fishing boats returned one by one, "
        "their lights fading as the sun climbed over the eastern hills. "
    )
    medium = tokenizer.encode(base * 40, add_special_tokens=True)[:MEDIUM_PREFIX_TOKENS]
    long_text = (
        "A research vessel crossed the northern sea, logging temperature, salinity, "
        "and the slow drift of ice while the crew repaired the winch on deck. "
    )
    long = tokenizer.encode(long_text * 80, add_special_tokens=True)[:LONG_PREFIX_TOKENS]
    if len(medium) < MEDIUM_PREFIX_TOKENS or len(long) < LONG_PREFIX_TOKENS:
        raise SystemExit("model tokenizer produced fewer tokens than requested")
    return tokenizer, medium, long


def unique_suffix(tokenizer, seed: int, length: int = SUFFIX_TOKENS) -> list[int]:
    text = (
        f"Request {seed} asks for a concise answer about item {seed * 7919} "
        "and its role in the surrounding narrative. "
    )
    ids = tokenizer.encode(text * 12, add_special_tokens=False)
    if len(ids) < length:
        raise RuntimeError("suffix token pool is too short")
    return ids[:length]


def short_prompt(tokenizer, seed: int) -> list[int]:
    text = f"Short independent question number {seed}: name a color and a shape."
    ids = tokenizer.encode(text * 8, add_special_tokens=False)
    return ids[:SHORT_TOKENS]


def stream_completion(
    base_url: str,
    model: str,
    token_ids: list[int],
    max_tokens: int,
    timeout: float,
    family: str,
) -> Result:
    payload = json.dumps(
        {
            "model": model,
            "prompt": token_ids,
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    first: float | None = None
    last: float | None = None
    tokens = 0
    usage_tokens = 0
    finish_reason = None
    usage_seen = False
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                event = json.loads(body)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                usage = event.get("usage") or {}
                if usage.get("completion_tokens"):
                    usage_tokens = int(usage["completion_tokens"])
                    usage_seen = True
                choices = event.get("choices") or []
                if not choices:
                    continue
                text = choices[0].get("text")
                if text is None:
                    text = (choices[0].get("delta") or {}).get("content") or ""
                if choices[0].get("finish_reason"):
                    finish_reason = str(choices[0]["finish_reason"])
                if not text:
                    continue
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                tokens += 1
        end = time.perf_counter()
        if first is None or last is None or tokens == 0:
            raise RuntimeError("stream returned no content")
        ttft = first - start
        measured = usage_tokens or tokens
        tpot = (last - first) / max(1, measured - 1)
        return Result(
            family=family,
            ok=True,
            ttft=ttft,
            tpot=tpot,
            total=end - start,
            tokens=measured,
            finish_reason=finish_reason,
            usage_seen=usage_seen,
        )
    except Exception as exc:  # noqa: BLE001 - load-test client reports failures
        return Result(family=family, ok=False, error=f"{type(exc).__name__}: {exc}")


def summarize(totals: Totals) -> dict:
    ok = [item for item in totals.results if item.ok]
    failed = [item for item in totals.results if not item.ok]
    families = sorted({item.family for item in ok})
    summary: dict = {
        "requests": len(totals.results),
        "ok": len(ok),
        "failed": len(failed),
        "families": {},
    }
    if failed:
        summary["errors"] = [item.error for item in failed[:5]]
    for family in families:
        items = [item for item in ok if item.family == family]
        summary["families"][family] = {
            "count": len(items),
            "ttft_p50_ms": round(percentile([i.ttft for i in items], 0.5) * 1000, 2),
            "ttft_p95_ms": round(percentile([i.ttft for i in items], 0.95) * 1000, 2),
            "tpot_p50_ms": round(percentile([i.tpot for i in items], 0.5) * 1000, 2),
            "tpot_p95_ms": round(percentile([i.tpot for i in items], 0.95) * 1000, 2),
            "total_p50_ms": round(percentile([i.total for i in items], 0.5) * 1000, 2),
            "total_p95_ms": round(percentile([i.total for i in items], 0.95) * 1000, 2),
        }
    summary["finish_reasons"] = {
        reason: sum(1 for item in ok if item.finish_reason == reason)
        for reason in sorted({item.finish_reason for item in ok}, key=str)
    }
    summary["missing_usage"] = sum(1 for item in ok if not item.usage_seen)
    summary["token_counts"] = sorted(item.tokens for item in ok)
    if ok:
        summary["all"] = {
            "ttft_p50_ms": round(percentile([i.ttft for i in ok], 0.5) * 1000, 2),
            "ttft_p95_ms": round(percentile([i.ttft for i in ok], 0.95) * 1000, 2),
            "tpot_p50_ms": round(percentile([i.tpot for i in ok], 0.5) * 1000, 2),
            "tpot_p95_ms": round(percentile([i.tpot for i in ok], 0.95) * 1000, 2),
            "total_p50_ms": round(percentile([i.total for i in ok], 0.5) * 1000, 2),
            "total_p95_ms": round(percentile([i.total for i in ok], 0.95) * 1000, 2),
            "mean_tokens": round(statistics.fmean(i.tokens for i in ok), 2),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--router-url", default="http://127.0.0.1:18083")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--output", default=None)
    parser.add_argument("--prefill-log", default=None)
    parser.add_argument("--warmup-puts", type=int, default=2)
    args = parser.parse_args()

    tokenizer, medium_prefix, long_prefix = build_token_pools(args.model)
    families = []
    for index in range(args.requests):
        bucket = index % 10
        if bucket < 5:
            family = "medium"
            tokens = medium_prefix + unique_suffix(tokenizer, index)
        elif bucket < 8:
            family = "long"
            tokens = long_prefix + unique_suffix(tokenizer, index + 10000)
        else:
            family = "short"
            tokens = short_prompt(tokenizer, index + 20000)
        families.append((family, tokens))

    if args.warmup:
        warm: list[Result] = []
        for family, prefix in (("medium", medium_prefix), ("long", long_prefix)):
            tokens = prefix + unique_suffix(tokenizer, 90000 + len(prefix))
            warm.append(
                stream_completion(
                    args.router_url,
                    args.model,
                    tokens,
                    min(args.max_tokens, 8),
                    args.timeout,
                    family,
                )
            )
        print("warmup", json.dumps([item.ok for item in warm]))
        if not all(item.ok for item in warm):
            print(json.dumps([item.error for item in warm], indent=2))
            return 1
        if args.prefill_log:
            deadline = time.time() + 120
            while True:
                try:
                    with open(args.prefill_log, encoding="utf-8") as handle:
                        text = handle.read()
                except OSError:
                    text = ""
                if text.count("KV pool put complete") >= args.warmup_puts:
                    break
                if time.time() > deadline:
                    print("warning: warmup pool puts did not finish in time")
                    break
                time.sleep(1)

    before = fetch_stats(args.router_url)
    totals = Totals()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                stream_completion,
                args.router_url,
                args.model,
                tokens,
                args.max_tokens,
                args.timeout,
                family,
            )
            for family, tokens in families
        ]
        for future in futures:
            totals.add(future.result())
    elapsed = time.perf_counter() - started
    after = fetch_stats(args.router_url)

    summary = summarize(totals)
    summary["concurrency"] = args.concurrency
    summary["wall_seconds"] = round(elapsed, 3)
    summary["throughput_rps"] = round(len(totals.results) / elapsed, 3)
    summary["prefix"] = {
        "queries": after["prefix_queries"] - before["prefix_queries"],
        "hit_requests": after["prefix_hit_requests"] - before["prefix_hit_requests"],
        "hit_blocks": after["prefix_hit_blocks"] - before["prefix_hit_blocks"],
        "hit_tokens": after["prefix_hit_tokens"] - before["prefix_hit_tokens"],
    }
    queries = summary["prefix"]["queries"]
    if queries:
        summary["prefix"]["hit_rate"] = round(
            summary["prefix"]["hit_requests"] / queries, 4
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
