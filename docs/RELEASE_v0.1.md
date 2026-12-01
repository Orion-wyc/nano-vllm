# nano-vllm v0.1 发布说明

本版本在 2P Ascend A3 上完成 nanorouter、worker 内部 API、Mooncake TransferEngine P/D 传输、KV 池化与并发压测。

## 1. 支持特性

| 能力 | 状态 | 位置 |
| --- | --- | --- |
| 纯 Rust nanorouter | 支持 | `nanorouter/` |
| 命令行配置 | 支持 | `nanorouter/src/config.rs` |
| tokenizer 与 chat template | 支持 | `nanorouter/src/tokenizer.rs` |
| 链式前缀键，与 Python 对拍 | 支持 | `nanorouter/src/prefix/keys.rs` |
| Mooncake 原生 `batch_is_exist` 查询 | 支持 | `nanorouter/src/prefix/mooncake.rs` |
| worker 健康检查、断路器、inflight 统计 | 支持 | `health.rs`、`breaker.rs`、`registry.rs` |
| `round_robin` / `least_loaded` / `prefix_aware` 选路 | 支持 | `selection.rs` |
| OpenAI `/v1/completions`、`/v1/chat/completions` | 支持 | `server.rs` |
| SSE 流式输出 | 支持 | `proxy.rs`、`server.rs` |
| Regular 代理 | 支持 | `server.rs` |
| P/D 两阶段编排 | 支持 | `pd.rs` |
| 前缀查询与命中计数 `/stats` | 支持 | `server.rs` |
| worker `/internal/health`、`info`、`generate`、`abort` | 支持 | `nanovllm/serving/internal_api.py` |
| TE KV/state 注册与 D Pull | 支持 | `transfer_engine.py`、`kv_registry.py`、`te_worker.py` |
| `pd_pull_done` notify 与超时释放 | 支持 | `te_worker.py`、`worker_runtime.py` |
| PDHandoff 序列化与 fingerprint 校验 | 支持 | `pd_handoff.py` |
| Mooncake Store 多段 KV Get/Put | 支持 | `kv_pool.py`、`kv_pool_worker.py` |
| block 边界 state snapshot | 支持 | `worker_runtime.py` |
| 并发 decode 流最终 update 广播 | 支持 | `worker_runtime.py` |
| Regular / P/D / Pool / Load 验证脚本 | 支持 | `scripts/verify_npu_2p_*.sh` |

## 2. 性能基线

环境：

```text
2P Ascend A3，device 0 / device 1
Qwen3.5-0.8B
max_model_len=4096，max_num_seqs=32，max_num_batched_tokens=8192
单 prefill worker + 单 decode worker
nanorouter prefix_aware
装载/解码均为 enforce-eager
```

压测：40 请求，concurrency 8，每请求 32 token。

请求分布：

- 20 个 medium：1024 token 共享前缀 + 128 token 独立后缀。
- 12 个 long：2048 token 共享前缀 + 128 token 独立后缀。
- 8 个 short：96 token 独立 prompt。

| 家族 | 数量 | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | 总延迟 p50 |
| --- | --- | --- | --- | --- | --- | --- |
| long | 12 | 1494 ms | 3004 ms | 87 ms | 107 ms | 4114 ms |
| medium | 20 | 1671 ms | 2444 ms | 84 ms | 104 ms | 4098 ms |
| short | 8 | 1844 ms | 2500 ms | 89 ms | 102 ms | 4132 ms |
| 全部 | 40 | 1590 ms | 2711 ms | 84 ms | 107 ms | 4110 ms |

汇总：

```text
ok=40 failed=0
finish_reasons={'length': 40}
token_counts=[32, 32, ..., 32]
wall=21.1 s
throughput=1.90 req/s
prefix queries=40
hit_requests=32
hit_blocks=176
hit_tokens=45056
hit_rate=0.80
prefill_pool_hits=32
prefill_pool_misses=0
```

单并发基线（8 请求，concurrency 1，32 token）：

```text
TTFT p50 475 ms
TPOT p50 53 ms
总延迟 p50 2133 ms
```

说明：TTFT 包含路由查询、P prefill、TE Pull 和 D 首 token；单 P + 单 D 下并发 8 的 TTFT 主要来自队列等待。TPOT 从 53 ms 增加到约 84 ms，decode 有批处理收益。

## 3. 验证结果

本机：

```text
Python: 205 passed
Rust unit: 109 passed, 1 ignored
Rust router integration: 15 passed
ruff / cargo fmt / cargo clippy: 通过
verify_all.sh: ALL CHECKS PASSED
```

远端 2P A3：

```text
npu_available True
device_count 2
Python: 205 passed
native query: hits=[True, False]
prefix match: all six scenarios ok
NPU CHECKS PASSED
```

真实模型端到端：

```text
Regular:  2P REGULAR CHECKS PASSED
P/D:      TE pull 25829376 bytes，notify 后释放 held blocks
Pool:     KV pool hit blocks=2 tokens=512，remaining=88，两次输出一致
Load:     40 请求全部成功，命中率 0.80
```

## 4. 部署约束

- P 和 D 的 `max_num_seqs` 必须一致，fingerprint 包含 state slot 数。
- Qwen3.5 多 block 前缀复用必须使用 `state_snapshots: "block"`；`final` 只能覆盖单个完整 block。
- 池化 put 固定在写入端自己的 segment；写入 worker 退出后对象不再可见。
- P/D 的 `mooncake.json` 使用 `protocol: "ascend"` 时，KV tensor 必须整块注册，state tensor 需按 2 MiB 对齐合并。
- nanorouter 使用 CLI 参数，不再读取 `NANO_ROUTER_*` 环境变量。

## 5. 已知限制

- 性能基线是单 P + 单 D，不包含多 P/多 D 扩展性。
- block snapshot 会按一个 block 一步执行 prefill，并保存每个边界的 state，长 prompt 预热成本较高。
- 池化 `ttl_s` 和 `register_alignment` 尚未透传到 Store。
- tokenizer 对拍尚未覆盖 200 条真实模型 prompt。
- 经典 Store 的 `tenant_id` 不生效，多租户需要 Store-RS 或 scope 隔离。

## 6. 复现

```bash
./scripts/verify_all.sh

python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc './scripts/verify_npu_remote.sh'

python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc './scripts/verify_npu_2p_pd.sh'

python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc './scripts/verify_npu_2p_pool.sh'

python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc 'NANO_LOAD_REQUESTS=40 NANO_LOAD_CONCURRENCY=8 ./scripts/verify_npu_2p_load.sh'
```
