# nanorouter 部署与验证指南

## 1. 当前状态

本次交付完成了设计文档中 nanorouter、worker 内部 API、TE 传输和 KV 池化的模块与引擎接驳。真实 Qwen3.5-0.8B 在 2P A3 上跑通了 Regular、TE P/D、池化命中和并发压测。

| 能力 | 状态 | 位置 |
| --- | --- | --- |
| Rust 配置与 Mooncake 配置解析 | 已实现 | `nanorouter/src/config.rs` |
| tokenizer 与 chat template | 已实现 | `nanorouter/src/tokenizer.rs` |
| 链式前缀键 | 已实现，与 Python 对拍 | `nanorouter/src/prefix/keys.rs` |
| Mooncake `dlopen` 客户端与批量查询 | 已实现 | `nanorouter/src/prefix/mooncake.rs` |
| 原生查询端到端验证 | 已实现 | `scripts/verify_nanorouter_native_query.py` |
| PrefixMatcher、H/S 与 reason | 已实现 | `nanorouter/src/prefix/matcher.rs` |
| 前缀匹配端到端验证 | 已实现 | `scripts/verify_nanorouter_prefix_match.py` |
| HTTP 路由、健康检查、断路器、选路 | 已实现 | `nanorouter/src/server.rs`、`health.rs`、`breaker.rs`、`selection.rs` |
| Regular 与 P/D 代理 | 已实现 | `nanorouter/src/proxy.rs`、`pd.rs` |
| KV 布局契约 | 已实现 | `nanovllm/serving/layout.py` |
| `kv-transfer-config` 解析 | 已实现 | `nanovllm/serving/kv_transfer_config.py` |
| worker `/internal/*` 接口 | 已实现 | `nanovllm/serving/internal_api.py` |
| TE 注册、Pull、Notify | 已实现 | `transfer_engine.py`、`kv_registry.py`、`te_worker.py` |
| PD 交接与 fingerprint | 已实现 | `pd_handoff.py` |
| KV 池化 Get/Put 与线程 | 已实现 | `kv_pool.py`、`kv_pool_worker.py`、`pool_coordinator.py` |
| 引擎接驳与 worker runtime | 已实现 | `worker_runtime.py`、`engine/llm_engine.py`、`engine/block_manager.py` |
| 部署前置检查 | 已实现 | `scripts/verify_nanorouter_prereq.py` |
| 2P A3 Regular 真实模型端到端 | 已验证 | `scripts/verify_npu_2p_regular.sh` |
| 2P A3 TE P/D 真实模型端到端 | 已验证 | `scripts/verify_npu_2p_pd.sh` |
| 2P A3 池化命中与输出一致 | 已验证 | `scripts/verify_npu_2p_pool.sh` |
| 2P A3 并发压测、TTFT/TPOT、命中率 | 已验证 | `scripts/verify_npu_2p_load.sh` |

## 2. 环境准备

目标环境：aarch64 Linux，Python 3.12，Mooncake NPU wheel 0.3.14。

### 2.1 Python 虚拟环境

仓库根目录使用 `.venv`，已被 `.gitignore` 忽略。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install -e .
```

`requirements.txt` 固定：

| 包 | 版本 |
| --- | --- |
| torch | 2.9.0 |
| torch_npu | 2.9.0.post9 |
| transformers | 5.5.4 |
| tokenizers | 0.22.2 |
| mooncake-transfer-engine-npu | 0.3.14 |
| fastapi / uvicorn / pydantic / httpx | 0.162.0 / 0.54.0 / 2.13.4 / 0.28.1 |

NPU 节点先加载 CANN：

```bash
source /home/developer/Ascend/cann-9.3.0/set_env.sh
```

CPU 节点上 `torch.npu.is_available()` 为 `False` 属于预期。

### 2.2 Rust 工具链

已验证：

```text
cargo 1.95.0
rustc 1.95.0
```

`nanorouter` 使用 Mooncake 官方 crate 的 `dlopen` 后端：

```toml
mooncake_store = { git = "https://github.com/kvcache-ai/Mooncake", tag = "v0.3.14", default-features = false, features = ["dlopen"] }
```

不需要 bindgen、libclang 或 C++ 构建。

### 2.3 npu-dev

`npu-dev` 会同步整个仓库目录，包括 `.venv` 和 `nanorouter/target`。当前 `.venv` 约 1.1 GB，首次同步需要预留时间。远端不需要重复安装依赖。

## 3. Mooncake 配置

只使用一个环境变量（Python worker 通过它读取；nanorouter 用 `--mooncake-config` 传入同一个文件）：

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake.json
```

`mooncake.json` 示例：

```json
{
  "local_hostname": "127.0.0.1",
  "metadata_server": "P2PHANDSHAKE",
  "global_segment_size": "1GB",
  "local_buffer_size": "64MB",
  "protocol": "tcp",
  "device_name": "",
  "master_server_address": "127.0.0.1:50051",
  "tenant_id": "default"
}
```

字段说明：

| 字段 | 说明 |
| --- | --- |
| `local_hostname` | 本机对外地址；空串由 Mooncake 探测 |
| `metadata_server` | 常用 `P2PHANDSHAKE` |
| `master_server_address` | master RPC 地址 |
| `protocol` | `tcp`、`rdma` 或 `ascend` |
| `device_name` | TE 设备名，TCP 下留空 |
| `global_segment_size` | 本 client 贡献的 DRAM，支持 `"1GB"` |
| `local_buffer_size` | TE 本地缓冲区，支持 `"64MB"` |
| `tenant_id` | 租户标识；经典 C API 不支持时用 scope 隔离 |

Rust 端还需要通过 `--mooncake-library` 指定运行库路径：

```bash
--mooncake-library $PWD/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so
```

启动 master：

```bash
.venv/bin/mooncake_master --rpc_port=50051 --metrics_port=9003
```

注意：master 未启动时，Mooncake client 会重试多次后才返回失败，不是立即报错。部署时应先启动 master。

## 4. KV Transfer 配置

worker 只读取一个配置来源：

```bash
export NANO_KV_TRANSFER_CONFIG_PATH=/path/to/kv_transfer_config.json
# 或
export NANO_KV_TRANSFER_CONFIG='{"kv_connector":"NanoMooncakeStoreConnector",...}'
```

示例：

```json
{
  "kv_connector": "NanoMooncakeStoreConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "pool": {
      "enabled": true,
      "ttl_s": 3600,
      "replica_num": 1,
      "max_batch_keys": 256,
      "register_alignment": 2097152
    },
    "transfer": {
      "notify_timeout_s": 60,
      "pull_workers": 8,
      "queue_size": 256
    },
    "prefix": {
      "lookahead_tokens": 0,
      "state_snapshots": "block"
    }
  }
}
```

| 字段 | 取值 |
| --- | --- |
| `kv_connector` | `NanoMooncakeConnector` / `NanoMooncakeStoreConnector` |
| `kv_role` | `kv_producer`（P）/ `kv_consumer`（D） |
| `extra_config.pool` | 省略时不启用池化 |
| `extra_config.transfer` | 省略时使用默认值 |
| `extra_config.prefix` | `lookahead_tokens`、`state_snapshots`；Qwen3.5 多 block 复用必须用 `block` |

未知字段会直接报错，避免拼写错误被忽略。

## 5. 构建

Python：

```bash
.venv/bin/python -m pip install -e .
```

Rust：

```bash
cd nanorouter
cargo build --release
```

查询探针：

```bash
cargo build --bin store_probe
```

## 6. 部署拓扑

Regular：

```text
client -> nanorouter :8080 -> regular worker(s)
                         `-> mooncake master
```

P/D + 池化：

```text
client
  |
nanorouter :8080
  |-- prefill worker :8101  --+
  |-- decode worker  :8102  <-+ TE Pull
  `-- mooncake master :50051
```

启动 master：

```bash
.venv/bin/mooncake_master --rpc_port=50051 --metrics_port=9003
```

启动 P/D worker（P 为 producer，D 为 consumer）：

```bash
# prefill
MOONCAKE_CONFIG_PATH=/path/to/mooncake-p.json \
  .venv/bin/python scripts/run_internal_worker.py \
  --model /path/to/model --host 0.0.0.0 --port 8101 \
  --role prefill --device-id 0 --worker-id prefill-0 \
  --kv-transfer-config /path/to/kv-p.json \
  --max-num-seqs 32 --max-model-len 4096 --max-num-batched-tokens 8192

# decode
MOONCAKE_CONFIG_PATH=/path/to/mooncake-d.json \
  .venv/bin/python scripts/run_internal_worker.py \
  --model /path/to/model --host 0.0.0.0 --port 8102 \
  --role decode --device-id 1 --worker-id decode-0 \
  --kv-transfer-config /path/to/kv-d.json \
  --max-num-seqs 32 --max-model-len 4096 --max-num-batched-tokens 8192
```

启动 router：

```bash
.npu-bin/nanorouter \
  --listen 0.0.0.0:8080 \
  --mode pd \
  --model /path/to/model \
  --prefill http://127.0.0.1:8101 \
  --decode http://127.0.0.1:8102 \
  --tokenizer /path/to/model \
  --policy prefix_aware \
  --mooncake-config /path/to/mooncake-router.json \
  --mooncake-library "$PWD/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"
```

`/health` 返回 worker 健康状态，`/stats` 返回前缀查询和命中计数，`/v1/completions` 与 `/v1/chat/completions` 提供 OpenAI 协议。

## 7. 验证

### 7.1 一键验证

```bash
./scripts/verify_all.sh
```

脚本依次执行：

- Python 全量测试
- ruff
- cargo fmt / clippy / test
- 前置检查
- 原生查询端到端
- 前缀匹配端到端

最近一次运行的输出摘要：

```text
205 passed, 11 subtests passed
All checks passed
109 passed; 0 failed; 1 ignored
15 passed (router integration)
prerequisite: 10 passed, 1 warned, 0 failed
native query: hits=[True, False]
prefix match: full hit / partial hit / state miss / no state all pass
ALL CHECKS PASSED
```

### 7.2 前置检查

```bash
.venv/bin/python scripts/verify_nanorouter_prereq.py \
  --config /path/to/mooncake.json \
  --library /path/to/libmooncake_store.so
```

检查项：

- Python 版本和 `.venv`
- torch、torch_npu、mooncake 导入
- `--config` 指向的 JSON 与字段
- `libmooncake_store.so`（`--library` 或 site-packages 自动发现）
- cargo/rustc
- `mooncake_store` 依赖写法

`torch.npu.is_available() = False` 在 CPU 节点记为 WARN，不阻断。缺少配置或库路径错误时退出码为 1。

### 7.3 原生查询端到端

```bash
.venv/bin/python scripts/verify_nanorouter_native_query.py
```

脚本行为：

1. 选择空闲端口，启动临时 `mooncake_master`。
2. Python 客户端 `setup` 并写入 `nano:verify:existing`。
3. 在写入客户端保持存活的情况下，调用 Rust `store_probe` 查询存在和不存在的 key。
4. 断言结果为 `[True, False]`。
5. 关闭 client 和 master。

最近一次结果：

```json
{
  "hits": [true, false],
  "keys": ["nano:verify:existing", "nano:verify:missing"],
  "library": ".venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"
}
```

### 7.4 分层验证

| 层级 | 命令 | 结果 |
| --- | --- | --- |
| Python 测试 | `pytest -q` | 205 passed，11 subtests |
| Python 风格 | `ruff check <新增模块>` | 通过 |
| Rust 单测 | `cargo test` | 109 passed，1 ignored |
| Rust 集成 | `cargo test --test router` | 15 passed |
| Rust 风格 | `cargo fmt --check` / `cargo clippy --all-targets` | 通过 |
| 跨语言 key | `tests/test_prefix_key_parity.py` | 与 Rust fixture 一致 |
| 原生查询 | `scripts/verify_nanorouter_native_query.py` | `[True, False]` |
| 前缀匹配 | `scripts/verify_nanorouter_prefix_match.py` | 6 个场景全部通过 |
| 部署前置 | `scripts/verify_nanorouter_prereq.py` | 10 PASS / 1 WARN |

### 7.5 前缀匹配端到端

```bash
.venv/bin/python scripts/verify_nanorouter_prefix_match.py
```

脚本启动临时 master，用 Python 写入 KV/state 对象，再用 Rust `prefix_probe` 执行匹配。覆盖场景：

| 场景 | 预期 |
| --- | --- |
| 全部命中 | `hit_tokens = candidate_tokens`，`reason = hit` |
| 分批查询 | `batch_size=2` 时结果与单批一致 |
| 部分命中 | 只写第一个 block，`reason = partial_hit` |
| 单候选 | 一个 block 命中时 `reason = hit` |
| 状态缺失 | state 边界缺失时回退到上一个边界 |
| 无状态布局 | `state_key = null`，只查 KV |

最近一次结果：

```text
plan.full_hit           ok
plan.full_hit_batched   ok
plan.partial_hit        ok
plan.single_candidate   ok
plan.state_missing      ok
plan.no_state           ok
ok True
```

`resume_position` 始终等于 `max(0, hit_tokens - block_size)`，最后一个命中 block 留给 worker 重算。

### 7.6 Router HTTP 与 P/D

`nanorouter/tests/router.rs` 使用 mock worker 覆盖：

- `/internal/info` 解析、布局漂移隔离。
- 非流式代理、SSE 代理、usage 合并。
- 断路器打开后不再派发。
- 无健康 worker 时 `/health` 返回 degraded。
- prefix_aware 选择。
- Regular `/v1/completions` 的 JSON 与 SSE 输出。
- P/D 交接透传、`no_decode_worker`。

### 7.7 远端 NPU 验证

通过 `npu-dev` 同步仓库和 `.venv`，使用 `.npu-bin` 中预编译的 aarch64 探针：

```bash
python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc './scripts/verify_npu_remote.sh'
```

最近一次结果：

```text
npu_available True
device_count 2
205 passed, 11 subtests passed
native query: hits=[True, False]
prefix match: all six scenarios ok
NPU CHECKS PASSED
```

远端环境确认：

- `torch 2.9.0+cpu`、`torch_npu 2.9.0.post9`。
- Mooncake 0.3.14 wheel 的 `libmooncake_store.so` 可被 Rust `dlopen` 客户端加载。
- Python 写入、Rust 批量查询在前缀匹配场景下一致。

注意：本节覆盖 Python 测试、原生查询和前缀匹配；真实模型 P/D、池化和压测见 7.9–7.11。

### 7.8 2P A3 Regular 端到端

脚本：`scripts/verify_npu_2p_regular.sh`。

拓扑：

```text
worker regular-0 (device 0, :18101)
worker regular-1 (device 1, :18102)
              |
        nanorouter :18080
              |
        mooncake master
```

执行：

```bash
python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc './scripts/verify_npu_2p_regular.sh'
```

最近一次结果：

```text
curl_status=0 http_code=200
completion_text ',\n\nI am working with a Python'
finish_reason length
usage {'completion_tokens': 8, 'prompt_tokens': 1, 'total_tokens': 9}
data: {"choices":[{"delta":{"content":" How"},...}]}
data: {"choices":[{"delta":{"content":" can"},"finish_reason":"length",...}]}
data: [DONE]
2P REGULAR CHECKS PASSED
```

验证内容：

- 两个 worker 分别在 device 0/1 加载 Qwen3.5-0.8B。
- 两个 worker 上报相同的 scope 和 fingerprint。
- nanorouter 完成 worker 探活、Regular 选路、非流式 completion 和流式 chat。
- chat template 的 `content.startswith/endswith` 已通过 minijinja 兼容改写。

### 7.9 2P A3 TE P/D 端到端

脚本：`scripts/verify_npu_2p_pd.sh`。

拓扑：

```text
prefill worker (device 0, :18201)  --TE pull-->  decode worker (device 1, :18202)
                         \---------------- nanorouter :18081 ---------------/
                                   mooncake master
```

执行：

```bash
python3 "$NPU_DEV" run \
  --env-file /home/developer/Ascend/cann-9.3.0/set_env.sh \
  -- bash -lc './scripts/verify_npu_2p_pd.sh'
```

最近一次结果：

```text
prefill role=prefill  capabilities={'pool': False, 'transfer_engine': True}
decode  role=decode   capabilities={'pool': False, 'transfer_engine': True}
http_code=200
completion_text ' The quick brown fox jumps over the lazy'
finish_reason length
usage {'completion_tokens': 8, 'prompt_tokens': 312, 'total_tokens': 320}
data: {"choices":[{"delta":{"content":" three"},...}]}
data: [DONE]
TE handoff: blocks=2
TE pull complete: blocks=2 bytes=25829376
TE notify released transfers: ['xfer-...']
2P PD CHECKS PASSED
```

关键点：

- TE 使用 `protocol: "ascend"`，D 直接 Pull P 的 HBM KV 与 recurrent state。
- 注册时整块注册 KV tensor，并把小的 state tensor 合并到 2 MiB 对齐区间；逐平面注册会触发 `rtsIpcMemGetExportKey` 失败。
- P 在收到 `pd_pull_done` notify 后才释放 held blocks；超时路径也会释放。
- 非流式 completion 和流式 chat 都经过同一个 P/D 两阶段路径。

### 7.10 2P A3 池化命中

脚本：`scripts/verify_npu_2p_pool.sh`。

配置要点：

```json
{
  "kv_connector": "NanoMooncakeStoreConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "pool": {"enabled": true, "max_batch_keys": 256},
    "prefix": {"lookahead_tokens": 0, "state_snapshots": "block"}
  }
}
```

验证流程：

1. P 处理 600 token 的 prompt，按 block 边界导出 KV 和 state，写入经典 Mooncake Store。
2. 用 `scripts/inspect_pool_keys.py` 确认 router 计算出的 KV/state key 都存在。
3. 同一 prompt 再请求一次，router 原生查询命中 2 个 block，P 只 prefill 剩余 88 token。
4. 两次请求 `temperature=0`，输出文本完全一致。

最近一次结果：

```text
KV pool put submitted: seq=1 tasks=1 snapshots=2
KV pool put complete: seq=1 success=True
kv [True, True]
state [True, True]
KV pool hit: blocks=2 tokens=512 state=True
KV pool prefill: prefix_tokens=512 remaining=88
first  text= ' and the fishing boats returned one by one' usage= {'completion_tokens': 8, 'prompt_tokens': 600}
second text= ' and the fishing boats returned one by one' usage= {'completion_tokens': 8, 'prompt_tokens': 600}
2P POOL CHECKS PASSED
```

`state_snapshots` 必须是 `block` 才能让 Qwen3.5 的多 block 前缀复用生效：`final` 只在最后一个完整 block 上写 state，matcher 无法得到连续的 state 边界。池化 put 还会把对象固定在写入端自己的 segment 上，避免被分配到只读 router 的 TCP segment 后出现 `TRANSFER_FAIL (-800)`。

### 7.11 2P A3 并发压测

脚本：`scripts/verify_npu_2p_load.sh`，压测客户端是 `scripts/loadtest_npu_2p.py`。

部署参数：

```text
max_model_len        4096
max_num_seqs         32
max_num_batched      8192
gpu_memory_utilization 0.40
P/D workers          device 0 / device 1
并发                 8
请求数               40
max_tokens           32
```

请求分布：

- 20 个 medium：1024 token 共享前缀 + 128 token 独立后缀。
- 12 个 long：2048 token 共享前缀 + 128 token 独立后缀。
- 8 个 short：96 token 独立 prompt，不命中前缀。

最近一次结果：

| 家族 | 数量 | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | 总延迟 p50 |
| --- | --- | --- | --- | --- | --- | --- |
| long | 12 | 1494 ms | 3004 ms | 87 ms | 107 ms | 4114 ms |
| medium | 20 | 1671 ms | 2444 ms | 84 ms | 104 ms | 4098 ms |
| short | 8 | 1844 ms | 2500 ms | 89 ms | 102 ms | 4132 ms |
| 全部 | 40 | 1590 ms | 2711 ms | 84 ms | 107 ms | 4110 ms |

```text
ok=40 failed=0
finish_reasons={'length': 40}
token_counts=[32, 32, ..., 32]
wall=21.1 s throughput=1.90 req/s
prefix queries=40 hit_requests=32 hit_blocks=176 hit_tokens=45056 hit_rate=0.80
prefill_pool_hits=32 prefill_pool_misses=0
```

单并发基线（8 个请求、concurrency 1、32 token）：

```text
TTFT p50 475 ms, TPOT p50 53 ms, 总延迟 p50 2133 ms
```

解读：

- 命中率 0.80 与请求分布一致：32 个共享前缀请求全部命中，8 个 short 不命中。
- TTFT 包含 router 查询、P prefill、TE Pull 和 D 首 token；并发 8 时 P 和 D 各只有一个进程，prefill 与 pull 排队，TTFT 从 475 ms 升到约 1.6 s。
- TPOT 从 53 ms 升到约 84 ms，说明 D 的 decode 有批处理收益，没有随并发线性恶化。
- 这批数字是单 P + 单 D 的粗略数据，用于验证链路和回归，不是生产容量结论。

## 8. 故障排查

| 现象 | 处理 |
| --- | --- |
| 提示 `missing required argument` | 按提示补全必填参数，`--help` 查看全部 |
| `libmooncake_store.so` 找不到 | 传 `--mooncake-library`，或安装 Mooncake wheel |
| master 连接超时 | 先启动 `mooncake_master`；client 会重试多次 |
| CPU 节点 `torch.npu.is_available()=False` | 预期；NPU 节点加载 CANN 环境 |
| Rust 依赖拉取失败 | 检查 `CARGO_HOME` 和 rsproxy 配置 |
| 跨进程查询总是 false | 确认写入 client 仍然存活；经典 Store 对象随 owner 退出而不可见 |

对象生命周期是经典 Store 的关键约束：写入 client 退出后，对象不再可见。P/D worker 和验证脚本都必须保持写入端存活。

## 9. 已知限制

- `state_snapshots: "block"` 会在每个 block 边界导出并保存 recurrent state，因此 Qwen3.5 的长 prompt 预热会更慢，state 对象也占空间；`final` 模式只能覆盖单个完整 block，无法满足多 block 复用。
- 开启 block snapshot 时，prefill 被强制按一个 block 一步执行，以触发每个边界回调；这会牺牲一部分 prefill 吞吐。
- P 和 D 的 `max_num_seqs` 必须一致：layout fingerprint 包含 state slot 数，不一致会在 D 侧指纹校验失败。
- 池化 put 固定在写入端自己的 segment 上；写入 worker 退出后对象不可见，经典 Store 的生命周期约束仍然成立。
- 池化的 `ttl_s` 和 `register_alignment` 还没有透传到 Store；当前只设置 `replica_num=1` 和 writer 放置偏好。
- TTFT/TPOT 是单个 P + 单个 D 的粗略数据，包含队列等待；多 P/多 D 的扩展性尚未测量。
- `health_check()` 不能证明 master 可达，master 不可达时 `setup` 会重试多次；部署时必须以 master 先启动为前提。
- tokenizer 对拍目前使用固定向量和小词表，尚未覆盖 200 条真实模型 prompt。
- `tenant_id` 在经典客户端中不生效，多租户需要 Store-RS 或 scope 隔离。
- `npu-dev` 同步配置排除了 `nanorouter/target`，远端使用 `.npu-bin` 中预编译的 aarch64 探针；新增 Rust 代码需要在本地重新构建并更新 `.npu-bin`。

## 10. 提交记录

```text
026ec1a fix(serving): keep concurrent decode streams on the final update
308ff5a fix(serving): keep pool writes on the writer segment
f26f4b2 feat(nanorouter): expose prefix stats and per-request plan debug
777331f fix(serving): register aligned KV memory and snapshot every block
a585504 feat(nanorouter): configure the router with command-line flags
981897d feat(nanorouter): support Qwen chat templates and 2P worker launch
c510477 test: add NPU remote verification and environment overrides
ffe93a3 feat(serving): wire TE and KV pooling into the engine
23d1432 feat(serving): add KV pooling data plane
5f43434 feat(serving): add TransferEngine P/D transfer modules
6aeee0e feat(serving): add worker internal API
ba55bcb feat(nanorouter): add HTTP front end, health, breaker, and selection
b4ab1fb docs: record prefix matcher verification
c1a780c feat(nanorouter): add prefix matcher and probe
b202dec docs: add deployment and verification guide
f687592 test: add native Mooncake query probe
81df85e chore: add nanorouter prerequisite verification script
fb5d986 feat(serving): add KV layout and kv-transfer-config contracts
9512263 feat(nanorouter): add config, tokenizer, and prefix key contracts
```

## 11. 下一步

P/D、TE 传输、池化命中和并发压测已在 2P A3 跑通。后续工作：

1. 补真实模型 tokenizer 对拍和 200 条 prompt 的 CI 门禁。
2. 采集前缀查询耗时、TE 字节数、Pull 等待和池化命中率的时间序列指标。
3. 扩展多 P / 多 D 拓扑，测量前缀选路和负载均衡下的 TTFT/TPOT。
4. 用真实 worker 验证断路器打开、半开恢复和请求重试。
5. 优化 block snapshot 的存储与 prefill 分块成本，评估只保留最近边界的策略。
