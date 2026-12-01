# nanorouter 部署与验证指南

## 1. 当前状态

本次交付完成了设计文档中 nanorouter、worker 内部 API、TE 传输和 KV 池化的模块与引擎接驳。协议、选路、健康检查、断路器、P/D 交接和池化读写都有单元或集成测试。真实模型 + 真实 Mooncake TE 的 NPU 端到端仍待补。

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
      "state_snapshots": "final"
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
| `extra_config.prefix` | `lookahead_tokens`、`state_snapshots` |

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

目标拓扑：

```text
client
  |
nanorouter :8080
  |-- prefill worker :8101
  |-- decode worker  :8102
  `-- mooncake master :50051
```

当前阶段可以启动的部分：

1. master。
2. nanorouter 启动自检（不含 HTTP 路由）。

启动自检需要 tokenizer、worker 列表和 Mooncake 配置：

```bash
cd nanorouter
cargo run --release -- \
  --model Qwen3-0.6B \
  --workers http://127.0.0.1:8000 \
  --tokenizer /path/to/Qwen3-0.6B \
  --mooncake-config /path/to/mooncake.json \
  --mooncake-library "$PWD/../.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"
```

启动自检会打印配置、tokenizer、Mooncake 连接结果。HTTP 监听、worker 探活和请求转发要在后续阶段完成后才可用。

## 7. 验证

### 7.1 一键验证

```bash
./scripts/verify_all.sh
```

脚本依次执行：

- Python 契约测试
- ruff
- cargo fmt / clippy / test
- 前置检查
- 原生查询端到端
- 前缀匹配端到端

最近一次运行的输出摘要：

```text
201 passed, 11 subtests passed
All checks passed
101 passed; 0 failed; 1 ignored
14 passed (router integration)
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
| Python 测试 | `pytest -q` | 201 passed，11 subtests |
| Python 风格 | `ruff check <新增模块>` | 通过 |
| Rust 单测 | `cargo test` | 101 passed，1 ignored |
| Rust 集成 | `cargo test --test router` | 14 passed |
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
201 passed, 11 subtests passed
native query: hits=[True, False]
prefix match: all six scenarios ok
NPU CHECKS PASSED
```

远端环境确认：

- `torch 2.9.0+cpu`、`torch_npu 2.9.0.post9`。
- Mooncake 0.3.14 wheel 的 `libmooncake_store.so` 可被 Rust `dlopen` 客户端加载。
- Python 写入、Rust 批量查询在前缀匹配场景下一致。

注意：远端验证覆盖的是 Python 测试、原生查询和前缀匹配。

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

真实模型 + 真实 Mooncake TE 的 P/D 与池化数据面仍需单独联调。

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

- 真实模型 + 真实 Mooncake TE 的 P/D 交接尚未在 NPU 上跑通；`te_worker.py` 和 `worker_runtime.py` 的路径由 FakeTE 单元测试覆盖。
- 真实 Mooncake Store 的池化 Get/Put 尚未接真实 KV 数据做端到端；`kv_pool.py` 和 `pool_coordinator.py` 由 FakeStore 测试覆盖。
- nanorouter 的 HTTP 与 P/D 路径使用 mock worker 测试，尚未接真实 `nanovllm` 模型进程。
- `health_check()` 不能证明 master 可达，master 不可达时 `setup` 会重试多次；部署时必须以 master 先启动为前提。
- tokenizer 对拍目前使用固定向量和小词表，尚未覆盖 200 条真实模型 prompt。
- `tenant_id` 在经典客户端中不生效，多租户需要 Store-RS 或 scope 隔离。
- 池化的 `replica_num`、`ttl_s`、`register_alignment` 尚未全部透传到 Mooncake；当前数据面只使用 `max_batch_keys` 和对齐检查。
- `npu-dev` 同步配置排除了 `nanorouter/target`，远端使用 `.npu-bin` 中预编译的 aarch64 探针；新增 Rust 代码需要在本地重新构建并更新 `.npu-bin`。

## 10. 提交记录

```text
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

Regular 2P 已完成真实模型验证。剩余工作集中在 P/D 和池化：

1. 在 NPU 上用 Qwen3.5-0.8B 跑真实 P/D：P 注册 KV，D 通过 TE Pull，确认 notify 释放。
2. 用第二次相同前缀请求验证真实池化命中，观察 prefill token 数下降。
3. 启动 nanorouter + 两个真实 P/D worker，验证前缀选路和断路器。
4. 补真实模型 tokenizer 对拍和 200 条 prompt 的 CI 门禁。
5. 采集前缀查询耗时、TE 字节数、Pull 等待和池化命中率指标。
