# nanorouter 部署与验证指南

## 1. 当前状态

本次交付完成了 nanorouter 的基础契约、Mooncake 原生查询路径和验证脚本。HTTP 前端、worker 内部接口接线、TE 传输和 KV 池化仍按设计文档后续阶段实现。

| 能力 | 状态 | 位置 |
| --- | --- | --- |
| Rust 配置与 Mooncake 配置解析 | 已实现 | `nanorouter/src/config.rs` |
| tokenizer 与 chat template | 已实现 | `nanorouter/src/tokenizer.rs` |
| 链式前缀键 | 已实现，与 Python 对拍 | `nanorouter/src/prefix/keys.rs` |
| Mooncake `dlopen` 客户端与批量查询 | 已实现 | `nanorouter/src/prefix/mooncake.rs` |
| 原生查询端到端验证 | 已实现 | `scripts/verify_nanorouter_native_query.py` |
| PrefixMatcher、H/S 与 reason | 已实现 | `nanorouter/src/prefix/matcher.rs` |
| 前缀匹配端到端验证 | 已实现 | `scripts/verify_nanorouter_prefix_match.py` |
| KV 布局契约 | 已实现 | `nanovllm/serving/layout.py` |
| `kv-transfer-config` 解析 | 已实现 | `nanovllm/serving/kv_transfer_config.py` |
| 部署前置检查 | 已实现 | `scripts/verify_nanorouter_prereq.py` |
| HTTP 路由、健康检查、断路器、选路 | 未实现 | 设计文档 3.7–3.9 |
| worker `/internal/*` 接线 | 未实现 | 设计文档 4.2 |
| TE 传输与 Notify | 未实现 | 设计文档 4.3 |
| KV 池化 Get/Put | 未实现 | 设计文档 4.4 |

当前可运行的命令是 nanorouter 启动自检、前置检查和原生查询探针，不是完整在线服务。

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

只使用一个环境变量：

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

Rust 端还需要运行库路径：

```bash
export MOONCAKE_STORE_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so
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
export NANO_ROUTER_MODEL=Qwen3-0.6B
export NANO_ROUTER_WORKERS=regular=http://127.0.0.1:8000
export NANO_ROUTER_TOKENIZER=/path/to/Qwen3-0.6B
export MOONCAKE_CONFIG_PATH=/path/to/mooncake.json
export MOONCAKE_STORE_LIBRARY=$PWD/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so

cd nanorouter
cargo run --release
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
36 passed, 11 subtests passed
All checks passed
48 passed; 0 failed; 1 ignored
prerequisite: 10 passed, 1 warned, 0 failed
native query: hits=[True, False]
prefix match: full hit / partial hit / state miss / no state all pass
ALL CHECKS PASSED
```

### 7.2 前置检查

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake.json \
  .venv/bin/python scripts/verify_nanorouter_prereq.py
```

检查项：

- Python 版本和 `.venv`
- torch、torch_npu、mooncake 导入
- `MOONCAKE_CONFIG_PATH` 与字段
- `libmooncake_store.so`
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
| Python 契约 | `pytest tests/test_layout.py tests/test_kv_transfer_config.py tests/test_prefix_key_parity.py` | 36 passed |
| Python 风格 | `ruff check ...` | 通过 |
| Rust 单测 | `cargo test` | 48 passed，1 ignored |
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

## 8. 故障排查

| 现象 | 处理 |
| --- | --- |
| `MOONCAKE_CONFIG_PATH is not set` | 导出配置路径 |
| `libmooncake_store.so` 找不到 | 设置 `MOONCAKE_STORE_LIBRARY`，或安装 Mooncake wheel |
| master 连接超时 | 先启动 `mooncake_master`；client 会重试多次 |
| CPU 节点 `torch.npu.is_available()=False` | 预期；NPU 节点加载 CANN 环境 |
| Rust 依赖拉取失败 | 检查 `CARGO_HOME` 和 rsproxy 配置 |
| 跨进程查询总是 false | 确认写入 client 仍然存活；经典 Store 对象随 owner 退出而不可见 |

对象生命周期是经典 Store 的关键约束：写入 client 退出后，对象不再可见。P/D worker 和验证脚本都必须保持写入端存活。

## 9. 已知限制

- HTTP 路由、健康检查、断路器、负载均衡尚未实现，`nanorouter` 目前只做启动自检。
- worker `/internal/info`、`/internal/generate`、`/internal/abort` 尚未接线。
- TE 传输、Notify 和 KV 池化尚未实现。
- `health_check()` 不能证明 master 可达，master 不可达时 `setup` 会重试多次；部署时必须以 master 先启动为前提。
- tokenizer 对拍目前使用固定向量和小词表，尚未覆盖 200 条真实模型 prompt。
- `tenant_id` 在经典客户端中不生效，多租户需要 Store-RS 或 scope 隔离。

## 10. 提交记录

```text
c1a780c feat(nanorouter): add prefix matcher and probe
b202dec docs: add deployment and verification guide
f687592 test: add native Mooncake query probe
81df85e chore: add nanorouter prerequisite verification script
fb5d986 feat(serving): add KV layout and kv-transfer-config contracts
9512263 feat(nanorouter): add config, tokenizer, and prefix key contracts
```

## 11. 下一步

1. A1：worker 注册、健康检查、断路器、inflight 和 Regular 代理。
2. A2 剩余：把 `PrefixMatcher` 接入 `prefix_aware` 选路。
3. B0：worker 内部 API 与布局发现接线。
4. B1：TE 注册、D Pull、Notify。
5. B2：KV 池化 Get/Put 与调度状态。
