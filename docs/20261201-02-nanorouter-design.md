# nanorouter 与 Mooncake 前缀匹配、TE 传输、KV 池化设计

## 1. 结论与范围

本次是一次全新开发，不保留旧实现和旧接口。vllm-router、旧的 HTTP/store KV 中转、旧的 `--mooncake-*` 参数和旧 OpenAI worker 协议全部移除。

最终形态：

- 新增 `nanorouter/`，纯 Rust 实现的对外 EntryPoint。
- 新增 worker 内部 KV 协议，nano-vllm 只作为 P/D/Regular 计算节点。
- P/D KV 传输只走 Mooncake TransferEngine，D 实例 Pull。
- 前缀查询只走 Mooncake 官方 Rust crate `mooncake_store`（native C API 的安全封装），无 HTTP 兜底。
- Mooncake 连接参数只从 `--mooncake-config` 读取。
- worker 的 KV 行为通过一份 `kv-transfer-config` 传递，结构对齐参考仓库的 `MoRIIOConfig`。

---

## 2. 目标架构

```mermaid
flowchart LR
    C[client] --> NR[nanorouter<br/>Rust entrypoint]
    NR -->|"token_ids + prefix_match"| P[prefill worker]
    NR -->|"token_ids + kv_transfer_params"| D[decode worker]
    NR -->|"mooncake_store batch_is_exist"| MS[(Mooncake Store)]
    P -->|"池化 Put / 前缀 Get"| MS
    D -->|"池化 Get"| MS
    P -->|"注册 KV/state 显存"| TE[TransferEngine]
    D -->|"TE Read（Pull）"| TE
    D -->|"TransferNotify"| P
```

| 组件 | 负责 | 不负责 |
| --- | --- | --- |
| nanorouter | OpenAI 协议、tokenizer、选路、健康、断路、前缀查询、P/D 编排 | 模型计算、KV 字节搬运、显存管理 |
| prefill worker | prefill 计算、池化读写、TE 注册、D 完成后释放 | 对外协议、选路 |
| decode worker | decode 计算、TE Pull、池化读写、notify | 对外协议、选路 |

worker 只监听内网地址，不对外提供 OpenAI 接口。所有客户端请求只经过 nanorouter。

---

## 3. nanorouter 设计

### 3.1 目录与 crate

```text
nanorouter/
  Cargo.toml
  src/
    main.rs
    config.rs          # Router 环境变量
    server.rs          # axum 路由
    tokenizer.rs       # tokenizer.json + chat template
    registry.rs        # worker 注册、inflight
    health.rs          # 周期探活与布局校验
    breaker.rs         # 断路器
    selection.rs       # round_robin / least_loaded / prefix_aware
    proxy.rs           # 普通请求、SSE、usage
    pd.rs              # 两阶段 P/D
    prefix/
      mod.rs
      keys.rs          # 与 Python 一致的链式哈希
      matcher.rs       # 连续命中、H/S、reason
      mooncake.rs      # mooncake_store 客户端与批量查询
    metrics.rs
```

依赖：`axum`、`tokio`、`reqwest`、`tokenizers`、`minijinja`、`sha2`、`hex`、`mooncake_store`、`serde`、`serde_json`、`tracing`、`metrics`。

`mooncake_store` 是 Mooncake 官方的 Rust 安全封装，通过 `dlopen` feature 在运行时加载 `libmooncake_store.so`，`MooncakeStore` 实现了 `Send + Sync`，可以直接放进 `Arc` 共享。

### 3.2 配置

**nanorouter 自身**

启动参数全部通过命令行传入，`-h/--help` 输出完整用法。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--listen` | `0.0.0.0:8080` | 监听地址 |
| `--mode` | `regular` | `regular` 或 `pd` |
| `--model` | 必填 | 对外模型名 |
| `--workers` | regular 模式必填 | regular worker URL 列表，逗号分隔 |
| `--prefill` | pd 模式必填 | prefill worker URL 列表，逗号分隔 |
| `--decode` | pd 模式必填 | decode worker URL 列表，逗号分隔 |
| `--tokenizer` | 必填 | `tokenizer.json` 或模型目录 |
| `--chat-template` | 空 | 自定义模板路径 |
| `--policy` | `prefix_aware` | `round_robin` / `least_loaded` / `prefix_aware` |
| `--request-timeout-ms` | `600000` | 整请求截止时间 |
| `--max-attempts` | `3` | 单阶段最大尝试次数 |
| `--health-interval-ms` | `10000` | 探活周期 |
| `--health-timeout-ms` | `2000` | 单次探活超时 |
| `--cb-failures` | `5` | 连续失败阈值 |
| `--cb-cooldown-ms` | `30000` | 断路器冷却 |
| `--cb-halfopen-max` | `1` | 半开并发试探 |
| `--prefix-query-batch` | `256` | 单次 `batch_is_exist` 上限 |
| `--prefix-query-concurrency` | `8` | 在途查询上限 |
| `--mooncake-config` | 必填 | Mooncake JSON 配置路径 |
| `--mooncake-library` | 必填 | `libmooncake_store.so` 路径 |

worker 列表（URL 逗号分隔，不带角色前缀）：

```text
# regular
--workers http://10.0.0.1:8000,http://10.0.0.2:8000

# pd
--mode pd --prefill http://10.0.0.1:8101 --decode http://10.0.0.2:8102
```

角色由 flag 决定：`--workers` 注册为 regular，`--prefill` 注册为 prefill，`--decode` 注册为 decode。模式与 flag 不匹配时启动失败，例如 regular 模式传 `--prefill` 会报错。

**Mooncake**

只认配置文件，路径由 `--mooncake-config` 给出：

| 参数 | 说明 |
| --- | --- |
| `--mooncake-config` | 必填，指向 `mooncake.json` |
| `--mooncake-library` | 必填，指向 Mooncake wheel 自带的 `libmooncake_store.so` |

```json
{
  "local_hostname": "127.0.0.1",
  "metadata_server": "P2PHANDSHAKE",
  "global_segment_size": 67108864,
  "local_buffer_size": 16777216,
  "protocol": "tcp",
  "device_name": "",
  "master_server_address": "127.0.0.1:50051",
  "tenant_id": "default"
}
```

规则：

- 文件缺失、JSON 非法或字段类型错误时启动失败。
- Router 与所有 worker 指向同一个文件。
- 整数字节和 `"64MB"` / `"1GB"` 字符串都接受。
- 不采用 `global_segment_size=0`。示例值是已验证的 64 MiB / 16 MiB。
- 动态库需在运行时可见（`LD_LIBRARY_PATH` 或构建时 rpath），不通过环境变量修改 Store 配置。
- Rust crate 用 git tag `v0.3.14` 加 `dlopen` feature，不依赖源码树构建；运行库路径由 `--mooncake-library` 指向 `.venv` 内 wheel 自带的 `libmooncake_store.so`。

### 3.3 启动流程

```text
1. 解析命令行参数
2. 读 --mooncake-config 并校验
3. 加载 tokenizer.json 与 chat template
4. 通过 `dlopen` 加载 `libmooncake_store.so`，创建 `MooncakeStore`，`setup()` 后执行 `health_check()`
5. 拉取所有 worker 的 /internal/info，校验 role、model、scope、block_size、fingerprint
6. 启动周期健康检查
7. 对外监听
```

任一步失败直接退出。

### 3.4 tokenizer

- `tokenizers::Tokenizer::from_file` 加载 `tokenizer.json`。
- completions：编码成 token IDs 后发给 worker，worker 不再编码。
- chat：读取 `tokenizer_config.json` 的 `chat_template`，用 `minijinja` 渲染后编码。
- 流式响应直接透传 worker 的 `delta_text`，Router 不二次解码。

兼容要求：

- 与 Python `AutoTokenizer.from_pretrained(..., use_fast=True).encode` 的 token IDs 完全一致。
- 与 `apply_chat_template(tokenize=False, add_generation_prompt=True)` 的输出一致。
- 200 条对拍用例作为 CI 门禁。

### 3.5 前缀匹配

#### 3.5.1 key 定义

必须与 worker 写入端逐字节一致：

```text
block_tokens = uint32_le(t0) || uint32_le(t1) || ... || uint32_le(tn)
scope_bytes  = utf8(scope)

h0 = sha256(scope_bytes || 0x00 || block_tokens_0)
hi = sha256(h_i-1_raw || block_tokens_i)

kv_key(h)    = "nano:kv:v1:{scope}:{hex(h)}"
state_key(h) = "nano:state:v1:{scope}:{hex(h)}"
```

要点：

- 上一块用 32 字节原始 digest，不是 hex。
- 首块拼 `scope || 0x00`，后续不拼 scope。
- token 用小端 uint32。

固定向量的 Python/Rust key 对拍作为门禁。

#### 3.5.2 Rust Store 客户端

使用 Mooncake 官方 crate `mooncake_store`，通过 `dlopen` 后端加载 wheel 内的 `libmooncake_store.so`，不手写 FFI，也不需要 bindgen 或 C++ 构建。

```toml
[dependencies]
mooncake_store = { git = "https://github.com/kvcache-ai/Mooncake", tag = "v0.3.14", default-features = false, features = ["dlopen"] }
```

```rust
use std::sync::Arc;
use mooncake_store::MooncakeStore;

mooncake_store::load_library(&cfg.store_library)?;
let store = Arc::new(MooncakeStore::new()?);
store.setup(
    &cfg.local_hostname,
    &cfg.metadata_server,
    cfg.global_segment_size,
    cfg.local_buffer_size,
    &cfg.protocol,
    &cfg.device_name,
    &cfg.master_server_address,
)?;
store.health_check()?;

let keys: Vec<&str> = block_keys.iter().map(String::as_str).collect();
let hits: Vec<bool> = store.batch_is_exist(&keys)?;
```

实现约束：

- `batch_is_exist` 接收 `&[&str]`，返回 `Result<Vec<bool>, StoreError>`。整体返回 `Err` 时本批全部按未命中处理，并保留此前已确认的前缀。
- `MooncakeStore` 是 `Send + Sync`，用 `Arc` 共享；方法本身阻塞，统一放 `spawn_blocking`，用信号量限制在途数量。
- 按 `--prefix-query-batch` 分批，失败后不再查询后续批次。
- `local_hostname` 取配置文件；为空时 UDP 探测本机出口 IP，回退 `127.0.0.1`。
- 启动阶段用 `health_check()` 确认 master 可达，失败拒绝启动。

构建与运行前提：

- `dlopen` 后端使用 crate 内预生成的绑定，不需要 `store_c.h`、libclang 或静态链接。
- 运行库路径由 `--mooncake-library` 指定，通常在启动脚本里指向 `.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so`；也可以调用 `mooncake_store::load_library(path)`。
- 该路径就是 Python wheel 自带的同一个库，Python worker 和 Rust Router 共用，避免两套 Mooncake 客户端版本漂移。
- 库缺失或版本不匹配在 M0 阶段直接暴露，不等到联调。
- 如果以后需要静态链接，可以切回默认的 `link` feature，并准备 Mooncake CMake 构建树和 `store_c.h`。

两套 Rust 客户端要区分：

| crate | 用途 | 适用 |
| --- | --- | --- |
| `mooncake_store` | 经典 Store 客户端，`new/setup/batch_is_exist` | 与现有 Python `MooncakeDistributedStore` 部署一致，首选 |
| `mooncake_store_client` | Store-RS，Redis metadata、TENT/classic TE、`tenant(...)` | 部署使用 Store-RS 时切换 |

性能参考（同机 loopback，Mooncake 0.3.14，Rust crate 底层仍是同一套 C API）：

| blocks | HTTP 逐 key | C API 逐 key | Rust crate 批量 |
| ---: | ---: | ---: | ---: |
| 64 | 22.1 ms | 4.0 ms | 0.14 ms |
| 256 | 91.6 ms | 13.7 ms | 0.35 ms |
| 1024 | 426.3 ms | 64.0 ms | 1.27 ms |

#### 3.5.3 查询流程

```mermaid
flowchart TD
    A[token_ids] --> B[按 block_size 切块]
    B --> C[链式哈希生成 kv/state keys]
    C --> D[分批 mooncake_store batch_is_exist]
    D --> E{连续命中且状态齐?}
    E -->|否| F[截断]
    E -->|是| G[继续]
    G --> E
    F --> H["H = 命中块 × block_size"]
    H --> I["S = max(0, H - block_size)"]
    I --> J[PrefixPlan]
```

规则：

- 候选上限扣 `lookahead_tokens` 后向下对齐。`lookahead_tokens` 由 worker 在 `/internal/info` 上报，Router 不再单独配置。
- 从第 0 块开始，遇到 KV 缺失即截断。
- 有 state 时，每个边界都要求 state key；缺失则回退到上一个有状态的边界。
- 只有一块命中时只用于工作量估算，不下发 `prefix_match`。
- 查询失败或超时返回空计划，请求走完整 prefill。

worker 上报 `kv_capabilities.pool=false` 时，Router 跳过前缀查询，直接按负载选路。

#### 3.5.4 scope 与布局

来源优先级：`/internal/info` 上报 > 环境变量覆盖（仅排障）。

启动时校验同角色 worker 的 `kv_scope`、`kv_block_size`、`kv_fingerprint`、`kv_has_state` 一致，否则拒绝启动。

### 3.6 tenant 限制

Mooncake 0.3.14 的经典 C API 和 `mooncake_store` crate 的 `setup` 都不接收 `tenant_id`。处理方式：

1. 部署使用 Store-RS 时，改用 `mooncake_store_client`，tenant 通过 builder 的 `.tenant(...)` 绑定。
2. 使用经典客户端时，把配置文件的 `tenant_id` 拼进 `scope`，做 key 命名空间隔离。
3. 启动日志打印实际使用的客户端类型和隔离方式。

验收必须包含跨租户同 key 不可见的测试。

### 3.7 健康检查与断路器

健康检查：

- 启动同步探测一次，失败拒绝启动。
- 运行期按周期并发探测 `/internal/info`。
- 校验 `status`、`role`、`model`、`kv_scope`、`kv_block_size`、`kv_fingerprint`、`max_model_len`。
- 角色或布局变化视为不健康，需要人工重启。

断路器：

```text
Closed --连续失败达到阈值--> Open
Open --冷却结束--> HalfOpen
HalfOpen --成功--> Closed
HalfOpen --失败--> Open
```

- 计入失败：连接失败、5xx、worker 响应超时。
- 不计入失败：4xx、客户端取消、Router 本地排队超时、整请求到期。
- HalfOpen 只放 `HALFOPEN_MAX` 个真实请求。

PD 模式 P 和 D 独立计数；P 成功后 D 全不可用返回 `no_decode_worker`。

### 3.8 负载均衡与重试

- 每个 worker 维护 `inflight: AtomicUsize`。
- 策略：

| 策略 | 行为 |
| --- | --- |
| `round_robin` | 健康 worker 间轮询 |
| `least_loaded` | 选 `inflight` 最小，平局轮询 |
| `prefix_aware` | 先按 `prompt_len - hit_tokens` 排序，再按 `inflight`，平局轮询 |

共享池下命中不绑定 worker，`prefix_aware` 只影响预计 prefill 工作量。

重试：

- 只重试连接失败、5xx、上游提前断连。
- 失败 worker 加入 `excluded`，只在剩余候选中选。
- P 重试不换阶段，沿用原截止时间。

### 3.9 P/D 编排与直接交接

本次不使用 Mooncake manifest 对象做交接。P 的交接信息直接放在响应里，Router 原样转给 D。这样可以少一次对象存储往返，也不需要 P/D 相互定位。

```mermaid
sequenceDiagram
    participant C as Client
    participant R as nanorouter
    participant P as Prefill
    participant D as Decode
    C->>R: OpenAI 请求
    R->>R: tokenize + prefix match
    R->>P: /internal/generate（max_tokens=1）+ prefix_match
    P->>P: prefill，pin block
    P-->>R: 首 token + kv_transfer_params
    R->>D: /internal/generate + kv_transfer_params
    D->>P: TE Read + TransferNotify
    D-->>R: token 流
    R-->>C: SSE / JSON
```

P 返回的 `kv_transfer_params`：

```json
{
  "do_remote_prefill": true,
  "transfer_id": "xfer-...",
  "remote_request_id": "...",
  "agent_metadata": {
    "engine_id": "...",
    "segment": "10.0.0.1:12345",
    "layout_fingerprint": "...",
    "planes_base": ["0x7f..", "..."],
    "block_stride": 3145728,
    "block_bytes": 3145728,
    "state_bases": ["0x7f..", "..."],
    "state_bytes": 20971520,
    "remote_block_ids": [3, 4, 5],
    "remote_state_id": 7,
    "first_token": 1234,
    "eos_token_id": 151645
  }
}
```

- Router 不解释字段，只做校验和透传。
- D 校验 `layout_fingerprint`，按平面生成 PullRange。
- P 在收到 `pd_pull_done` 前保持 block pin；超时兜底释放。
- P 响应丢失时，Router 按失败处理；重试会重新 prefill，不复用已 pin 的 block。

### 3.10 失败与降级

| 场景 | 行为 |
| --- | --- |
| Mooncake 库加载或 setup 失败 | 启动失败 |
| 前缀查询超时/失败 | 按未命中，请求继续 |
| 布局不一致 | 启动失败或剔除 worker |
| 无健康 worker | 503 |
| P 成功但 D 全不可用 | 503 `no_decode_worker` |
| worker 断连 | 可重试错误，超过次数返回 502 |
| 客户端断开 | 取消上游，不重试 |
| P 交接超时 | 释放 pin，请求失败 |

---

## 4. worker 改造

### 4.1 布局契约

新增 `nanovllm/serving/layout.py`：

```python
@dataclass(frozen=True)
class KVLayout:
    scope: str
    block_size: int
    num_kv_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_itemsize: int
    num_blocks: int
    num_state_slots: int
    fingerprint: str

    def block_segments(self, block_id: int) -> tuple[Segment, ...]: ...
    def state_segments(self, state_slot: int) -> tuple[Segment, ...]: ...
```

nano 的 KV cache 是 `[2, L, N, B, H, D]`，一个 block 对应 `2 × L` 段，每段 `B*H*D*itemsize` 字节。池化对象和 TE range 共用这套换算。

### 4.2 worker 内部 API

只保留内部协议，不再实现 OpenAI 协议。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/internal/info` | 健康、布局、能力 |
| GET | `/internal/health` | 轻量探活 |
| POST | `/internal/generate` | 生成，支持 SSE |
| POST | `/internal/abort` | 取消 |

`/internal/info`：

```json
{
  "status": "ok",
  "ready": true,
  "role": "P",
  "model": "...",
  "max_model_len": 4096,
  "kv_scope": "...",
  "kv_block_size": 256,
  "kv_has_state": true,
  "kv_fingerprint": "...",
  "kv_planes": 12,
  "kv_plane_bytes": 3145728,
  "kv_lookahead_tokens": 0,
  "kv_capabilities": {"pool": true, "transfer_engine": true}
}
```

`/internal/generate` 请求：

```json
{
  "request_id": "...",
  "token_ids": [1, 2, 3],
  "sampling": {
    "max_tokens": 128,
    "temperature": 0.6,
    "top_p": 1.0,
    "top_k": -1,
    "ignore_eos": false,
    "stop": ["..."]
  },
  "prefix_match": {
    "resume_position": 512,
    "num_blocks": 2,
    "num_tokens": 512,
    "block_hashes": ["..."],
    "state_key": "nano:state:v1:...",
    "reason": "hit"
  },
  "kv_transfer_params": null,
  "stream": true
}
```

响应事件保持现有内部结构：`request_id`、`token_ids`、`delta_text`、`finished`、`finish_reason`、`usage`、`kv_transfer_params`。Router 负责转换成 OpenAI 响应。

### 4.3 TE 传输

新增 `nanovllm/serving/transfer_engine.py`、`kv_registry.py`、`pd_handoff.py`，重写 `pd_worker.py`：

- 进程级 TE 单例，池化和 P/D 共用，按 `(ptr, nbytes)` 去重注册。
- P：prefill 后 pin block，注册 KV/state，生成 `agent_metadata`。
- D：校验 fingerprint，按平面生成 PullRange，`batch_transfer_sync(Read)` 直写本地显存，发送 `pd_pull_done`。
- P 侧 `NotifyListener` 轮询 `get_notifies`，释放 pin。
- 只有 TE 一条传输路径，不再有 store/http 后端切换。

### 4.4 KV 池化

新增 `kv_pool.py`、`kv_pool_worker.py`、`pool_coordinator.py`，改造 `block_manager.py`、`sequence.py`、`scheduler.py`、`llm_engine.py`：

- `exists/put/get` 用 `batch_is_exist`、`batch_put_from_multi_buffers`、`batch_get_into_multi_buffers`。
- 多段对象，顺序 `(kv, layer)`。
- 独立 Get/Put 线程与 completion 队列。
- 装载期间 pin block，失败降级为完整 prefill。
- Put 失败不影响生成。

### 4.5 KV 配置传递

worker 只接收一份 `kv-transfer-config`，结构对齐参考仓库的 `MoRIIOConfig`。Mooncake 连接参数仍由 `MOONCAKE_CONFIG_PATH` 提供，不在 KV 配置里重复。

传递方式：

| 变量 | 说明 |
| --- | --- |
| `NANO_KV_TRANSFER_CONFIG_PATH` | 必填，指向 `kv_transfer_config.json` |

也可以由启动脚本把它序列化成单行 JSON 放进 `NANO_KV_TRANSFER_CONFIG`，二选一，优先后者。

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

字段约定：

| 字段 | 取值 | 说明 |
| --- | --- | --- |
| `kv_connector` | `NanoMooncakeConnector` / `NanoMooncakeStoreConnector` | 后者开启池化 |
| `kv_role` | `kv_producer` / `kv_consumer` | P 为 producer，D 为 consumer |
| `extra_config.pool` | 对象或省略 | 省略时不启用池化 |
| `extra_config.transfer` | 对象或省略 | 省略时用默认值 |
| `extra_config.prefix` | 对象或省略 | `lookahead_tokens`、`state_snapshots` |

职责边界：

- `kv_role` 决定 worker 是 P 还是 D，不再用 `--role` 区分。
- 池化开关由 `kv_connector` 决定，不再有额外的布尔参数。
- 池化参数只在 `pool` 内，TE 参数只在 `transfer` 内，避免平铺。
- 缺失字段用默认值；未知字段报错，避免拼写错误被静默忽略。
- Router 不需要这份配置，它从 `/internal/info` 读取布局和能力。

### 4.6 删除项

全新开发，以下内容直接删除：

| 删除 | 原因 |
| --- | --- |
| `nanovllm/serving/router.py` 的 vllm-router 适配 | nanorouter 取代 |
| `nanovllm/serving/mooncake_bootstrap.py` | 不再需要 `/query` bootstrap |
| `nanovllm/serving/pd_transfer.py` | HTTP KV 中转删除 |
| `nanovllm/serving/pd_mooncake.py` | manifest 对象交接改为直接交接 |
| `nanovllm/serving/mooncake_store.py` | 能力合并进 `kv_pool.py` |
| `--kv-store`、`--kv-transfer-backend`、`--mooncake-*`、`--role` 等参数 | 由 `kv-transfer-config` 和 `MOONCAKE_CONFIG_PATH` 取代 |
| Python 侧 OpenAI 协议与 chat template | 由 nanorouter 承担 |
| 旧 PD 脚本中的 HTTP/store 路径 | 不再支持 |

---

## 5. 开发与部署环境

### 5.1 Python 环境

项目使用仓库根目录下的 `.venv`，已在 `.gitignore` 中忽略。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` 固定了 A3 部署使用的版本：

| 包 | 版本 |
| --- | --- |
| torch | `2.9.0`（镜像提供 `+cpu` 构建） |
| torch_npu | `2.9.0.post9` |
| transformers | `5.5.4` |
| tokenizers | `0.22.2` |
| mooncake-transfer-engine-npu | `0.3.14` |
| fastapi / uvicorn / pydantic / httpx | `0.162.0` / `0.54.0` / `2.13.4` / `0.28.1` |

验证：

```bash
.venv/bin/python -c "import torch, torch_npu, mooncake; from mooncake.store import MooncakeDistributedStore; print(torch.__version__, torch_npu.__version__)"
```

CPU 节点上 `torch.npu.is_available()` 为 `False` 属于预期。NPU 节点先 `source /home/developer/Ascend/cann-9.3.0/set_env.sh`。

`npu-dev` 会同步整个仓库目录，包括 `.venv`，远端不需要重复安装。当前 `.venv` 约 1.1 GB，同步时间需要计入验证成本。

### 5.2 Rust 环境

已验证的版本：

```text
cargo 1.95.0
rustc 1.95.0
CARGO_HOME=/mnt/workspace/Envs/vllm_dev/cargo
crates.io 镜像：rsproxy.cn
```

`nanorouter` 依赖 Mooncake 官方 crate，使用 `dlopen` 后端：

```toml
[dependencies]
mooncake_store = { git = "https://github.com/kvcache-ai/Mooncake", tag = "v0.3.14", default-features = false, features = ["dlopen"] }
```

`dlopen` 后端使用仓库内预生成的绑定，不需要 bindgen、libclang 或 C++ 构建。运行时通过 `--mooncake-library` 指定 wheel 内的库：

```bash
--mooncake-library $PWD/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so
```

也可以在代码里调用 `mooncake_store::load_library(path)`。

已验证内容：

- crate 能编译并加载 wheel 内的 `libmooncake_store.so`。
- `MooncakeStore::new()`、`setup()`、`health_check()`、`batch_is_exist()` 可用。
- `batch_is_exist` 接收 `&[&str]`，返回 `Vec<bool>`。
- Rust 客户端能查到 Python 客户端写入的 key，前提是写入端进程仍然存活。

### 5.3 Mooncake 运行

```bash
.venv/bin/mooncake_master --rpc_port=50051 --metrics_port=9003
```

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake.json
```

（Python worker 和 Mooncake Python 客户端使用该变量；nanorouter 用 `--mooncake-config` 传入同一文件。）

经典 Store 的对象落在写入 client 的 segment 里。写入 client 退出后，对象不再可见。因此：

- P/D worker 必须保持进程存活，直到对应 KV 被消费或过期。
- Router 只依赖 master 元数据做存在性查询，但对象 owner 必须在线。
- 验证前缀命中时，写入端进程不能提前退出。

### 5.4 依赖来源

| 依赖 | 来源 |
| --- | --- |
| Python 包 | 华为云 PyPI 镜像 `https://repo.huaweicloud.com/repository/pypi/simple` |
| Rust crates | `rsproxy.cn` |
| Mooncake Python 包 | `mooncake-transfer-engine-npu==0.3.14` |
| Mooncake Rust crate | GitHub `kvcache-ai/Mooncake` tag `v0.3.14` |

### 5.5 已完成的验证

| 项 | 方式 | 结果 |
| --- | --- | --- |
| Python 环境 | `python3 -m venv .venv` + `pip install -r requirements.txt` | torch `2.9.0+cpu`、torch_npu `2.9.0.post9` |
| Mooncake Python 客户端 | `MooncakeDistributedStore.setup/put/get/batch_is_exist` | `setup=0`，读写与存在性查询正常 |
| Rust crate 编译 | `mooncake_store` tag `v0.3.14`，`dlopen` feature | 编译通过，无 bindgen/libclang |
| Rust 加载运行库 | `--mooncake-library` 指向 wheel 内 `libmooncake_store.so` | `MooncakeStore::new/setup/health_check` 成功 |
| 跨进程查询 | Python 写入并保持存活，Rust `batch_is_exist` | `hits=[true, false]`，与 Python 结果一致 |

验证过程中确认了两个容易踩错的行为：

- `batch_is_exist` 的参数是 `&[&str]`，不是 `&[String]`。
- 经典 Store 的对象落在写入 client 的 segment 里，写入进程退出后对象不可见；跨进程验证必须让写入端保持存活。

---

## 6. 关键流程

### 6.1 普通请求

```mermaid
sequenceDiagram
    participant C as Client
    participant R as nanorouter
    participant W as worker
    C->>R: POST /v1/completions
    R->>R: tokenize
    R->>R: prefix match
    R->>W: /internal/generate
    W-->>R: token 事件
    R-->>C: SSE / JSON
```

### 6.2 池化写入

```mermaid
sequenceDiagram
    participant E as Engine
    participant W as PoolWorker
    participant BM as BlockManager
    participant M as Mooncake
    E->>BM: pin_blocks
    E->>W: submit PutTask
    W->>W: wait kv_write_done
    W->>M: batch_put_from_multi_buffers
    M-->>W: results
    W-->>E: PutCompletion
    E->>BM: unpin_blocks
```

### 6.3 TE Pull

```mermaid
sequenceDiagram
    participant R as nanorouter
    participant P as Prefill
    participant D as Decode
    R->>P: generate + prefix_match
    P->>P: pin block
    P-->>R: kv_transfer_params
    R->>D: generate + kv_transfer_params
    D->>P: TE Read
    D->>P: TransferNotify
    P->>P: unpin
```

---

## 7. 实施计划

### 7.1 已完成的前置

- 仓库根目录 `.venv` 和 `requirements.txt`。
- Mooncake master + Python 客户端的读写与存在性查询。
- Rust `mooncake_store` crate 的 `dlopen` 探针和跨进程查询。

### 7.2 任务分解

#### A0 nanorouter 骨架与契约

文件：

- `nanorouter/Cargo.toml`
- `nanorouter/src/main.rs`
- `nanorouter/src/config.rs`
- `nanorouter/src/tokenizer.rs`
- `nanorouter/src/prefix/keys.rs`

Python 侧：

- `tests/test_tokenizer_parity.py`
- `tests/test_prefix_key_parity.py`

完成标准：

- 参数缺失、`--mooncake-config` 非法、tokenizer 缺失时启动失败。
- 同一 prompt 的 token IDs 与 Python 一致。
- 同一 token 序列的 prefix key 与 Python 逐字节一致。

#### A1 Regular 模式

文件：

- `nanorouter/src/registry.rs`
- `nanorouter/src/health.rs`
- `nanorouter/src/breaker.rs`
- `nanorouter/src/selection.rs`
- `nanorouter/src/proxy.rs`
- `nanorouter/src/metrics.rs`
- `nanorouter/src/server.rs`

完成标准：

- `/v1/completions`、`/v1/chat/completions`、SSE、usage 正常。
- 多 worker 轮询与最小负载选路正常。
- 杀掉 worker 后断路器打开，不再派发。
- 启动时布局不一致拒绝启动。

#### A2 前缀匹配

文件：

- `nanorouter/src/prefix/mooncake.rs`
- `nanorouter/src/prefix/matcher.rs`

Python 侧：

- `/internal/generate` 接收并校验 `prefix_match`。

完成标准：

- `mooncake_store` 批量查询与 Python 一致。
- 连续截断、state 边界、`H/S`、reason 正确。
- 只有一块命中时不下发 `prefix_match`。
- 查询失败或超时按未命中处理。

#### A3 P/D 编排

文件：

- `nanorouter/src/pd.rs`
- `nanorouter/src/selection.rs` 的 D 侧选择

完成标准：

- P 成功后选 D，`kv_transfer_params` 原样透传。
- P 失败按预算重试，D 不可用返回 `no_decode_worker`。
- 流式和非流式 usage 正确。

#### B0 worker 内部接口与布局

文件：

- `nanovllm/serving/layout.py`
- `nanovllm/serving/kv_transfer_config.py`
- `nanovllm/serving/api_server.py`
- `nanovllm/engine/model_runner.py` 的地址暴露

完成标准：

- `/internal/info` 返回 scope、block size、fingerprint、能力。
- `kv-transfer-config` 缺失字段用默认值，未知字段报错。
- Router 能发现布局；不一致拒绝启动。

#### B1 TE 传输

文件：

- `nanovllm/serving/transfer_engine.py`
- `nanovllm/serving/kv_registry.py`
- `nanovllm/serving/pd_handoff.py`
- `nanovllm/serving/pd_worker.py`

完成标准：

- P 注册 KV/state，D 按平面 Pull，直写本地显存。
- D 完成后 Notify，P 收到后才释放。
- fingerprint 不一致拒绝交接。
- 超时能释放 pin。

#### B2 KV 池化

文件：

- `nanovllm/serving/kv_pool.py`
- `nanovllm/serving/kv_pool_worker.py`
- `nanovllm/serving/pool_coordinator.py`
- `nanovllm/engine/block_manager.py`、`sequence.py`、`scheduler.py`、`llm_engine.py`

完成标准：

- 第二次相同前缀命中池化，prefill token 数下降。
- Put 异步完成，失败不影响生成。
- Get 失败降级为完整 prefill。
- 无 pin 泄漏、无悬挂任务。

#### C 联调与收尾

- 新增 `scripts/verify_nanorouter_regular.py`、`verify_nanorouter_prefix.py`、`verify_nanorouter_pd.py`、`verify_nanorouter_pool.py`。
- 指标：前缀命中、查询耗时、TE 字节数、Pull 等待、池化成功率。
- 更新 README 和设计文档。
- NPU 双卡验证与性能冒烟。

### 7.3 顺序与依赖

```text
A0 ──> A1 ──> A2 ──> A3
 │
B0 ──> B1
 │
 └──> B2
A1 + B0 ──> Regular 联调
A3 + B0 + B1 ──> PD 联调
B2 ──> 池化联调
全部 ──> C
```

- A0 和 B0 可以并行。
- A2 依赖 A0 的 key 和 B0 的布局。
- A3 依赖 A2、A1 和 B1 的交接结构。
- B2 依赖 B0 的布局和块管理改造。
- C 必须等 A3、B2 完成。

### 7.4 验证分层

| 层级 | 内容 |
| --- | --- |
| Rust 单测 | key、config、matcher、breaker、selection |
| Python 单测 | layout、kv-transfer-config、pool client、TE ranges |
| 跨语言 | token IDs、prefix key、`batch_is_exist` |
| 组件 | FakeStore/FakeTE，覆盖短读、超时、异常、布局不一致 |
| 端到端 | 单卡 Regular、双卡 PD、池化命中 |
| 稳定性 | 20 次重复请求，block/pin 计数归零 |

### 7.5 里程碑

| 里程碑 | 内容 |
| --- | --- |
| M0 | 环境与契约（部分已完成） |
| M1 | Regular 端到端 |
| M2 | 前缀匹配端到端 |
| M3 | PD + TE 端到端 |
| M4 | 池化端到端 |
| M5 | 联调、文档、NPU 验证 |

## 8. 决策

### 已确认

| 决策 | 结论 |
| --- | --- |
| Router | 自研 `nanorouter/`，纯 Rust |
| 历史兼容 | 不考虑，删除旧实现 |
| 查询后端 | Mooncake 官方 `mooncake_store` crate 批量，无 HTTP 兜底 |
| Store 客户端 | 经典 `mooncake_store`，git tag `v0.3.14`，`dlopen` feature |
| 运行库路径 | `--mooncake-library` 指向 `.venv` 内 wheel 的 `libmooncake_store.so` |
| Python 环境 | 仓库根目录 `.venv`，依赖由 `requirements.txt` 固定 |
| Mooncake 配置 | 由 `--mooncake-config` 指定 |
| worker KV 配置 | 一份 `kv-transfer-config`，结构对齐参考仓库 |
| KV 传输 | 只走 TE，D Pull |
| KV 布局 | 多段对象（`2×L` 平面） |
| 键格式 | `nano:kv:v1:{scope}:{hash}` |
| P/D 交接 | 响应直接带 `kv_transfer_params`，不落对象存储 |

### 待确认

**决策 1：TE 协议**

建议 A3 优先在 `mooncake.json` 配置 `protocol: "ascend"`；不可用时退 `tcp` 做功能验证。需要目标机器的 Mooncake 版本和 TE 能力确认。

**决策 2：tokenizer 覆盖范围**

建议首期只支持 `tokenizer.json` + 文本 chat template，不支持多模态和工具调用模板。

**决策 3：Qwen3.5 状态策略**

建议默认 `state_snapshots: "final"`。该模式下 Qwen3.5 只能复用完整 prompt 边界；要支持任意 block 前缀复用，需要改成 `"block"` 并接受每边界约 20 MiB 的存储成本。全 attention 模型不受影响。

---

## 9. 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| Rust tokenizer 与 Python 不一致 | key 不同、输出偏移 | 对拍测试 + CI 门禁 |
| chat template 结构变化 | chat 请求失败 | 启动解析，失败即退出 |
| `mooncake_store` / 运行库版本不匹配 | 无法查询 | M0 已验证 v0.3.14 + `dlopen`；git tag 和 wheel 版本固定 |
| 写入 client 退出后对象不可见 | 前缀命中率下降或 miss | P/D worker 保持存活；验证脚本保持写入端进程 |
| tenant 不被经典客户端支持 | 隔离失效 | 改用 `mooncake_store_client`，或用 scope 隔离并验证 |
| native 调用阻塞 | 吞吐受限 | `spawn_blocking` + 信号量 + 分批 |
| 布局漂移 | 读到错误 KV | 启动校验 fingerprint |
| P block 提前释放 | D 读脏数据 | pin + notify + 超时 |
| 多段对象成本 | 池化收益下降 | 平面合并、批量、限制单批 |
| 交接响应丢失 | 请求失败 | 重试重新 prefill；P 超时释放 |

---

## 10. 验收清单

- token IDs 与 Python 完全一致。
- Rust 前缀 key 与 Python 完全一致。
- `mooncake_store` 查询结果与 Python `batch_is_exist` 一致（写入端进程存活）。
- 相同前缀第二次请求 `prefix_hit_blocks > 0`，`resume_position` 正确。
- 杀掉 worker 后断路器打开，不再派发。
- P/D 端到端通过，usage 与 finish_reason 正确。
- TE 直拉成功，P 收到 notify 后才释放 block。
- 池化 Get/Put 零拷贝，失败降级为 miss。
- 无 block 泄漏、无 pin 泄漏、无悬挂任务。
- 跨租户同 key 不可见。

---

## 11. 参考文件

| 主题 | 路径 |
| --- | --- |
| Mooncake Store Rust API | https://kvcache-ai.github.io/Mooncake/api-reference/rust/mooncake-store.html |
| Mooncake Store Rust Guide | https://kvcache-ai.github.io/Mooncake/api-reference/rust/store-rs.html |
| Mooncake Transfer Engine Rust API | https://kvcache-ai.github.io/Mooncake/api-reference/rust/transfer-engine.html |
| native C API 行为参考 | `../torch_tutorial/mooncake_demo/rust_match/src/native.rs` |
| native 性能对比 | `../torch_tutorial/mooncake_demo/rust_match/BENCHMARK.md` |
| Router 前缀查询参考 | `../cann-deepinfer-recipe/router/src/backend/prefix_store.rs` |
| 前缀契约 | `../cann-deepinfer-recipe/docs/modules/kv-cache-pooling/REQ-KVP-02-prefix-matcher.md` |
| native 查询与 tenant 限制 | `../cann-deepinfer-recipe/docs/architecture/pd-integration-20261125/20261126-12-serving-cli-rfc.md` |
| `kv-transfer-config` 结构 | `../cann-deepinfer-recipe/DeepInfer/deepinfer/kv_cache/transfer/config.py` |
| `MOONCAKE_CONFIG_PATH` 契约 | `../cann-deepinfer-recipe/docs/modules/kv-cache-pooling/REQ-KVP-01-mooncake-store-init.md` |
| TE 单例与注册 | `../cann-deepinfer-recipe/DeepInfer/deepinfer/kv_cache/transfer/engine.py`、`backends/mooncake/te.py`、`registry.py` |
| D 侧 Pull 与 Notify | `../cann-deepinfer-recipe/DeepInfer/deepinfer/kv_cache/transfer/backends/mooncake/pull_worker.py`、`notify.py` |
| 池化后端与线程 | `../cann-deepinfer-recipe/DeepInfer/deepinfer/kv_cache/pool/backends/mooncake.py`、`worker.py` |
