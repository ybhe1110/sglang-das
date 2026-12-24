# AIgate · GET /v2/loads

在 `direct_rank_v2` 部署中向目标 P 或 D listener 发起 GET。每个 listener 只返回本 rank 的数据。
使用与 gRPC LoadMonitor 相同的 Scheduler 内存样本，独立采样 Rust 在途账本。
无需启用 Prometheus 或 SHM。旧部署返回 404，不再校验 `X-SGLang-Instance-ID`。

## PreQuery 和正式执行的边界

### 1 · 分词与命中查询

Rust 当前执行蓝色部分，返回无签名二进制 Artifact；命中已知时返回单一响应头 `X-SGLang-Cache-Hint: l3=<hit_tokens>`，未启用或查询失败时省略该头。
黄色部分为 Rust 待接入的调用，绿色部分为已实现的 CakeBox 查询逻辑。

```mermaid
sequenceDiagram
    participant F as AIgate Frontend
    participant R as Rust 准备节点
    participant C as CakeBox
    participant M as Mooncake Master
    rect rgb(234,245,255)
        F->>R: POST /internal/v1/chat/prepare
        R->>R: prepare → v2::build → prepare::prepare
        R->>R: 取得 input_ids 和长度 S，encode_wire 生成无签名 Artifact
        Note over R: Prepare 不入账，不绑定执行 rank
    end
    opt 生成 Key 和发起查询待接入，当前跳过此段
        rect rgb(255,247,225)
            R->>R: 按存储布局生成 page_key 与各 PP 的 KV、SWA 物理 Key
            R->>C: POST /v1/prequery/pages
        end
        rect rgb(231,247,239)
            Note over C,M: CakeBox 已实现，与 SDK 共用 ResolveReadPages
            C->>C: ReadJson → ReadPageRequest → ResolveReadPages
            C->>C: Impl::Route 按 page_key 选后端
            loop 每个后端按批查询
                C->>M: Impl::QueryResolved → BatchGetReplicaList
                M-->>C: 逐对象副本状态与层级
            end
            C->>C: 同页同池跨 PP 取交集 → AdvancePageHit
            Note over C,M: KV 连续前缀与 SWA 尾窗均可读才更新 H
            C-->>R: ok + hit_tokens H，或 unknown 且无 H
        end
    end
    R-->>F: 返回无签名 Artifact（命中已知时附带 X-SGLang-Cache-Hint: l3=H）
```

HTTP 与 SDK 的 `CakeResolveReadPages` 共用 `CakeBoxService::ResolveReadPages`。
HTTP 只查可读性。每页须列全分片，允许不同对象分别位于 L3 或 L4。
`AdvancePageHit` 检查 KV 连续前缀和 SWA 尾窗，只在合法边界更新 `H = readable_pages × page_size`。

### 2 · 正式入账、采样与核销

下图展示 Rust 已实现的处理。网关传入已知估计和 EPP 轮询均为接口使用示例。
Prepared 执行复用 Core 的生成链路，无需额外请求 `/generate`。

```mermaid
sequenceDiagram
    participant F as AIgate Frontend
    participant R as Rust P 或 D
    participant L as 本 rank 账本
    participant S as Scheduler
    participant E as EPP
    F->>R: POST /internal/v1/chat/completions/prepared
    R->>R: execute → parse_execution_mode → v2::restore
    Note over R: 校验帧与 S，仅 P 接收可选 uncached_tokens U
    R->>R: admit → generate_reserved → submit_with_generation
    rect rgb(234,245,255)
        R->>L: Generation::charge
        Note over R,L: P 已知记 U = S − H，未知记 S。D 记请求数与 S
    end
    R->>S: Intake::push_to_channel → 排队和执行
    opt P listener 且 PP=1
        S-->>R: 首个 Chunk 启动前上报实际匹配后的剩余量
        loop 每个完成的 Prefill Batch
            S-->>R: update_prefill_remaining 批量上报
            R->>L: 按内部 RID 和执行代次更新剩余量
        end
    end
    opt Scheduler 发布新样本
        S-->>R: publish_dp_load → SampleSlot::publish
    end
    rect rgb(231,247,239)
        E->>R: GET /v2/loads
        R->>L: loads_v2 → sample_ledger
        L-->>R: 同一把锁下取得时间 T 和在途合计
        R-->>E: ledger + scheduler_status + loads
    end
    alt 终帧或错误
        S-->>R: 返回执行结果
        R->>L: ResponseSink::try_send → GenerationLoad::finish
    else 取消或丢弃请求
        R->>L: GenerationIndex::remove
    end
    Note over R,L: 同一笔 charge 只释放一次，普通流式帧不核销
```

例如 S = 96、H = 64 时，网关可传 U = 32。若查询成功且 H = 0，P 记 96，未知数不增加；
若未查询或查询失败，P 同样记 96，未知请求数增加 1。

源码入口为 [Prepare 和执行](src/api_server/http/openai/prepared.rs)、
[签名包与估计校验](src/api_server/http/openai/prepared/v2.rs)、
[Core 账本](src/api_server/core/handle.rs)、[响应与核销](src/message/response.rs)、
[负载查询](src/api_server/http/loads.rs)。

## 正式执行

Prepare 不入账。网关在 Prepared Chat v2 的 P 端 `X-SGLang-Execution` 中按需追加 `uncached_tokens`（最多 6 个字段），Artifact 正文保持原样。
D 端固定 6 个字段（携带 `disagg_prefill_dp_rank`，不带 `uncached_tokens`）。

```json
{
  "rid": "r1",
  "bootstrap_host": "p",
  "bootstrap_port": 30000,
  "bootstrap_room": 123,
  "bootstrap_pair_key": "pair1",
  "uncached_tokens": 32
}
```

- P 使用已验证的输入长度 S。命中已知时传整数 `uncached_tokens` = U，要求 0 ≤ U ≤ S。U = 0 为已知全命中。
- 省略 `uncached_tokens` 时，P 按 S 计入 U，同时增加未知请求数。显式传 `null`、负数或大于 S 返回 400。
- P 自动按自身 rank 补齐 `routed_dp_rank` 和 `disagg_prefill_dp_rank`；D 自动按自身 rank 补齐 `routed_dp_rank` 并校验 `disagg_prefill_dp_rank`。
- 正式提交到 Core 的 Intake 时入账，覆盖 Bootstrap、排队和执行。完成、失败、取消或断开时释放一次。
  原生文本和多模态请求在最终输入 ID 就绪时补齐长度。内部预热和健康检查不入账。
- D 统计在途请求数和输入长度。D 不承担 Prefill，未命中量和未知估计数均为 0。

## 响应节选

以下为 S = 96、U = 32 的 P 端示例。时间戳使用 UTC。

```json
{
  "global_dp_rank": 0,
  "global_dp_size": 8,
  "role": "prefill",
  "timestamp": "2026-12-21T10:00:00.000000+00:00",
  "version": "1.2.3",
  "accelerator": "GPU",
  "num_accelerators": 4,
  "ledger": {
    "num_inflight_reqs": 1,
    "num_inflight_prompt_tokens": 96,
    "num_inflight_uncached_tokens": 32,
    "num_inflight_unknown_reqs": 0,
    "num_remaining_prefill_tokens": 16,
    "num_prefill_compute_reqs": 1,
    "num_prefill_kv_pending_reqs": 0
  },
  "scheduler_status": {
    "ready": true,
    "sample_seq": 1208,
    "age_ms": 85
  },
  "loads": [
    {
      "dp_rank": 0,
      "timestamp": 1797847199.915,
      "num_running_reqs": 0,
      "num_waiting_reqs": 0,
      "num_waiting_uncached_tokens": 0,
      "num_used_tokens": 32768,
      "num_total_tokens": 131072,
      "max_total_num_tokens": 131072,
      "max_running_requests": 128,
      "token_usage": 0.25
    }
  ]
}
```

`loads` 保留最近一次 Scheduler 样本的全局 rank、时间和队列、KV 等指标。首次发布前为 `[]`，
`sample_seq`、`age_ms` 为 null。预热中、无样本或样本过期时 `ready=false`，账本仍可读取。
读取不会刷新样本或改变序号。HTTP 200 只代表查询成功，准入仍需检查 `ready` 和容量。

顶层 `timestamp` 为 Rust 持锁采样账本的时间，EPP 将其转换成 Unix 毫秒 T，按实例和 rank 仅补计授权时间 t > T 的本地预扣。
`ledger.num_inflight_*` 是 v2 扩展，包含排队和执行中的请求。`loads[].timestamp` 和 `num_waiting_*` 沿用 Scheduler 的采样时间和等待队列口径。
旧版调度器可继续使用账本 U。采用动态负载的调度器可用剩余量代替账本 U，再补计 T 之后的本地 U。
D 用账本请求数加本地请求数。Scheduler 队列与上述请求有重叠，不能直接相加。
该近似依赖跨主机时钟同步，授权后跨过 T 才入账的请求可能短暂少计。

## Prefill 剩余计算量

| ledger 字段 | 含义 |
| --- | --- |
| `num_remaining_prefill_tokens` | P 上排队和执行中请求剩余输入 Token 的总和。计量单位是 Token，无法直接换算为 GPU 时间。 |
| `num_prefill_compute_reqs` | 仍待计算或尚未确认计算完成的 P 请求数，包括预估全部命中的排队请求。 |
| `num_prefill_kv_pending_reqs` | 已完成最后一块计算、仍在账本中等待交接或终态的 P 请求数，可能还在等待 D 注册。该值不代表正在传输的 KV 字节数。 |

P 的两个请求数之和等于 `num_inflight_reqs`，D 的三个新增字段均为 0。
P 初始按 U 入账，未知命中时使用完整输入。实际前缀匹配可以向上或向下修正估计。
每个 Chunk 完成后，使用启动时的全局前缀长度和本块长度计算
`max(0, 输入长度 - 前缀长度 - 本块长度)`。后续 Chunk 的前缀已含之前的计算量。
示例中输入 96，估计命中 64，实际命中 64，已完成 16，原始 U 仍是 32，剩余 16。

每个 direct-rank P listener 在 PP=1 时独立上报。PP>1 保留初始估计到终态。
普通重试按新代次暂记完整输入，再按新前缀校正。已完成计算、为等待 D 而让出资源的请求
仍计入 `num_prefill_kv_pending_reqs`，剩余计算量为 0。直到 bootstrap 成功且重新进入
等待队列，才暂记完整输入。再次启动时用实际命中量校正，避免假设让出前的缓存仍驻留。
重复、过期、已取消或已核销的进度不会重复扣减。

本地进度上报失败时，每个内部 RID 仅保留最新的绝对值。P 调度循环即使没有新批次也会重试。
每轮最多补报 64 条，仍有积压时两轮补报至少间隔 50 ms。每个 listener 最多暂存 4096 条，
超限时淘汰最早的待补报项并计数。持续故障或超限时，剩余量可能滞后至后续有效更新或请求终态。
重试只保留请求弱引用，取消或终态会清理待补报项。元数据异常只跳过受影响的上报。

READY 只控制交接时机。计算完成不会释放 KV，也不会刷新 Scheduler 样本时间。
需要同时更新 Python 和 Rust 扩展。旧版接口缺少新增字段时可回退到 U，不能将缺失值当成 0。
