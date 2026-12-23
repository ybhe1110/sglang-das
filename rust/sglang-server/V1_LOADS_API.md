# Rust `/v1/loads`：响应字段与负载协议

本文适用于 `codex/rust-optimistic-pd` 分支。实际路由为 **`GET /v1/loads`（复数）**，没有 `/v1/load` 别名。本文示例是构造数据。

相关文档：[服务发现](SERVER_INFO_API.md)、[Prometheus 指标](METRICS_API.md)、[AIgate v2](AIGATE_DIRECT_RANK_INTEGRATION.md)。

## 1. 用途与覆盖范围

`/v1/loads` 用于兼容性负载查询和诊断。每个 Rust HTTP listener 读取自己 Scheduler 的共享内存快照，**不会汇总其他 rank**，也不在请求过程中同步查询 Scheduler。

`X-SGLang-Instance-ID` 为可选请求头；已提供但不匹配时仍返回 409，响应没有新增 instance ID 字段。HTTP 生成、tokenize 和取消同样不要求此头；PD 请求体的 P 身份/rank 校验及 v2 负载订阅身份校验保留。Engine 尚未完成启动时，本接口仍可能返回 503。

AIgate v2 的持续选路输入应来自每个 rank 的 gRPC `LoadMonitorService`：它有实例/Engine 代次和样本有效期语义。本 v1 JSON 没有这些保障，不能把一次成功 v1 请求当作 v2 订阅或新鲜度证明。collector v1 部署应遵循其 `/v1/dp_state` 的单一负载来源约定，避免重复计算成员。

## 2. 数据来源及可用条件

```text
Scheduler LoadInquirer.get_loads()
    → LoadSnapshot → ShmLoadSnapshotWriter 的本 rank 槽
    → Rust spawn_blocking 读取文件（非阻塞共享 flock）
    → 默认值恢复 / 选择可选分组 / dp_rank 改写为 listener 本地 0
    → JSON 或 Prometheus text
```

SHM 文件头包含 `SLNS` 标识、版本号 2、物理槽数和槽大小，载荷采用 MessagePack 编码。仅当请求显式指定 `?include=dp_budget` 且调度器发布了实际预算时，接口才返回预算字段。

单节点 SHM 模式下，DP 大于 1 时每个 rank 都有独立的 `sglang_loads_*_dp{rank}of{size}.shm` 文件。单 rank 沿用原路径。每个文件包含 12 字节文件头和一个 16 KiB 槽。Python 启动桥接将物理槽数 1、槽号 0 传给 Rust，快照中的 `dp_rank` 和 `deployment_info` 仍使用全局编号。写锁只影响同一文件的读取，Rust 在 20 ms 预算内重试共享锁，超时仍返回 503。

Python 的 TokenizerManager 和 DataParallelController 按需映射各文件。聚合时依次读取、释放各 rank 的锁，跳过尚未发布的 rank，保持全局编号顺序。每条快照内部一致，各 rank 的采样时刻可能不同。升级时同一实例的 Scheduler 和 Python 读取端需要一同更新。

多节点或强制使用 ZMQ 时，集中收集进程继续使用多槽文件，Rust listener 使用各自的本地镜像。配置了 `load_snapshot_path` 时，Rust 优先读取该路径。未配置路径时，PD listener 读取调度器直接提交的本地快照，快照缺失或过期会返回 503。全局 rank 见顶层 `global_dp_rank`，详见 [Optimistic PD](OPTIMISTIC_PD.md)。v2 gRPC 订阅有独立的数据路径。

## 3. 查询参数

| 参数 | 类型 | 当前语义 |
|---|---|---|
| `dp_rank` | 可选有符号整数 | 不传或为 0：读取当前 listener；任何其他值（含负数）返回空 `loads`。**不是全局 rank 选择器** |
| `include` | 可选逗号分隔字符串 | `all`、`core`、`memory`、`spec`、`lora`、`disagg`、`queues`、`dp_budget`。不传或空字符串为常规字段，预算需显式指定 |
| `format` | 可选字符串 | 恰好为 `prometheus` 时返回文本；其他值仍返回 JSON |

core 字段始终存在，`include=memory` 会保留 core。读取数据前解析 include，没有 `all` 时未知字段返回 400。需要预算请单独指定 `include=dp_budget`。

示例：

```bash
curl -sS 'http://NODE_IP:RANK_PORT/v1/loads?include=core,disagg,queues'
curl -sS 'http://NODE_IP:RANK_PORT/v1/loads?dp_rank=0&format=prometheus'
```

要读取全局 DP rank 5，应连接 rank 5 的端口并省略 `dp_rank` 或传 0；不要向主端口发送 `dp_rank=5`。

## 4. 顶层 JSON 响应

| 字段 | 类型 | 含义 |
|---|---|---|
| `global_dp_rank` | integer | 当前 listener 的全局服务 DP rank，部署字段未设置时回退 0 |
| `global_dp_size` | integer | Engine 的有效服务 DP 数，至少 1 |
| `timestamp` | string | 本次 HTTP 响应生成时的 UTC ISO 8601 时间，**不是样本生成时间** |
| `version` | string | SGLang 包版本 |
| `accelerator` | string 或 null | 启动时采集的加速器名称/描述，可未知 |
| `num_accelerators` | integer | 启动桥接计算的每 DP 加速器数，不是整个 P/D 池设备数 |
| `loads` | array | 当前 listener 的 0 或 1 条负载记录 |

AIgate 若消费此格式，应将 `global_dp_rank` 与连接地址、所属 Engine 关联；不能将不同 listener 的 `loads[].dp_rank = 0` 当作同一 rank。

## 5. `loads[]` core 字段全集

| 字段 | 类型/单位 | 含义与限制 |
|---|---|---|
| `timestamp` | number，Unix 秒 | Scheduler `time.time()` 生成快照的时间；不同于顶层 HTTP 时间 |
| `dp_rank` | integer，恒为 0 | Rust listener 本地视角；真实 rank 在顶层 `global_dp_rank` |
| `num_running_reqs` | integer，请求数 | 当前 running batch 的请求数 |
| `num_waiting_reqs` | integer，请求数 | 相关等待队列合计：普通 waiting，P 加 bootstrap；D 加 prealloc、transfer、retracted |
| `num_waiting_uncached_tokens` | integer，token | 等待 prefill 计算的未缓存 token 估计；有 prefix 匹配时使用匹配值，否则按近期命中率估计；D 为 0 |
| `num_used_tokens` | integer，token | KV pool 已使用量，由 pool observer 统计，混合模型遵循其池口径 |
| `num_total_tokens` | integer，token | 已用 KV + 尚需记账的队列 token；D 已预分配的 transfer/waiting 不重复加入 |
| `num_active_tokens` | integer，token | `max(0, num_total_tokens - awaiting_kv_tokens)`；D 去除 prealloc/transfer 中尚待 P 侧 KV 的 token |
| `num_prealloc_ready_tokens` | integer，token | D prealloc 队列中 `waiting_for_input` 请求的 token 合计；其他模式通常为 0 |
| `max_total_num_tokens` | integer，token | 当前 Scheduler KV token 容量上限 |
| `max_running_requests` | integer，请求数 | 当前 Scheduler 运行请求容量上限 |
| `token_usage` | number，比率 | pool observer 给出的 KV/相关池使用口径，保留四位小数；不能简单用总待处理 token 除容量替代 |
| `gen_throughput` | number，token/s | 最近统计的生成吞吐，保留两位小数，不是累计计数 |
| `cache_hit_rate` | number，比率 | 近期缓存命中率，保留四位小数 |
| `utilization` | number | Scheduler 的利用率估计，**不是 DCU 硬件利用率**；P 可为 -1；未设置 SLO 容量时 D 可能保持初始 0 |
| `total_prefill_uncached_tokens` | integer，累计 token | 有效 prefill 时间样本对应的未缓存计算 token 累计量，进程重启归零 |
| `total_prefill_busy_us` | integer，累计微秒 | prefill 忙碌时间累计量；统计已避免 overlap 调度的重复计时 |
| `decode_moments` | number[6] 或 null | decode step 回归所需的累计矩统计，见下节；无有效 step 时 null |

标量因 MessagePack `omit_defaults` 缺失时恢复为 0/0.0，`decode_moments` 恢复为 null。因此 0 可能是缺省/未初始化，不一定代表空闲。特别是 `max_total_num_tokens <= 0` 时，不能计算可信容量比率。

### `decode_moments` 的 6 个位置

每个有效 decode step 的 batch size 为 b、时长为 t（微秒）、生成 token 数为 g：

| 下标 | 累计值 | 用途 |
|---|---|---|
| 0 | Σ1 | 有效 step 样本数 |
| 1 | Σb | batch size 合计 |
| 2 | Σt | step 时间合计，微秒 |
| 3 | Σb² | batch size 二阶矩 |
| 4 | Σ(b×t) | batch size 与时长交叉矩 |
| 5 | Σg | 有效 step 的生成 token 合计 |

可取同一实例两个时点的差分估计 decode 成本。进程重启、计数回退、样本数不足时必须重置窗口；它不是逐请求时延，也不是当前排队请求数。

`utilization` 的当前实现：P 设为 -1；D 只有存在有效 `max_running_requests_under_SLO` 时才更新为运行请求比率与 token 使用比率的较大值，否则可能一直为 0。不要用这个字段单独做过载判断。

Rust collector 和 v2 负载订阅均保留 `-1`，不将它归零或视为无效样本。`utilization` 允许有限非负数（包括大于 1 的过载估计）或精确的 `-1`；其他负数及非数字值仍被拒绝。负载是否新鲜由真实采样时间和 TTL 决定，与这个哨兵值无关。

## 6. 可选内部对象

只有 include 选择该分组且 Scheduler 确实提供数据时才输出对应对象；缺失表示不适用或不可得，不能按零补全后宣称健康。

| JSON 对象 | include 名称 | 字段 | 类型/含义 |
|---|---|---|---|
| `memory` | `memory` | `weight_gb` | number，权重占用，GB 口径 |
| `memory` | `memory` | `kv_cache_gb` | number，KV cache 占用，GB 口径 |
| `memory` | `memory` | `graph_gb` | number，各 graph phase 内存之和 |
| `memory` | `memory` | `token_capacity` | integer，KV token 容量 |
| `speculative` | `spec` | `accept_length` | number，累计接受 token / speculative forward 次数 |
| `speculative` | `spec` | `accept_rate` | number，Scheduler 最近统计的接受率 |
| `lora` | `lora` | `slots_used` | integer，已使用 adapter slot |
| `lora` | `lora` | `slots_total` | integer，slot 总容量 |
| `lora` | `lora` | `utilization` | number，LoRA slot 利用率；不同于 core utilization |
| `disaggregation` | `disagg` | `mode` | string，`prefill`、`decode`、字符串 `"null"` |
| `disaggregation` | `disagg` | `prefill_bootstrap_queue_reqs` | integer，P 等待 bootstrap 的请求数 |
| `disaggregation` | `disagg` | `prefill_inflight_queue_reqs` | integer，P inflight 队列请求数 |
| `disaggregation` | `disagg` | `decode_prealloc_queue_reqs` | integer，D 预分配队列请求数 |
| `disaggregation` | `disagg` | `decode_transfer_queue_reqs` | integer，D 等待传输完成的请求数 |
| `disaggregation` | `disagg` | `decode_retracted_queue_reqs` | integer，D 回退请求队列数 |
| `disaggregation` | `disagg` | `kv_transfer_speed_gb_s` | number，KV 传输速度，GB/s |
| `disaggregation` | `disagg` | `kv_transfer_latency_ms` | number，KV 传输时延，毫秒 |
| `queues` | `queues` | `waiting` | integer，普通 waiting 队列长度 |
| `queues` | `queues` | `grammar` | integer，grammar 队列统计 |
| `queues` | `queues` | `paused` | integer，暂停请求统计 |
| `queues` | `queues` | `retracted` | integer，回退请求统计，不等同 D prealloc 的专用 retracted 队列长度 |
| `queues` | `queues` | `prealloc_ready` | integer，D prealloc 队列中 `waiting_for_input` 的请求数 |

这些队列可能具有不同统计时刻或包含关系，不能把 core、disagg、queues 所有计数相加当作总请求数。

## 7. JSON 示例

以下示例连接全局 DP rank 5，使用 `include=core,disagg,queues`；虽然记录内是 rank 0，负载仍属于 Engine 的 rank 5。

```json
{
  "global_dp_rank": 5,
  "global_dp_size": 8,
  "timestamp": "2026-12-10T02:00:00.100000+00:00",
  "version": "example-build",
  "accelerator": null,
  "num_accelerators": 1,
  "loads": [{
    "timestamp": 1796868000.0,
    "dp_rank": 0,
    "num_running_reqs": 4,
    "num_waiting_reqs": 3,
    "num_waiting_uncached_tokens": 0,
    "num_used_tokens": 10000,
    "num_total_tokens": 12000,
    "num_active_tokens": 9000,
    "num_prealloc_ready_tokens": 2000,
    "max_total_num_tokens": 100000,
    "max_running_requests": 128,
    "token_usage": 0.1,
    "gen_throughput": 120.0,
    "cache_hit_rate": 0.5,
    "utilization": 0.0,
    "total_prefill_uncached_tokens": 0,
    "total_prefill_busy_us": 0,
    "decode_moments": [2.0, 8.0, 40000.0, 32.0, 160000.0, 8.0],
    "disaggregation": {
      "mode": "decode",
      "prefill_bootstrap_queue_reqs": 0,
      "prefill_inflight_queue_reqs": 0,
      "decode_prealloc_queue_reqs": 1,
      "decode_transfer_queue_reqs": 1,
      "decode_retracted_queue_reqs": 0,
      "kv_transfer_speed_gb_s": 10.0,
      "kv_transfer_latency_ms": 2.0
    },
    "queues": {"waiting": 1, "grammar": 0, "paused": 0, "retracted": 0, "prealloc_ready": 1}
  }]
}
```

## 8. `format=prometheus`

Content-Type：`text/plain; version=0.0.4; charset=utf-8`。

```text
# TYPE sglang_num_running_reqs gauge
sglang_num_running_reqs{dp_rank="0"} 4
# TYPE sglang_disagg_decode_transfer_queue_reqs gauge
sglang_disagg_decode_transfer_queue_reqs{dp_rank="0"} 1
```

转换规则：

- core 数值字段 → `sglang_<field>{dp_rank="0"}`；`dp_rank` 本身不作为数值样本输出。
- 分组数值字段 → `sglang_<prefix>_<field>`，prefix 为 `memory`、`spec`、`lora`、`disagg`、`queues`。
- 字符串 `mode`、数组 `decode_moments`、null 不输出。顶层 global rank/size、版本、加速器等元数据也不输出。
- **当前所有输出都声明 gauge**，包括逻辑上是累计量的 prefill 字段。不能因为该类型声明而忘记累计值的重启/差分语义。
- 空记录仅产生空白文本；不是有效的“所有负载为零”。

它与 `/metrics` 的 `sglang:` 命名、标签、历史计数和节点聚合机制不同，不应把两个文本接口混接为同一指标源。

## 9. 有效期、错误及客户端处理

| 情况 | 当前结果 | 调用方解释 |
|---|---|---|
| 没有可用的 SHM 或新鲜的本地 PD 快照 | 503 | 检查调度器采样和 listener 的本地快照发布状态 |
| Engine 未就绪 | 503 | 不选入可服务容量 |
| 共享内存 writer 锁忙 | 503，`Retry-After: 1` | 有界退避重试；不得当成空闲样本 |
| 文件/槽不存在、header/版本不匹配、空槽等 | 通常 200、`loads: []` | 无有效数据，不是零负载 |
| 非零本地 `dp_rank` | 200、`loads: []` | 查询对象不在此 listener |
| 反序列化/分组不合法 | 相应快照可被丢弃为空 | 监控数据缺失；需要诊断发布者 |
| 无效 query / include | 400（无数据源可能先 503） | 修正请求 |
| 已提供实例 ID 但不匹配 | 409 | 重新发现目标身份 |
| blocking 读取任务退出 | 503 | 当前读取不可用 |

本接口不输出 TTL、样本序列号、Engine generation 或 source instance ID，也不主动拒绝旧但可读的样本。顶层 timestamp 每次请求都会变化，不能证明 Scheduler 还在更新。需要判时效时至少查看 `loads[].timestamp` 并考虑时钟偏差；v2 选路应优先使用带单调年龄/有效期语义的订阅。

## 10. 实现位置

- [Rust 路由、CORE/SECTIONS 字段及文本转换](src/api_server/http/loads.rs)。
- [LoadSnapshot 数据结构及 SHM/ZMQ 协议](../../python/sglang/srt/managers/load_snapshot.py)。
- [Scheduler 字段计算](../../python/sglang/srt/managers/scheduler_components/load_inquirer.py)。
- [利用率统计限制](../../python/sglang/srt/managers/scheduler_components/metrics_reporter.py)。
- [decode 矩及 prefill 计时](../../python/sglang/srt/managers/scheduler.py)、[启动数据源选择](../../python/sglang/srt/rust_server/config.py)。
