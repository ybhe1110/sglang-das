# Rust `/server_info`：字段、发现协议与 rank 覆盖

核对日期：2026-12-10。适用分支：`codex/rust-http-utility-aigate`，基于 `13167723c56a` 及当前工作区的标准发现契约修复。本文描述本地实现，不代表任意社区版本。示例均为说明结构的构造数据，不是集群实测。

相关文档：[负载接口](V1_LOADS_API.md)、[监控接口](METRICS_API.md)、[AIgate v2 集成契约](AIGATE_DIRECT_RANK_INTEGRATION.md)。

## 1. rank 0 是否已经包含所有 rank 的信息

HTTP v1 的 [Optimistic PD](OPTIMISTIC_PD.md) 目录按 rank 提供 `url`，P 另带 `bootstrap_address`，不声明 v2 的进程身份。以下描述适用于 v2。

**包含当前 Engine 全部 DP listener 的地址和完整启动实例身份，不包含全部 rank 的动态状态或负载。** 当前 `/server_info` 的 `server_info_scope: "listener"` 描述动态状态范围；`dp_listeners[].identity` 则提供 Engine 级身份目录。AIgate 只读节点主端口，不再逐 rank 做 HTTP 身份探测。

| 需要的信息 | 主端口 `/server_info` | 正确读取方式 |
|---|---|---|
| 模型、有效上下文、启动配置、协议能力 | 有 | 每个节点基础 HTTP 端口读取完整文档 |
| 当前节点的全部 Rust listener 端口 | 有，`deployment_info.node_listeners` | 与该节点可达 IP 组合；不要使用通配绑定地址 |
| 当前 Engine 的全部 DP HTTP 地址 | v2 有，`deployment_info.rust_server_endpoints`、`dp_listeners` | 跨节点目录，基于已绑定且完成启动协调的成员 |
| 当前 listener 的身份、缓存状态、订阅地址 | 有 | 顶层 `listener_identity`、`runtime_state_cache`、`load_monitor` |
| 其他 DP rank 的完整身份及实例 UUID | 有，`dp_listeners[].identity` | 来自启动协调器的完整目录，随后由 v2 订阅握手确认真实实例 |
| 当前 Engine 全部 DP rank 的诊断状态 | 没有自动汇入 | 按需请求 `/server_info/dp`，检查 `partial` 和每项状态 |
| 当前 Engine 全部 DP rank 的实时负载 | 没有 | AIgate 对各 rank 建立 v2 gRPC 负载订阅 |
| 全部物理 TP/CP/EP worker 的独立状态 | 没有 | `/server_info/dp` 也只枚举 DP 服务 leader，不枚举每张卡 |
| 整个资源池里所有 P、D Engine | 没有 | 由 AIgate 的 Engine 发现与订阅管理汇集 |

“主端口”是**每个节点的基础 HTTP 端口**。多节点时，它不一定对应全局 DP rank 0；不能用 `当前端口 - global_dp_rank` 推导主端口。`deployment_info.dp_rank` 才是该 listener 的全局服务 DP rank。

## 2. 主端口身份目录：已移除逐 rank 身份探测

AIgate 每轮发现只从节点基础端口读取 `/server_info`。完整响应声明 `routing_capabilities.rank_directory_version: 1`，每项 `dp_listeners` 同时携带地址和该 rank 自己的六字段 `identity`。这些身份来自已完成预绑定的 Engine 启动目录，读取接口不向 Scheduler 或其他 rank 发起查询。

交互顺序：

```text
AIgate → 节点基础端口 /server_info
       ← 模型/配置/能力 + Engine DP 地址和完整身份目录
AIgate → 各 rank 的 gRPC LoadMonitorService
       → Register(expected_identity = 对应目录项身份)
       ← 身份核对成功、ready、带有效期的负载样本
AIgate → 被选中的 P/D HTTP listener
       → 无实例头派发；保留 PD 请求体元数据，按原地址和原 rid 取消
```

`rank_info_version` 能力及 AIgate 的 compact/full peer 探测分支已删除。新版 AIgate 要求 `rank_directory_version == 1`，拒绝缺失身份、重复 UUID、混合 generation、rank 不匹配、地址越界或主端口自身身份矛盾的目录；不会回退到逐 rank 查询，也不会取消实例校验。升级时先部署支持身份目录的 Rust，再升级 AIgate；旧 Rust 地址目录不满足新版 AIgate 契约。

发现循环仍在每轮完成后等待约 2～3 秒，但每轮只读主端口。各 rank 的 gRPC 订阅继续存在，用于负载推送、租约和身份确认，它不是额外的 HTTP 身份探测。

### 重启、旧目录与正在执行的 PD 请求

如果主端口暂时仍返回旧 UUID，新进程的订阅注册会因 `expected_identity` 不符而返回 gRPC `FailedPrecondition`，不会接受旧身份负载。主端口更新为新一轮 Engine 启动目录后，AIgate 刷新身份并重建订阅；收到 ready 和新鲜负载后，新请求可正常选路。

启动目录是同一 Engine generation 的固定成员表，不支持把单个 replacement rank 静默插入旧 Engine 代次。发现不再逐 rank 比较模型配置；模型/上下文采用主端口的 Engine 配置，部署必须保持 Engine 各 rank 配置一致。

已发出的请求仍属于原实例。旧 P 的 KV、bootstrap 配对和执行状态不能迁移到新 P；生成、取消及 PD 重算继续携带原实例 ID。探测删除后，握手、样本时效和请求侧实例校验共同保护重启竞态。

`/server_info/rank` 只保留为显式 `/server_info/dp` 聚合诊断的内部缓存读取接口；AIgate 不调用它。它不再携带用于发现的上下文、能力或 listener 地址字段。

## 3. 请求、响应及字段来源

| 路径 | 方法 | 范围与开销 |
|---|---|---|
| `/server_info` | GET | 完整发现文档；v2 为启动元数据与本 listener 缓存 |
| `/get_server_info` | GET | `/server_info` 的兼容别名 |
| `/server_info/rank` | GET | v2 按需 DP 诊断的本 rank 缓存读取；不用于 AIgate 发现 |
| `/server_info/dp` | GET | v2 当前 Engine 的有界聚合诊断，会请求其他 listener |

成功响应为 JSON；以上发现/诊断响应使用 `Cache-Control: no-store`。发现接口不强制首次请求携带实例 ID；**已提供但与当前实例不符的 ID 仍返回 409**。发现可以在 Engine 尚未就绪时返回 200，调用方必须读取就绪字段。

生成链路：

```text
Python ServerArgs.resolved_dict()
  + launch_command + scheduler 启动容量 + kv_events
  → config._launch_server_info()：脱敏、记录配置上下文、写入有效上下文
  → Rust CoreHandle.server_info()：加入类型化模型/部署/身份/缓存字段
  → ServerInfo.to_json()：平铺启动字段，类型化字段覆盖同名启动字段
```

`launch_fields` 是内部容器名，响应没有这一层。启动配置直接位于 JSON 顶层。v2 的动态状态由 Scheduler 主动发布，读取时不刷新样本年龄；非 v2 路径仍可能执行 Scheduler 控制查询。

## 4. 顶层字段

“省略”与 JSON `null` 不同。标注可省略的字段未就绪或不适用时不会出现；启动参数中的可选值则常以 `null` 出现。

| 字段 | 类型/存在条件 | 含义与使用方式 |
|---|---|---|
| `model_path` | string | 模型加载来源，不是 HTTP 路由地址 |
| `served_model_name` | string | 对外服务模型名，亦用于指标标签 |
| `tokenizer_path` | string | tokenizer 来源 |
| `context_length` | integer，token 数 | **有效 `ModelConfig.context_len`，AIgate 以它为上下文发现基准** |
| `max_context_length` | integer，token 数 | 有效上下文的兼容别名，应等于 `context_length` |
| `configured_context_length` | integer 或 null | 启动配置的上下文覆盖记录；null 表示未显式指定，不表示没有上限 |
| `max_total_num_tokens` | integer | 当前 Scheduler 初始化得出的 KV token 容量；不是 Engine 所有 DP 容量之和 |
| `max_req_input_len` | integer，来自启动桥接 | Scheduler 允许的输入长度上限；还需结合输出预留和请求校验，不能只检查模型 context |
| `version` | string | SGLang 包版本；不是实例代次或协议版本 |
| `frontend` | string，`rust` | 当前前端实现 |
| `host` | string | 绑定 host，可能为 `0.0.0.0`；不一定可用于远程连接 |
| `port` | integer | 当前 listener 实际 HTTP 端口，已含本节点偏移 |
| `incremental_streaming_output` | boolean | 输出流的增量模式配置 |
| `disaggregation_mode` | string | `prefill`、`decode` 或字符串 `"null"`（非 JSON null） |
| `deployment_info` | object | 部署拓扑和标准 listener 地址发现，见下一节 |
| `server_info_scope` | string，`listener` | 动态信息的范围，不代表 Engine 聚合快照 |
| `routing_capabilities` | object | 协议能力声明；不是当前负载或健康状态 |
| `listener_identity` | object，可省略 | collector/v2 当前 listener 身份；legacy 无身份时不构造假 UUID |
| `dp_listeners` | array，空时省略 | v2 当前 Engine 的 DP 地址及完整启动身份目录 |
| `load_monitor` | object，v2 | 当前 listener 的负载订阅入口与参数，不含负载数值 |
| `observability` | object | 节点 metrics 抓取地址和覆盖范围 |
| `internal_states` | array | 类型白名单内的当前 listener Scheduler 状态；v2 长度为 0 或 1 |
| `runtime_state_cache` | object，v2 | 本 listener 状态缓存的可用性、年龄、TTL |
| `startup_time` | object，可省略 | 当前 Rust/Scheduler 的启动耗时，单位秒；不是所有 rank 的启动耗时表 |
| `status` | string，来自启动信息 | 当前桥接写入 `ready`；是启动记录，**不得代替实时 `engine_ready`** |
| `enable_http2` | boolean | 当前 HTTP 桥接报告 false；不能据此否定独立 gRPC 服务 |
| `launch_command` | string 或 null | 启动命令记录，受生成/脱敏逻辑约束 |
| `kv_events` | object 或 null | KV 事件发布描述，与 v2 gRPC 负载订阅不是同一协议 |
| 其他平铺启动字段 | 多种 JSON 类型 | 解析后的 ServerArgs 配置；按配置命名空间列于文末。字段存在不等于 Rust 支持该功能 |

三个上下文值若有差异，`configured_context_length` 用于追溯配置，`context_length` / `max_context_length` 用于有效模型上限；实际请求还要通过输入长度、输出长度和容量校验。P、D 配对时两侧有效模型限制应兼容。

## 5. `deployment_info` 与地址目录

| 字段 | 类型 | 含义 |
|---|---|---|
| `disaggregation_bootstrap_port` | integer 或 null | 原有 PD bootstrap 配置端口，如 8998。兼容旧路径，不能据此覆盖 v2 选定 P rank 的 bootstrap 地址 |
| `node_rank` / `nnodes` | integer / integer | 当前 Engine 内的节点序号/节点数 |
| `dp_size` | integer | 有效服务 DP rank 数；不要等同 WORLD 总进程数 |
| `dp_rank` | integer 或 null | 当前 listener 的全局服务 DP rank |
| `dist_init_addr` | string 或 null | 分布式初始化地址，不是推理/订阅入口 |
| `base_gpu_id` | integer | 本节点设备起始编号 |
| `page_size` | integer 或 null | KV 分页粒度，单位 token |
| `dcp_size` | integer | Decode Context Parallel 并行度 |
| `max_running_requests` | integer 或 null | 部署记录的最大运行请求配置；实际每 DP 限制可查 `effective_max_running_requests_per_dp` |
| `max_prefill_tokens` | integer | prefill 批处理 token 配置上限 |
| `enable_dp_attention` | boolean | 是否启用 attention DP |
| `speculative_algorithm` | string 或 null | speculative 算法配置；不表示已经产生接受率样本 |
| `enable_hierarchical_cache` | boolean | 是否启用分层缓存 |
| `hicache_ratio` | number 或 null | host cache 与相关设备缓存的配置比例 |
| `hicache_size` | integer | host cache 大小配置（GiB），0 时通常由比例推导 |
| `hicache_write_policy` | string 或 null | 分层缓存写策略 |
| `hicache_host_total_tokens` | integer 或 null | host cache token 容量；当前启动构造可为 null，不应视作零容量 |
| `kv_event_sources` | array | 显式 KV 事件源：每项 `dp_rank`、`endpoint`、`topic`、`block_size` |
| `node_listeners` | array | 社区标准字段：**当前节点**的 Rust listener 表 |
| `rust_server_endpoints` | array | 当前本地 HTTP v2：**当前 Engine** 全部 DP HTTP endpoint；非 v2 可为空 |

`node_listeners[]` 的全部字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `port_offset` | integer | 当前节点内的 listener 端口偏移，非全局 DP rank |
| `dp_rank` | integer | 该 listener 的全局服务 DP rank |
| `http_port` | integer | 已绑定的 HTTP 端口 |
| `grpc_port` | integer 或 null | gRPC 端口；不能假定始终存在 |

`rust_server_endpoints[]` 只有 `dp_rank` 和 `endpoint`，后者是带 `http://` 的完整地址。

`dp_listeners[]` 包含 `dp_rank`、`url`（完整 HTTP URL）、`grpc_address`（host:port）、`bootstrap_address`（P rank 的 host:port，D 通常 null）和 `identity`。`identity` 与顶层 `listener_identity` 使用相同六字段：group、Engine、generation、role、global DP rank、source instance ID；每项使用自身 UUID，不能复制主端口 UUID。标准 `rust_server_endpoints` 仍只提供地址，不加入本地身份扩展。

`node_listeners` 已进入 `api.v1` protobuf；本地 `rust_server_endpoints` 当前是 HTTP 元数据扩展，未进入该 protobuf。不能把 HTTP JSON 与 gRPC `GetServerInfo` 字段集合视为完全相同。

### 8998 与 P rank 配对

`disaggregation_bootstrap_port: 8998` 保留配置/旧 bootstrap 兼容意义。v2 中 AIgate 应使用选中的 P listener 公布的 bootstrap 地址，并把明确的 `disagg_prefill_dp_rank` 传到 P、D 两侧；不得重新把所有请求指向固定 8998。

`follow_bootstrap_room` 的旧推导 `room % P_DP数量` 不能保证与 EPP 已选出的 P rank 一致。当前 v2 契约要求显式 P rank，room 用于配对关联；随机 room 不应改变选路结果。保留该端口字段不等于要求 AIgate v2 继续依赖旧推导。

## 6. 协议能力、身份、订阅与监控入口

### `routing_capabilities`

| 字段 | v2 值/含义 |
|---|---|
| `schema_version` | 2；legacy/collector 为 1 |
| `direct_rank_http` | true，各 DP leader 独立 HTTP 服务 |
| `dp_state_schema_versions` | collector 配置时 `[1]`，否则 `[]`；与 v2 订阅版本分开 |
| `instance_fencing` | v2/collector 为 true；支持校验显式提供的实例头。它不表示 HTTP 实例头必填，也不保证无头请求具有 D 进程代次栅栏；v2 订阅及 PD 请求体另有身份校验 |
| `load_monitor_versions` | v2 为 `[2]`，否则 `[]` |
| `routing_mode` | `direct_rank_v2`、`collector_v1` 或 `legacy` |
| `rank_directory_version` | v2 为 1，其他模式为 0；`dp_listeners[].identity` 完整启动身份目录版本 |

### `listener_identity`

| 字段 | 含义 |
|---|---|
| `group_id` | P/D 资源组标识 |
| `engine_id` | 一个逻辑 Engine 的标识 |
| `engine_generation` | Engine 本次协同启动的代次；v2 有，collector 可省略 |
| `role` | `prefill` / `decode` 等服务角色，按实际部署读取 |
| `global_dp_rank` | Engine 内 DP rank |
| `source_instance_id` | 当前 listener 进程实例标识，重启必须更换；不是认证凭据 |

AIgate 应检查组、Engine、代次、角色、rank 与所选目标一致，再保存 UUID。HTTP 生成、tokenize 和取消不再发送 `X-SGLang-Instance-ID`；P UUID 仍写入两份生成请求的 `disagg_prefill_instance_id`，各自 rank 由 listener 地址选定，`routed_dp_rank` 仅用于可选校验。v2 订阅继续校验完整身份。身份标识本身不代替网络鉴权。

### `load_monitor`

| 字段 | 类型/含义 |
|---|---|
| `schema_version` | integer，2 |
| `transport` | string，`grpc` |
| `service` | string，`sglang.router.loadmonitor.v2.LoadMonitorService` |
| `address` | string，当前 rank 的 gRPC host:port |
| `sample_interval_ms` | integer，负载发布间隔（毫秒） |
| `sample_ttl_ms` | integer，样本有效期（毫秒） |
| `engine_ready` | boolean，本次 Engine 启动就绪条件；仍需验证订阅样本身份和新鲜度 |

### `observability`

| 字段 | 含义 |
|---|---|
| `metrics_enabled` | 是否启用指标 |
| `metrics_address` | 本节点基础 metrics host:port；关闭或 host 不可发布时为 null |
| `metrics_port` | 本节点基础端口；关闭时 null |
| `metrics_path` | `/metrics` |
| `metrics_scope` | `node`，表示本 Engine 在本节点的 Python 多进程指标目录 |
| `rust_http_metrics_scope` | v2 为 `node`；其他模式为 `listener` |

通配 host 导致地址为空但 port 有值时，可使用发现连接的可达 host 加该 port。跨节点 Engine 必须抓取各节点基础端口，详见 [metrics 文档](METRICS_API.md)。

## 7. 缓存及 `internal_states[]`

| `runtime_state_cache` 字段 | 含义 |
|---|---|
| `available` | 是否曾收到可用样本；true 不保证新鲜 |
| `status` | `warming` 无样本；`fresh` 年龄小于 TTL；`stale` 已过期 |
| `age_ms` | 从发布样本到本次读取的年龄；无样本时 null；读取不会续期 |
| `ttl_ms` | 当前缓存有效期，毫秒 |

无样本时 `internal_states: []`。过期样本仍可返回用于诊断，但必须同时标记 stale。发布状态有 256 KiB 大小限制；状态字段由白名单公开，原始 Scheduler 全部内部数据不会透传。

以下 `internal_states[]` 字段默认可省略；缺失不能解释为数值 0 或功能正常。

| 字段 | 类型 | 含义 |
|---|---|---|
| `world_size` | integer | 分布式 WORLD 规模；不是状态数组长度 |
| `disaggregation_mode` | string | 当前 Scheduler 的 P/D 模式 |
| `decode_cuda_graph_bs` | integer[] | decode CUDA graph 覆盖的 batch size |
| `decode_cuda_graph_memory_gb` | number | decode/verify/draft 相关 graph 显存量 |
| `last_gen_throughput` | number | 最近统计的生成吞吐，token/s |
| `effective_max_running_requests_per_dp` | integer | 实际每 DP 最大运行请求数 |
| `avg_spec_accept_length` | number | speculative 历史平均接受长度；未产生数据时可缺失 |
| `is_scaling_elastic_ep` | boolean | 是否处于弹性 EP 调整中 |
| `effective_ep_size` / `pending_ep_size` | integer | 当前生效/待生效 EP 规模 |
| `scale_phase` | string | 弹性调整阶段 |
| `elastic_ep_last_error` | string | 最近弹性调整错误 |
| `memory_usage` | object | 当前 Scheduler 的内存/容量统计，见下表 |
| `step_time_dict` | object，键为 batch size 的字符串，值为 number[] | batch size 对应的 step 耗时历史（秒，由日志窗口平均）；只在启用记录时存在；v2 最多保留 64 个键，每键最后 64 个样本 |
| `rust_mm_transport` | object，值为非负整数 | 多模态交接的进程内累计计数，见下表 |

弹性 EP 字段属于公共白名单，**不表示当前 v2 启动校验允许启用弹性 EP**。`world_size` 也不表示已收集每个物理 rank 的状态。

| `memory_usage` 子字段 | 含义 |
|---|---|
| `weight` | 权重内存，GB 口径 |
| `kvcache` | KV cache 内存，number 或 NumPy 桥接产生的数字 string，客户端应兼容两者 |
| `startup_available` | 启动时可用设备内存，GB 口径 |
| `token_capacity` | KV token 容量 |
| `token_capacity_swa` | SWA token 容量，无适用值时为 null |
| `graph` | phase → 内存量；常见键 `prefill`、`decode`、`target_verify`、`draft_prefill`、`draft_decode`、`draft_extend` |

`rust_mm_transport` 当前键：`inline_features` / `shm_features` 为经内联/共享内存交接的 feature 数；`inline_bytes` / `shm_bytes` 为对应字节量；`copies` 为该交接路径记录的拷贝次数。它们不是模型推理请求总数。

`startup_time` 当前键：`load_weight`、`kv_cache_allocation`、`scheduler_e2e`、`tokenizer_e2e` 和 `cuda_graph`（上述 phase → 秒）。Rust 的 `tokenizer_e2e` 保留 Python 字段名，实际表示嵌入 Rust 的 Scheduler 进程从创建到初始化结束的时间，不表示新增了 Python tokenizer 进程。

## 8. `kv_events` 描述对象

未启用、配置不适合公开或不是可发布的 TCP endpoint 时为 null。

| 字段 | 含义 |
|---|---|
| `publisher` | 当前为 `zmq` |
| `endpoint_host` | 发布绑定 host；为 `*`、`0.0.0.0`、`::` 时须替换为服务可达 host |
| `endpoint_port_base` | KV SUB 端口基值；rank r 端口为 base + r |
| `topic` | SUB 主题前缀，空字符串表示订阅全部 |
| `block_size` | KV 事件块大小；路由缓存匹配必须使用相同粒度 |
| `dp_size` | 发布者 DP 数；DCP 不额外增加这一数量 |
| `load_endpoint_port_base` / `load_topic` | 可选，独立 ZMQ load 发布端口基值/主题；使用已解析的基值，不自行猜端口 |
| `replay_endpoint_port_base` | 可选，事件 replay ROUTER 端口基值，rank r 加 r |

这些 ZMQ 端口与 `load_monitor.address` 的 gRPC v2 服务不同。

## 9. 精简响应示例

下面是从完整响应中选取的字段，省略了大量启动配置。两个 DP rank 位于同一节点，示例只展示 rank 0 的动态状态。

```json
{
  "frontend": "rust",
  "context_length": 32768,
  "max_context_length": 32768,
  "configured_context_length": null,
  "server_info_scope": "listener",
  "routing_capabilities": {
    "schema_version": 2, "routing_mode": "direct_rank_v2", "direct_rank_http": true,
    "instance_fencing": true, "load_monitor_versions": [2],
    "rank_directory_version": 1, "dp_state_schema_versions": []
  },
  "deployment_info": {
    "node_rank": 0,
    "nnodes": 1,
    "dp_size": 2,
    "dp_rank": 0,
    "disaggregation_bootstrap_port": 8998,
    "node_listeners": [
      {"port_offset": 0, "dp_rank": 0, "http_port": 30000, "grpc_port": 31000},
      {"port_offset": 1, "dp_rank": 1, "http_port": 30001, "grpc_port": 31001}
    ],
    "rust_server_endpoints": [
      {"dp_rank": 0, "endpoint": "http://10.0.0.20:30000"},
      {"dp_rank": 1, "endpoint": "http://10.0.0.20:30001"}
    ]
  },
  "listener_identity": {
    "group_id": "pd-pool", "engine_id": "decode-a", "engine_generation": "generation-1",
    "role": "decode", "global_dp_rank": 0, "source_instance_id": "rank-0-instance"
  },
  "dp_listeners": [
    {"dp_rank": 0, "url": "http://10.0.0.20:30000", "grpc_address": "10.0.0.20:31000",
     "bootstrap_address": null,
     "identity": {"group_id": "pd-pool", "engine_id": "decode-a", "engine_generation": "generation-1",
                  "role": "decode", "global_dp_rank": 0, "source_instance_id": "rank-0-instance"}},
    {"dp_rank": 1, "url": "http://10.0.0.20:30001", "grpc_address": "10.0.0.20:31001",
     "bootstrap_address": null,
     "identity": {"group_id": "pd-pool", "engine_id": "decode-a", "engine_generation": "generation-1",
                  "role": "decode", "global_dp_rank": 1, "source_instance_id": "rank-1-instance"}}
  ],
  "runtime_state_cache": {"available": true, "status": "fresh", "age_ms": 25, "ttl_ms": 1000},
  "internal_states": [{"world_size": 2, "last_gen_throughput": 120.0}],
  "load_monitor": {
    "schema_version": 2, "transport": "grpc",
    "service": "sglang.router.loadmonitor.v2.LoadMonitorService",
    "address": "10.0.0.20:31000", "sample_interval_ms": 100, "sample_ttl_ms": 1000,
    "engine_ready": true
  }
}
```

`GET /server_info/rank` 诊断叶子响应只有四个顶层字段：`listener_identity`、`runtime_state_cache`、`internal_states`、`load_monitor`（仅 `engine_ready`）。完整发现从主端口完成；AIgate 不调用这个诊断叶子。

## 10. 全 DP 诊断 `/server_info/dp`

该接口遍历当前 Engine 的启动目录，校验每个响应的完整身份；结果按全局 DP rank 排序。

| 字段 | 含义 |
|---|---|
| `schema_version` | 当前为 1，诊断响应自身版本 |
| `scope` | `engine` |
| `group_id` / `engine_id` / `engine_generation` | 被诊断 Engine 的身份 |
| `partial` | 任一 rank 的 `status` 不是 `fresh` 时 true |
| `ranks` | 每个 DP 服务 leader 的结果数组 |
| `ranks[].identity` | 完整六字段身份，字段同 `listener_identity` |
| `ranks[].url` | 被检查 rank 的 HTTP URL |
| `ranks[].status` | 下述诊断状态 |
| `ranks[].runtime_state_cache` | 缓存时效信息；失败时 null |
| `ranks[].engine_ready` | 成功响应中的就绪值；失败项可能省略，聚合限额失败时为 null |
| `ranks[].internal_states` | 该 rank 的 0/1 个状态，失败时空数组 |
| `ranks[].error` | 失败原因，仅失败项出现 |

状态值：`fresh`、`stale`、`warming`、`identity_mismatch`、`unreachable`、`http_error`、`timeout`、`invalid_response`、`response_too_large`、`unavailable`、`aggregate_limit`。调用方应保留未知状态的兼容处理。

该接口最多同时接受 2 个聚合请求，peer 并发上限 16；单次 HTTP 超时 750 ms，整体期限 1 s（含排队）；单 peer 响应上限 512 KiB，聚合 `internal_states` 上限 8 MiB。繁忙时 503；部分 peer 失败时通常仍是 200，必须检查 `partial`。远端样本年龄加上请求耗时，不能因转发重新变“新鲜”。

`partial: false` 只表示全部诊断样本 fresh，**不保证每项 `engine_ready: true`**。这是多时刻缓存的有界聚合，不是全部 rank 的原子快照，不适合作为每次请求的选路同步调用。

## 11. 错误与核对方式

| 情况 | 行为 |
|---|---|
| 实例 ID 已提供但不匹配 | 409，重新发现身份，不能绕过校验重发生成 |
| 非 v2 请求 `/server_info/rank` 或 `/server_info/dp` | 400 |
| v2 状态未产生/过期 | 发现仍可 200，缓存分别为 warming/stale |
| 聚合诊断繁忙 | 503 |
| 非 v2 Scheduler 查询不可用/返回错误 | 可出现 503、499（响应流中断）、500（无效响应） |

```bash
curl -sS http://NODE_IP:BASE_PORT/server_info
curl -sS http://NODE_IP:RANK_PORT/server_info/rank
curl -sS http://NODE_IP:BASE_PORT/server_info/dp
```

核对时比较目录 rank 集合、各 rank 身份、代次、缓存年龄、engine_ready，而不是只检查数组长度或 HTTP 200。各 rank 的完整接口保留兼容，但 AIgate 只读节点基础端口；上面的 rank curl 仅用于人工诊断。

## 12. 实现位置

- [HTTP 路由与完整响应](src/api_server/http/info.rs)、[紧凑发现与 DP 聚合](src/api_server/http/diagnostics.rs)。
- [类型化字段与覆盖规则](src/message/info.rs)、[部署字段](src/message/config.rs)、[Core 组装](src/api_server/core/handle.rs)。
- [Python 启动桥接](../../python/sglang/srt/rust_server/config.py)、[Scheduler 动态状态](../../python/sglang/srt/managers/scheduler_components/internal_state.py)。
- [启动耗时](../../python/sglang/srt/observability/startup_time.py)、[KV 发布描述](../../python/sglang/srt/runtime_context.py)。

## 附录 A：平铺启动配置字段目录

共 **572 个配置声明字段**。正文单独解释了有效值覆盖、运行时字段及内部对象。

本附录静态提取当前 `ServerArgs._INPUT_NAMESPACES` 的声明字段；不导入 SGLang，不触发 DCU 初始化。响应值来自解析后的配置，下面的“声明默认值”不是实际部署值。源码 CLI 说明保留原文，便于与参数定义逐项核对。`Derived` 运行时变量不属于这一平铺配置表。

可选参数通常以 null 表示未指定；嵌套配置/字典按对应功能的配置 schema 透传，并非本文新增的发现契约。插件扩展、后续版本及类型化覆盖可能改变实际字段。出现一个开关只说明配置有该键，不代表 Rust 支持或已经启用它。

### `model`

来源：[model.py](../../python/sglang/srt/arg_groups/fields/model.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `model_path` | `str` | `必填/无声明默认值` | The path of the model weights. This can be a local folder or a Hugging Face repo ID. |
| `load_format` | `str` | `'auto'` | The format of the model weights to load. "auto" will try to load the weights in the safetensors format and fall back to the pytorch bin format if safetensors format is not available. "pt" will load the weights in the pytorch bin format. "safetensors" will load the weights in the safetensors format. "instanttensor" will load Safetensors weights using InstantTensor's high-performance distributed loader. "npcache" will load the weights in pytorch format and store a numpy cache to speed up the loading. "dummy" will initialize the weights with random values, which is mainly for profiling."gguf" will load the weights in the gguf format. "expert_pack" is experimental and loads only the validated DeepSeek-V4-Flash-0731 MXFP4 or text-only Kimi-K3 Q2_K GGUF model with routed experts stored in an SSD expert pack. "bitsandbytes" will load the weights using bitsandbytes quantization."layered" loads weights layer by layer so that one can quantize a layer before loading another to make the peak memory envelope smaller."presharded" performs a normal first-time load (with quantization), then dumps a per-rank/per-tensor sharded checkpoint with content deduplication into &lt;model_path&gt;/presharded/&lt;parallelism+quant subfolder&gt;/. Subsequent runs with the same parallelism+quantization config load directly from this presharded checkpoint and skip re-quantization. The dump directory must be on a shared filesystem across all ranks/nodes. Optional model_loader_extra_config roots: presharded_path (target) and draft_presharded_path (speculative draft); each replaces &lt;model_path&gt;/presharded and still gets a config subfolder appended. Use a writable path when model_path is read-only (e.g. HF cache mounts). |
| `model_loader_extra_config` | `str` | `'{}'` | Extra config for model loader. This will be passed to the model loader corresponding to the chosen load_format. For load_format=presharded, JSON may include presharded_path (target cache root), draft_presharded_path (draft cache root), max_file_bytes, hash_num_threads, and verify_on_load. |
| `trust_remote_code` | `bool` | `False` | Whether or not to allow for custom models defined on the Hub in their own modeling files. |
| `context_length` | `Optional[int]` | `None` | f"The model's maximum context length. Defaults to None (will use the value from the model's config.json instead).\n\n{human_readable_int.__doc__}" |
| `is_embedding` | `bool` | `False` | Whether to use a CausalLM as an embedding model. |
| `revision` | `Optional[str]` | `None` | The specific model version to use. It can be a branch name, a tag name, or a commit id. If unspecified, will use the default version. |
| `model_impl` | `str` | `'auto'` | Which implementation of the model to use. * "auto" will try to use the SGLang implementation if it exists and fall back to the Transformers implementation if no SGLang implementation is available. * "sglang" will use the SGLang model implementation. * "transformers" will use the Transformers model * "mindspore" will use the MindSpore model implementation. |
| `model_config_parser` | `str` | `'auto'` | Which model-config parser to use. "auto" picks "mistral" via the is_mistral_model name heuristic, else "hf" (AutoConfig over config.json). Plugins can register additional parsers via @register_model_config_parser. |
| `json_model_override_args` | `str` | `'{}'` | A dictionary in JSON string format used to override default model configurations. |
| `dtype` | `str` | `'auto'` | Data type for model weights and activations. * "auto" will use FP16 precision for FP32 and FP16 models, and BF16 precision for BF16 models. * "half" for FP16. Recommended for AWQ quantization. * "float16" is the same as "half". * "bfloat16" for a balance between precision and range. * "float" is shorthand for FP32 precision. * "float32" for FP32 precision. |
| `quantization` | `Optional[str]` | `None` | The quantization method. |
| `quantization_param_path` | `Optional[str]` | `None` | Path to the JSON file containing the KV cache scaling factors. This should generally be supplied, when KV cache dtype is FP8. Otherwise, KV cache scaling factors default to 1.0, which may cause accuracy issues. |
| `kv_cache_dtype` | `str` | `'auto'` | Data type for kv cache storage. "auto" will use model data type. "bf16" or "bfloat16" for BF16 KV cache. "fp8_e5m2" and "fp8_e4m3" are supported for CUDA 11.8+. "mxfp8" is supported by the FA4 backend. "nvfp4" selects the NVFP4 FP4 E2M1 KV cache recipe; "fp4_mx_block16" selects the MX-style block-size-16 FP4 E2M1 KV cache recipe. Both require CUDA 12.8+ and PyTorch 2.8.0+ |
| `qsa_indexer_dtype` | `str` | `'auto'` | Storage dtype of the compressed QSA indexer cache and index query (Qwen4-Exp). "fp8_e4m3" stores them as plain e4m3 and scores blocks with fp8 GEMMs (CUDA SM90+). The main KV cache is unaffected. |
| `modelopt_quant` | `Optional[Union[str, Dict]]` | `None` | The ModelOpt quantization configuration. Supported values: 'fp8', 'int4_awq', 'w4a8_awq', 'nvfp4', 'nvfp4_awq'. This requires the NVIDIA Model Optimizer library to be installed: pip install nvidia-modelopt |
| `modelopt_checkpoint_restore_path` | `Optional[str]` | `None` | Path to restore a previously saved ModelOpt quantized checkpoint. If provided, the quantization process will be skipped and the model will be loaded from this checkpoint. |
| `modelopt_checkpoint_save_path` | `Optional[str]` | `None` | Path to save the ModelOpt quantized checkpoint after quantization. This allows reusing the quantized model in future runs. |
| `modelopt_export_path` | `Optional[str]` | `None` | Path to export the quantized model in HuggingFace format after ModelOpt quantization. The exported model can then be used directly with SGLang for inference. If not provided, the model will not be exported. |
| `quantize_and_serve` | `bool` | `False` | Quantize the model with ModelOpt and immediately serve it without exporting. This is useful for development and prototyping. For production, it's recommended to use separate quantization and deployment steps. |
| `rl_quant_profile` | `Optional[str]` | `None` | Path to the FlashRL quantization profile. Required when using --load-format flash_rl. |
| `startup_weight_load_mode` | `Literal['serial', 'overlap']` | `'serial'` | Control startup weight loading relative to CUDA graph capture. 'serial' preserves the existing startup order; 'overlap' stages checkpoint files while CUDA graphs are captured and commits the real weights afterward. |
| `custom_weight_loader` | `Optional[List[str]]` | `None` | The custom dataloader which used to update the model. Should be set with a valid import path, such as my_package.weight_load_func |
| `weight_loader_disable_mmap` | `bool` | `False` | Disable mmap while loading weight using safetensors. |
| `weight_loader_prefetch_checkpoints` | `bool` | `False` | Prefetch checkpoint files into OS page cache before loading. Each rank prefetches a fraction of the shards, reducing total network I/O on shared filesystems (NFS/Lustre) from N*checkpoint to 1*checkpoint. Recommended for models on network storage. When enabled, multi-threaded safetensors loading is disabled by default to avoid I/O oversubscription with the prefetch threads; set enable_multithread_load=true in --model-loader-extra-config to keep multi-threaded loading (e.g. on local NVMe where prefetch is a no-op). |
| `weight_loader_prefetch_num_threads` | `int` | `4` | Number of threads per rank for checkpoint prefetching (default: 4). |
| `weight_loader_drop_cache_after_load` | `bool` | `False` | Call posix_fadvise(DONTNEED) on each safetensors shard after loading it. |
| `remote_instance_weight_loader_seed_instance_ip` | `Optional[str]` | `None` | The ip of the seed instance for loading weights from remote instance. |
| `remote_instance_weight_loader_seed_instance_service_port` | `Optional[int]` | `None` | The service port of the seed instance for loading weights from remote instance. |
| `remote_instance_weight_loader_send_weights_group_ports` | `Optional[List[int]]` | `None` | The communication group ports for loading weights from remote instance. |
| `remote_instance_weight_loader_backend` | `Literal['transfer_engine', 'nccl', 'modelexpress']` | `'nccl'` | The backend for loading weights from remote instance. Can be 'transfer_engine', 'nccl', or 'modelexpress'. Default is 'nccl'. |
| `remote_instance_weight_loader_start_seed_via_transfer_engine` | `bool` | `False` | Start seed server via transfer engine backend for remote instance weight loader. |
| `engine_info_bootstrap_port` | `int` | `6789` | Port for the engine info bootstrap server. Default is 6789. Must be set explicitly when running multiple instances on the same node. |
| `modelexpress_config` | `Optional[str]` | `None` | JSON config for ModelExpress P2P weight loading. Keys: "url" (optional gRPC host:port override), "transport" ("nixl" or "transfer_engine"). Example: '{"url": "localhost:8001", "transport": "nixl"}' |
| `download_dir` | `Optional[str]` | `None` | Model download directory for huggingface. |
| `model_checksum` | `Optional[str]` | `None` | Model file integrity verification. If provided without value, uses model-path as HF repo ID. Otherwise, provide checksums JSON file path or HuggingFace repo ID. |
| `delete_ckpt_after_loading` | `bool` | `False` | Delete the model checkpoint after loading the model. |
| `decrypted_config_file` | `Optional[str]` | `None` | The path of the decrypted config file. |
| `decrypted_draft_config_file` | `Optional[str]` | `None` | The path of the decrypted draft config file. |
| `checkpoint_engine_wait_weights_before_ready` | `bool` | `False` | If set, the server will wait for initial weights to be loaded via checkpoint-engine or other update methods before serving inference requests. |
| `weight_cache_mode` | `str` | `'off'` | Weight cache mode. 'off': normal disk loading. 'daemon': launch weight cache daemon (holds weights in GPU memory). Engine-spawned daemons are co-terminal with the engine and do NOT persist across restarts, so this alone does not speed up restart (the first start is slower). For fast recovery, run the standalone daemon (python -m sglang.srt.weight_cache.daemon) and connect with 'client'. 'client': connect to existing daemon and load via IPC. With EAGLE, EAGLE3, or DSPARK, only the target uses the weight cache. |
| `weight_cache_socket` | `Optional[str]` | `None` | Unix socket path for weight cache daemon (client mode).If not set, derives the path from SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE using the caller's physical GPU UUID. |
| `weight_cache_timeout` | `int` | `1800` | Timeout in seconds for weight cache daemon readiness (default: 1800). |

### `exec.deterministic`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_deterministic_inference` | `bool` | `False` | Enable deterministic inference mode with batch invariant ops. |
| `rl_on_policy_target` | `Optional[str]` | `None` | The training system that SGLang needs to match for true on-policy. |

### `exec.dllm`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `dllm_algorithm` | `Optional[str]` | `None` | The diffusion LLM algorithm, such as LowConfidence. |
| `dllm_algorithm_config` | `Optional[str]` | `None` | The diffusion LLM algorithm configurations. Must be a YAML file. |
| `dllm_fdfo` | `bool` | `True` | Enable First-Done-First-Out (FDFO) scheduling for diffusion LLM inference. Enabled by default; use --no-dllm-fdfo to fall back to synchronous block scheduling. |

### `exec.offload`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `cpu_offload_gb` | `int` | `0` | How many GBs of RAM to reserve for CPU offloading. |
| `offload_group_size` | `int` | `-1` | Number of layers per group in offloading. |
| `offload_num_in_group` | `int` | `1` | Number of layers to be offloaded within a group. |
| `offload_prefetch_step` | `int` | `1` | Steps to prefetch in offloading. |
| `offload_mode` | `str` | `'cpu'` | Mode of offloading. |
| `ple_offload_embedding` | `Optional[bool]` | `None` | Offload Qwen4 PLE n-gram embedding weights to CPU pinned memory. Enabled by default for BF16 Qwen4-Exp on CUDA; use --no-ple-offload-embedding to disable. |
| `ple_offload_backend` | `str` | `'pinned'` | Host storage for the offloaded Qwen4 PLE n-gram table. 'pinned' (default) uses CPU pinned memory. 'file' maps a sparse file under --ple-offload-dir and lets the gather kernel read it directly; use it on unified-memory devices (e.g. GB10 / DGX Spark) where pinned host memory comes out of the same pool as the model weights. Requires a device that reports cudaDevAttrPageableMemoryAccessUsesHostPageTables. |
| `ple_offload_dir` | `Optional[str]` | `None` | Directory for the file-backed PLE table when --ple-offload-backend is 'file'. Defaults to $SGLANG_CACHE_DIR/ple/&lt;model path&gt;, one directory per checkpoint. The file is sparse and reused across restarts; put it on fast local storage (NVMe). |

### `exec.overlap`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_two_batch_overlap` | `bool` | `False` | Enabling two micro batches to overlap. |
| `enable_single_batch_overlap` | `bool` | `False` | Let computation and communication overlap within one micro batch. |
| `tbo_token_distribution_threshold` | `float` | `0.48` | The threshold of token distribution between two batches in micro-batch-overlap, determines whether to two-batch-overlap or two-chunk-overlap. Set to 0 denote disable two-chunk-overlap. |

### `lora`

来源：[lora.py](../../python/sglang/srt/arg_groups/fields/lora.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_lora` | `Optional[bool]` | `None` | Enable LoRA support for the model. This argument is automatically set to True if `--lora-paths` is provided for backward compatibility. |
| `enable_lora_overlap_loading` | `Optional[bool]` | `None` | Enable asynchronous LoRA weight loading in order to overlap H2D transfers with GPU compute. This should be enabled if you find that your LoRA workloads are bottlenecked by adapter weight loading, for example when frequently loading large LoRA adapters. |
| `max_lora_rank` | `Optional[int]` | `None` | The maximum rank of LoRA adapters. If not specified, it will be automatically inferred from the adapters provided in --lora-paths. |
| `lora_target_modules` | `Optional[Union[set[str], List[str]]]` | `None` | The union set of all target modules where LoRA should be applied. If not specified, it will be automatically inferred from the adapters provided in --lora-paths. If 'all' is specified, all supported modules will be targeted. |
| `lora_paths` | `Optional[Union[dict[str, str], List[dict[str, str]], List[str], List[LoRARef]]]` | `None` | The list of LoRA adapters to load. Each adapter must be specified in one of the following formats: &lt;PATH&gt; &#124; &lt;NAME&gt;=&lt;PATH&gt; &#124; JSON with schema {"lora_name":str,"lora_path":str,"pinned":bool} |
| `max_loaded_loras` | `Optional[int]` | `None` | If specified, it limits the maximum number of LoRA adapters loaded in CPU memory at a time. The value must be greater than or equal to `--max-loras-per-batch`. |
| `max_loras_per_batch` | `int` | `8` | Maximum number of adapters for a running batch, include base-only request. |
| `lora_eviction_policy` | `str` | `'lru'` | LoRA adapter eviction policy when memory pool is full. 'lru': Least Recently Used (default, better cache efficiency). 'fifo': First-In-First-Out. |
| `lora_backend` | `str` | `'csgmv'` | Choose the kernel backend for multi-LoRA serving. |
| `max_lora_chunk_size` | `Optional[int]` | `16` | Maximum chunk size for the ChunkedSGMV LoRA backend. Only used when --lora-backend is 'csgmv'. Choosing a larger value might improve performance. |
| `experts_shared_outer_loras` | `Optional[bool]` | `None` | Force shared outer LoRA mode for MoE models. When set, w1/w3 lora_A and w2 lora_B are shared across experts (expert_dim=1). Use --no-experts-shared-outer-loras to force disable. By default this is auto-detected from adapter weights. |
| `lora_use_virtual_experts` | `bool` | `False` | Enable virtual expert computation for MoE models. When set, the model will use virtual expert computation. |
| `lora_strict_loading` | `bool` | `False` | Enable strict loading for LoRA adapters. When set, mismatched or missing keys in the adapter weights will raise an error. |
| `lora_drain_wait_threshold` | `float` | `0.0` | When any LoRA adapter request waits longer than this threshold (in seconds), the scheduler will selectively drain one running adapter to make room. This mitigates extreme tail latency under high or skewed workloads by preventing a small set of adapters from monopolizing batch slots. Set to 0 to disable draining (default). |

### `disagg`

来源：[disagg.py](../../python/sglang/srt/arg_groups/fields/disagg.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `decoupled_spec_bind_endpoint` | `Optional[str]` | `None` | ZMQ endpoint this engine binds for its inbound channel in decoupled speculative decoding (verifier: result PULL; drafter: control PULL). |
| `decoupled_spec_connect_endpoints` | `Optional[List[str]]` | `None` | Peer inbound (bind) endpoints to connect to, ordered by peer rank, for decoupled speculative decoding. |
| `decoupled_spec_rank` | `Optional[int]` | `None` | This engine's rank within its own role space (verifier-rank or drafter-rank) for decoupled speculative decoding. |
| `decoupled_spec_role` | `Literal['null', 'verifier', 'drafter']` | `'null'` | Role in decoupled speculative decoding: 'null' disables it, 'verifier' runs the target/verify half, 'drafter' runs the draft half. |
| `disaggregation_mode` | `Literal['null', 'prefill', 'decode']` | `'null'` | Only used for PD disaggregation. "prefill" for prefill-only server, and "decode" for decode-only server. If not specified, it is not PD disaggregated |
| `disaggregation_decode_allocation_policy` | `Literal['early', 'prefill_complete']` | `'early'` | When to reserve per-request decode KV in disaggregated serving. prefill_complete retains KV on prefill until prefill finishes, then admits it on decode. Set the same policy on both roles. Default: early. |
| `disaggregation_transfer_backend` | `str` | `'mooncake'` | The backend for disaggregation transfer. Default is mooncake. |
| `disaggregation_enable_kv_checksum` | `bool` | `False` | Compute an Adler-32 checksum over each request's KV pages on prefill and verify it on decode. Enable on both prefill and decode engines. A mismatch aborts the request, or raises in CI. Disabled by default. |
| `disaggregation_bootstrap_port` | `int` | `8998` | Bootstrap server port on the prefill server. Default is 8998. |
| `disaggregation_ib_device` | `Optional[str]` | `None` | The InfiniBand devices for disaggregation transfer. Supports a single device (e.g., --disaggregation-ib-device mlx5_0), a shared comma-separated list (e.g., --disaggregation-ib-device mlx5_0,mlx5_1), a per-GPU JSON mapping (e.g., --disaggregation-ib-device '{"0": "mlx5_0,mlx5_1", "1": "mlx5_2"}'), or a path to a JSON file containing that mapping. Default is None, which triggers automatic device detection when mooncake backend is enabled. |
| `disaggregation_decode_enable_radix_cache` | `bool` | `False` | Enable radix cache on decode server (PD mode). Caches KV prefixes to avoid redundant transfers. Incompatible with --enable-hisparse, --disaggregation-transfer-backend fake, and speculative algorithms other than EAGLE, EAGLE3, and DSPARK. HCU DeepSeek-V4 speculative support remains experimental. |
| `disaggregation_decode_enable_offload_kvcache` | `bool` | `False` | Enable async KV cache offloading on decode server (PD mode). |
| `disaggregation_decode_retraction_backup` | `Optional[str]` | `None` | Storage backend for KV preserved across PD decode retraction. 'cpu_tensor' uses per-request CPU tensors. 'host_pool' uses a reserved HiCache pool and does not fall back on exhaustion. 'none' keeps no backup: a retracted request is aborted with 503 for the client to retry. If omitted, the backend is inferred from the decode KV pool. |
| `num_reserved_decode_tokens` | `int` | `512` | Number of decode tokens that will have memory reserved when adding new request to the running batch. |
| `disaggregation_decode_extra_slots` | `Optional[int]` | `None` | Number of extra decode req_to_token slots pre-allocated for in-transfer requests (PD mode). If unset, defaults to 0 (or 2x the per-worker running batch for small batches). |
| `disaggregation_decode_polling_interval` | `int` | `1` | The interval to poll requests in decode server. Can be set to &gt;1 to reduce the overhead of this. |
| `enable_pd_role_switch` | `bool` | `False` | Allow runtime prefill&lt;-&gt;decode role switch via /pd_role_switch (PD mode). |
| `optimistic_prefill_attempts` | `int` | `0` | Number of optimistic prefill forward passes that skip the bootstrap wait. |
| `encoder_only` | `bool` | `False` | For MLLM with an encoder, launch an encoder-only server |
| `language_only` | `bool` | `False` | For VLM, load weights for the language model only. |
| `language_model_only` | `bool` | `False` | Skip the multimodal encoder entirely: its weights are never loaded and the tower is never built, freeing that GPU memory for KV cache. Multimodal requests are rejected. Unlike --language-only this is a standalone mode, not part of encoder/decoder disaggregation. |
| `encoder_transfer_backend` | `str` | `'auto'` | The backend for encoder disaggregation transfer. Auto selects a model- and TP-aware backend. |
| `encoder_urls` | `List[str]` | `msgspec.field(default_factory=list)` | List of encoder server urls. |
| `encoder_bootstrap_port` | `int` | `8997` | Port for the EncoderBootstrapServer that runs in the language-only tokenizer manager process. Encoders register here, and language-only receivers fetch the current URL list from here. |
| `encoder_register_urls` | `List[str]` | `msgspec.field(default_factory=list)` | One or more EncoderBootstrapServer URLs to register this encoder with on startup, for dynamic encoder discovery. Example: --encoder-register-urls http://prefill0:8997 http://prefill1:8997. Used with --encoder-only servers. |
| `enable_adaptive_dispatch_to_encoder` | `bool` | `False` | When enabled, adaptively dispatch: multi-image requests go to encoder in language_only epd mode, single-image requests are processed locally. |
| `enable_pdmux` | `bool` | `False` | Enable PD-Multiplexing, PD running on greenctx stream. |
| `pdmux_config_path` | `Optional[str]` | `None` | The path of the PD-Multiplexing config file. |
| `sm_group_num` | `int` | `8` | Number of sm partition groups. |
| `disaggregation_decode_host_receive_threshold` | `float` | `1.0` | Device token usage fraction at which incoming KV is received in the decode retraction host pool, excluding evictable cache pages. Range [0, 1]; 1 disables host receive (default), 0 always uses host receive. Size with --hicache-size or --hicache-ratio; requires dense NHD MHA buffers (including separate paged SWA pools) and a transfer backend that supports host destinations. No built-in backend currently supports this. |

### `spec`

来源：[spec.py](../../python/sglang/srt/arg_groups/fields/spec.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `speculative_algorithm` | `Optional[str]` | `None` | Speculative algorithm. Builtins: EAGLE, EAGLE3, NEXTN, STANDALONE, NGRAM, DFLASH, DSPARK, UNO. Or any name registered via `SpeculativeAlgorithm.register`. |
| `uno_lora_path` | `Optional[str]` | `None` | Path to the UNO draft LoRA checkpoint. |
| `speculative_draft_model_path` | `Optional[str]` | `None` | The path of the draft model weights. This can be a local folder or a Hugging Face repo ID. |
| `speculative_boundary_reduction` | `Literal['ar', 'rs', 'rsv', 'rs+rsv']` | `'rs+rsv'` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `speculative_draft_model_revision` | `Optional[str]` | `None` | The specific draft model version to use. It can be a branch name, a tag name, or a commit id. If unspecified, will use the default version. |
| `speculative_draft_load_format` | `Optional[str]` | `None` | The format of the draft model weights to load. If not specified, will use the same format as --load-format. Use 'dummy' to initialize draft model weights with random values for profiling. |
| `speculative_num_steps` | `Optional[int]` | `None` | The number of steps sampled from draft model in Speculative Decoding. |
| `speculative_eagle_topk` | `Optional[int]` | `None` | The number of tokens sampled from the draft model in eagle2 each step. |
| `speculative_draft_lm_head_vp_size` | `int` | `1` | Node-local vocabulary parallel size for EAGLE draft top-1 or DSPARK full draft logits. Requires attention TP=1 and DP LM-head. DSPARK retains greedy and stochastic proposal sampling. |
| `speculative_num_draft_tokens` | `Optional[int]` | `None` | The number of tokens sampled from the draft model in Speculative Decoding. |
| `speculative_dflash_block_size` | `Optional[int]` | `None` | DFLASH only. Block size (verify window length). Alias of --speculative-num-draft-tokens for DFLASH. |
| `speculative_domino_candidate_pool_size` | `int` | `2048` | Domino only. Size of the approximate block-shared base-logit candidate pool. Set to 0 to score the full vocabulary. |
| `speculative_dspark_block_size` | `Optional[int]` | `None` | DSPARK only. Draft block size gamma (number of proposed draft tokens). The verify window is gamma + 1, so this sets --speculative-num-draft-tokens = gamma + 1. Omit to auto-infer gamma from the draft checkpoint block_size. |
| `speculative_dspark_sps_table_path` | `Optional[str]` | `None` | DSPARK only. Path to a pre-profiled SPS cost table (JSON) built offline with sglang.benchmark.dspark_sps_profiler, consumed by the ragged-verify scheduler (cap-accept / compact). Omit for an uninitialized flat constant-SPS table: the budget degenerates to verify-all (zero throughput gain by itself). |
| `speculative_dspark_confidence_sts_path` | `Optional[str]` | `None` | DSPARK only. Optional path to a per-position STS (sequential temperature scaling) calibration JSON, fit offline with sglang.benchmark.dspark_sts_fit. Calibrates the confidence-head survival probabilities the ragged-verify scheduler consumes. Omit to use identity (no calibration); losslessness is unaffected either way. |
| `speculative_dspark_align_verify_tokens_to_graph_tier` | `bool` | `False` | DSPARK compact ragged-verify only. Fill the per-request verify lengths so the total verify-token count reaches the cuda-graph tier the forward is already padded to: round the dp-max scheduled total up to the captured token bucket and let the top-k allocator admit that many real draft tokens (confidence-ordered). This recovers the padding the forward pays for anyway -- both the cuda-graph bucket round-up and the dp cross-rank max -- turning it into extra real verification at the same step time. Off by default; when off the schedule is byte-for-byte unchanged. |
| `speculative_accept_threshold_single` | `float` | `1.0` | Accept a draft token if its probability in the target model is greater than this threshold. |
| `speculative_accept_threshold_acc` | `float` | `1.0` | The accept probability of a draft token is raised from its target probability p to min(1, p / threshold_acc). |
| `speculative_use_rejection_sampling` | `bool` | `False` | Use rejection sampling for speculative decoding (requires topk=1). |
| `speculative_use_block_verification` | `bool` | `False` | Use block verification for EAGLE/EAGLE3/NEXTN (requires topk=1) or for sampled DFLASH/DSPARK drafts, on CUDA or ROCm. |
| `speculative_token_map` | `Optional[str]` | `None` | The path of the draft model's small vocab table. |
| `speculative_attention_mode` | `str` | `'prefill'` | Attention backend for speculative decoding operations (both target verify and draft extend). Can be one of 'prefill' (default) or 'decode'. |
| `speculative_draft_attention_backend` | `Optional[str]` | `None` | Attention backend for speculative decoding drafting. |
| `speculative_dsa_topk_backend` | `str` | `'sgl-kernel'` | DSA indexer top-k backend for speculative draft workers. Options: 'sgl-kernel', 'torch', 'flashinfer'. The 'torch' backend currently requires SGLANG_DSA_FUSE_TOPK=false. |
| `speculative_draft_kv_cache_dtype` | `Optional[str]` | `None` | KV cache dtype for the speculative draft model only. The draft pool is allocated with one slot per target token (draft and target share a slot index space), so for a small draft it can still rival the target pool: a 5-layer DFLASH draft costs 10240 bytes/token in bf16. Setting fp8_e4m3 halves the draft pool; the saving shows up as free device memory, so raise --mem-fraction-static to convert it into KV capacity. Default follows --kv-cache-dtype. |
| `speculative_draft_window_size` | `Optional[int]` | `None` | Sliding window size for the draft model. Honored by Llama EAGLE-3 (`LlamaForCausalLMEagle3`), DFLASH, and the built-in EAGLE/MTP draft-decode path on the Triton and FlashInfer draft backends; other EAGLE-3 backends (e.g. MLA-based drafters) silently ignore it. For Llama EAGLE-3, the drafter only attends to the most recent N keys (verifier hidden states + its own outputs); the verifier is unaffected. For DFLASH, the draft worker keeps a recent target-token window in its local KV cache (paged backends may retain up to one extra page on the left for alignment). For the built-in EAGLE/MTP draft, each draft-decode step attends to a --speculative-draft-sink-size sink plus the most recent N tokens, leaving the target verify pass unchanged; it is ignored (with a warning) if the draft model has a native sliding window of its own. Default is full attention/context. |
| `speculative_draft_sink_size` | `Optional[int]` | `None` | Number of leading 'attention sink' tokens the draft always attends to, in addition to the --speculative-draft-window-size recent window (StreamingLLM-style). Honored only by the built-in EAGLE/MTP draft-decode path on the Triton and FlashInfer draft backends; the Llama EAGLE-3 and DFLASH windows ignore it. 0/unset =&gt; pure recent window. Requires --speculative-draft-window-size. |
| `speculative_moe_runner_backend` | `Optional[str]` | `None` | Choose the runner backend for MoE in speculative decoding. Defaults to --moe-runner-backend, except flashinfer_megamoe defaults the draft to flashinfer_trtllm (draft layers are typically unquantized, which flashinfer_megamoe's global-expert-id dispatch doesn't support). |
| `speculative_moe_a2a_backend` | `Optional[str]` | `None` | Choose the backend for MoE A2A in speculative decoding. Defaults to --moe-a2a-backend, except flashinfer_megamoe defaults the draft to none (draft layers are typically unquantized, which flashinfer_megamoe's global-expert-id dispatch doesn't support). |
| `speculative_enable_w4a4_mxfp4_megamoe` | `Optional[bool]` | `None` | Whether the draft model's MXFP4 MegaMoE layers use the W4A4 mxf4xmxf4 MMA type (see --enable-w4a4-mxfp4-megamoe). Pass --no-speculative-enable-w4a4-mxfp4-megamoe to keep the draft on fp8xfp4 (W4A8) while the target runs W4A4. Same as --enable-w4a4-mxfp4-megamoe if unset. A draft that runs MXFP4 MegaMoE with a different MMA type from the target may allocate an additional MegaMoE symmetric buffer after the KV pool is sized; lower --mem-fraction-static if CUDA-graph capture runs out of memory. |
| `speculative_draft_model_quantization` | `Optional[str]` | `None` | The quantization method for speculative model. |
| `_speculative_draft_quantization_explicitly_set` | `Optional[bool]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `enable_multi_layer_eagle` | `bool` | `False` | Enable multi-layer Eagle speculative decoding. |
| `speculative_adaptive` | `bool` | `False` | Enable adaptive speculative decoding that dynamically adjusts num_steps based on acceptance rate. |
| `speculative_adaptive_config` | `Optional[str]` | `None` | Path to a JSON config file for adaptive speculative decoding tuning knobs. |
| `spec_trace_dir` | `Optional[str]` | `None` | Directory to write decoupled speculative decoding trace files. |
| `speculative_ngram_min_bfs_breadth` | `int` | `1` | The minimum breadth for BFS (Breadth-First Search) in ngram speculative decoding. |
| `speculative_ngram_max_bfs_breadth` | `int` | `10` | The maximum breadth for BFS (Breadth-First Search) in ngram speculative decoding. |
| `speculative_ngram_match_type` | `Literal['BFS', 'PROB']` | `'BFS'` | The match type for cache tree. |
| `speculative_ngram_max_trie_depth` | `int` | `18` | The max trie depth for ngram speculative decoding. |
| `speculative_ngram_capacity` | `int` | `10 * 1000 * 1000` | The cache capacity for ngram speculative decoding. |
| `speculative_ngram_external_corpus_path` | `Optional[str]` | `None` | Path to an external JSONL corpus to pre-load into SAM at startup. Additional corpora can be added at runtime via POST /add_external_corpus. |
| `speculative_ngram_external_sam_budget` | `int` | `0` | Number of draft nodes reserved for the external SAM subtree in ngram speculative decoding. |
| `speculative_ngram_external_corpus_max_tokens` | `int` | `10000000` | Fail startup if the tokenized external ngram corpus exceeds this many tokens. Tune this based on your CPU memory budget. |

### `exec.moe`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_fused_moe_sum_all_reduce` | `bool` | `False` | Enable fused moe triton and sum all reduce. |
| `moe_a2a_backend` | `Literal['none', 'deepep', 'mooncake', 'nixl', 'mori', 'ascend_fuseep', 'flashinfer', 'megamoe', 'deepep_v2', 'ascend_tp', 'pplx', 'flashinfer_megamoe']` | `'none'` | Choose the backend for MoE A2A. |
| `enable_w4a4_mxfp4_megamoe` | `bool` | `False` | Enable the W4A4 MXFP4 MegaMoE path with DeepGEMM's mxf4xmxf4 MMA type. Use with --moe-a2a-backend megamoe. |
| `deepep_v2_mode` | `Literal['direct', 'hybrid']` | `'direct'` | DeepEP v2 ElasticBuffer communication topology, fixed at server init: `direct` (single-node NVLink) or `hybrid` (multi-node scale-out). Layout/grouped-GEMM and the decode CUDA graph are chosen per batch by inference phase, independent of this knob; not equivalent to DeepEP v1 normal/low_latency. |
| `moe_runner_backend` | `str` | `'auto'` | Choose the runner backend for MoE. |
| `flashinfer_mxfp4_moe_precision` | `Literal['default', 'bf16', 'fp8']` | `'default'` | Choose the computation precision of flashinfer mxfp4 moe. On SM90, `fp8` selects the Humming-style MXFP4-weight x FP8-activation path introduced by FlashInfer #3738 and requires FlashInfer &gt;= 0.6.18. |
| `deepep_mode` | `Literal['auto', 'normal', 'low_latency']` | `'auto'` | Select the mode when enable DeepEP or MoriEP MoE, could be `normal`, `low_latency` or `auto`. Default is `auto`, which means `low_latency` for decode batch and `normal` for prefill batch. |
| `fuseep_mode` | `Literal[1, 2]` | `2` | Select the mode when enable Ascend FuseEP MoE, 1 -&gt; dispatch_gmm_combine_decode is executed；2 -&gt; dispatch_ffn_combine is executed (support hybrid deployment when 2). |
| `deepep_dispatcher_output_dtype` | `Literal['auto', 'bf16', 'fp8', 'int8', 'nvfp4']` | `'auto'` | Select DeepEP dispatcher output dtype |
| `flashinfer_a2a_dispatch_type` | `Optional[Literal['auto', 'bf16', 'nvfp4', 'mxfp8']]` | `None` | Select FlashInfer A2A dispatcher activation dtype. |
| `ep_num_redundant_experts` | `int` | `0` | Allocate this number of redundant experts in expert parallel. |
| `ep_dispatch_algorithm` | `Optional[Literal['static', 'dynamic', 'fake', 'lp', 'load_aware']]` | `None` | The algorithm to choose ranks for redundant experts in expert parallel. |
| `ep_static_dispatch_policy` | `Literal['nearest', 'locality_fair']` | `'nearest'` | Choose the replica-selection policy for static expert dispatch. `nearest` preserves the legacy nearest-replica behavior. `locality_fair` builds a deterministic source-rank-to-replica map that preserves same-GPU, then same-node locality while balancing static bindings among equally local replicas; it does not rebalance live token traffic. |
| `init_expert_location` | `str` | `'trivial'` | Initial location of EP experts. |
| `enable_eplb` | `bool` | `False` | Enable EPLB algorithm |
| `eplb_algorithm` | `str` | `'auto'` | Chosen EPLB algorithm |
| `eplb_rebalance_num_iterations` | `int` | `1000` | Number of iterations to automatically trigger a EPLB re-balance. |
| `eplb_rebalance_layers_per_chunk` | `Optional[int]` | `None` | Number of layers to rebalance per forward pass. |
| `eplb_min_rebalancing_utilization_threshold` | `float` | `1.0` | Minimum threshold for GPU average utilization to trigger EPLB rebalancing. Must be in the range [0.0, 1.0]. |
| `expert_distribution_recorder_mode` | `Optional[Literal['stat', 'stat_approx', 'per_pass', 'per_token']]` | `None` | Mode of expert distribution recorder. |
| `expert_distribution_recorder_buffer_size` | `Optional[int]` | `None` | Circular buffer size of expert distribution recorder. Set to -1 to denote infinite buffer. |
| `expert_balancedness_report_mode` | `Literal['off', 'server_log', 'prometheus', 'both']` | `'off'` | Where to report expert balancedness. Options: off, server_log, prometheus, both. |
| `deepep_config` | `Optional[str]` | `None` | Tuned DeepEP config suitable for your own cluster. It can be either a string with JSON content or a file path. |
| `elastic_ep_backend` | `Literal[None, 'mooncake', 'nixl']` | `None` | Specify the collective communication backend for elastic EP. Supports 'mooncake' and 'nixl'. |
| `enable_elastic_expert_backup` | `bool` | `False` | Enable elastic expert backup feature. |
| `mooncake_ib_device` | `Optional[str]` | `None` | The InfiniBand devices for Mooncake Backend transfer, accepts multiple comma-separated devices (e.g., --mooncake-ib-device mlx5_0,mlx5_1). Default is None, which triggers automatic device detection when Mooncake Backend is enabled. |
| `enable_waterfill` | `bool` | `False` | Enable Waterfill: dispatch the fused shared expert as an extra routed expert slot to the least-loaded EP rank. Supports DeepEP and MegaMOE MoE A2A backends, implicitly enables shared-expert fusion, and supports --deepep-mode auto, normal, or low_latency when used with DeepEP. Use auto or low_latency for production DeepEP decode so CUDA graph remains enabled. Supported on DeepSeek-V3/R1 with EP &gt;= 2. |
| `ep_join_mode` | `Optional[Literal['scale', 'recover']]` | `None` | Join mode for elastic EP. 'recover' rejoins an existing slot after a fault. 'scale' joins as a new rank beyond the original group size and requires --node-rank 1. |
| `elastic_ep_scale_timeout` | `float` | `600` | Timeout in seconds for a pending elastic EP scale operation. |
| `disable_flashinfer_cutlass_moe_fp4_allgather` | `bool` | `False` | Disables quantize before all-gather for flashinfer cutlass moe. |
| `disable_shared_experts_fusion` | `bool` | `False` | Disable the built-in shared experts fusion optimization for DeepSeek V3/R1. Note: Waterfill (--enable-waterfill) routes the shared expert as an extra MoE slot, so the shared expert is not separated from the MoE path when Waterfill is enabled. |
| `enforce_shared_experts_fusion` | `bool` | `False` | Enforce shared experts fusion even when it would normally be disabled (e.g. under DeepEP). Mutually exclusive with --disable-shared-experts-fusion. |
| `kt_weight_path` | `Optional[str]` | `None` | [ktransformers parameter] The path of the quantized expert weights for amx kernel. A local folder. |
| `kt_method` | `str` | `'AMXINT4'` | [ktransformers parameter] Quantization formats for CPU execution. |
| `kt_cpuinfer` | `Optional[int]` | `None` | [ktransformers parameter] The number of CPUInfer threads. |
| `kt_threadpool_count` | `int` | `2` | [ktransformers parameter] One-to-one with the number of NUMA nodes (one thread pool per NUMA). |
| `kt_num_gpu_experts` | `Optional[int]` | `None` | [ktransformers parameter] The number of GPU experts. |
| `kt_max_deferred_experts_per_token` | `Optional[int]` | `None` | [ktransformers parameter] Maximum number of experts deferred to CPU per token. All MoE layers except the final one use this value; the final layer always uses 0. |
| `record_nolora_graph` | `bool` | `True` | Record no-lora graph. |

### `exec.comm`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_layerwise_nvtx_marker` | `bool` | `False` | Enable layerwise NVTX profiling annotations for the model. |
| `enable_nccl_nvls` | `bool` | `False` | Enable NCCL NVLS for prefill heavy requests when available. |
| `enable_symm_mem` | `bool` | `False` | Enable NCCL symmetric memory for fast collectives. |
| `disable_custom_all_reduce` | `bool` | `False` | Disable the custom all-reduce kernel and fall back to NCCL. |
| `custom_all_reduce_backend` | `str` | `'auto'` | Choose the custom all-reduce backend. 'auto' picks aiter on HIP/HCU when available otherwise the native SGLang implementation; 'native' forces the SGLang kernel; 'aiter' forces the Hygon/HCU aiter kernel and, when AITER_AR_TRANSPORT=fabric, fails hard rather than silently falling back; 'off' disables custom all-reduce entirely. --disable-custom-all-reduce overrides this and forces 'off'. |
| `enable_mscclpp` | `bool` | `False` | Enable MSCCL++ for tuned AllReduce and AllGather messages, with NCCL fallback. |
| `enable_torch_symm_mem` | `bool` | `False` | Enable using torch symm mem for all-reduce kernel and fall back to NCCL. Only supports CUDA device SM90 and above. SM90 supports world size 4, 6, 8. SM100 supports world size 6, 8. |
| `enable_scattered_sconv` | `bool` | `False` | Inkling: replace the attention/MLP output all-reduce with a hidden-dimension reduce-scatter, run the channelwise output short convolution on the [T, H/P] shard, then all-gather before the residual add. This shards the convolution cache across tensor-parallel ranks without changing communication volume. |
| `pre_warm_nccl` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `boundary_reduction` | `Literal['auto', 'ar', 'rs', 'rsv', 'rs+rsv']` | `'auto'` | Select FFN boundary reduction: ar uses all-reduce then token redistribution; rs and rsv permit fixed-size and variable-size reduce-scatter respectively; rs+rsv permits both (RSv first). Unsupported paths fall back to ar. The option applies to the FFN stages of decoders built with stage boundaries, where auto resolves the model default; other models ignore it. Required attention and MoE collectives and all-reduce fusion are unaffected. |
| `enable_quant_communications` | `Optional[bool]` | `False` | Enable INT8 quantization of TP communications (limited support). |
| `enable_flashinfer_allreduce_fusion` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `enforce_disable_flashinfer_allreduce_fusion` | `bool` | `False` | Enforce disable FlashInfer allreduce fusion. |
| `flashinfer_allreduce_fusion_backend` | `Optional[Literal['auto', 'trtllm', 'mnnvl', 'cutedsl']]` | `None` | Enable FlashInfer allreduce fusion and choose backend. Requires SM90 or SM10X NVIDIA GPUs. When unspecified, supported MiMo configurations use cutedsl; other supported models use auto. 'auto': choose mnnvl on Blackwell (SM100/SM103) systems (single- and multi-node) and trtllm on SM90 single-node systems. 'trtllm': available on single-node systems only. 'mnnvl': available on SM90 single-node systems and SM100/SM103 single-node or multi-node systems via MNNVL fabric. 'cutedsl': Blackwell-only bf16 MNNVL CuTe DSL backend; also fuses the MoE finalize and the shared-expert add into the collective when the MoE runner can defer them. Fuses allreduce with Residual + RMSNorm for supported MoE models. |
| `enable_aiter_allreduce_fusion` | `bool` | `False` | Enable Aiter AllReduce Fusion. |
| `disable_aiter_allreduce_fusion_in_prefill` | `bool` | `False` | Disable Aiter AllReduce Fusion for prefill batches (EXTEND / MIXED / SPLIT_PREFILL) while keeping it for decode. Only meaningful with --enable-aiter-allreduce-fusion. |
| `disable_aiter_allreduce_fusion_in_decode` | `bool` | `False` | Disable Aiter AllReduce Fusion for decode batches (DECODE / TARGET_VERIFY / draft-extend / IDLE) while keeping it for prefill. Only meaningful with --enable-aiter-allreduce-fusion. |

### `exec.graph`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `cuda_graph_config` | `Optional[CudaGraphConfig]` | `None` | Per-phase CUDA graph settings as JSON, e.g. '{"decode":{"backend":"full","max_bs":256},"prefill":{"backend":"breakable"}}'. Allowed backends per phase: full, breakable, disabled. JSON wins over the per-phase --cuda-graph-* convenience flags and over legacy flags. |
| `cuda_graph_backend_decode` | `Optional[Literal['full', 'breakable', 'disabled']]` | `None` | Backend for the decode phase. Folds into cuda_graph_config[decode].backend. |
| `cuda_graph_backend_prefill` | `Optional[Literal['full', 'breakable', 'disabled']]` | `None` | Backend for the prefill phase. Folds into cuda_graph_config[prefill].backend. |
| `cuda_graph_max_bs_decode` | `Optional[int]` | `None` | Maximum batch size captured for the decode cuda graph. |
| `cuda_graph_max_bs_prefill` | `Optional[int]` | `None` | Maximum batch size captured for the prefill cuda graph. |
| `cuda_graph_max_seq_len_prefill` | `Optional[int]` | `None` | Longest sequence a prefill cuda graph replay admits; longer batches run eager prefill. Folds into cuda_graph_config[prefill].max_seq_len. |
| `cuda_graph_bs_decode` | `Optional[List[int]]` | `None` | Explicit list of batch sizes to capture for the decode cuda graph. |
| `cuda_graph_bs_prefill` | `Optional[List[int]]` | `None` | Explicit list of batch sizes to capture for the prefill cuda graph. |
| `cuda_graph_prefill_max_context` | `Optional[int]` | `None` | f'Maximum context length supported by DeepSeek-V4 breakable/full prefill CUDA graphs. Context-shaped attention metadata and indexer logits are allocated at this fixed size instead of the model maximum. Larger live contexts fall back to eager.\n\n{human_readable_int.__doc__}' |
| `disable_prefill_cuda_graph` | `bool` | `False` | Disable the prefill-phase CUDA graph. Convenience for --cuda-graph-backend-prefill=disabled. |
| `disable_decode_cuda_graph` | `bool` | `False` | Disable the decode-phase CUDA graph. Convenience for --cuda-graph-backend-decode=disabled. |
| `disable_cuda_graph` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `disable_cuda_graph_padding` | `bool` | `False` | Disable cuda graph when padding is needed. Still uses cuda graph when padding is not needed. |
| `enable_profile_cuda_graph` | `bool` | `False` | Enable profiling of cuda graph capture. |
| `enable_cudagraph_gc` | `bool` | `False` | Enable garbage collection during CUDA graph capture. If disabled (default), GC is frozen during capture to speed up the process. |
| `debug_cuda_graph` | `bool` | `False` | Enable debug/eager mode for CUDA graph using breakable CUDA graph. When enabled, graph breaks are inserted so every operation runs eagerly while still going through the CUDA graph capture / replay path. Useful for debugging CUDA graph capture / replay issues. |
| `enable_torch_compile` | `bool` | `False` | Optimize the model with torch.compile. Experimental feature. |
| `enable_torch_compile_debug_mode` | `bool` | `False` | Enable debug mode for torch compile |
| `torch_compile_max_bs` | `int` | `32` | Set the maximum batch size when using torch compile. |

### `exec.mamba`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `mamba_backend` | `str` | `'triton'` | Choose the kernel backend for Mamba SSM operations. Default is 'triton'. Options: 'triton' (default), 'flashinfer' (requires FlashInfer with Mamba support). |
| `mamba_ssm_dtype` | `Optional[str]` | `None` | The data type of the SSM states in mamba cache. If not set, will be read from model config (mamba_ssm_dtype). |
| `mamba_max_states_per_path` | `int` | `-1` | Maximum number of cached Mamba states retained per root-to-tail path (-1 means unlimited). When enabled, after each insert the shallowest eligible interior states beyond the cap are removed while their full KV remains. Tail, fork, and locked nodes are preserved. Must be -1 or a positive integer. |
| `enable_mamba_cache_stochastic_rounding` | `bool` | `False` | Enable stochastic rounding when writing FP16 Mamba SSM cache states. Requires --mamba-ssm-dtype float16 and CUDA. With --mamba-backend triton, requires SM100. |
| `mamba_cache_philox_rounds` | `int` | `0` | Number of Philox rounds to use for stochastic rounding of FP16 Mamba SSM cache writes. Triton uses the Triton default when set to 0; FlashInfer uses 10 rounds when set to 0. |
| `mamba_radix_cache_strategy` | `str` | `'auto'` | The strategy to use for mamba radix cache. |
| `uses_mamba_radix_cache` | `bool` | `False` | (Derived) whether the model routes through the hybrid-mamba radix cache handling; resolved from the model architecture, no CLI surface. |
| `mamba_track_interval` | `int` | `256` | The interval to track the mamba state during decode. |
| `enable_int8_mamba_checkpoint` | `bool` | `False` | Store radix-cached linear-attn (mamba) states in int8 (separate checkpoint pool) for ~2x cached-prefix capacity at fixed memory. |
| `int8_mamba_ckpt_size` | `Optional[int]` | `None` | Number of int8 mamba checkpoint slots (default: 2x the active mamba pool size). |
| `linear_attn_backend` | `str` | `'triton'` | The default kernel backend for linear attention (GDN/KDA). Can be overridden per-mode by --linear-attn-decode-backend and --linear-attn-prefill-backend. The Helion backend is KDA-only. |
| `linear_attn_decode_backend` | `Optional[str]` | `None` | Override the kernel backend for linear attention decode. If not set, uses --linear-attn-backend. |
| `linear_attn_prefill_backend` | `Optional[str]` | `None` | Override the kernel backend for linear attention prefill/extend. If not set, uses --linear-attn-backend; compatible SM100 GDN models may automatically select FlashInfer. |
| `linear_attn_verify_backend` | `Optional[str]` | `None` | Override the kernel backend for linear attention speculative target-verify. If not set, follows the decode backend (flashinfer decode -&gt; flashinfer verify, otherwise triton). KDA supports triton, nv_cutedsl, and flashinfer verify backends. |
| `enable_linear_replayssm` | `bool` | `False` | Enable the ReplaySSM buffered output-only linear-attn decode kernel. Primarily a GDN (scalar-gate) decode-bandwidth optimization (~1.2-1.5x at batch &gt;= 64). KDA uses its selected Triton or Helion implementation, but its per-K gate ring is larger and ReplaySSM is typically slower than packed KDA decode; benchmark before enabling it. Requires the Triton linear-attn decode backend, or Helion for KDA, and --mamba-radix-cache-strategy no_buffer (the default). |
| `linear_replayssm_cache_len` | `int` | `16` | Ring-buffer length L for ReplaySSM linear-attn decode. The full recurrent state is flushed to HBM every L decode steps. |
| `enable_linear_replayssm_spec` | `bool` | `False` | Enable the ReplaySSM spec-verify: fold-every-commit -- a per-slot raw-input window replaces the recurrent verify's per-draft full-state snapshots. GDN or KDA hybrid linear-attn models, linear-chain (--speculative-eagle-topk in {None, 1}) only. |

### `exec.kernel`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `attention_backend` | `Optional[str]` | `None` | Choose the kernels for attention layers. |
| `decode_attention_backend` | `Optional[str]` | `None` | Choose the kernels for decode attention layers (have priority over --attention-backend). |
| `enable_lean_attention` | `Optional[bool]` | `None` | Enable Lean (Work-Centric) Attention decode kernel for long-context serving. When None (default), uses auto-gate that activates Lean for long contexts and falls back to standard kernel for short contexts. Set to True to force enable, False to force disable. |
| `monokernel_backend` | `Optional[str]` | `None` | Select a registered monokernel backend, e.g. amd from sgl-amd-mono. Supported decode and verify steps use persistent kernels; other steps use the standard forward. An unsupported startup configuration raises an error listing the reasons. Experimental feature. |
| `prefill_attention_backend` | `Optional[str]` | `None` | Choose the kernels for prefill attention layers (have priority over --attention-backend). |
| `prefill_kv_cache_dequant_dtype` | `str` | `'auto'` | Online dequantization dtype used by prefill attention when --kv-cache-dtype=nvfp4. 'nvfp4' reads the packed cache directly without additional dequantization; 'fp8_e4m3' dequantizes it into a temporary FP8 workspace. This does not change the stored KV-cache dtype. 'auto' selects NVFP4 without additional dequantization on SM100 and FP8 E4M3 otherwise. |
| `sampling_backend` | `Optional[str]` | `None` | Choose the kernels for sampling layers. |
| `grammar_backend` | `Optional[str]` | `None` | Choose the backend for grammar-guided decoding. |
| `fp8_gemm_runner_backend` | `str` | `'auto'` | Choose the runner backend for Blockwise FP8 GEMM operations. Options: 'auto' (default, auto-selects based on hardware; MXFP8 dense picks flashinfer_cutedsl on SM100/SM103 and FlashInfer CUTLASS on other supported Blackwell GPUs), 'deep_gemm' (JIT-compiled; enabled by default on NVIDIA Hopper (SM90) and Blackwell (SM100) when DeepGEMM is installed), 'flashinfer_trtllm' (optimal for Blackwell and low-latency), 'flashinfer_cutlass' (FlashInfer CUTLASS groupwise FP8 GEMM), 'flashinfer_cutedsl' (FlashInfer CuTe DSL MXFP8 GEMM on SM100/SM103), 'flashinfer_deepgemm' (Hopper SM90 only; uses swapAB optimization for small M dimensions in decoding), 'cutlass' (optimal for SM120 GPUs), 'triton' (fallback, widely compatible), 'aiter' (ROCm only). |
| `fp4_gemm_runner_backend` | `str` | `'auto'` | Choose the runner backend for NVFP4 GEMM operations. Options: 'auto' (default; selects flashinfer_cutedsl on SM100, marlin on SM80-SM90, flashinfer_cutlass otherwise (including SM120)), 'flashinfer_cutlass' (FlashInfer CUTLASS backend), 'flashinfer_cudnn' (FlashInfer cuDNN backend, optimal on CUDA 13+ with cuDNN 9.15+), 'flashinfer_cutedsl' (FlashInfer CuTe DSL backend), 'flashinfer_trtllm' (FlashInfer TensorRT-LLM backend, requires different weight preparation with shuffling), 'marlin' (weight-only W4A16 fallback for SM80+). |
| `bf16_gemm_backend` | `str` | `'auto'` | Choose the backend for unquantized BF16 GEMM operations. Options: 'auto' (default; selects 'cutedsl' on SM10x GPUs, except deterministic inference selects 'torch'; otherwise uses cuBLAS via torch.nn.functional.linear), 'cutedsl' (SGLang JIT CuTe DSL TGV BF16 GEMM on SM10x; dispatches between the allowlisted low-M Split-K kernel, the CuTe DSL kernel, and cuBLAS; set SGLANG_ENABLE_BF16_SPLITK_GEMM=0 to disable Split-K), 'gemv', 'torch' (always uses cuBLAS via torch.nn.functional.linear). |
| `dsa_prefill_backend` | `Optional[str]` | `None` | DSA (DeepSeek Sparse Attention) prefill backend. If not specified, auto-detects based on hardware and kv_cache_dtype. |
| `dsv4_prefill_backend` | `str` | `'auto'` | DeepSeek-V4 sparse prefill backend. 'auto' and 'flashmla_sparse' use the existing BF16 sparse prefill path; 'flashmla_sparse_q8' enables the Q8KV8 sparse prefill path. |
| `dsa_triton_union` | `int` | `0` | Union group size for --dsa-prefill-backend triton_sparse_mla: 0 disables, 2 or 4 make G adjacent query tokens share one gathered index set (mathematically exact; an ownership mask restores each token's own softmax support). |
| `dsa_decode_backend` | `Optional[str]` | `None` | DSA (DeepSeek Sparse Attention) decode backend. If not specified, auto-detects based on hardware and kv_cache_dtype. |
| `dsv4_attn_backend` | `str` | `'auto'` | DeepSeek V4 attention backend. 'auto' (default) resolves to 'flashmla_mega' where it is supported and 'flashmla' otherwise. 'trtllm' (opt-in, SM100/SM103 with FP8 KV cache) switches the SWA/compressed KV pools to a uniform 512-dim FP8 layout and runs decode and sparse prefill through the flashinfer trtllm-gen sparse MLA kernel. 'flashmla_mega' (DeepSeek-V4.1 on SM100/SM103) runs the fused Q-RoPE + sparse attention + inverse-RoPE + MXFP8 FlashMLA kernel. The backend choice is shared by prefill and decode. |
| `dsa_paged_mqa_logits_backend` | `str` | `'auto'` | DSA indexer paged MQA logits kernel backend. Options: 'auto' (DeepGEMM on CUDA, aiter on ROCm, LightOp on HCU), 'deepgemm', 'cutedsl' (SM100), 'aiter' (ROCm), 'lightop' (HCU). |
| `dsa_topk_backend` | `str` | `'sgl-kernel'` | DSA indexer top-k backend for the target model. Options: 'sgl-kernel', 'torch', 'flashinfer'. The 'torch' backend currently requires SGLANG_DSA_FUSE_TOPK=false. |
| `disable_flashinfer_autotune` | `bool` | `False` | Disable FlashInfer autotuning. |
| `flashinfer_autotune_skip_ops` | `Optional[List[str]]` | `None` | FlashInfer custom-op identifiers to skip during autotuning. Skipped ops use FlashInfer's heuristic fallback. |
| `triton_attention_reduce_in_fp32` | `bool` | `False` | Cast the intermediate attention results to fp32 to avoid possible crashes related to fp16.This only affects Triton attention kernels. |
| `triton_attention_num_kv_splits` | `int` | `8` | The number of KV splits in flash decoding Triton kernel. Larger value is better in longer context scenarios. The default value is 8. |
| `triton_attention_split_tile_size` | `Optional[int]` | `None` | The size of split KV tile in flash decoding Triton kernel. Used for deterministic inference. |
| `flashinfer_mla_disable_ragged` | `bool` | `False` | Not using ragged prefill wrapper when running flashinfer mla |
| `enable_fused_qk_norm_rope` | `Optional[bool]` | `None` | Fuse q/k normalization and rope rotary embedding into one kernel. By default this is enabled on XPU and disabled elsewhere. Pass --enable-fused-qk-norm-rope or --no-enable-fused-qk-norm-rope to force it either way. |
| `enable_precise_embedding_interpolation` | `bool` | `False` | Enable corner alignment for resize of embeddings grid to ensure more accurate(but slower) evaluation of interpolated embedding values. |
| `enable_deepseek_v4_fp4_indexer` | `bool` | `False` | Enable the experimental FP4 C4 indexer path for DeepSeek V4. Default keeps the existing indexer implementation. |
| `enable_dsa_fused_indexer` | `Optional[bool]` | `None` | Use the four-kernel fused DSA indexer decode path in place of the 12-launch aiter/torch chain. By default this is enabled wherever it is supported -- gfx950 (MI355X) with aiter preshuffle and an fp8 e4m3fn index cache -- and the runtime declines with a logged reason wherever any of that is missing. Pass --no-enable-dsa-fused-indexer to force the standard path. |
| `pack_paged_kv_to_varlen` | `Literal['auto', 'on', 'off']` | `'auto'` | Control the optional packed paged-KV to varlen attention path. 'auto' uses shape/platform heuristics, 'on' keeps only correctness guards, and 'off' disables the path. |
| `pack_paged_kv_to_varlen_min_kv_tokens` | `int` | `16384` | Minimum total KV tokens for the packed paged-KV auto policy. |
| `pack_paged_kv_to_varlen_min_q_tokens` | `int` | `8192` | Minimum query tokens for the packed paged-KV auto policy. |

### `observability`

来源：[observability.py](../../python/sglang/srt/arg_groups/fields/observability.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `log_level` | `str` | `'info'` | The logging level of all loggers. |
| `log_level_http` | `Optional[str]` | `None` | The logging level of HTTP server. If not set, reuse --log-level by default. |
| `log_requests` | `bool` | `False` | Log metadata, inputs, outputs of all requests. The verbosity is decided by --log-requests-level |
| `log_requests_level` | `int` | `2` | 0: Log metadata (no sampling parameters). 1: Log metadata and sampling parameters. 2: Log metadata, sampling parameters and partial input/output. 3: Log every input/output. |
| `log_requests_format` | `str` | `'text'` | Format for request logging: 'text' (human-readable) or 'json' (structured) |
| `log_requests_target` | `Optional[List[str]]` | `None` | Target(s) for request logging: 'stdout' and/or directory path(s) for file output. Can specify multiple targets, e.g., '--log-requests-target stdout /my/path'. |
| `uvicorn_access_log_exclude_prefixes` | `List[str]` | `msgspec.field(default_factory=list)` | Exclude uvicorn access logs whose request path starts with any of these prefixes. Defaults to empty (disabled). Example: --uvicorn-access-log-exclude-prefixes /metrics /health |
| `crash_dump_folder` | `Optional[str]` | `None` | Folder path to dump requests from the last 5 min before a crash (if any). If not specified, crash dumping is disabled. |
| `show_time_cost` | `bool` | `False` | Show time cost of custom marks. |
| `enable_metrics` | `bool` | `False` | Enable log prometheus metrics. |
| `smg_http_sidecar_port` | `Optional[int]` | `None` | Port for the HTTP sidecar server in legacy SMG gRPC mode (--smg-grpc-mode). Serves Prometheus metrics and profiling endpoints. Defaults to --port + 1. Not used in HTTP mode. |
| `enable_mfu_metrics` | `bool` | `False` | Enable estimated MFU-related prometheus metrics. |
| `enable_metrics_for_all_schedulers` | `bool` | `False` | Enable --enable-metrics-for-all-schedulers when you want schedulers on all TP ranks (not just TP 0) to record request metrics separately. This is especially useful when dp_attention is enabled, as otherwise all metrics appear to come from TP 0. |
| `load_snapshot_publish_interval` | `int` | `15` | Publish load snapshot to shared memory every N decode iterations. Prefill and idle always publish immediately. |
| `tokenizer_metrics_custom_labels_header` | `str` | `'x-custom-labels'` | Specify the HTTP header for passing custom labels for tokenizer metrics. |
| `tokenizer_metrics_allowed_custom_labels` | `Optional[List[str]]` | `None` | The custom labels allowed for tokenizer metrics. The labels are specified via a dict in '--tokenizer-metrics-custom-labels-header' field in HTTP requests, e.g., {'label1': 'value1', 'label2': 'value2'} is allowed if '--tokenizer-metrics-allowed-custom-labels label1 label2' is set. |
| `extra_metric_labels` | `Optional[Dict[str, str]]` | `None` | The custom labels for metrics. e.g. '{"label1": "value1", "label2": "value2"}' |
| `bucket_time_to_first_token` | `Optional[List[float]]` | `None` | The buckets of time to first token, specified as a list of floats. |
| `bucket_inter_token_latency` | `Optional[List[float]]` | `None` | The buckets of inter-token latency, specified as a list of floats. |
| `bucket_e2e_request_latency` | `Optional[List[float]]` | `None` | The buckets of end-to-end request latency, specified as a list of floats. |
| `prompt_tokens_buckets` | `Optional[List[str]]` | `None` | The buckets rule of prompt tokens. Supports 3 rule types: 'default' uses predefined buckets; 'tse &lt;middle&gt; &lt;base&gt; &lt;count&gt;' generates two sides exponential distributed buckets (e.g., 'tse 1000 2 8' generates buckets [984.0, 992.0, 996.0, 998.0, 1000.0, 1002.0, 1004.0, 1008.0, 1016.0]).); 'custom &lt;value1&gt; &lt;value2&gt; ...' uses custom bucket values (e.g., 'custom 10 50 100 500'). |
| `generation_tokens_buckets` | `Optional[List[str]]` | `None` | The buckets rule for generation tokens histogram. Supports 3 rule types: 'default' uses predefined buckets; 'tse &lt;middle&gt; &lt;base&gt; &lt;count&gt;' generates two sides exponential distributed buckets (e.g., 'tse 1000 2 8' generates buckets [984.0, 992.0, 996.0, 998.0, 1000.0, 1002.0, 1004.0, 1008.0, 1016.0]).); 'custom &lt;value1&gt; &lt;value2&gt; ...' uses custom bucket values (e.g., 'custom 10 50 100 500'). |
| `gc_warning_threshold_secs` | `float` | `0.0` | The threshold for long GC warning. If a GC takes longer than this, a warning will be logged. Set to 0 to disable. |
| `decode_log_interval` | `int` | `40` | The log and metrics reporting interval (in decode iterations) for decode batches. |
| `enable_request_time_stats_logging` | `bool` | `False` | Enable per request time stats logging |
| `kv_events_config` | `Optional[str]` | `None` | Config in json format for NVIDIA dynamo KV event publishing. Publishing will be enabled if this flag is used. Runtime-load publishing for load-aware routers is a separate opt-in; see --load-publish-endpoint. Set replay_endpoint (e.g. tcp://*:5558) to let routers re-fetch dropped batches; /server_info advertises its port. |
| `load_publish_endpoint` | `Optional[str]` | `None` | Opt in to the runtime-load PUB socket that load-aware routers subscribe to. Off by default (unset or 'off'). Use 'auto' to reserve the dp_size ports packed after the --kv-events-config range, or a wildcard-host TCP address (e.g. tcp://*:6000) to place it explicitly; rank r binds port+r and /server_info advertises the base under the kv_events block. Requires --kv-events-config to describe a publisher (routers discover the base through /server_info); startup fails if this is set without one, is not bindable, or overlaps the KV range. Note: 'auto' reserves 2*dp_size ports from the KV base — space co-hosted engines accordingly. The router-facing update cadence follows --load-snapshot-publish-interval (shared to avoid double-collecting the snapshot), so a large value there also staleness-caps this feed. |
| `enable_forward_pass_metrics` | `bool` | `False` | Enable per-iteration forward pass metrics via ZMQ IPC. External consumers (e.g. Dynamo planner) subscribe to the IPC endpoint exposed in server_args.forward_pass_metrics_ipc_name. |
| `forward_pass_metrics_worker_id` | `str` | `''` | argparse.SUPPRESS |
| `forward_pass_metrics_ipc_name` | `Optional[str]` | `None` | argparse.SUPPRESS |
| `enable_trace` | `bool` | `False` | Enable opentelemetry trace |
| `trace_modules` | `str` | `'request'` | Select the components to trace. Available options are 'request' and 'mooncake'. Format: &lt;module1 name&gt;,&lt;module2 name&gt;,... |
| `otlp_traces_endpoint` | `str` | `'localhost:4317'` | Config opentelemetry collector endpoint if --enable-trace is set. format: &lt;ip&gt;:&lt;port&gt; |
| `otlp_service_name` | `Optional[str]` | `None` | Service name for OTLP traces (displayed as 'service.name' in trace backends). If unset, falls back to the OTEL_SERVICE_NAME env var, then to 'sglang'. |
| `export_metrics_to_file` | `bool` | `False` | Export performance metrics for each request to local file (e.g. for forwarding to external systems). |
| `export_metrics_to_file_dir` | `Optional[str]` | `None` | Directory path for writing performance metrics files (required when --export-metrics-to-file is enabled). |
| `stat_loggers` | `Optional[Dict[str, type]]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `kv_canary` | `str` | `'none'` | KV cache canary mode. 'none' disables the canary (default). 'log' prints them while the server keeps running (production-safe). 'raise' fails the server on the first detected mismatch (CI lane). |
| `kv_canary_real_data` | `str` | `'none'` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `kv_canary_sweep_interval` | `int` | `0` | Every N forward steps, run a full-pool sweep. |
| `debug_tensor_dump_output_folder` | `Optional[str]` | `None` | The output folder for dumping tensors. In Eagle mode, tensor outputs from draft and target models are stored in separate subdirectories ('draft' and 'target'). |
| `debug_tensor_dump_layers` | `Optional[List[int]]` | `None` | The layer ids to dump. Dump all layers if not specified. |
| `debug_tensor_dump_input_file` | `Optional[str]` | `None` | The input filename for dumping tensors |
| `forward_hooks` | `Optional[List[dict[str, Any]]]` | `None` | JSON-formatted forward hook specifications to attach to the model. |
| `msprobe_dump_config` | `Optional[str]` | `None` | The path of the JSON configuration file for msProbe. If specified, enables msProbe dump. |

### `device`

来源：[device.py](../../python/sglang/srt/arg_groups/fields/device.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `device` | `Optional[str]` | `None` | The device to use ('cuda', 'xpu', 'hpu', 'npu', 'cpu', 'musa'). Defaults to auto-detection if not specified. |
| `base_gpu_id` | `int` | `0` | The base GPU ID to start allocating GPUs from. Useful when running multiple instances on the same machine. |
| `gpu_id_step` | `int` | `1` | The delta between consecutive GPU IDs that are used. For example, setting it to 2 will use GPU 0,2,4,... |
| `random_seed` | `Optional[int]` | `None` | The random seed. |
| `mlx_enable_sampling` | `bool` | `False` | MLX backend only: sample decode tokens (temperature / top-k / top-p / min-p) instead of greedy argmax. Sampling runs inside the lazy MLX graph, so it works with the overlap scheduler; first tokens from prefill/extend are sampled too. Greedy requests keep exact argmax behavior. Also enables on the MLX path: grammar vocab masks and custom logit processors (these break decode chaining per step; custom processors run on pure-decode steps only), logit_bias, output logprobs (sampled token / top-k / token_ids; prompt input logprobs are not computed), NaN sanitization (SGLANG_SANITIZE_NAN_LOGITS), and per-request sampling_seed under --enable-deterministic-inference (deterministic within MLX only). Penalties are not applied. |
| `watchdog_timeout` | `float` | `300` | Set watchdog timeout in seconds. If a forward batch takes longer than this, the server will crash to prevent hanging. |
| `soft_watchdog_timeout` | `Optional[float]` | `None` | Set soft watchdog timeout in seconds. If a forward batch takes longer than this, the server will dump information for debugging. |
| `sleep_on_idle` | `bool` | `False` | Reduce CPU usage when sglang is idle. |
| `use_ray` | `bool` | `False` | Use Ray actors for scheduler process management. |
| `custom_sigquit_handler` | `Optional[Callable]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `numa_node` | `Optional[List[int]]` | `None` | Sets the numa node for the subprocesses. i-th element corresponds to i-th subprocess. If unset, will be automatically detected on NUMA systems. |
| `gc_threshold` | `Optional[List[int]]` | `None` | Set the garbage collection thresholds (the collection frequency). Accepts 1 to 3 integers. |

### `parallel`

来源：[parallel.py](../../python/sglang/srt/arg_groups/fields/parallel.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `nccl_port` | `Optional[int]` | `None` | The port for NCCL distributed environment setup. Defaults to a random port. |
| `dist_timeout` | `Optional[int]` | `None` | Set timeout for torch.distributed initialization. |
| `dist_init_addr` | `Optional[str]` | `None` | The host address for initializing distributed backend (e.g., `192.168.0.2:25000`). |
| `gated_launch_port` | `Optional[int]` | `None` | The port of the gated launch control server. When set, every rank blocks right after the distributed environment is initialized, before any sizable GPU allocation, until `POST /gate/activate` is sent to this port on the host of the first rank. This lets an external orchestrator defer the memory hungry part of startup to a safe window. Defaults to None, which disables the gate. |
| `nnodes` | `int` | `1` | The number of nodes. |
| `node_rank` | `int` | `0` | The node rank. |
| `tp_size` | `int` | `1` | The tensor parallelism size. |
| `dcp_size` | `int` | `1` | The decode context parallelism size. |
| `pp_size` | `int` | `1` | The pipeline parallelism size. |
| `pp_max_micro_batch_size` | `Optional[int]` | `None` | The maximum micro batch size in pipeline parallelism. |
| `pp_async_batch_depth` | `int` | `0` | The async batch depth of pipeline parallelism. |
| `dp_size` | `int` | `1` | The number of data-parallel replicas of the model. |
| `attn_dp_size` | `int` | `1` | The attention data parallelism size: the number of data-parallel attention groups inside the TP group, one scheduler each, while the FFN stays tensor parallel. |
| `load_balance_method` | `str` | `'auto'` | The load balancing strategy for data parallelism. |
| `attn_cp_size` | `int` | `1` | The attention context parallelism size. |
| `moe_dp_size` | `int` | `1` | The moe data parallelism size. |
| `dwdp_size` | `int` | `1` | DWDP (Distributed Weight Data Parallelism) group size. When &gt; 1, MoE prefill uses weight prefetch instead of token all-to-all. Must equal tp_size. Only supported with --disaggregation-mode null or prefill. |
| `dcp_comm_backend` | `Optional[str]` | `None` | Communication backend for the decode context-parallel (DCP) attention reduction: 'ag_rs' (AllGather + ReduceScatter), 'a2a' (one All-to-All exchange of output+LSE, then a local LSE combine), or 'fi_a2a' (FlashInfer MNNVL All-to-All kernel; requires Blackwell and a DCP group within one MNNVL domain). Unset resolves to 'fi_a2a' where supported, else 'a2a' on CUDA/ROCm/XPU, else 'ag_rs'. |
| `dcp_replicate_q_proj` | `Optional[bool]` | `None` | For MLA decode context parallelism with the a2a/fi_a2a backend: replicate the Q projection so each DCP rank computes the full-head query locally (redundant projection compute), eliminating the per-layer head-dim all-gather of Q. Trades a small amount of extra GEMM for one fewer collective per layer. Use --no-dcp-replicate-q-proj to disable the model-specific default. |
| `enable_prefill_cp` | `bool` | `False` | Enable context parallelism for the prefill phase. Select the layout with --cp-strategy. |
| `cp_strategy` | `Optional[str]` | `None` | Sharding strategy for prefill CP. 'zigzag' assigns each rank one early and one late sequence block; 'interleave' assigns token indices modulo the CP size. |
| `enable_cp_tp_group_sharing` | `bool` | `False` | (Derived) CP-TP group sharing: prefill CP for hybrid linear-attention models where the CP group is the TP group; the residual stream, attention and indexer are CP-sharded while MoE and linear attention keep TP. Resolved from the model architecture. |
| `mla_kv_prefetch_ring_size` | `int` | `1` | Number of remote Main-KV prefetch slots for DSA LayerSplit (at least one). |
| `enable_dsa_cache_layer_split` | `bool` | `False` | Split DSA (DeepSeek Sparse Attention) GPU KV/indexer cache layers across context-parallel ranks to reduce per-rank KV memory. Currently only supported with the mooncake transfer backend (mooncake / mooncake_tcp); mori/nixl support will be added later by the community. |
| `enable_dsa_prefill_context_parallel` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `dsa_prefill_cp_mode` | `str` | `'round-robin-split'` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `enable_prefill_context_parallel` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `prefill_cp_mode` | `str` | `'in-seq-split'` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `enable_cp_cache_layer_split` | `bool` | `False` | Split DeepSeek V4.1 prefill SWA and compressed KV layers across CP ranks. Requires interleave CP and Mooncake PD transfer. |
| `enable_cp_decode_attn_tp` | `bool` | `False` | Enable attention tensor-parallel weight slicing during decode under context parallel (cp_size&gt;1). Slices the replicated attention linears to the local CP partition, eliminating redundant decode GEMMs. |
| `enable_kv_cache_sharding` | `bool` | `False` | Shard at-rest KV cache storage at page granularity across the group that currently replicates it (attention-CP ranks for GQA models under prefill CP; attention-TP ranks for MLA models), multiplying the group's unique KV capacity. Prefill workers of PD disaggregation only. |
| `enable_dp_attention` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `enable_dp_attention_local_control_broadcast` | `bool` | `False` | With DP-attention, send control messages to every DP group leader and broadcast within attn_tp_group instead of the full tp_group. Eliminates a costly all-ranks gloo sync on every scheduler iteration. |
| `enable_dp_lm_head` | `bool` | `False` | Enable vocabulary parallel across the attention TP group to avoid all-gather across DP groups, optimizing performance under DP attention. |
| `enable_tp_lm_head_all_to_all` | `Optional[bool]` | `None` | Use all-to-all instead of TP all-gather followed by DP scatter for the TP-sharded LM head under DP attention. By default this is enabled only on decode-only PD nodes with pure DP attention (tp_size == attn_dp_size &gt; 1 and attn_cp_size == 1), and disabled on prefill-only and colocated nodes. Pass --no-enable-tp-lm-head-all-to-all to opt out. The path is incompatible with --enable-dp-lm-head; batches without an equal padded row count fall back to the existing all-gather path. |
| `enable_attn_tp_input_scattered` | `bool` | `False` | Allow input of attention to be scattered when only using tensor parallelism, to reduce the computational load of operations such as qkv latent. |
| `enable_shared_experts_attn_tp` | `bool` | `False` | Shard shared expert weights across the attention TP group when using an expert-parallel all-to-all backend. |
| `shared_experts_tp_size` | `Optional[int]` | `None` | Shared-expert TP size for Kimi-K3 with an expert-parallel all-to-all backend. Must divide attention TP size. Overrides --enable-shared-experts-attn-tp when set; 1 replicates the weights. |
| `enable_dense_mlp_attn_tp` | `bool` | `False` | Shard dense MLP weights across the attention TP group under DP attention. |
| `enable_layernorm_sp` | `bool` | `False` | Enable Megatron-style sequence parallelism (arXiv:2205.05198) for the LayerNorm/residual regions under pure tensor parallelism: the row-parallel all-reduce becomes reduce-scatter + all-gather, so LayerNorm runs on sequence-sharded activations with no extra communication volume. Prefill only; supports Qwen3 dense and Muse Spark ModelOpt NVFP4 with TP4/EP4 or TP8/EP8 with FlashInfer A2A or MegaMoE. Muse Spark requires the FlashInfer TRT-LLM MoE runner and NVLink/NVSwitch. |
| `enable_megamoe_for_layernorm_sp` | `bool` | `False` | Use fused MegaMoE for Muse Spark NVFP4 TP4/EP4 or TP8/EP8 LayerNorm-SP prefill, including BF16 excluded layers. Decode retains the FlashInfer TRT-LLM MoE runner and all-reduce, sharing expert weights with prefill. Requires --enable-layernorm-sp, DeepGEMM with post-expert normalization, and NVLink/NVSwitch. No FlashInfer A2A backend is required when enabled. |
| `disable_attn_tp_gather` | `bool` | `False` | Disable scheduler-side attn_tp_gather (the upstream SP path that pads num_tokens to attn_tp_size and pre-allocates a gathered buffer). Use for models that manage SP scatter/gather at the model level (e.g., perform their own all_gather/reduce_scatter inside attention) and do not consume the upstream gathered_buffer. Without this, the cuda graph runner pads num_tokens to attn_tp_size, which can cause kernel autotuners to select wrong-sized variants at small batches. |
| `enable_p2p_check` | `bool` | `False` | Enable P2P check for GPU access, otherwise the p2p access is allowed by default. |
| `ep_size` | `int` | `1` | The expert parallelism size. |
| `moe_dense_tp_size` | `Optional[int]` | `None` | TP size for MoE dense MLP layers. This flag is useful when, with large TP size, there are errors caused by weights in MLP layers having dimension smaller than the min dimension GEMM supports. |
| `ep_join_rank_offset` | `int` | `0` | Global rank offset of an elastic EP joining group. Scale joiners must set this to the current effective EP size. |
| `elastic_ep_initial_size` | `Optional[int]` | `None` | EP size used to define the immutable per-rank expert storage layout. Scale joiners must use the primary deployment's launch-time EP size. |
| `max_ep_size` | `Optional[int]` | `None` | Maximum EP size the server can scale to at runtime. Pre-allocates active-rank state and backend buffers to this size. Defaults to the launch-time world size. |
| `minimax_opt` | `bool` | `False` | Enable MiniMax M2 sequence-parallel prefill optimization over TP ranks. |
| `hy3_sp` | `bool` | `False` | Enable Hunyuan V3 sequence parallelism over TP ranks. |

### `memory`

来源：[memory.py](../../python/sglang/srt/arg_groups/fields/memory.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `radix_eviction_policy` | `str` | `'lru'` | The eviction policy of radix trees. 'lru' stands for Least Recently Used, 'lfu' stands for Least Frequently Used, 'slru' stands for Segmented Least Recently Used, 'priority' evicts lower-priority requests first, and 'tlru' stands for Tail-Optimized LRU (arXiv:2510.15152), which evicts the part of a conversation that cannot affect tail TTFT before falling back to LRU. See https://docs.sglang.io/docs/advanced_features/radix_eviction_policy for what each policy optimizes for. |
| `_radix_eviction_policy_explicitly_set` | `bool` | `False` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `radix_eviction_policy_config` | `Optional[Dict[str, Any]]` | `None` | Tuning parameters for --radix-eviction-policy, as a json object passed to the policy as keyword arguments. 'slru' takes protected_threshold (int, default 2), e.g. '{"protected_threshold": 4}'; 'tlru' takes threshold and next_prompt_estimate (ints, tokens), e.g. '{"threshold": 4096, "next_prompt_estimate": 512}'. An unrecognized key fails at startup, naming the key and the policy. See https://docs.sglang.io/docs/advanced_features/radix_eviction_policy#policy-parameters for the full parameter list. |
| `disable_radix_cache` | `bool` | `False` | Disable RadixAttention for prefix caching. |
| `enable_page_major_kv_layout` | `bool` | `False` | Store the Mamba state and full/SWA KV caches as one entry per token slot, holding every layer's state, in a single page-granular buffer instead of one buffer per layer. Implied by --enable-unified-memory, and currently supported only with it. |
| `enable_unified_memory` | `bool` | `False` | Replace the statically-partitioned hybrid-model pools (full-attn KV + SWA/Mamba state) with one byte buffer split dynamically between sub-pools. Requires stride-aware attention, linear-attention and Mamba backends; the allowed backends and the supported PD-disaggregation and speculative-decoding configurations are validated at startup. |
| `enable_session_radix_cache` | `bool` | `False` | Track per-session references on UnifiedRadixCache KV: eviction consumes unreferenced entries before referenced ones, and closing a session only dereferences its KV. |
| `radix_cache_backend` | `Optional[str]` | `None` | Name of a radix-cache backend previously registered via register_radix_cache_backend. Omit this flag to use the built-in default cache selection chain. |
| `enable_hierarchical_cache` | `bool` | `False` | Enable hierarchical cache |
| `hicache_host_memory_mode` | `str` | `'cache'` | Whether host memory is a persistent HiCache tier (cache) or a transient staging buffer between GPU and the storage backend (buffer_only). buffer_only requires --hicache-storage-backend. |
| `hicache_ratio` | `Optional[float]` | `None` | The ratio of the size of host KV cache memory pool to the size of device pool. Defaults to 2.0 in cache mode, 1.2 in buffer_only mode, or 0.2 for backup-only host-pool decode retraction. |
| `hicache_size` | `int` | `0` | The size of host KV cache memory pool in gigabytes. Overrides --hicache-ratio in either host memory mode. |
| `hicache_host_memory_fraction` | `Optional[float]` | `0.8` | Fraction of the available host memory, bounded by visible cgroup memory.max/memory.high or v1 memory limits (after a 10 GiB reserve) that the HiCache host pools of all ranks on this machine may use. Applies only when neither --hicache-ratio nor --hicache-size is set: the default ratio is then reduced until the pools fit. Lower it when several engines share a memory cgroup. |
| `hicache_write_policy` | `str` | `'write_through'` | The write policy of hierarchical cache. |
| `hicache_io_backend` | `str` | `'kernel'` | The IO backend for KV cache transfer between CPU and GPU |
| `hicache_mem_layout` | `str` | `'page_first'` | The layout of host memory pool for hierarchical cache. |
| `hicache_storage_backend` | `Optional[str]` | `None` | The storage backend for hierarchical KV cache. Built-in backends: file, mooncake, npu_memcache, hf3fs, nixl, aibrix, tensorcast, seaweedfs. For dynamic backend, use --hicache-storage-backend-extra-config to specify: backend_name (custom name), module_path (Python module path), class_name (backend class name). |
| `hicache_storage_prefetch_policy` | `str` | `'timeout'` | Control when prefetching from the storage backend should stop. |
| `hicache_storage_backend_extra_config` | `Optional[str]` | `None` | A dictionary in JSON string format, or a string starting with a leading '@' and a config file in JSON/YAML/TOML format, containing extra configuration for the storage backend. |
| `hicache_storage_prefetch_retry_poll_interval` | `int` | `8` | Scheduling passes a queued request waits before its storage availability check is re-issued, when the prefetch found nothing and a backup may still be committing (under load the first check can run before it does). A re-issue that waits on staging or a moved match instead goes out on the next pass. Only passes that reach prefill scheduling count. 0 disables miss retries; known-hit deferrals are always re-issued. |
| `hicache_storage_prefetch_retry_max_attempts` | `int` | `8` | Storage availability re-issues a queued request may make, paced miss polls and immediate re-issues alike; past the cap it is admitted with whatever the device holds. 0 disables re-issues. |
| `enable_unified_cache_external_linker` | `bool` | `False` | Link UnifiedRadixCache directly to an external KV store (direct L3), with no host cache tier. |
| `unified_cache_external_linker_backend` | `str` | `'mooncake'` | Storage backend for --enable-unified-cache-external-linker. |
| `enable_linker_mla_dedup` | `bool` | `False` | Load replicated MLA KV on rank 0 and broadcast each layer with the Mooncake linker. |
| `mooncake_page_wise_load_threshold` | `int` | `10` | Minimum number of Mooncake direct-linker keys that switches loading from the layer-wise flow to the complete-page flow. |
| `mooncake_enable_page_wise_load` | `bool` | `False` | Enable page-wise loading for Mooncake direct-linker. When enabled, switches from layer-wise flow to complete-page flow based on key count threshold. |
| `mooncake_enable_waiting_queue_dfs_prefetch` | `bool` | `False` | Prefetch Mooncake DFS objects into its pinned session cache while requests wait in the FCFS scheduler queue. Hold admission until the prefetch is ready on all ranks; failures use the normal external load path. |
| `mooncake_waiting_queue_dfs_prefetch_max_requests` | `int` | `8` | Maximum number of preparing, queued, reading, or ready Mooncake waiting-queue DFS-prefetch requests retained per scheduler rank. |
| `mooncake_waiting_queue_dfs_prefetch_workers` | `int` | `2` | Maximum number of background workers reading Mooncake DFS objects for waiting-queue prefetch. Capped by the request limit. |
| `mooncake_waiting_queue_dfs_prefetch_max_bytes` | `int` | `1073741824` | Maximum estimated active pinned-buffer capacity for waiting-queue DFS prefetch per scheduler rank. |
| `enable_hisparse` | `bool` | `False` | Enable hierarchical sparse attention |
| `hisparse_config` | `Optional[str]` | `None` | A dictionary in JSON string format for hierarchical sparse attention configuration. Example: '{"top_k": 2048, "device_buffer_size": 4096, "host_to_device_ratio": 2}' |
| `enable_lmcache` | `bool` | `False` | Using LMCache as an alternative hierarchical cache solution |
| `lmcache_config_file` | `Optional[str]` | `None` | Path to the LMCache YAML configuration file |
| `enable_flexkv` | `bool` | `False` | Route the default RadixCache through FlexKV's KVManager for host-tier (CPU / SSD / Remote) KV cache offload. Equivalent to --radix-cache-backend=flexkv but also participates in the auto-selection chain alongside --enable-lmcache. |
| `flexkv_config_file` | `Optional[str]` | `None` | Path to the FlexKV YAML / JSON configuration file. Equivalent to setting the FLEXKV_CONFIG_PATH environment variable. |

### `schedule`

来源：[schedule.py](../../python/sglang/srt/arg_groups/fields/schedule.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `mem_fraction_static` | `Optional[float]` | `None` | The fraction of the memory used for static allocation (model weights and KV cache memory pool). Use a smaller value if you see out-of-memory errors. |
| `max_running_requests` | `Optional[int]` | `None` | The maximum number of running requests. |
| `max_queued_requests` | `Optional[int]` | `None` | The maximum number of queued requests. This option is ignored when using disaggregation-mode. |
| `max_total_tokens` | `Optional[int]` | `None` | 'The maximum number of tokens in the memory pool. If not specified, it will be automatically calculated based on the memory usage fraction. This option is typically used for development and debugging purposes.' + f'\n\n{human_readable_int.__doc__}' |
| `chunked_prefill_size` | `Optional[int]` | `None` | The maximum number of tokens in a chunk for the chunked prefill. Setting this to -1 means disabling chunked prefill. |
| `prefill_decode_interval` | `Optional[int]` | `None` | The number of decode rounds to run after a prefill batch before scheduling the next prefill. By default, this is disabled except for profiled Qwen3-VL serving configurations on Hopper. In data-parallel attention mode, the interval is synchronized across all DP ranks. Set to 0 to disable. |
| `enable_dynamic_chunking` | `bool` | `False` | Enable dynamic chunk size adjustment for pipeline parallelism. When enabled, chunk sizes are dynamically calculated based on fitted function to maintain consistent execution time across chunks. |
| `max_prefill_tokens` | `int` | `16384` | "The maximum number of tokens in a prefill batch. The real bound will be the maximum of this value and the model's maximum context length." + f'\n\n{human_readable_int.__doc__}' |
| `prefill_max_requests` | `Optional[int]` | `None` | The maximum number of requests in a prefill batch. If not specified, there is no limit. |
| `schedule_policy` | `str` | `'fcfs'` | The scheduling policy of the requests. |
| `enable_priority_scheduling` | `bool` | `False` | Enable priority scheduling. Requests with higher priority integer values will be scheduled first by default. |
| `disable_priority_preemption` | `bool` | `False` | Disable priority scheduling preemption. |
| `default_priority_value` | `Optional[int]` | `None` | Default priority for requests without explicit priority. |
| `abort_on_priority_when_disabled` | `bool` | `False` | If set, abort requests that specify a priority when priority scheduling is disabled. |
| `schedule_low_priority_values_first` | `bool` | `False` | If specified with --enable-priority-scheduling, the scheduler will schedule requests with lower priority integer values first. |
| `priority_scheduling_preemption_threshold` | `int` | `10` | Minimum difference in priorities for an incoming request to have to preempt running request(s). |
| `retraction_policy` | `str` | `'length'` | The decode retraction policy to use when the KV cache is full. 'length' preserves the existing behavior and retracts short-output, long-input requests first. 'priority' retracts lower-priority requests first, using the same priority direction as priority scheduling. |
| `schedule_conservativeness` | `float` | `1.0` | How conservative the schedule policy is. A larger value means more conservative scheduling. Use a larger value if you see requests being retracted frequently. |
| `page_size` | `Optional[int]` | `None` | The number of tokens in a page. |
| `c128_page_size` | `int` | `16` | The physical page size of the NPU DSV4 C128 KV cache. Must be a positive multiple of 16. |
| `swa_full_tokens_ratio` | `Optional[float]` | `None` | The ratio of SWA layer KV tokens / full layer KV tokens, regardless of the number of swa:full layers. It should be between 0 and 1. E.g. 0.5 means if each swa layer has 50 tokens, then each full layer has 100 tokens. |
| `_swa_full_tokens_ratio_explicitly_set` | `Optional[bool]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `swa_prefix_tails` | `Optional[int]` | `None` | When the SWA KV pool is sized from the request cap (DeepSeek-V4 family), how many radix-cached prefix tails it keeps room for. Each tail is one sliding window plus one page. Default: 4 x max_running_requests per attention-DP rank, multiplied by num_layers // draft_layers under encoder SWA bounded replay with DSpark (only draft layers are paged there); 0 when the radix cache is disabled. |
| `disable_hybrid_swa_memory` | `bool` | `False` | Disable the hybrid SWA memory pool. |
| `prefill_only_disable_kv_cache` | `bool` | `False` | Skip the physical KV cache allocation for embedding-mode prefill-only workloads. Currently only valid with --is-embedding, --chunked-prefill-size=-1, --disable-radix-cache, an FA prefill backend, and non-FP4 KV cache so the fa_skip_kv_cache path is active (no layer reads or writes the cache). Other prefill-only workloads such as scoring/MIS may benefit from this later once their attention paths stop using paged KV. Scheduler admission accounting is unchanged; per-layer K/V tensors are sized to (page_size, head_num, head_dim) placeholders so GPU memory is not wasted. |
| `disable_chunked_prefix_cache` | `bool` | `False` | Disable chunked prefix cache feature for deepseek, which should save overhead for short sequences. |
| `disable_overlap_schedule` | `bool` | `False` | Disable the overlap scheduler, which overlaps the CPU scheduler with GPU model worker. |
| `num_continuous_decode_steps` | `int` | `1` | Run multiple continuous decoding steps to reduce scheduling overhead. This can potentially increase throughput but may also increase time-to-first-token latency. The default value is 1, meaning only run one decoding step at a time. |
| `scheduler_recv_interval` | `int` | `1` | The interval to poll requests in scheduler. Can be set to &gt;1 to reduce the overhead of this. |
| `enable_mixed_chunk` | `bool` | `False` | Enabling mixing prefill and decode in a batch when using chunked prefill. |
| `max_mamba_cache_size` | `Optional[int]` | `None` | The maximum size of the mamba cache. |
| `mamba_full_memory_ratio` | `Optional[float]` | `None` | The ratio of mamba state memory to full kv cache memory. |
| `enable_prefill_delayer` | `bool` | `False` | Enable prefill delayer for DP attention to reduce idle time. |
| `prefill_delayer_max_delay_passes` | `int` | `30` | Maximum forward passes to delay prefill. |
| `prefill_delayer_token_usage_low_watermark` | `Optional[float]` | `None` | Token usage low watermark for prefill delayer. |
| `prefill_delayer_forward_passes_buckets` | `Optional[List[float]]` | `None` | Custom buckets for prefill delayer forward passes histogram. 0 and max_delay_passes-1 will be auto-added. |
| `prefill_delayer_wait_seconds_buckets` | `Optional[List[float]]` | `None` | Custom buckets for prefill delayer wait seconds histogram. 0 will be auto-added. |
| `prefill_delayer_queue_min_ratio` | `Optional[float]` | `None` | Opt-in to the adaptive queue-based delay trigger (independent of the slot-based one). Delays prefill until the waiting queue reaches min(running_req * ratio, prefill_max_requests), falling back to the observed max_prefill_bs when no request limit is set. Unset (default) keeps the original slot-only behavior. Typical: 0.1 ~ 0.5. |
| `prefill_delayer_max_delay_ms` | `Optional[float]` | `None` | Wall-clock cap (ms) on a single queue-trigger delay; once exceeded, prefill is force-released to bound worst-case TTFT. Only consulted when --prefill-delayer-queue-min-ratio is set. Typical: 1000 ~ 5000; defaults to 5000 if unset. |
| `min_free_slots_delay` | `Optional[int]` | `None` | Hold new prefills until at least N running-request slots have freed up, so they are admitted in one batch instead of one at a time. Useful when each admission is disproportionately expensive, e.g. speculative decoding with a separate draft prefill pass. An explicit value always wins, capped by max-running-requests (1 disables). When unset, DFlash workloads auto-enable the formula; other workloads stay disabled. Not supported with pipeline parallelism. |
| `enable_prefill_idle_coalescing` | `bool` | `False` | When the engine is idle, briefly delay its first prefill batch so concurrently arriving requests can join it. Queue growth resets a short settle window, allowing natural BS2/4/8/16/32 formation. Does not affect refill scheduling while a batch is running. Disabled by default. |
| `prefill_idle_coalesce_max_delay_ms` | `float` | `50.0` | Maximum wall-clock delay in milliseconds for idle first-request coalescing. Once reached, the single request is released. |
| `prefill_idle_coalesce_settle_ms` | `float` | `10.0` | Queue quiet time in milliseconds before releasing an idle batch containing at least two requests. Queue growth resets this timer. |
| `prefill_idle_coalesce_burst_max_delay_ms` | `float` | `500.0` | Maximum total idle coalescing delay in milliseconds after a second request has formed a burst. This is separate from the smaller single-request delay bound. |
| `prefill_idle_coalesce_max_batch_size` | `int` | `32` | Maximum request count collected by idle prefill coalescing. The batch is released immediately at this size; ordinary scheduler token and KV capacity checks still apply. |

### `exec.features`

来源：[exec_.py](../../python/sglang/srt/arg_groups/fields/exec_.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_fp32_lm_head` | `bool` | `False` | If set, the LM head outputs (logits) are in FP32. |
| `enable_tf32_matmul` | `Optional[bool]` | `None` | Enable float32 matmuls to use TensorFloat32 precision for better performance (via torch.set_float32_matmul_precision). CUDA only. Defaults to the model's preference, otherwise disabled. |
| `enable_memory_saver` | `bool` | `False` | Allow saving memory using release_memory_occupation and resume_memory_occupation |
| `enable_weights_cpu_backup` | `bool` | `False` | Save model weights (both main model and draft model, if any) to CPU memory during release_weights_occupation and resume_weights_occupation |
| `enable_draft_weights_cpu_backup` | `bool` | `False` | Save draft model weights to CPU memory during release_weights_occupation and resume_weights_occupation |
| `enable_custom_logit_processor` | `bool` | `False` | Enable users to pass custom logit processors to the server (disabled by default for security) |
| `enable_watermark` | `bool` | `False` | Enable Aaronson-Gumbel text watermarking. |
| `watermark_config` | `Optional[str]` | `None` | Watermark settings as a JSON file path or an inline JSON object with optional key, key_b, context_window, mixing_probability, max_probability, default_enabled, and enforce_all fields. |
| `watermark_key` | `Optional[str]` | `None` | Resolved from --watermark-config. |
| `watermark_key_b` | `Optional[str]` | `None` | Resolved from --watermark-config. |
| `watermark_context_window` | `int` | `4` | Resolved from --watermark-config. |
| `watermark_mixing_probability` | `float` | `0.5` | Resolved from --watermark-config. |
| `watermark_max_probability` | `float` | `1.0` | Resolved from --watermark-config. |
| `watermark_default_enabled` | `bool` | `False` | Resolved from --watermark-config. |
| `watermark_enforce_all` | `bool` | `False` | Resolved from --watermark-config. |
| `enable_return_hidden_states` | `bool` | `False` | Enable returning full hidden states with responses. Equivalent to `--return-hidden-states-mode full`. |
| `return_hidden_states_mode` | `Optional[str]` | `None` | Set the maximum hidden-state return mode supported by the server. `last` allows requests with return_hidden_states=False or `last`; `full` also allows return_hidden_states=True. |
| `enable_return_routed_experts` | `bool` | `False` | Enable returning routed experts of each layer with responses. |
| `enable_return_indexer_topk` | `bool` | `False` | Enable returning indexer topk indices of layers with indexer with responses. |
| `enable_encoder_swa_bounded_replay` | `bool` | `False` | DeepSeek-V4.1 encoder SWA bounded replay: cache Main KV and Indexer keys only, rebuild request-owned SWA windows on prefix hits. Experimental; CUDA, gfx950 and HCU. HCU PD requires Mooncake and matching replay configuration on both peers. |
| `enable_decoder_swa_bounded_replay` | `Optional[bool]` | `None` | Enable DeepSeek-V4.1 decoder SWA bounded replay. Defaults on for supported configurations. Not numerically equivalent to full prefill; requests for prompt logprobs compute every prompt row. Use --no-enable-decoder-swa-bounded-replay to retain full prefill, e.g. for RL rollouts whose logprobs must match the trainer. |
| `sampling_mask_max_tokens` | `int` | `4096` | The maximum number of token IDs in a returned sampling mask. Requests are aborted if their realized sampling support exceeds this limit. Use the same value on disaggregated prefill and decode nodes; clients should set top_k below the limit to leave headroom for cutoff ties. |
| `disable_outlines_disk_cache` | `bool` | `False` | Disable disk cache of outlines to avoid possible crashes related to file system or high concurrency. |
| `enable_mis` | `bool` | `False` | Enable Multi-Item Scoring optimization. Combines query and multiple items into a single sequence for efficient batch processing. Requires --attention-backend flashinfer; auto-disables CUDA graph, radix cache, and chunked prefill. |

### `mm`

来源：[mm.py](../../python/sglang/srt/arg_groups/fields/mm.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_multimodal` | `Optional[bool]` | `None` | Enable the multimodal functionality for the served model. If the model being served is not multimodal, nothing will happen |
| `mm_attention_backend` | `Optional[str]` | `None` | Set multimodal attention backend. |
| `enable_broadcast_mm_inputs_process` | `bool` | `False` | Enable broadcast mm-inputs process in scheduler. |
| `enable_prefix_mm_cache` | `bool` | `False` | Enable prefix multimodal cache. Currently only supports mm-only. |
| `mm_enable_dp_encoder` | `Optional[bool]` | `None` | Enabling data parallelism for mm encoder. The dp size will be set to the tp size automatically. |
| `mm_process_config` | `Optional[Dict[str, Any]]` | `None` | Multimodal preprocessing config, a json config contains keys: `image`, `video`, `audio` |
| `mm_processor_worker_num` | `int` | `0` | Number of threads for multimodal processor calls. 0 selects the model-specific default. Only processors with isolated-worker support can use more than one thread. |
| `mm_io_worker_num` | `int` | `0` | Number of threads for multimodal data loading and decoding. 0 selects the model-specific default. SGLANG_IO_WORKERS remains supported as an environment override when this argument is 0. |
| `allowed_media_domains` | `List[str]` | `msgspec.field(default_factory=list)` | Restrict client-supplied HTTP(S) image, video, and audio URLs to these exact hostnames. Redirect destinations are checked against the same allowlist. When unset, remote media from any domain is allowed. |
| `media_url_max_file_size_mb` | `int` | `64` | Maximum size in MiB for one client-supplied remote media download. The limit is enforced while streaming; set to 0 to disable it. |
| `mm_preprocess_cache_size_mb` | `Optional[int]` | `None` | CPU memory budget for content-addressed multimodal preprocessing artifacts. Unset selects a model-specific default (256 MiB for Kimi-K3); 0 disables the cache. The budget is divided across tokenizer workers and does not reserve GPU memory. |
| `trust_mm_content_hashes` | `bool` | `False` | Trust caller-provided multimodal SHA-256 content hashes. This can skip reading media on a hot metadata-cache hit; only enable it when the caller guarantees that hashes identify immutable media bytes. |
| `limit_mm_data_per_request` | `Optional[Union[str, Dict[str, int]]]` | `None` | Limit the number of multimodal inputs per request. e.g. '{"image": 1, "video": 1, "audio": 1}' |
| `enable_mm_global_cache` | `bool` | `False` | Enable global multimodal embedding cache to skip redundant ViT inference. |
| `image_processor_backend` | `Literal['auto', 'torchvision', 'pil']` | `'auto'` | Image processor backend. 'auto' lets Transformers select the best available backend. |
| `mm_global_cache_backend` | `str` | `'mooncake'` | Storage backend for the multimodal global embedding cache. Used when --enable-mm-global-cache is set. |
| `disable_fast_image_processor` | `bool` | `False` | Deprecated. Use --image-processor-backend=pil instead. |
| `mm_feature_transport` | `Optional[Literal['cpu', 'cuda_ipc', 'cuda_vmm']]` | `None` | Transport multimodal features through CPU memory, a bounded CUDA IPC pool, or a bounded CUDA VMM pool. Unset uses cpu except for validated multi-node GB200/GB300 MNNVL models, which use cuda_vmm when an IMEX channel is available. Select cuda_ipc explicitly for single-node GPU transport. GPU transports reserve SGLANG_MM_FEATURE_CACHE_MB (default 1024 MiB) on the base GPU and fall back to CPU transport when the pool is full. |

### `serving`

来源：[serving.py](../../python/sglang/srt/arg_groups/fields/serving.py)。

| 字段 | 声明类型 | 声明默认值 | 源码用途说明 |
|---|---|---|---|
| `enable_response_store` | `bool` | `False` | Enable in-memory Responses storage for retrieval, chaining, and background requests. Disabled by default; unsupported with prefill-decode disaggregation. Storage has no TTL or size limit. |
| `tokenizer_path` | `Optional[str]` | `None` | The path of the tokenizer. |
| `tokenizer_mode` | `str` | `'auto'` | Tokenizer mode. 'auto' will use the fast tokenizer if available, and 'slow' will always use the slow tokenizer. |
| `tokenizer_backend` | `str` | `'huggingface'` | Tokenizer backend. 'huggingface' uses the default HuggingFace tokenizers library, and 'fastokens' uses the fastokens library for faster tokenization. Requires the fastokens package to be installed. |
| `tokenizer_worker_num` | `int` | `1` | The worker num of the tokenizer manager. |
| `detokenizer_worker_num` | `int` | `1` | The worker num of the detokenizer manager. |
| `skip_tokenizer_init` | `bool` | `False` | If set, skip init tokenizer and pass input_ids in generate request. |
| `host` | `str` | `'127.0.0.1'` | The host of the HTTP server. |
| `dp_state_config` | `Optional[str]` | `None` | Path to the Rust P/D group directory JSON configuration. Disabled when unset. |
| `rust_routing_config` | `Optional[str]` | `None` | Path to direct-rank routing v2 JSON (identity, startup coordinator and load subscription). |
| `port` | `int` | `30000` | The port of the HTTP server. |
| `fastapi_root_path` | `str` | `''` | App is behind a path based routing proxy. |
| `smg_grpc_mode` | `bool` | `False` | Use the legacy SMG gRPC server (smg-grpc-servicer) instead of the HTTP server. Replaces the deprecated --grpc-mode. |
| `grpc_mode` | `bool` | `False` | (Deprecated, use --smg-grpc-mode) Legacy SMG gRPC server selector. |
| `grpc_port` | `Optional[int]` | `None` | Port for the native gRPC server, started alongside HTTP. Setting this (or SGLANG_GRPC_PORT) enables the native gRPC server; it is off by default. Follower nodes expose GetServerInfo only. In legacy --smg-grpc-mode this is the SMG server port and defaults to --port + 10000. |
| `grpc_response_timeout_secs` | `int` | `300` | Timeout in seconds waiting for each native gRPC response chunk, including the first. Must be positive. Defaults to 300. |
| `grpc_worker_threads` | `Optional[int]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `sidecar` | `Optional[str]` | `None` | Start a locally managed sidecar against the native gRPC server. The selected module must expose main(argv) and read the resolved native gRPC endpoint from SGLANG_GRPC_ENDPOINT. Requires --grpc-port or SGLANG_GRPC_PORT. |
| `sidecar_args` | `Optional[List[str]]` | `None` | JSON array passed to the selected sidecar module's main(argv) function. --sidecar-shutdown-timeout SECONDS is consumed by SGLang. |
| `skip_server_warmup` | `bool` | `False` | If set, skip warmup. |
| `warmups` | `Optional[str]` | `None` | Specify custom warmup functions (csv) to run before server starts eg. --warmups=warmup_name1,warmup_name2 will run the functions `warmup_name1` and `warmup_name2` specified in warmup.py before the server starts listening for requests |
| `enable_http2` | `bool` | `False` | Use Granian instead of Uvicorn as the ASGI server, enabling HTTP/1.1 and HTTP/2 auto-negotiation. Clients may use h2c (cleartext HTTP/2) or plain HTTP/1.1. Requires 'pip install sglang[http2]'. |
| `http2_max_concurrent_streams` | `int` | `200` | Maximum number of concurrent streams advertised on each HTTP/2 connection (1 to 2^32 - 1). Only applies with --enable-http2. |
| `http2_initial_connection_window_size` | `int` | `1024 * 1024` | Initial connection-level HTTP/2 receive window in bytes (1024 to 2^31 - 1). Only applies with --enable-http2. |
| `ssl_keyfile` | `Optional[str]` | `None` | The file path to the SSL key file. |
| `ssl_certfile` | `Optional[str]` | `None` | The file path to the SSL certificate file. |
| `ssl_ca_certs` | `Optional[str]` | `None` | The CA certificates file. |
| `ssl_keyfile_password` | `Optional[str]` | `None` | The password to decrypt the SSL keyfile. |
| `enable_ssl_refresh` | `bool` | `False` | Enable automatic SSL certificate hot-reloading when cert/key files change on disk. Requires --ssl-certfile and --ssl-keyfile. |
| `api_key` | `Optional[str]` | `None` | Set API key of the server. It is also used in the OpenAI API compatible server. |
| `admin_api_key` | `Optional[str]` | `None` | Set admin API key for sensitive management endpoints (e.g. /hicache/storage-backend/clear). When set, admin endpoints require this key and do NOT accept --api-key. |
| `served_model_name` | `Optional[str]` | `None` | Override the model name returned by the v1/models endpoint in OpenAI API server. |
| `weight_version` | `str` | `'default'` | Version identifier for the model weights. Defaults to 'default' if not specified. |
| `chat_template` | `Optional[str]` | `None` | The buliltin chat template name or the path of the chat template file. This is only used for OpenAI-compatible API server. |
| `trust_request_chat_template` | `bool` | `False` | Allow a request to override the server chat template via its chat_template_kwargs. Off by default for safety. |
| `hf_chat_template_name` | `Optional[str]` | `None` | When the HuggingFace tokenizer has multiple chat templates (e.g., 'default', 'tool_use', 'rag'), specify which named template to use. If not set, the first available template is used. |
| `completion_template` | `Optional[str]` | `None` | The buliltin completion template name or the path of the completion template file. This is only used for OpenAI-compatible API server. only for code completion currently. |
| `file_storage_path` | `Optional[str]` | `None` | The path of the file storage in backend. |
| `enable_cache_report` | `bool` | `False` | Return number of cached tokens in usage.prompt_tokens_details for each openai request. |
| `return_input_ids` | `bool` | `False` | Return prompt (input) token ids on the response-level sglext extension for every chat completion request, as if return_input_ids_in_sglext were set on the request. |
| `return_output_ids` | `bool` | `False` | Return sampled output token ids on the response-level sglext extension for every chat completion request, as if return_output_ids_in_sglext were set on the request. |
| `reasoning_parser` | `Optional[str]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `default_chat_template_kwargs` | `Optional[Dict[str, Any]]` | `None` | Default chat template kwargs applied to every request when not overridden per-request. Keys must match what the model's chat template expects (e.g. enable_thinking, thinking, reasoning_effort). Per-request chat_template_kwargs takes precedence. |
| `strip_thinking_cache` | `bool` | `False` | Skip caching reasoning-model output (thinking + answer) in the radix tree on finish; keep only the prompt prefix. Opt-in: changes cache contents. |
| `enable_strict_thinking` | `bool` | `False` | Enable strict token filtering during the thinking phase. Blocks model-specific excluded tokens (e.g., tool call markers) during reasoning. Requires a grammar backend that supports token filtering. |
| `tool_call_parser` | `Optional[str]` | `None` | 未声明 CLI help；参见该命名空间源码及相关处理器。 |
| `tool_server` | `Optional[str]` | `None` | Either 'demo' or a comma-separated list of tool server urls to use for the model. If not specified, no tool server will be used. |
| `sampling_defaults` | `str` | `'model'` | Where to get default sampling parameters. 'openai' uses SGLang/OpenAI defaults (temperature=1.0, top_p=1.0, etc.). 'model' uses the model's generation_config.json to get the recommended sampling parameters if available. Default is 'model'. |
| `asr_max_buffer_seconds` | `int` | `60` | Maximum seconds of PCM audio the streaming ASR WebSocket handler will accumulate before closing the session with a buffer_overflow error. Guards against OOM when a client streams audio faster than inference can consume it. Default 60s. |
| `asr_max_concurrent_sessions` | `int` | `32` | Maximum number of concurrent realtime ASR WebSocket sessions served by /v1/realtime. New connections beyond this cap are accepted, sent an error{code:too_many_sessions} frame, and closed. Default 32. |
| `preferred_sampling_params` | `Optional[str]` | `None` | json-formatted sampling settings that will be returned in /get_model_info |
| `allow_auto_truncate` | `bool` | `False` | Allow automatically truncating requests that exceed the maximum input length instead of returning an error. |
| `stream_interval` | `int` | `1` | The interval (or buffer size) for streaming in terms of the token length. A smaller value makes streaming smoother, while a larger value makes the throughput higher |
| `batch_notify_size` | `int` | `16` | Number of streaming notifications to batch before yielding to the event loop. Reduces asyncio wakeup overhead under high concurrency. |
| `stream_response_default_include_usage` | `bool` | `False` | Include usage in every streaming response (even when stream_options is not specified). |
| `incremental_streaming_output` | `bool` | `False` | Whether to output as a sequence of disjoint segments. |
| `enable_streaming_session` | `bool` | `False` | Enable streaming session mode and StreamingSession wrapper. |
| `constrained_json_whitespace_pattern` | `Optional[str]` | `None` | (outlines and llguidance backends only) Regex pattern for syntactic whitespaces allowed in JSON constrained output. For example, to allow the model generate consecutive whitespaces, set the pattern to [ ]* |
| `constrained_json_disable_any_whitespace` | `bool` | `False` | (xgrammar and llguidance backends only) Enforce compact representation in JSON constrained output. |
| `constrained_json_max_whitespace_cnt` | `Optional[int]` | `None` | (xgrammar backend only) Max consecutive whitespace chars allowed in JSON constrained output. None means unbounded. |
| `enable_dynamic_batch_tokenizer` | `bool` | `False` | Enable async dynamic batch tokenizer for improved performance when multiple requests arrive concurrently. |
| `dynamic_batch_tokenizer_batch_size` | `int` | `32` | [Only used if --enable-dynamic-batch-tokenizer is set] Maximum batch size for dynamic batch tokenizer. |
| `dynamic_batch_tokenizer_batch_timeout` | `float` | `0.002` | [Only used if --enable-dynamic-batch-tokenizer is set] Timeout in seconds for batching tokenization requests. |
| `enable_tokenizer_batch_encode` | `bool` | `False` | Enable batch tokenization for improved performance when processing multiple text inputs. Do not use with image inputs, pre-tokenized input_ids, or input_embeds. |
| `disable_tokenizer_batch_decode` | `bool` | `False` | Disable batch decoding when decoding multiple completions. |
| `glm_adaptive_max_tokens` | `bool` | `False` | Reduce requested completion tokens to fit the GLM context budget. |
| `glm_check_chat_prompt_length` | `bool` | `False` | Return HTTP 413 when the GLM prompt and completion exceed the context budget. |
| `glm_check_total_num_tokens` | `bool` | `False` | Check that the KV token capacity can hold the configured GLM context length. |
| `glm_decoding_constraint_module` | `Optional[str]` | `None` | Module exporting GLM generation_constraint and get_special_token_config. |
| `glm_disable_nothink` | `bool` | `False` | Reject requests that disable thinking for thinking-only GLM models. |
| `glm_ignore_decoding_constraint_exception` | `bool` | `False` | Log GLM constraint errors and continue without the constraint. |
| `glm_special_token_escape_seed` | `Optional[int]` | `None` | Seed used to escape GLM special token strings while preserving token IDs. |
