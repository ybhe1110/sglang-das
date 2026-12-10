# Rust `/metrics`：指标字段、采集协议与全 rank 覆盖

核对日期：2026-12-10。适用分支：`codex/rust-http-utility-aigate`，基于 `13167723c56a` 及当前工作区修复。本文区分“接口能够导出”和“部署确实产生了指标”，不将源码注册项当作集群实测结果。

相关文档：[服务发现与 rank 范围](SERVER_INFO_API.md)、[v1 负载快照](V1_LOADS_API.md)。

## 1. 接口及覆盖范围

| 路径 | 可用位置 | 响应内容 |
|---|---|---|
| `GET /metrics` | 启用 metrics 的节点基础 HTTP listener | 本节点 Python 多进程文件 + Rust 指标；v2 聚合本节点其他 Rust listener |
| `/metrics/`、`/metrics/{path}` | 同上 | 兼容 metrics 挂载子路径，走相同抓取逻辑 |
| `GET /metrics/rust` | 启用 metrics 的每个 listener | 当前 listener 的 Rust 原生指标；不重复读取 Python 多进程目录 |

必须启用 `--enable-metrics`；关闭时无指标路由（404）。地址通过 `/server_info.observability` 发现。v2 的 `rust_http_metrics_scope` 为 `node`；非 v2 为 `listener`。

**当前 v2 已支持从各节点基础端口覆盖该节点的 Rust DP 服务 rank。** 多节点 Engine 仍需抓取每个节点的基础端口，不能只抓全局 rank 0。这里的 node 是“本 Engine 在本节点的实例”，不是整台物理机上所有 Engine，更不是整个 P/D 池。

完整性还取决于：

1. Rust peer 的抓取是否成功：看 `sglang:rust_http_metrics_rank_up{dp_rank}`。
2. Python 各进程是否启用了对应指标并写入同一个有效目录：没产生的指标无法由 Rust 合并补出来。
3. 是否已产生相关事件：Rust 多数指标是首次观察到后才出现，缺少某条 series 不一定是零。

`/metrics` 用于 Prometheus 周期拉取。Rust 不通过该接口主动向 AIgate 推送负载；AIgate v2 选路使用独立的负载订阅。

## 2. 响应体协议

Content-Type 为 `text/plain; version=0.0.4; charset=utf-8`，不是 JSON。基本结构如下（示例数值为构造数据）：

```text
# HELP sglang:num_requests_total ...
# TYPE sglang:num_requests_total counter
sglang:num_requests_total{engine_type="decode",is_streaming="true",model_name="example"} 12
# TYPE sglang:time_to_first_token_seconds histogram
sglang:time_to_first_token_seconds_bucket{engine_type="decode",is_streaming="true",le="0.1",model_name="example"} 4
sglang:time_to_first_token_seconds_bucket{engine_type="decode",is_streaming="true",le="+Inf",model_name="example"} 12
sglang:time_to_first_token_seconds_sum{engine_type="decode",is_streaming="true",model_name="example"} 3.6
sglang:time_to_first_token_seconds_count{engine_type="decode",is_streaming="true",model_name="example"} 12
sglang:rust_http_metrics_rank_up{dp_rank="0"} 1
sglang:rust_http_metrics_rank_up{dp_rank="1"} 0
```

示例省略中间 histogram buckets；注释 HELP 文本也已简写。部分 Rust worker 指标只有 sample 行，没有 HELP/TYPE 行，应按下表的实际计数语义理解。

| 部分 | 含义 |
|---|---|
| metric name | 指标族名称；主命名空间为 `sglang:` |
| `{label="value"}` | 同一指标的维度；name + 完整标签组确定一条时间序列 |
| 行末数值 | 当前采样值，可能为整数、小数或 Prometheus 特殊浮点值 |
| `# HELP` | 指标说明；不是另一条样本 |
| `# TYPE` | counter/gauge/histogram/summary 等类型元信息 |
| histogram `_bucket{le="x"}` | 观察值 ≤ x 的累计次数；桶相互包含，不能直接相加 |
| histogram `_sum` / `_count` | 观察值之和/次数；时间指标 sum 单位为秒 |
| `le="+Inf"` | 包含全部观察值的最后一桶，应等于 count |

文本没有统一的 JSON `timestamp`、instance ID、TTL 或就绪字段。Prometheus 抓取成功时间不等于 Scheduler 更新了负载；`up=1` 也不保证所有 rank 的内部指标新鲜。

## 3. 内部生成与合并

```text
Python Scheduler / cache / storage 等指标生产者
  → prometheus_client 多进程 mmap 文件
  → 基础 listener 在 blocking worker 中读取/合并（不占 Python GIL）

当前 listener：公共请求生命周期 + HTTP middleware + worker pool
  → Rust 本地计数器/直方图

v2 同节点其他 listener：/metrics/rust + 预期实例 ID 校验
  → 相同 name+labels 的 Rust series 合并

Python 文本 + 已合并 Rust 文本 → /metrics
```

Python 合并遵循其 multiprocess 口径：counter/histogram 累加，gauge 按 `sum`、`min`、`max`、`mostrecent`、`all` 及 live 变体处理。`mostrecent` 按写入时间选值；`all` 可保留 pid 标签。live 语义仍依赖 Python 进程生命周期对文件的管理。损坏文件可被跳过，目录读取失败则返回 500；因此 HTTP 200 并不证明每个 Python 文件都有效。

Rust v2 使用目录中**与自身公布 HTTP IP 相同**的其他成员作为本节点 peer；这依赖正确的节点地址发布。请求携带 peer 自己的实例 ID，并核对响应头 UUID；不跟随重定向。各 peer 750 ms HTTP 超时、含排队最长 1 s、单响应 8 MiB 上限，共享 peer 并发 16；基础抓取并发上限 2。原生指标中相同完整标签的 counter、gauge、histogram bucket/sum/count 相加，HELP/TYPE 去重。

Python 与 Rust 两个来源之间不会按任意相同名称自动去重。正常 Rust 部署中请求生命周期统计由 Rust 接管，不应再启动另一个 Python TokenizerManager 为同一批请求重复写同名请求指标。不同 Engine 也不应错误共享同一个多进程目录。

## 4. 标签契约

下文用 B 表示公共请求标签，用 S 表示额外的流式标签：

| 标签组/字段 | 含义 |
|---|---|
| B：`model_name` | 服务模型名 |
| B：`engine_type` | `prefill`、`decode`、`unified` |
| B：`extra_metric_labels` | 配置提供的附加标签 |
| B：`priority` | 仅启用优先级调度时存在；未赋值可为空字符串 |
| B：允许的 custom labels | 由 `tokenizer_metrics_allowed_custom_labels` 限定；未提供的允许标签可为空 |
| S：`is_streaming` | 字符串 `true` / `false` |
| HTTP：`endpoint` | 匹配的路由模板，未匹配为 `unmatched`，避免直接以任意 URL 扩张标签 |
| HTTP：`method` | HTTP 方法 |
| HTTP：`status_code` | 仅响应计数使用，记录响应头状态码 |
| worker：`lane` | `short`、`long`、`generation` |
| worker/覆盖：`dp_rank` | 实际全局服务 DP rank |

Rust 请求指标通常**没有 dp_rank 标签**，基础端口把同标签的各 rank 值相加。要查看某个 rank 的原生请求指标，可诊断性读取该 rank 的 `/metrics/rust`；正式监控不要同时把它与基础端口聚合值相加。

Python Scheduler 的标签由生产者决定，常见 `model_name`、`engine_type`、`tp_rank`、`pp_rank`、`moe_ep_rank`，以及条件性的 `dp_rank`、`priority`、extra labels。不要假设每条 Python 指标都带 `dp_rank`，也不要假设该标签永远等于 HTTP listener 的全局 attention DP rank。

## 5. Rust 请求生命周期指标全集

下表的指标名前均带 `sglang:`。支持 processor 与 typed 公共链路，共用一次性结束标记。

| 名称 | 类型 | 标签 | 含义/触发条件 |
|---|---|---|---|
| `prompt_tokens_total` | counter | B+S | 收到终结帧时累计其 prompt token |
| `generation_tokens_total` | counter | B+S | 终结帧对应的累计 completion token |
| `num_requests_total` | counter | B+S | 收到终结帧的生成请求数；不等于所有 HTTP 请求数 |
| `cached_tokens_total` | counter | B + `cache_source` | 缓存命中 token；source 为 device/host/storage，缺少明细时回退 total |
| `spec_verify_calls_total` | counter | B | 终结帧报告的 speculative verify 次数，有有效值才增加 |
| `num_so_requests_total` | counter | B | 使用 JSON schema/regex/EBNF/structural tag 的终结请求数 |
| `num_aborted_requests_total` | counter | B | 生命周期 outcome 为 aborted 或 disconnected 的次数 |
| `rust_request_outcomes_total` | counter | B + `outcome` | completed、aborted、disconnected、error，整个生命周期只记一次 |
| `time_to_first_token_seconds` | histogram | B+S | 创建公共请求观察器至首个非 abort 输出帧的耗时；P 不记录 |
| `inter_token_latency_seconds` | histogram | B | 新 token 间隔：帧间耗时除新增 token 数，并按新增数加权；P 不记录 |
| `request_time_per_output_token_seconds` | histogram | B+S | 正常 stop/length 结束且输出 >1 token 时，首帧后耗时/(token数-1)；P 不记录 |
| `e2e_request_latency_seconds` | histogram | B+S | 创建公共请求观察器至终结帧；不包括客户端消费完 SSE 的额外时间 |
| `prompt_tokens_histogram` | histogram | B | 每个终结请求的 prompt token 数 |
| `uncached_prompt_tokens_histogram` | histogram | B | `max(prompt_tokens-cached_tokens, 0)` |
| `generation_tokens_histogram` | histogram | B | 每个终结请求的 completion token 数 |
| `outbound_latency_seconds` | histogram | B | 首帧 Scheduler 单调时钟 emit 时间至 Rust 观察的耗时；有 emit 数据才记录；P 不记录 |
| `get_loads_duration_seconds` | histogram | B 的默认标签值 | HTTP 中间件中 `/v1/loads` 从进入处理到返回响应头的耗时，包含准入校验、SHM 读取及响应构造；也观察错误响应，不含客户端消费 body 的时间 |

### 结束、异常和 PD 口径

- 正常终结帧累计请求/token/长度和 E2E，并记录 completed。
- abort 终结帧仍可携带部分 usage，按该终结帧计数，并记录 aborted；没有终结帧时不能补造 token 或 E2E。
- 错误、取消、流式断连若没有终结帧，记录一次 outcome；aborted/disconnected 同时增加 abort counter，不伪造 `num_requests_total`。
- 输出在公共生命周期中观察，processor/typed 适配器不会各算一次；帧只有元数据且没有新增 token 时，不制造额外 ITL 样本。发生 retraction 导致累计 token 回退时重置相应间隔基准。
- P 保留自己的请求、prompt、终结统计；不写 decode 的 TTFT/ITL/TPOT/outbound。若统计用户请求总数，通常以 D 或入口 AIgate 为口径，不能把 P+D 请求数相加。
- 指标是请求执行实例的统计，不是按 rid 跨进程去重的全池账本；多 choice 子请求、重试和配对两侧都应按具体执行语义解释。

## 6. Rust HTTP 与 worker 指标全集

| 完整名称 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `sglang:http_requests_total` | counter | endpoint、method、extra labels | 进入 HTTP 中间件的请求数，包含发现、负载、抓取及错误请求 |
| `sglang:http_responses_total` | counter | 上述 + status_code | 返回响应头时计数；SSE 后续断连/失败不会把已发出的 200 改成 500 |
| `sglang:http_requests_active` | gauge | endpoint、method、extra labels | 响应 body 生命周期未结束的 HTTP 请求，包含流式；断连/drop 释放 |
| `sglang:routing_keys_active` | gauge | 无 | 当前 listener 活跃 `X-smg-routing-key` 的不同键数，内部引用计数；节点求和不是跨 rank 全局去重 |
| `sglang:rust_http_in_flight` | gauge | lane、dp_rank | worker 已占用的准入槽，包括排队、上传/准备和响应消费阶段，不能当作 GPU running 数 |
| `sglang:rust_http_rejected_total` | counter | lane、dp_rank | 对应 worker lane 拒绝次数 |
| `sglang:rust_http_metrics_rank_up` | gauge | dp_rank | v2 本次基础端口抓取中，该 rank 原生指标读取成功为 1，失败为 0；自身为 1 |

HTTP 中间件覆盖挂载在其内部的主 HTTP 路由；单独合并的 bootstrap registry 路由不应被假定全部纳入这些计数。`routing_keys_active` 初始为 0；其他 series 可能首次事件后才出现。

## 7. histogram 默认桶边界

以下均为有限边界，最后自动加入 `+Inf`。秒与 token 桶不可混用。

| 指标 | 默认有限边界 |
|---|---|
| TTFT | 0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400 |
| E2E | TTFT 的全部边界，再加 600, 1200, 1800, 2400 |
| ITL / TPOT | 0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.060, 0.080, 0.100, 0.200, 0.400, 0.600, 0.800, 1, 2, 4, 6, 8 |
| outbound | 0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100, 0.200, 0.500, 1, 2, 5, 10, 20, 40, 60 |
| get_loads | 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1 |
| prompt / uncached prompt / generation tokens | 100, 300, 500, 700, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 12500, 15000, 17500, 20000, 22500, 25000, 27500, 30000, 35000, 40000, 60000, 80000, 100000, 200000, 300000, 400000, 600000, 800000, 1000000, 1100000 |

`bucket_time_to_first_token`、`bucket_inter_token_latency`、`bucket_e2e_request_latency` 可覆盖对应时间桶，其中 ITL 配置同时作用 TPOT。`prompt_tokens_buckets` / `generation_tokens_buckets` 支持当前 Python 的 default/custom/tse 规则；有效边界会过滤、排序、去重，无有效值时回退默认。跨 rank 聚合直方图要求相同配置；不要混合桶边界不一致的不同部署求分位数。

## 8. Python 生产者导出的指标

Rust 读取 Python 已写出的实际 family，保持名称、标签和多进程合并语义，并非把它们全部重命名成上面的 Rust 列表。主要用途如下：

| 生产者/类别 | 典型内容 | 是否保证出现 |
|---|---|---|
| Scheduler | running/waiting/grammar、吞吐、token pool 容量、cache hit、批次、调度时延 | 受 enable_metrics 和 Scheduler rank 筛选控制 |
| PD Scheduler | P bootstrap/inflight，D prealloc/transfer/host receive，KV 速度/时延等 | 受角色和功能配置控制 |
| speculative | 接受长度/率、verify/draft 统计 | 算法开启并产生数据后 |
| KV / HiCache / storage | 缓存容量、命中、读写、存储后端时延 | 按缓存及存储后端启用 |
| LoRA / expert / encoder | adapter slot、专家分发、多模态编码 | 对应功能启用且生产者创建 |
| Python TokenizerManager | 原 Python 请求指标定义 | Rust 部署通常由 Rust 公共生命周期接管；不能仅因源码有注册就认为还运行该进程 |
| 其他模块 | 动态注册的 feature 指标 | 以实际文本为准，不承诺固定字段数 |

当前 Scheduler 一般在 `attn_tp_rank == 0` 或启用 `enable_metrics_for_all_schedulers` 时采集。因此“多进程文件都合并了”不等于“每个 TP/CP/EP 物理 rank 都独立上报”。更多生产者还有自己的 rank/功能条件。

文末附上 `metrics_collector.py` 的注册目录，包含名字/类型/标签表达式/说明，用于查阅 Python family；表达式型名字需在运行时展开。它是源码目录，不是当前镜像实测清单，也不覆盖其他文件的全部插件指标。

## 9. 错误、部分成功与验收

| 情况 | 结果/处理 |
|---|---|
| 关闭 metrics 或向非基础端口请求完整 metrics | 通常 404；检查发现的 metrics 地址 |
| 抓取并发超过 2 | 503，`metrics scrape capacity exhausted` |
| Python 目录读取/合并任务错误 | 500 |
| 某 Rust rank 超时、身份不匹配、不可达、响应过大 | 基础响应可仍 200；对应 rank_up=0，该 rank 样本缺失 |
| Python 某文件损坏/缺少对应生产者 | 可仍 200；rank_up 只说明 Rust peer 抓取，不能证明 Python 完整性 |
| 携带其他 listener 的实例 ID 抓基础端口 | 可能 409；不能复用推理 rank 的 UUID |

建议实际集群验证：

1. 读取各节点 `/server_info.observability`，每节点只配一个基础抓取目标。
2. 对照该节点 `deployment_info.node_listeners` 的 dp_rank 集合，检查 v2 rank_up 无遗漏且全部为 1。
3. 分别向每个 D rank 发请求，比较基础端口计数增量与对应 `/metrics/rust`；避免同时将两者作为正式累计数据源。
4. 验证正常完成、取消、准备错误、SSE 断连各只增加一次对应 outcome；确认 HTTP active 和 worker in_flight 能回落。
5. 检查 P 没有混入 decode 延迟口径；用户级 QPS 选择 D/AIgate 口径。
6. 阻断某个 rank 的 metrics 访问，确认基础抓取仍有其他 rank 指标且 rank_up=0，而不是所有负载看似归零。
7. 对照 Python 生产者配置检查目标 Scheduler 标签和容量/PD 指标；不能只看 Prometheus 自带 up。

示例 PromQL（按实际标签再加集群/模型过滤）：

```promql
# 缺少原生指标的 rank；完全没有 rank_up series 需另做 absent/目标清单检查
sglang:rust_http_metrics_rank_up == 0

# D 侧终结请求速率，不把 P 侧重复累计
sum by (model_name) (rate(sglang:num_requests_total{engine_type="decode"}[5m]))

# D 侧 TTFT P99，先合桶后计算分位数
histogram_quantile(0.99, sum by (le, model_name) (
  rate(sglang:time_to_first_token_seconds_bucket{engine_type="decode"}[5m])
))
```

## 10. 与 Python 对齐的准确边界

当前实现已覆盖公共生成生命周期、取消/错误/断连 outcome、Python 兼容请求指标、HTTP middleware 和 v2 本节点 Rust rank 聚合，并能导出 Python 多进程目录里已有的指标。**这不等于任意 Python 部署的所有指标都在 Rust 部署中保证存在**：生产者、功能开关、统计阶段、rank 筛选和实际事件都决定响应内容。全节点抓取、rank_up、生产者字段与生命周期实测应一起验收。

## 11. 实现位置

- [metrics 路由与节点聚合](src/api_server/http/metrics.rs)、[路由挂载](src/api_server/http/app.rs)、[HTTP 计时与 body 生命周期](src/api_server/http/observability.rs)。
- [Rust 请求/HTTP 指标和桶](src/utils/request_metrics.rs)、[Python mmap 合并](src/utils/prometheus.rs)。
- [Python 指标注册](../../python/sglang/srt/observability/metrics_collector.py)、[Scheduler 指标更新](../../python/sglang/srt/managers/scheduler_components/metrics_reporter.py)。

## 附录 A：Python 指标注册目录

共 **170 处注册调用**；与正文 Rust 原生指标目录分开。

从当前 `metrics_collector.py` 的 Gauge/Counter/Histogram/Summary 注册调用静态提取；说明保留源码 HELP 原文。动态名字/标签表达式按原样列出。不同条件分支可能重复注册同一名称，列表项数不等于运行时指标族数。

Gauge 未显式指定 multiprocess_mode 时使用 Python 客户端默认；Histogram 的 `_bucket/_sum/_count` 及 Counter 的 `_total` 等按客户端导出规则展开。表内名字是注册表达式，不保证与所有导出后缀完全相同。各生产者的 `labels.keys()` 表示它收到的基础标签集合，不能跨类假定相同。

### `QueueCount`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `(req.priority for req in reqs)` | Counter | `无显式标签` | `客户端默认` |  |

### `SchedulerMetricsCollector`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `sglang:num_running_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of running requests. |
| `sglang:num_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of requests in the waiting queue. |
| `sglang:num_grammar_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of requests in the grammar waiting queue. |
| `sglang:gen_throughput` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The generation throughput (token/s). |
| `sglang:cache_hit_rate` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The prefix cache hit rate. |
| `sglang:decode_sum_seq_lens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The sum of all sequence lengths in decode. |
| `sglang:token_usage` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The token usage. |
| `sglang:full_token_usage` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The token usage for full attention layers. |
| `sglang:swa_token_usage` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The token usage for SWA layers. |
| `sglang:mamba_usage` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The token usage for Mamba layers. |
| `sglang:num_used_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of used tokens. |
| `sglang:kv_available_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of free token slots in the KV cache pool. |
| `sglang:kv_evictable_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of evictable (radix-cached) token slots in the KV cache pool. |
| `sglang:kv_used_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of actively used token slots in the KV cache pool. |
| `sglang:swa_available_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of free token slots in the SWA pool (hybrid-SWA only). |
| `sglang:swa_evictable_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of evictable (radix-cached) token slots in the SWA pool. |
| `sglang:swa_used_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of actively used token slots in the SWA pool. |
| `sglang:mamba_available_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of free state slots in the mamba SSM pool (hybrid-SSM only). |
| `sglang:mamba_evictable_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of evictable (radix-cached) state slots in the mamba SSM pool. |
| `sglang:mamba_used_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of actively used state slots in the mamba SSM pool. |
| `sglang:weight_load_duration_seconds` | Gauge | `[*labels.keys(), 'source']` | `multiprocess_mode=mostrecent` | Wall time of the most recent update_weights_from_&lt;source&gt; call on this scheduler rank (seconds). `source` label is one of: disk, distributed, tensor, ipc. Event-detection via changes(...[&lt;range&gt;]) &gt; 0 — no separate counter needed. |
| `sglang:spec_accept_length` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Mean acceptance length of speculative decoding (accepted drafts + bonus token per forward). |
| `sglang:spec_accept_rate` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Speculative acceptance rate (`accepted drafts / proposed drafts` in batch). |
| `sglang:spec_cap_length` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Mean DSpark confidence-scheduled verify window per verify step, incl the bonus slot (0 when no cap is scheduled). |
| `sglang:spec_block_accept_length` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Mean uncapped full-block accept length per verify step (accept + cap-trimmed drafts; exact only in DSpark cap-accept mode). |
| `sglang:spec_num_steps` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Currently active speculative_num_steps. |
| `sglang:spec_num_draft_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Currently active speculative_num_draft_tokens (decouples from steps under topk&gt;1). |
| `sglang:num_retracted_reqs` | Gauge | `labels.keys()` | `客户端默认` | The number of retracted requests. |
| `sglang:num_retracted_requests_total` | Counter | `labels.keys()` | `客户端默认` | Total number of retracted requests. |
| `sglang:num_retracted_input_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Total number of retracted input tokens. |
| `sglang:num_retracted_output_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Total number of retracted output tokens. |
| `sglang:num_paused_reqs` | Gauge | `labels.keys()` | `客户端默认` | The number of paused requests by async weight sync. |
| `sglang:num_prefill_bootstrap_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of requests in the prefill bootstrap queue. |
| `sglang:num_prefill_inflight_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of requests in the prefill inflight queue. |
| `sglang:num_decode_prealloc_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of requests in the decode prealloc queue. |
| `sglang:num_decode_transfer_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of requests in the decode transfer queue. |
| `sglang:num_decode_host_receive_queue_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Requests in the decode transfer queue receiving into host memory or waiting for device admission. |
| `sglang:num_decode_host_receive_reqs_total` | Counter | `labels.keys()` | `客户端默认` | Total requests admitted to receive prefill KV in host memory. |
| `sglang:num_decode_deferred_kv_release_reqs` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of failed decode requests whose KV allocations are held pending drain acknowledgement, including quarantined releases. |
| `sglang:decode_deferred_kv_release_seconds` | Histogram | `labels.keys()` | `buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 120, 300)` | Histogram of time spent holding deferred decode KV releases. |
| `sglang:decode_deferred_kv_release_total` | Counter | `list(labels.keys()) + ['outcome']` | `客户端默认` | Total deferred decode KV release resolution attempts. |
| `sglang:kv_transfer_speed_gb_s` | Histogram | `labels.keys()` | `buckets=(0.1, 0.5, 1, 5, 10, 25, 50, 100, 200, 400)` | Histogram of KV cache transfer speed in GB/s. |
| `sglang:kv_transfer_latency_ms` | Histogram | `labels.keys()` | `buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)` | Histogram of KV cache transfer latency in ms. |
| `sglang:pending_prealloc_token_usage` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The token usage for pending preallocated tokens (not preallocated yet). |
| `sglang:pre_allocated_token_usage` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The token usage for pre-allocated tokens (already allocated, transferring KV). |
| `sglang:num_bootstrap_failed_reqs_total` | Counter | `labels.keys()` | `客户端默认` | The number of bootstrap failed requests. |
| `sglang:num_transfer_failed_reqs_total` | Counter | `labels.keys()` | `客户端默认` | The number of transfer failed requests. |
| `sglang:num_prefill_retries_total` | Counter | `labels.keys()` | `客户端默认` | Total number of prefill retries. |
| `sglang:kv_transfer_bootstrap_ms` | Histogram | `labels.keys()` | `buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500)` | Histogram of KV transfer bootstrap time in ms. |
| `sglang:kv_transfer_alloc_ms` | Histogram | `labels.keys()` | `buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500)` | Histogram of KV transfer allocation waiting time in ms. |
| `sglang:kv_transfer_total_mb` | Histogram | `labels.keys()` | `buckets=(1, 5, 10, 50, 100, 500, 1000, 5000, 10000)` | Histogram of KV cache transfer size in MB. |
| `sglang:utilization` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The utilization. |
| `sglang:fwd_occupancy` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Forward pass GPU occupancy percentage. |
| `sglang:new_token_ratio` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The new token ratio. |
| `sglang:is_cuda_graph` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Whether the batch is using CUDA graph. |
| `sglang:cuda_graph_passes_total` | Counter | `list(labels.keys()) + ['mode']` | `客户端默认` | Total number of forward passes categorized by CUDA graph. |
| `sglang:lora_pool_slots_used` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of LoRA adapter slots currently occupied in GPU memory. |
| `sglang:lora_pool_slots_total` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Total number of LoRA adapter slots available (max_loras_per_batch). |
| `sglang:lora_pool_utilization` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | LoRA pool utilization ratio (used/total). 1.0 means pool is full. |
| `sglang:hicache_host_used_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of tokens currently used in the host KV cache. |
| `sglang:hicache_host_total_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Total capacity of the host KV cache in tokens. |
| `sglang:num_streaming_sessions` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of streaming sessions. |
| `sglang:streaming_session_held_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The number of KV tokens currently held by streaming session slots. |
| `sglang:num_unique_running_routing_keys` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of unique routing keys in running batch. |
| `sglang:queue_time_seconds` | Histogram | `labels.keys()` | `buckets=[0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 4, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000, 2500, 3000]` | Histogram of queueing time in seconds. |
| `sglang:per_stage_req_latency_seconds` | Histogram | `list(labels.keys()) + ['stage']` | `buckets=exponential_buckets(start=0.001, width=1.62, length=30)` | The latency of each stage of requests. |
| `sglang:grammar_compilation_time_seconds` | Histogram | `labels.keys()` | `buckets=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 90, 120, 240]` | Histogram of grammar compilation time in seconds. |
| `sglang:num_grammar_cache_hit_total` | Counter | `labels.keys()` | `客户端默认` | Number of grammar cache hits. |
| `sglang:num_grammar_aborted_total` | Counter | `labels.keys()` | `客户端默认` | Number of grammar aborted requests. |
| `sglang:num_grammar_timeout_total` | Counter | `labels.keys()` | `客户端默认` | Number of grammar timeouts. |
| `sglang:num_grammar_total` | Counter | `labels.keys()` | `客户端默认` | Number of the total grammar requests. |
| `sglang:grammar_schema_count` | Histogram | `labels.keys()` | `buckets=[0, 1, 2, 5, 10, 20, 30, 40, 60, 80, 100, 120, 140, 160, 180, 200, 300, 400, 500, 700, 1000]` | Histogram of grammar schema count. |
| `sglang:grammar_ebnf_size` | Histogram | `labels.keys()` | `buckets=[0, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000, 30000, 50000, 100000]` | Histogram of grammar EBNF size. |
| `sglang:grammar_tree_traversal_time_avg` | Histogram | `labels.keys()` | `buckets=tree_traversal_time_buckets` | Histogram of average grammar tree traversal time in seconds. |
| `sglang:grammar_tree_traversal_time_max` | Histogram | `labels.keys()` | `buckets=tree_traversal_time_buckets` | Histogram of max grammar tree traversal time in seconds. |
| `sglang:eplb_balancedness` | Summary | `list(labels.keys()) + ['forward_mode']` | `客户端默认` | Balancedness of MoE in expert parallelism. |
| `sglang:realtime_tokens_total` | Counter | `list(labels.keys()) + ['mode']` | `客户端默认` | Total number of tokens processed (updated on each log interval). mode: prefill_compute, prefill_cache, decode. |
| `sglang:prefill_effective_tokens_total` | Counter | `list(labels.keys()) + ['mode']` | `客户端默认` | Effective prefill tokens with retracted-request re-counts excluded, updated on each log interval. mode: device_hit, host_hit, storage_hit, input. Windowed prefix cache hit rate = rate(sum of *_hit) / rate(sum of all modes); per-tier rate uses a single *_hit mode in the numerator. |
| `sglang:forward_execution_seconds_total` | Counter | `list(labels.keys()) + ['category']` | `客户端默认` | Total time that GPU is busy executing model forward passes. Refer to ForwardMode for category labels. |
| `sglang:scheduler_idle_seconds_total` | Counter | `labels.keys()` | `客户端默认` | Total wall time while the scheduler has no runnable or queued work. |
| `sglang:scheduler_process_cpu_seconds_total` | Counter | `labels.keys()` | `客户端默认` | Total CPU time consumed by the scheduler process across all threads. |
| `sglang:scheduler_stage_seconds_total` | Counter | `list(labels.keys()) + ['category', 'forward_overlap']` | `客户端默认` | f"Total scheduler-loop wall time exclusively attributed to each stage. forward_overlap ({', '.join(FORWARD_OVERLAP_CATEGORIES)}): full=both endpoints active, partial=one, none=no observed overlap (including unavailable timing). Not exact overlapped/exposed seconds." |
| `sglang:estimated_flops_per_gpu_total` | Counter | `labels.keys()` | `客户端默认` | Estimated number of floating point operations per GPU (for Model FLOPs Utilization calculations). |
| `sglang:estimated_read_bytes_per_gpu_total` | Counter | `labels.keys()` | `客户端默认` | Estimated number of bytes read from memory per GPU (for Model FLOPs Utilization calculations). |
| `sglang:estimated_write_bytes_per_gpu_total` | Counter | `labels.keys()` | `客户端默认` | Estimated number of bytes written to memory per GPU (for Model FLOPs Utilization calculations). |
| `sglang:dp_cooperation_realtime_tokens_total` | Counter | `list(labels.keys()) + ['mode', 'num_prefill_ranks']` | `客户端默认` | Total number of tokens processed with labels about DP cooperation. mode: prefill_compute, prefill_cache, decode. |
| `sglang:dp_cooperation_forward_execution_seconds_total` | Counter | `list(labels.keys()) + ['category', 'num_prefill_ranks']` | `客户端默认` | Total time that GPU is busy executing model forward passes, with labels about DP cooperation. Refer to ForwardMode for category labels. |
| `sglang:dp_attention_tokens_total` | Counter | `list(labels.keys()) + ['kind']` | `客户端默认` | Tokens of MLP-sync steps on this DP rank. kind=scheduled: tokens this rank ran; kind=imbalance: tokens the busiest rank ran beyond this rank, i.e. capacity lost to DP imbalance on this rank. On speculative-decode steps the unit is batch rows (requests). |
| `sglang:dp_attention_steps_total` | Counter | `list(labels.keys()) + ['rank_state']` | `客户端默认` | MLP-sync steps on this DP rank. rank_state=idle: this rank had no tokens and only ran to keep the DP collectives in lockstep. |
| `sglang:dp_attention_pairs_total` | Counter | `list(labels.keys()) + ['kind']` | `客户端默认` | Causal (query, key) pairs attended by MLP-sync steps on this DP rank, pricing every layer as full attention: a decode row reads its sequence, a prefill chunk its prefix plus the pairs within the chunk. kind=scheduled: this rank; kind=imbalance: the busiest rank's excess over this rank. The context-length counterpart of sglang:dp_attention_tokens_total; like it, speculative-decode steps count one query per row. Sliding-window layers execute fewer pairs than counted, so on hybrid-SWA models long rows are overstated. |
| `sglang:dp_attention_token_imbalance_ratio` | Histogram | `labels.keys()` | `buckets=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0)` | Per MLP-sync step, max tokens over mean tokens across the DP ranks (1.0 = balanced, num_dp_ranks = one busy rank). Reported once per engine, by the scheduler of DP rank 0. |
| `sglang:dp_attention_sync_wait_seconds` | Histogram | `labels.keys()` | `buckets=(0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)` | Wall time of this DP rank's scheduler MLP-sync all-gather per step. On the gloo path (the default with overlap scheduling) this is waiting for the slowest rank; on the device-group paths it also includes the gather's stream sync. |
| `sglang:prefill_delayer_wait_forward_passes` | Histogram | `labels.keys()` | `buckets=sorted(set((x for x in get_schedule().prefill_delayer_forward_passes_buckets or [5, 20, 50, 100, 200] if x &lt; max_delay)) &#124; {0, max_delay - 1})` | Histogram of forward passes waited by prefill delayer. |
| `sglang:prefill_delayer_wait_seconds` | Histogram | `labels.keys()` | `buckets=sorted(set(get_schedule().prefill_delayer_wait_seconds_buckets or [1, 2, 5, 10, 20, 50, 100, 200, 500]) &#124; {0})` | Histogram of wait time in seconds by prefill delayer. |
| `sglang:prefill_delayer_outcomes_total` | Counter | `[*labels.keys(), 'input_estimation', 'output_allow', 'output_reason', 'actual_execution']` | `客户端默认` | Prefill delayer outcome counts. |
| `sglang:max_total_num_tokens` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Maximum total number of tokens in the KV cache pool. |
| `sglang:max_total_num_tokens_swa` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Maximum total number of tokens in the SWA KV cache pool. |
| `sglang:weight_memory_usage_gb` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Memory used by model weights in GB. |
| `sglang:kv_cache_memory_usage_gb` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Memory used by the KV cache pools in GB. |
| `sglang:graph_memory_usage_gb` | Gauge | `list(labels.keys()) + ['phase']` | `multiprocess_mode=mostrecent` | Memory used by captured device graphs in GB. |
| `sglang:max_running_requests_under_SLO` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | The maximum number of running requests under SLO. |
| `sglang:page_size` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | KV cache page size in tokens. |
| `sglang:num_pages` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Number of KV cache pages. |
| `sglang:context_len` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Maximum context length. |
| `sglang:startup_available_gpu_memory_gb` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Available GPU memory in GB at startup. |
| `sglang:num_grammar_cache_entries` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Entries in the per-rank grammar object cache. |
| `sglang:grammar_backend_cache_bytes` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Bytes held by the xgrammar compiler caches (grammar-level + rule-level). |
| `sglang:grammar_first_mask_fill_seconds` | Histogram | `labels.keys()` | `buckets=[0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]` | Duration of a request's first grammar vocab-mask fill (where the deferred cost of dynamic compilation lands). |

### `TokenizerMetricsCollector`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `sglang:startup_time_seconds` | Gauge | `[*labels.keys(), 'phase']` | `multiprocess_mode=mostrecent` | Engine startup duration by phase in seconds. |
| `sglang:startup_cuda_graph_time_seconds` | Gauge | `[*labels.keys(), 'phase']` | `multiprocess_mode=mostrecent` | CUDA graph capture duration by phase in seconds. |
| `sglang:prompt_tokens_total` | Counter | `list(labels.keys()) + ['is_streaming']` | `客户端默认` | Number of prefill tokens processed. |
| `sglang:generation_tokens_total` | Counter | `list(labels.keys()) + ['is_streaming']` | `客户端默认` | Number of generation tokens processed. |
| `sglang:spec_verify_calls_total` | Counter | `labels.keys()` | `客户端默认` | Number of speculative decoding verification calls. |
| `sglang:prompt_tokens_histogram` | Histogram | `labels.keys()` | `buckets=generate_buckets(get_observability().prompt_tokens_buckets, default_bucket_prompt_tokens)` | Histogram of prompt token length. |
| `sglang:uncached_prompt_tokens_histogram` | Histogram | `labels.keys()` | `buckets=generate_buckets(get_observability().prompt_tokens_buckets, default_bucket_prompt_tokens)` | Histogram of uncached (compute) prompt token length. |
| `sglang:generation_tokens_histogram` | Histogram | `labels.keys()` | `buckets=generate_buckets(get_observability().generation_tokens_buckets, default_bucket_prompt_tokens)` | Histogram of generation token length. |
| `sglang:cached_tokens_total` | Counter | `list(labels.keys()) + ['cache_source']` | `客户端默认` | Number of cached prompt tokens by source (device/host/storage). |
| `sglang:num_requests_total` | Counter | `list(labels.keys()) + ['is_streaming']` | `客户端默认` | Number of requests processed. |
| `sglang:get_loads_duration_seconds` | Histogram | `labels.keys()` | `buckets=(0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0)` | Time spent serving /v1/loads requests (seconds). |
| `sglang:num_so_requests_total` | Counter | `labels.keys()` | `客户端默认` | Number of structured output requests processed. |
| `sglang:num_aborted_requests_total` | Counter | `labels.keys()` | `客户端默认` | Number of requests aborted. |
| `sglang:outbound_latency_seconds` | Histogram | `labels.keys()` | `buckets=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0]` | Latency from scheduler output-batch emit to first-token observation in the API server (detokenizer + router + http worker event loop). |
| `sglang:time_to_first_token_seconds` | Histogram | `[*labels.keys(), 'is_streaming']` | `buckets=bucket_time_to_first_token` | Histogram of time to first token in seconds. |
| `sglang:inter_token_latency_seconds` | Histogram | `labels.keys()` | `buckets=bucket_inter_token_latency` | Histogram of inter-token latency in seconds. |
| `sglang:request_time_per_output_token_seconds` | Histogram | `[*labels.keys(), 'is_streaming']` | `buckets=bucket_inter_token_latency` | Per-request TPOT in seconds: (finished_time - first_token_time) / (completion_tokens - 1). |
| `sglang:e2e_request_latency_seconds` | Histogram | `list(labels.keys()) + ['is_streaming']` | `buckets=bucket_e2e_request_latency` | Histogram of End-to-end request latency in seconds |

### `StorageMetricsCollector`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `sglang:prefetched_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Prompt tokens successfully transferred from L3 storage into host memory, before admission-time reuse or discard. |
| `sglang:backuped_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Number of backuped tokens. |
| `sglang:l4_prefetched_tokens_total` | Counter | `l4_source_labels` | `客户端默认` | Number of tokens prefetched from L4 by source. |
| `sglang:l4_backuped_tokens_total` | Counter | `l4_source_labels` | `客户端默认` | Number of tokens backed up to L4 by source. |
| `sglang:l4_prefetched_tokens_per_request` | Histogram | `l4_source_labels` | `buckets=token_buckets` | Tokens successfully prefetched from L4 per request. |
| `sglang:l4_backuped_tokens_per_operation` | Histogram | `l4_source_labels` | `buckets=token_buckets` | Tokens successfully backed up to L4 per operation. |
| `sglang:l4_prefetch_duration_seconds` | Histogram | `l4_result_labels` | `buckets=duration_buckets` | L4 prefetch wall-clock duration in seconds. |
| `sglang:l4_backup_duration_seconds` | Histogram | `l4_result_labels` | `buckets=duration_buckets` | L4 backup wall-clock duration in seconds. |
| `sglang:storage_prefetch_hit_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Storage-hit tokens returned by an L3 query before host allocation, transfer, or cache insertion. |
| `sglang:storage_prefetch_unfulfilled_tokens_total` | Counter | `list(labels.keys()) + ['reason']` | `客户端默认` | Attempt-level storage-hit tokens that did not become a usable prefetch result, by diagnostic reason. This is not a final prefill cache-miss counter. anchor_lost means the original device prefix was no longer present when the prefetch needed it; aux_window_trim means a staged aux trailing window could not be trimmed to the shorter splice, so the loaded span was released; device_overlap means the live device prefix diverged from the request's view at splice time, so the span beyond it was released; cache_admission_shortfall means an L3-loaded L2 span was no longer reusable when cache-mode admission ran; deadline means the storage prefetch stop policy ended the read before it completed. |
| `sglang:storage_prefetch_deferred_tokens_total` | Counter | `list(labels.keys()) + ['reason']` | `客户端默认` | Storage-prefetch token-attempts deferred for later reuse, by transient capacity reason. |
| `sglang:hicache_backup_dropped_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Buffer-mode backup tokens that never reached L3 because admission rejected them or the source became stale before the D2H staging launched; the write path lagging device churn is the common cause, and the span rewrites only on a later recompute. |
| `sglang:hicache_prefetch_aux_alloc_failed_tokens_total` | Counter | `labels.keys()` | `客户端默认` | Prefetch tokens abandoned because an aux pool (e.g. the SWA trailing window) could not allocate host staging — the whole storage fetch is forfeited, not just the aux part. |
| `sglang:prefetch_pgs` | Histogram | `labels.keys()` | `buckets=bucket_io` | Histogram of prefetch pages of batches. |
| `sglang:backup_pgs` | Histogram | `labels.keys()` | `buckets=bucket_io` | Histogram of backup pages of batches. |
| `sglang:prefetch_bandwidth` | Histogram | `labels.keys()` | `buckets=bucket_bandwidth` | Histogram of per-op L3 prefetch wire bandwidth in GB/s: transferred bytes (compressed size when KV compression is on) over the op's IO wall time. |
| `sglang:backup_bandwidth` | Histogram | `labels.keys()` | `buckets=bucket_bandwidth` | Histogram of per-op L3 backup wire bandwidth in GB/s: transferred bytes over the op's IO wall time, excluding pages the backend already held (the log line's processing_throughput includes them). |

### `ExpertDispatchCollector`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `sglang:eplb_gpu_physical_count` | Histogram | `{'layer'}` | `buckets=ep_size_buckets` | The selected count of physical experts on each layer and GPU rank. |

### `RadixCacheMetricsCollector`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `sglang:eviction_duration_seconds` | Histogram | `labels.keys()` | `buckets=bucket_eviction_duration` | End-to-end time of a device eviction pass in seconds; under --hicache-write-policy write_back this includes the blocking D-&gt;H backup (see sglang:hicache_backup_duration_seconds for the copy alone). |
| `sglang:evicted_tokens_total` | Counter | `labels.keys()` | `客户端默认` | The number of device KV token slots freed by eviction, regardless of whether the data was backed up to host (see sglang:hicache_backup_tokens_total) or destroyed (see sglang:hicache_dropped_tokens_total). |
| `sglang:load_back_duration_seconds` | Histogram | `labels.keys()` | `buckets=bucket_load_back_duration` | GPU-stream span of a merged host-to-device load-back copy loop, including gaps between per-layer I/O submissions but excluding pre-transfer queue and fence waits. |
| `sglang:load_back_tokens_total` | Counter | `list(labels.keys()) + ['pool']` | `客户端默认` | The number of tokens loaded back from local host DRAM (L2) to GPU, by host pool (kv, swa, mamba, ...). Every TP rank reports the same logical count under its own rank labels; read one rank rather than summing ranks. |
| `sglang:hicache_backup_duration_seconds` | Histogram | `labels.keys()` | `buckets=bucket_backup_duration` | Time taken to back up KV cache from GPU to local host DRAM (L2) in seconds, per merged write op. Covers all D-&gt;H backups regardless of --hicache-write-policy. Distinct from the host-to-storage (L3) sglang:backuped_tokens_total. |
| `sglang:hicache_backup_bytes_total` | Counter | `labels.keys()` | `客户端默认` | Bytes backed up from GPU to local host DRAM (L2), all pools combined, including draft/sidecar transfers that the token counter excludes. Each rank reports its own KV shard; sum ranks for the physical total. A window's byte delta divided by the same window's hicache_backup_duration_seconds sum is the bytes-weighted active bandwidth; the plain rate is wall-clock payload traffic that includes idle time. |
| `sglang:load_back_bytes_total` | Counter | `labels.keys()` | `客户端默认` | Bytes loaded back from local host DRAM (L2) to GPU, all pools combined, including draft/sidecar transfers that the token counter excludes. Each rank reports its own KV shard; sum ranks for the physical total. A window's byte delta divided by the same window's load_back_duration_seconds sum is the bytes-weighted active bandwidth; the plain rate is wall-clock payload traffic that includes idle time. |
| `sglang:hicache_backup_tokens_total` | Counter | `list(labels.keys()) + ['pool']` | `客户端默认` | The number of tokens backed up from GPU to local host DRAM (L2), by host pool (kv, swa, mamba, ...). Covers all D-&gt;H backups regardless of --hicache-write-policy. Distinct from the host-to-storage (L3) sglang:backuped_tokens_total. Every TP rank reports the same logical count under its own rank labels; read one rank rather than summing ranks. |
| `sglang:hicache_dropped_tokens_total` | Counter | `list(labels.keys()) + ['reason', 'pool']` | `客户端默认` | The number of logical device KV tokens destroyed without a host backup. The pool label is always kv; reason is host_pressure for write-back failure, or write_through_unbacked_eviction when eager write-through did not complete before eviction. |

### `EncoderMetricsCollector`

| 注册名称/表达式 | 类型 | 标签表达式 | 多进程模式/桶配置 | 源码 HELP 含义 |
|---|---|---|---|---|
| `sglang:encoder_cache_evictions_total` | Counter | `list(labels.keys()) + ['modality']` | `客户端默认` | Total cache evictions. |
| `sglang:encoder_cache_size_mb` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Current cache size in MB. |
| `sglang:encoder_cache_entries` | Gauge | `labels.keys()` | `multiprocess_mode=mostrecent` | Current number of cache entries. |
| `sglang:encoder_cache_hit_tokens_total` | Counter | `list(labels.keys()) + ['modality']` | `客户端默认` | Total tokens served from cache (cache hits). |
| `sglang:encoder_cache_total_tokens_total` | Counter | `list(labels.keys()) + ['modality']` | `客户端默认` | Total tokens processed (hit + miss). |
| `sglang:encoder_cache_hit_files_total` | Counter | `list(labels.keys()) + ['modality']` | `客户端默认` | Total files served from cache. |
| `sglang:encoder_cache_total_files_total` | Counter | `list(labels.keys()) + ['modality']` | `客户端默认` | Total files processed (hit + miss). |
| `sglang:encoder_requests_total` | Counter | `list(labels.keys()) + ['modality', 'status']` | `客户端默认` | Total encoder requests by modality and status. |
| `sglang:encoder_requests_received_total` | Counter | `list(labels.keys()) + ['modality']` | `客户端默认` | Total requests received by encoder (at receive time), per DP rank. |
| `sglang:encoder_mm_items_per_batch` | Histogram | `list(labels.keys()) + ['modality']` | `buckets=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64, 128]` | Histogram of multimodal items processed per encoder batch. |
| `sglang:encoder_mm_items_per_request` | Histogram | `list(labels.keys()) + ['modality']` | `buckets=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 64]` | Histogram of multimodal items per individual encoder request. |
| `sglang:encoder_request_e2e_latency_seconds` | Histogram | `list(labels.keys()) + ['modality']` | `buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60]` | Histogram of per-request end-to-end encoder latency in seconds (queue wait + encode). |
| `sglang:encoder_queue_wait_seconds` | Histogram | `list(labels.keys()) + ['modality']` | `buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10]` | Time request spent waiting in scheduler queue. |
| `sglang:encoder_preprocess_seconds` | Histogram | `list(labels.keys()) + ['modality']` | `buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30]` | Data loading and preprocessing latency. |
| `sglang:encoder_model_forward_seconds` | Histogram | `list(labels.keys()) + ['modality']` | `buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]` | GPU model forward pass latency. |
| `sglang:encoder_transfer_seconds` | Histogram | `list(labels.keys()) + ['backend']` | `buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2]` | Embedding transfer latency to prefill node. |
