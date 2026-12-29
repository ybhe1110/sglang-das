# AIgate 对接 Rust 单次分词协议

> 本文说明 `codex/rust-aigate-single-tokenization` 的 Prepared Chat v1 对接方案。
> v2 部署与升级步骤见 [一次分词部署说明](PREPARED_CHAT_V2.md)。

本文配置已采用引擎自动计算的预处理指纹和可选 Bearer。
2026-12-11 合入的 HTTP utility 与 [历史审计](PREPARED_CHAT_AUDIT.md) 只作为演进记录。

本文中标为 v1 或 `SGLPP001` 的 framing 仅用于兼容周期内的旧客户端。新部署默认使用
Prepared v2 和 `application/vnd.sglang.prepared-chat.v2`，只有设置
`SGLANG_ENABLE_RUST_PREPARED_CHAT_V1=true` 时才保留旧协议入口。

**AIgate 必须增加独立 prepared 模式。现有“冻结 JSON → tokenize 取 count → P/D 各发
Chat JSON”仍会在消费端做完整输入分词。单次分词模式改为“冻结 JSON → prepare 一次
→ P/D 原样转发同一份签名二进制”，只把执行身份放在单独的 HTTP header。**

本文列出 SGLang 侧协议和 AIgate 的接入要求。AIgate 文件位置取自当时的 `AIgate-rust-v2` 工作区（HEAD `13076b9`，含未提交修改），部署前请核对实际客户端能力。

## 1. 与普通 HTTP 对接的差异

| 项目 | HTTP utility 分支的普通链路 | 单次分词 prepared 链路 |
|---|---|---|
| 完整输入准备 | `/v1/tokenize` 计数，生成端仍准备 prompt | `/internal/v1/chat/prepare` 产出可直接执行的 token IDs、采样和回复状态 |
| P/D 请求正文 | Chat JSON，P/D 各自渲染、编码 | 相同二进制 artifact；P/D 不再渲染模板或调用完整 prompt encode |
| 执行端点 | `/v1/chat/completions` | `/internal/v1/chat/completions/prepared` |
| 请求 MIME | `application/json` | `application/vnd.sglang.prepared-chat.v1` |
| rid、bootstrap、rank、P 实例 | JSON body 中的路由字段 | `x-sglang-execution` JSON header，正文不可修改 |
| 输出预算 | 普通路径按自身规则处理 | prepare 前必须确定正数预算；签名后不能按 P/D bucket 分别调整 |
| 能力匹配 | 模型、部署路由/传输能力 | 另外要求 profile 和完整 fingerprint 相同；上下文及 reserved tokens 逐目标检查 |
| 认证 | 无统一 API/admin-key 中间件，配置这些 key 会拒绝启动 | 三个内部端点默认不检查 Bearer，显式配置凭据时启用鉴权。artifact 始终要求 HMAC |
| 单桶请求 | 原计数流程可按策略跳过 | 只要选择 prepared 模式，也必须 prepare，不能跳过 |
| 输出 | OpenAI Chat JSON/SSE | 同一 ChatReply 输出形状；不是原生 `/generate` 返回值 |
| 发现、负载、指标、abort | 已有 HTTP/direct-rank v2 协议 | 沿用这些协议；新增能力查询与 artifact 生命周期管理 |
| 重试 | 现有网关策略 | 能力明确 `transparent_retry=false`；禁止通用 POST 重放或失败后退回 JSON 重分词 |

“一次”限定正常成功链路的**完整输入准备**。stop 字符串可能额外编码，输出仍需反分词；
网络失败后的重新 prepare 也可能再次计算。线上 IDs 是 u32，消费时扩宽为内部 i64，
因此不宣称端到端零拷贝。

## 2. 支持范围和入口选择

| 功能 | prepared v1 | 对接要求 |
|---|---|---|
| 纯文本 Chat，单 prompt，`n=1` | 支持 | model 与准备实例的 `served_model_name` 精确相等 |
| 非流式 / SSE / usage | 支持 | prepare 保留最终 `stream` 与 `stream_options` |
| stop、基础采样、随机 seed | 支持 | 归一化后进入签名元数据 |
| reasoning | 复用 Rust parser 与模板 | 保存起始 reasoning 状态并传入引擎；真实模型 parity 仍须验收 |
| 不同上下文桶 / P/D 复用 | 支持 | 指纹相同，P/D 各自满足预算，KV 配置兼容 |
| tools、tool history、tool_choice | 不支持 | prepare 返回 400；普通 Chat 的 tools 能力不代表 prepared 支持 |
| 图片、音频、视频、EPD | 不支持 | 多模态模型启用 prepared 配置会启动失败；只传 IDs 无法携带媒体特征 |
| logprobs、response_format / grammar | 不支持 | 包含未获准顶层字段即 400，包括显式传 `null` 或 `false` |
| LoRA、session、批量、`n>1` | 不支持 | 不得静默忽略或降级 |
| `separate_reasoning`、`stream_reasoning` 开关 | 不支持请求覆盖 | 使用当前 text profile 的固定回复行为 |
| `preferred_sampling_params` 服务端覆盖 | 不支持 | 启用 prepared 时拒绝该配置，避免未签名的采样/grammar 覆盖 |

AIgate 在准备前按白名单选择模式。不在范围内的请求可以按明确策略选普通 HTTP，或拒绝；
不能先宣称单次分词，再在消费失败时切回普通接口。普通 HTTP 的完整功能另见
[HTTP 接口](AIGATE_HTTP_INTERFACES.md)。

## 3. 配置、版本和能力发现

准备端及全部消费端设置 `SGLANG_ENABLE_RUST_PREPARED_CHAT=true`。Prepared 使用内置默认配置，不再读取 JSON 文件。默认只使用 v2。

兼容周期内可额外设置 `SGLANG_ENABLE_RUST_PREPARED_CHAT_V1=true`，用于承接旧 v1 客户端。能力接口会将 `prepared_v1.deprecated` 标记为 `true`。迁移完成后移除该开关并重启，所有请求统一使用 `application/vnd.sglang.prepared-chat.v2`。

```json
{
  "profile": "deepseek-text-v1",
  "artifact_key": "<独立随机 HMAC 密钥，至少 32 字节>"
}
```

必须替换上面的占位值。未设置环境变量时，Prepared Chat 关闭，三个端点返回 404。配置错误直接导致启动失败。
v1 要求初始化 tokenizer、关闭 auto-truncate，且模型为 text-only。准备端和消费端必须共享
profile、语义配置和必填的 `artifact_key`。签名密钥只保留在引擎侧。两种 HTTP 模式均检查 HMAC、有效期、指纹和 P/D 身份。

- 省略 `bearer_token` 时，三个端点默认无需凭据。**任何能访问这些端点的调用方都可取得签名包并请求推理。** 限制访问来源并保护传输通道。
- 已配置有效 `bearer_token` 的部署升级后继续鉴权。该字段须为至少 32 字节、无空白的可打印 ASCII 字符串，且与 `artifact_key` 不同。显式配置 `null`、空串或其他无效值会导致启动失败。
- 迁移到无凭据模式时，先升级所有引擎，删除各端的 `bearer_token` 并重启，确认成功后再移除客户端凭据。该配置仅影响下列三个端点，`/abort_request` 和管理接口保持原有行为。

### 引擎自动计算预处理指纹

启动时，Rust 根据实际加载的 tokenizer、特殊 token、所选模板及渲染器、处理器版本和语义设置计算 `fingerprint`。
模板参数、默认采样和解析器等设置会影响结果。能力发现、签发和执行校验都复用启动时的指纹。
更新相关内容后重启引擎并刷新能力缓存。挂载路径、P/D 角色、rank 和上下文桶大小不参与计算。
须另行检查上下文预算、KV dtype、page size、布局和传输兼容性。

部署无需生成或填写摘要。升级时允许保留旧字段 `preprocess_fingerprint`，新引擎忽略其值。
关键输入加载或计算失败时，引擎不宣告兼容，禁止使用旧值兜底。

### 升级与配对

自动指纹使用新的语义版本。v1 的 magic、MIME 和 Metadata.version 保持不变。
AIgate 直接比对能力接口和 artifact 中的完整指纹，无需计算或硬编码摘要。
新旧节点混部时，准备端、P 和 D 只在同版本、同 profile、同指纹的组内配对。
执行端发现指纹不匹配时返回 409，网关应使缓存失效并终止本次请求。
保留旧配置和完整旧组，回滚前先排空新版本的在途请求，再恢复旧版本及其配套配置。
禁止将新旧 artifact 跨组转发或自动重新分词。

### 端点与能力字段

AIgate 对下列三个端点应按目标配置内部凭据。未配置时省略 `Authorization`，启用鉴权时发送 `Authorization: Bearer <bearer_token>`。两种模式均禁止透传用户的 `Authorization`。

| 方法、路径 | 请求 | 成功响应 |
|---|---|---|
| GET `/internal/v1/chat/capabilities` | 无正文 | 下表 JSON |
| POST `/internal/v1/chat/prepare` | 最终 Chat JSON，`application/json` | 二进制 artifact，MIME 见下节 |
| POST `/internal/v1/chat/completions/prepared` | artifact + 执行 header | OpenAI Chat JSON 或 SSE |

| capabilities 字段 | 类型 / 当前值 | AIgate 用途 |
|---|---|---|
| `version` | integer，2 | framing 协议版本 |
| `profile`、`fingerprint` | string | prepare 服务及 P/D 三方完全匹配 |
| `media_type` | string | `application/vnd.sglang.prepared-chat.v2` |
| `max_ids` | integer，1048576 | 校验 token_count 上限 |
| `max_artifact_bytes` | integer，4456496 | 限额读取响应，禁止无界 ReadAll |
| `context_length` | integer | 本实例的有效上下文桶大小 |
| `num_reserved_tokens` | integer | 路由预算必须计入 |
| `ttl_seconds` | integer，300 | artifact 最大有效期 |
| `n` | integer，1 | 只能单 choice |
| `multimodal`、`tools`、`logprobs` | boolean，false | 禁止路由这些语义到 prepared |
| `transparent_retry` | boolean，false | 禁止执行端透明重放 |

能力按实例/版本缓存，并在重启、版本变更、409 后失效。能力不是 ready 或新鲜负载证明。
direct-rank 引擎未 ready 时外层中间件可以先返回 503，不能把它解释为协议不支持。

## 4. prepare 的最终 JSON

只有以下顶层字段获准；未知字段会拒绝，不会自动删除：

| 字段 | 约束 / 功能 |
|---|---|
| `model` | 必填 string，精确 served model name |
| `messages` | 必填非空数组；每项只允许 `role`、`content`、可选 `name` |
| `messages[].role` | `system` / `developer` / `user` / `assistant` |
| `messages[].content` | string；不接受多模态/content-parts 数组或 tool history |
| `stream` | boolean，省略为 false |
| `stream_options` | 按 Chat 协议携带 `include_usage`；不得在 prepare 前剥离 |
| `n` | 省略或整数 1 |
| `max_completion_tokens`、`max_tokens` | 至少一个明确正整数；前者优先。推荐只发一个 |
| `min_tokens`、`ignore_eos` | 最少生成长度、EOS 策略，经 sampling 校验 |
| `temperature`、`top_p` | 浮点采样控制，省略使用部署/Chat 默认值 |
| `frequency_penalty`、`presence_penalty` | 浮点惩罚 |
| `seed` | 整数随机种子 |
| `stop` | string 或 string[]，与模板 stop 合并 |
| `chat_template_kwargs` | 模板参数对象，所有影响输入/回复的值在冻结时确定 |
| `reasoning_effort` | 按模型模板支持的语义解析，不承诺所有模型通用 |
| `service_tier` | 沿用 typed Chat 的服务等级/回复字段 |

`top_k`、`min_p`、`repetition_penalty` 出现在签名采样元数据中，但不是当前 prepare 请求
顶层白名单；它们可来自部署默认值。同样，`stop_token_ids` 元数据不意味着允许用户提交
同名顶层字段。不要将“输出元数据字段”直接当作“请求可选字段”。

冻结前物化模板动态日期等默认值，移除网关内部 rid/bootstrap/rank。
`source_sha256` 是**发送的确切 JSON 字节**的 SHA256，不是重新序列化对象的摘要。
prepare 成功后，messages、sampling、stream、kwargs 均不可改。

## 5. 二进制 artifact 和元数据

| 位置 | 长度 | 内容 |
|---|---|---|
| offset 0 | 8 bytes | ASCII `SGLPP001` |
| offset 8 | 4 bytes | metadata_length，u32 little-endian |
| offset 12 | 4 bytes | token_count，u32 little-endian |
| offset 16 | metadata_length | UTF-8 JSON Metadata |
| 紧接元数据 | token_count × 4 | 连续 u32 little-endian token IDs |
| 最后 | 32 bytes | 此前全部字节的 HMAC-SHA256 |

精确长度必须等于 `16 + metadata_length + 4 * token_count + 32`，不允许尾随字节。
prepare JSON ≤8 MiB，metadata ≤256 KiB，IDs 数量 1..1048576，artifact ≤4456496 bytes。
不要转 base64，不要重新编码成 JSON token 数组，不要解出 IDs 后重建二进制正文。

| Metadata 字段 | 类型 / 功能 |
|---|---|
| `version` | integer，1 |
| `profile`、`fingerprint` | string，绑定预处理兼容性 |
| `source_sha256` | string，最终 JSON 字节摘要 |
| `issued_at`、`expires_at` | Unix 秒整数；有效期 ≤300 秒，要求 `issued_at <= now < expires_at` |
| `count` | integer，必须等于固定头 token_count 及 IDs 数量 |
| `stop_str_max_len` | integer，签名后的 stop 检测窗口，消费者无需重新 encode stop |
| `sampling` | 下表；归一化后的执行采样 |
| `reply` | 下表；生成端回复状态，不需要再次渲染模板 |

| `sampling` 字段 | 类型 / 含义 |
|---|---|
| `max_new_tokens`、`min_new_tokens` | i64，最终生成预算和下限 |
| `temperature`、`top_p`、`min_p` | f64 |
| `top_k` | i64，greedy 等已归一化 |
| `frequency_penalty`、`presence_penalty`、`repetition_penalty` | f64 |
| `sampling_seed` | i64 或 null |
| `ignore_eos` | boolean |
| `skip_special_tokens`、`spaces_between_special_tokens` | boolean，保持 parser/反分词行为 |
| `stop` | string[]，包含模板 stop |
| `stop_token_ids` | i64[] 或 null |

| `reply` 字段 | 类型 / 含义 |
|---|---|
| `stream`、`include_usage` | boolean |
| `model` | string |
| `reasoning_parser` | string 或 null |
| `starts_in_reasoning` | boolean，同时恢复为引擎的 `require_reasoning` |
| `service_tier` | Chat service tier 枚举或 null |

AIgate 只需解析有界头部和小 metadata、验证长度/count/source hash/profile/fingerprint/TTL，
其余字节保存为不可变 `[]byte`。引擎负责 HMAC 验签和完整 metadata、词表、预算校验；
网关不持有签名 key。prepare 响应应通过可信内部通道获取，不能接受用户上传的 artifact。

TTL 使用墙上时钟，需要同步时钟；与 Monitor v2 的单调时钟负载 TTL 是两套机制。

## 6. 执行信封：与普通 Chat body 最大的变化

`x-sglang-execution` 是不超过 4096 bytes 的 JSON header，未知字段一律 400。
同一 attempt 的 P/D 使用相同 artifact、rid、room、pair key 和 P 身份；
只有目标 `routed_dp_rank` 和可选目标实例 HTTP header 随目标改变。

| 字段 | 类型 | 必填与校验 | 来源 |
|---|---|---|---|
| `rid` | string | 必填，1..128 ASCII 字母/数字/`-`/`_` | 每次 attempt 新生成；用于输出 ID 和 abort |
| `bootstrap_host` | string | PD 必填，非空，≤253 bytes | 选中的 P bootstrap 地址 |
| `bootstrap_port` | i64 | PD 必填，1..65535 | P 的 bootstrap 端口，不能猜测为 D 端口 |
| `bootstrap_room` | i64 | PD 必填，非负 | 同 attempt 的 P/D 一致；不同 attempt 重新分配 |
| `bootstrap_pair_key` | string | PD 必填，1..128 ASCII bytes | 新随机 nonce，不能沿用旧 attempt |
| `decode_tp_size` | i64 或省略 | 如果提供必须 >0 | 选中 D 的 TP 配置 |
| `routed_dp_rank` | i64 或省略 | 建议始终显式发送；如果提供必须匹配目标 listener，省略不改变当前 listener | 发 P 填 P rank，发 D 填 D rank |
| `disagg_prefill_dp_rank` | i64 或省略 | 非负；P 上必须匹配自身；v2 P/D 均必填 | 两端都填选中的 P global rank |
| `disagg_prefill_instance_id` | string 或省略 | 可选；提供时 1..256 可打印 ASCII，无空白；v2 P 校验自身身份 | 从 P 目录读取的 source_instance_id，两端一致 |

非 PD 最小信封为 `{"rid":"request-42-attempt-1"}`。
P 实例字段缺省保持 None，不会自动补新身份；显式旧身份不能静默降级为缺省。
D 会将收到的 P 身份继续传到内部请求/恢复链路。AIgate 已有新目录时应保留该字段。

`X-SGLang-Instance-ID` 是**另一个普通 HTTP header**：可选，用于校验当前目标 listener。
发 P 用 P 的 ID，发 D 用 D 的 ID，错配返回 409；未发时沿用普通 HTTP 的兼容行为。
不要把 D 的 ID 填进 `disagg_prefill_instance_id`，也不要把实例头放进执行 JSON。

信封不在 artifact HMAC 内，由受信任的内部网关控制。网关必须清理用户同名 header。
prepared 不读取普通 Chat 的 rank override/header override 来改写信封或签名采样。
Go 的 room 等整数用 `int64` / `json.Number`，不要经 `map[string]any` 的 float64 中转。

例如 P rank 0、D rank 5：

```json
{"rid":"req42-attempt1","bootstrap_host":"10.0.0.10","bootstrap_port":8998,"bootstrap_room":9007199254740993,"bootstrap_pair_key":"fresh-random-pair-key","decode_tp_size":8,"routed_dp_rank":0,"disagg_prefill_dp_rank":0,"disagg_prefill_instance_id":"p-process-uuid"}
```

发 D 时只将其中 `routed_dp_rank` 改成 5，分别用 `bytes.NewReader(artifact)` 建两个 Body。
P/D 并发发起；不能等 P 完成后才启动 D。D 的 Chat 输出返回客户端，P 的响应也必须读到
终态并纳入错误/收尾处理，不能只检查 P 已返回响应头。

## 7. 路由、负载和监控沿用什么

1. `/server_info` 从每节点 base HTTP 端口读取。direct-rank v2 要求
   `routing_mode=direct_rank_v2`、`rank_directory_version=1`、`load_monitor_versions` 含 2。
   从 `dp_listeners[].identity` 获取 group、engine、engine_generation、role、global_dp_rank、
   source_instance_id 及 HTTP/gRPC/bootstrap 地址；不把 base rank 身份复制给其他 rank。
2. 每 rank 按 [Monitor v2](../../proto/sglang/router/loadmonitor/v2/load_monitor.proto)
   用完整 expected_identity 注册。Register/KeepAlive 续的是连接租约；只有原始 sample tick、
   TTL 与 sample_seq 确认新鲜负载。断流、STALE、DRAINING 即摘除；READY 仍需有新鲜样本。
3. 路由额外绑定 prepared profile/fingerprint 和每个候选的 reserved tokens。逐 P、逐 D 检查
   `count + sampling.max_new_tokens + num_reserved_tokens <= context_length`，并校验模型/KV/传输兼容。
   prepare 节点自己的小 bucket 不限制产物长度。P、D 独立 Engine 的 generation 无需相等。
4. `/v1/loads` 是旧式 listener 范围读取；`loads[0].dp_rank=0` 是局部编号，实际身份看
   global rank。direct-rank v2 选路使用 gRPC 样本，不能混入另一套轮询负载。
   Prefill 的 `token_utilization=-1` 表示不适用，不能当作异常值或推导空闲容量。
5. `/metrics` 按发现返回的 node base 地址每节点抓一次；`/metrics/rust` 是 rank 指标。
   部分聚合失败可能仍 HTTP 200，要看 `sglang:rust_http_metrics_rank_up`。
   `/server_info/dp`、weights checker 等保留原诊断语义，不作为高频选路数据源。

collector-v1 部署仍按 [P/D 状态契约](AIGATE_PD_STATE_INTEGRATION.md) 使用 `/v1/dp_state`，
不与 direct-rank v2 混用。完整发现、端口和负载字段见
[直接 rank 对接](AIGATE_DIRECT_RANK_INTEGRATION.md)、[server_info](SERVER_INFO_API.md)、
[loads](V1_LOADS_API.md)、[metrics](METRICS_API.md)。单分词不要求修改这些 protobuf 的负载字段，
但 AIgate 内部 EPP→Frontend 路由协议需要携带 prepared 兼容能力和最终预算。

## 8. 错误、取消和重试边界

| HTTP 状态 | 主要触发条件 | 网关处理 |
|---|---|---|
| 400 | 不支持字段、格式/MIME、签名、TTL、token ID、预算、错误 rank/P 身份 | 返回明确错误；不退回普通 Chat、不自动重发执行 |
| 401 | 已启用 Bearer，内部凭据缺失或错误 | 修正部署凭据，避免重试风暴 |
| 404 | prepared 未启用 | 更新能力；不要将已选择 prepared 的请求悄悄降级 |
| 409 | profile/fingerprint 不匹配，或显式目标实例头过期 | 失效能力/目录，终止当前 attempt |
| 413 | 上传超过上限 | 拒绝，不改小预算或截断 IDs |
| 499 | 已登记请求在准备/准入阶段被取消 | 停止同 attempt，并处理另一端收尾 |
| 503 | CPU 队列满、服务不可用、Engine 未 ready | 区分过载和实例状态；CPU lane 过载带 `Retry-After: 1`，不是 GPU 接受回执 |
| 504 | prepare/上传或 Core 提交等待超时 | 结束当前 attempt，检查/取消另一端 |

prepared 的 Core 提交失败在尚未发送响应头时保留真实 HTTP 状态，即便 `stream=true`。
提交之后沿用 typed Chat JSON/SSE 错误语义；HTTP 200 不是推理成功证明，流式错误也必须解析。
指纹不匹配返回 409。结构或签名无效的 v1 包可能在检查指纹前就被拒绝并返回 400。

生成准备 worker 验证二进制。prepare 默认使用独立的 1 个 worker 和 4 个在途槽，
通过 `--rust-prompt-prepare-workers` 和 `--rust-prompt-prepare-capacity` 调整。
JSON 上限 8 MiB，响应字节持有槽位至发送或丢弃。执行复用有界生成准备队列。
参见 [P、D 线程池配置建议](PREPARED_CHAT.md#pd-workers)。
准备/上传最多 60 秒；向 Core 提交前复查 TTL，提交等待最多 `min(60 秒, 剩余 TTL)`。
这些不是 GPU 推理完成 deadline，也不表示旧 KV 已释放。

取消接口沿用 `POST /abort_request`、`Content-Type: application/json`、`{"rid":"本attempt的rid"}`。
两端都发往**原来选中的 listener**，并关闭相关 HTTP Body；不因重新发现而改发新实例。
可选目标实例头如使用，必须绑定原目标。对未知 rid 也可返回 200，所以 200 只表示请求已处理，
不是 Scheduler/GPU/KV 回收凭证。单次取消禁止用 `abort_all:true`。

prepared 在 artifact 上传/排队验证前登记取消 ticket，并把同一个 ticket 交给 Core，
避免准备期间的 abort 在提交时被重新登记覆盖。仍没有“取消先于请求到达”的持久 fence、
跨节点 exactly-once、完整 KV contract 或双端已释放证明。artifact 在 TTL 内可复用，签名不防重放。
因此 `transparent_retry=false` 保持不变。若 prepare 本身在任何执行之前失败，可在独立有界
准备策略内重试；它不等同于 P/D 执行重试，也可能重复分词。

## 9. AIgate 实施清单

以下位置来自当时核查的 AIgate 版本。表中新增名称为接入建议，实际 API 以部署版本为准。

| 位置 | 核查时的行为 | 接入要求 |
|---|---|---|
| `internal/session/session.go: Request` | `PreparedEngineJSON` 保存最终 JSON | 增加 immutable artifact bytes、count、profile、fingerprint、source hash、expires_at、max_new_tokens；与 Session/Body 同生命周期 |
| `internal/inference/tokenize.go: PrepareRequest/Tokenize` | `/v1/tokenize` 只返回 count；删除 `stream_options`，强制 `stream=false` | 新增 prepare 客户端，保留最终回复模式，限额读二进制并校验；禁止把现有 Tokenize 直接换 URL 后复用 |
| `internal/frontend/tokenize.go: callRouteWithTokenize` | 计数阶段与多桶/路由策略耦合 | 独立选择 legacy/prepared，单桶 prepared 也准备一次；prepare 完成后锁定语义和预算 |
| `internal/modeldirectory`、`internal/routing/tokenize.go`、`internal/proto/router/v1/router.proto` | 目录/路由带模型、桶、P/D 身份 | 增加 prepared 能力与匹配条件；路由结果固定 artifact 语义、预算和 P/D 有效期 |
| `internal/inference/client.go: Dispatch/requestBody` | 对 JSON 注入 rid、bootstrap、P 身份与各自 rank，再 Marshal | prepared 构建独立执行信封；两端共用 artifact，禁止进入 JSON requestBody 修改流程 |
| `internal/inference/client.go: send/execute` | 请求 Content-Type 固定 JSON，含连接失败重试逻辑 | 支持 binary body/MIME 和执行头，仅在配置内部凭据时发送 Bearer。prepared 执行关闭通用重放策略，维持当前 JSON/SSE 响应处理 |
| `internal/inference/abort.go` 与 P/D attempt 管理 | 保存 upstream 地址/rid 并取消 | 记录同 attempt 的两端状态、原始身份和 Body；任一端失败/超时/断连都收尾；不把 abort 200 当双端释放证明 |
| 网关测试与观测 | 现有 JSON/token-count 指标与错误分类 | 增加 prepare 耗时、artifact 大小/过期、协议错配、双端取消结果；不记录 token IDs、完整 prompt 或密钥 |

建议交付顺序：先实现能力读取与二进制解析/校验，再实现冻结 JSON 和 prepare，随后接入
路由兼容检查、binary dispatch/双端收尾，最后开启按模型配置的灰度入口。不要一次性替换所有模型。

Go 头部读取核心（错误处理略）：

```go
if len(data) < 48 || len(data) > 4456496 || string(data[:8]) != "SGLPP001" {
    return errBadArtifact
}
metaLen := uint64(binary.LittleEndian.Uint32(data[8:12]))
count := uint64(binary.LittleEndian.Uint32(data[12:16]))
if metaLen > 262144 || count == 0 || count > 1048576 ||
    uint64(len(data)) != 16+metaLen+4*count+32 {
    return errBadArtifact
}
// 用明确整数类型解析 metadata；核对 count、source_sha256、profile、fingerprint、TTL。
// 不修改 data；P/D 分别使用 bytes.NewReader(data)。引擎负责 HMAC 验签。
```

## 10. 联调验收与代码入口

- 对比不同挂载目录和上下文桶的指纹。修改所选模板或特殊 token 后重启应得到新指纹，仅改变旧字段的值应不影响指纹。验证缺少关键输入时不会宣告兼容，以及新旧组之间拒绝不匹配的指纹。
- 用相同真实 tokenizer/template 比较普通 Chat 和 prepare 的 IDs、采样、stop、reasoning，
  并证明 P/D consumer 的完整 prompt encode 次数为 0；包含中文、特殊 token 和长输入边界。
- 相同 artifact 发往两个兼容 bucket；覆盖 reserved token 刚好满足/超限、错误指纹和过期。
- direct-rank P/D 验证错误 rank、缺 P rank、P 重启旧身份、显式目标实例头错配；
  无 P 实例字段时保留兼容行为，不得捏造新身份。
- unary、SSE、usage、预填充 reasoning 对照；prepared 不支持的功能必须明确拒绝。
- 注入上传/CPU 队列/Core 队列过载、准备中 abort、D 断连、P 先失败、503/504 与流内错误；
  检查原两端收尾、取消登记及队列槽位回收，禁止透明切换 JSON 或重放。
- GPU/P/D 压测另验证 KV 收尾、显存稳定、准确率、TTFT 和吞吐；CPU/Rust 单测不能替代。

实现入口：
[prepared.rs](src/api_server/http/openai/prepared.rs)（认证、wire、消费、执行）、
[chat.rs](src/api_server/http/openai/chat.rs)（共享模板/采样和回复）、
[work.rs](src/api_server/http/work.rs)（限额与 worker）、
[回归测试](src/api_server/http/openai/prepared/tests.rs)、
[dp_state.rs](src/api_server/http/dp_state.rs)（HTTP ready/可选实例头）。

Linux 开发环境验证命令：

```bash
cd rust
cargo test --locked -p sglang-server --lib api_server::http::openai::prepared
cargo test --locked -p sglang-server --lib api_server::http
```

[合并记录](SINGLE_TOKENIZATION_MERGE_VALIDATION.md) 仅记录 2026-12-11 版本的验证结果，未覆盖此后的自动指纹和可选 Bearer。
