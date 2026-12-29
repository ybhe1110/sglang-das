# AIgate 与 SGLang Rust 的一次分词部署说明

本文说明 SGLang `codex/rust-aigate-single-tokenization` 与 AIgate `codex/merge-rust-v2` 远程 EPP 模式的对接目标。对外仍使用 `POST /v1/chat/completions`。新协议按模型启用，默认关闭。首次部署需要一起更新 Rust、EPP 和 Frontend。内嵌路由模式保留原行为。

如需在分词时估计可复用前缀，请参阅 [Mooncake L3 预查询](MOONCAKE_PREQUERY.md)。命中提示通过单一响应头 `X-SGLang-Cache-Hint: l3=<hit_tokens>` 传递（无命中信息或失败时省略），不写入 Artifact。

## 支持范围

| 请求 | 行为 |
| --- | --- |
| 白名单模型、OpenAI Chat、纯文本、单个选择，输出上限可省略 | 使用 Prepared Chat v2，支持 JSON 和 SSE |
| 带图片等媒体、Anthropic、多个选择或模型未启用 v2 | 保留原路由与处理逻辑，沿用其限制 |
| 已选 v2 但无兼容节点、鉴权失败、签名错误、过期或过载 | 返回错误，禁止自动重新分词或单边重放 |
| 旧版内部调用方 | 纯文本引擎保留 [Prepared v1](PREPARED_CHAT.md) 契约 |

每个成功的 v2 请求只对完整输入做一次编码。模板内辅助处理、停止词处理、输出反分词和用户主动重新发起的请求不计入这一次。没有跨请求缓存或分布式执行去重。

## 输出上限与执行上下文

普通 Chat、Prepared v1 和 v2 优先使用非空的 `max_completion_tokens`，其次取
`max_tokens`。显式值必须为正整数。两者都省略或为 `null` 时，Prepare 保留 JSON
`null`，执行端按本端剩余上下文计算上限。

- Prepare 端不按自身上下文桶截断输入。v2 顶层 `max_new_tokens` 必须存在，值为正整数或 JSON `null`。
- 执行端计算 `context_length - input_tokens - num_reserved_tokens`，指定上限时取用户上限和剩余空间的较小值，缺省时使用全部剩余空间。无生成空间或无法满足 `min_tokens` 时返回 400。

## 请求路径

启用 [Optimistic PD](OPTIMISTIC_PD.md) 时，步骤 4 和 5 改为先选 P 并向它派发，
收到 P 的 READY 后再选择和派发 D。P 走 SSE，D 保持原始 `stream`，两端复用同一份计划。

1. Frontend 检查文本和模型白名单，通过已有 gRPC `SelectTokenizeEndpoint(prepared_v2=true)` 请求准备节点。单桶、关闭旧计数选路时也执行。EPP 轮询支持协议且负载新鲜的候选，准备端可以是 P 或 D。
2. Frontend 使用普通 Chat 的请求整理逻辑，应用 thinking、日期、续写与流式 usage 默认值，去除由网关管理的 RID 和 PD 字段，冻结最终 JSON。只调用一次 `POST /internal/v1/chat/prepare`，用 `Accept: application/vnd.sglang.prepared-chat.v2` 协商。
3. Rust 复用普通 Chat 的模板渲染、processor 或 typed 适配、参数归一化和响应设置。在 `prompt-prepare` 或短请求池生成无签名二进制 Artifact。此时不绑定执行 rank，也不按准备节点的上下文截断输入。AIgate 校验帧长、预算、流式标记与有效期。
4. Frontend 将输入数量与可选输出上限传给 EPP 的 `SelectRoute`。P/D 必须同上下文桶、同传输组、同引擎组。EPP 按输出上限和负载选择候选，执行端再按自身剩余空间收缩上限。路由 RPC 切换 EPP 时沿用已准备结果。
5. 传统模式下 Frontend 向 P/D 并行发送同一份二进制正文到 `POST /internal/v1/chat/completions/prepared`，以相同的 v2 MIME 作为 Content-Type。`X-SGLang-Execution` 精简为：Prefill 携带 `rid`、`bootstrap_host`、`bootstrap_port`、`bootstrap_room`、`bootstrap_pair_key` 及可选 `uncached_tokens`（5–6 字段）；Decode 携带 `rid`、`bootstrap_host`、`bootstrap_port`、`bootstrap_room`、`bootstrap_pair_key`、`disagg_prefill_dp_rank`（6 字段）。不再传递 `routed_dp_rank`、`cache_status`、`decode_tp_size` 或任何进程实例 ID。
6. Rust 在上传阶段预留原 RID 的取消票据。执行端验证帧结构、有效期、指纹、词表、目标上下文与 PD 信息，按自身 rank 自动补齐 `routed_dp_rank`（P 同时补齐 `disagg_prefill_dp_rank`），按普通 Chat 的处理分支构造响应器。用已有 input_ids 提交 Core 和 Python Scheduler，跳过完整提示词渲染和编码。AIgate 沿用 P 确认、D 输出、断连和 `/abort_request` 逻辑。取消使用执行 RID，已结束的一端不用重复取消。

普通 Chat 与 v2 都受现有网关字段策略约束。例如早期联调版本 AIgate 的 `requestBody` 会移除 `response_format`，Rust 直连支持该字段并不代表通过网关可以透传。工具和思考输出要求正确配置相应的解析器。相同配置和 Core 输出帧应产生相同响应语义，动态 ID、时间戳、硬件和并行调度导致的采样差异需要分别评估。

## 启用与回滚

### 1. 升级 Rust 并准备配置

所有互通的 P/D 实例都设置 `SGLANG_ENABLE_RUST_PREPARED_CHAT=true`。Prepared 使用内置默认配置，
不再读取 `prepared.json` 或其他运行时配置文件。多模态模型仍只允许纯文本请求使用 v2，
含媒体请求继续走原路径。关闭自动截断，保留 tokenizer 初始化，不配置
`preferred_sampling_params`。容器内按每个 listener 的 CPU 预算调整启动参数。

```bash
export SGLANG_RUST_SERVER=1
export SGLANG_ENABLE_RUST_PREPARED_CHAT=true
# 追加到现有启动命令的示例参数
# --rust-prompt-prepare-workers 4 --rust-prompt-prepare-capacity 16
```

#### 预处理指纹

Rust 在启动时根据实际加载的内容计算 `fingerprint`。能力发现、签发和执行校验都复用该值，请求期间无需重读文件或重新计算指纹。更换 tokenizer、模板或相关配置后，重启受影响的引擎并重新发现能力。

- 指纹覆盖 tokenizer 内容、特殊 token、实际选中的模板及渲染器、处理器版本和影响请求语义的设置，包括默认采样、模板参数和解析器。
- DeepSeek V4.1 的 `--dsv41-prompt-encoder` 也参与指纹计算。使用 1214 权重和分段编码时，准备端、P 和 D 端统一指定 `--dsv41-prompt-encoder fastokens-segmented`。从启用自动截断的部署切换到 Prepared Chat 时，先移除 `--allow-auto-truncate`，再设置 `SGLANG_ENABLE_RUST_PREPARED_CHAT=true`。
- 本地挂载路径、P/D 角色、rank 和上下文桶大小不参与指纹。网关仍要分别校验上下文预算、实例身份和 KV 传输兼容性。
- 部署无需生成摘要。为兼容旧配置，新引擎接受 `preprocess_fingerprint` 但忽略其值。关键内容加载或计算失败时，引擎不宣告 Prepared Chat 兼容能力，也不会使用旧值兜底。

#### HTTP Bearer 鉴权

Rust 启动时读取 `SGLANG_ENABLE_RUST_PREPARED_CHAT`。未设置或为 `false` 时，Prepared Chat 关闭，三个内部端点返回 404。为 `true` 时启用内置默认配置，运行时不读取 JSON 配置文件。默认仅接受 v2，v1 只在兼容开关开启时接受。

默认只接受 v2。旧客户端需要在兼容周期内额外设置
`SGLANG_ENABLE_RUST_PREPARED_CHAT_V1=true`。兼容模式会在能力接口中标记
`prepared_v1.deprecated=true`，保留旧客户端所需的顶层 v1 能力字段，并输出迁移警告。新客户端必须发送
`Accept: application/vnd.sglang.prepared-chat.v2`，执行时使用相同的
`Content-Type`。完成所有客户端迁移后删除 v1 开关并重启，未携带 v2 MIME 的请求会返回 406。

兼容周期按部署迁移进度推进，不设服务端自动到期时间。迁移阶段保持默认配置，
先让客户端读取能力接口并切换到 v2 MIME。过渡阶段临时设置
`SGLANG_ENABLE_RUST_PREPARED_CHAT_V1=true`，同时观察能力接口中的
`prepared_v1.deprecated`，确认仍有 v1 流量时继续迁移对应调用方。收口阶段确认
所有 prepare 和 execute 调用都使用 v2 后删除该环境变量并重启，随后 v1 请求稳定返回
406。回滚到旧调用方时只能重新启用兼容开关，并应在下一次发布前完成迁移。

| 引擎配置 | 调用方行为与结果 |
| --- | --- |
| 省略 `bearer_token`（默认） | 调用 `GET /internal/v1/chat/capabilities`、`POST /internal/v1/chat/prepare` 和 `POST /internal/v1/chat/completions/prepared` 无需 `Authorization`，即使传入也不校验。 |
| 设置有效的 `bearer_token` | 每次调用都要发送 `Authorization: Bearer <bearer_token>`，缺失或错误返回 401。原有带凭据的配置升级后仍执行鉴权。 |
| 值为 `null`、空字符串、非字符串或不符合要求 | 引擎拒绝启动。要关闭校验，删除整个字段再重启。 |

要启用鉴权，在上面的 JSON 中加入 `"bearer_token": "<独立随机凭据>"`，把占位符替换为至少 32 字节、无空白的可打印 ASCII 字符串。

**省略 Bearer 后，任何能访问引擎端口的调用方均可请求准备包并提交推理。** 将这些端点限制在可信网络内，保护传输通道，不记录密钥、执行头或提示词。两种模式均保留有效期、预处理指纹和上下文预算校验。

#### 准备线程与容量限制

`short_prompt_workers` 默认为 0。设为 1 时，上例为短请求保留 1 个线程及 1 个槽，其他请求使用 3 个线程及 15 个槽。短请求要求已知 Content-Length 且不超过 32 KiB。预留数须小于总线程数和总容量。D 有 8 个 listener 时要按 8 倍核算，不能直接照搬 P 的配置。容量耗尽时在推理前拒绝。超长输入需留意请求 JSON 上限 64 MiB、元数据 2 MiB、最多 1,048,576 个 ID 和执行头 4096 字节。

### 2. 升级 EPP 并检查发现结果

EPP 读取 direct_rank_v2 节点主端口 `/server_info.prepared_chat_v2`，把能力复制给本节点各 rank，无需向其他 rank 探测。替换以下示例地址，检查同组准备端、P、D 的指纹是否完全一致。脚本在缺少能力、单台节点上报的两个上下文长度不一致或节点间指纹不匹配时返回非零状态。各节点可以属于不同的上下文桶。参数及签名配置需覆盖每个 listener。

```bash
(
  set -eo pipefail
  expected=""
  for host in 10.113.46.79 10.113.46.76; do
    actual=$(curl -fsS --max-time 5 "http://$host:30000/server_info" |
      jq -er 'select(.context_length != null and
                     .context_length == .prepared_chat_v2.context_length)
              | .prepared_chat_v2.fingerprint
              | select(type == "string" and length > 0)')
    printf '%s %s\n' "$host" "$actual"
    if [[ -n "$expected" && "$actual" != "$expected" ]]; then
      echo 'Prepared Chat 指纹不匹配' >&2
      exit 1
    fi
    expected="$actual"
  done
)
```

### 3. 开启 Frontend 模型白名单

下面是配套 Frontend 的目标配置。部署前确认所用 AIgate 版本支持 v2 和可选 Bearer。无凭据时应省略 `prepared_chat_bearer_file` 和内部 `Authorization` 请求头，禁止转发用户的同名头。开启鉴权时，文件仅包含原始凭据，不含 `Bearer ` 前缀。超时示例考虑长输入，需根据准备耗时与网关总超时校准。旧计数和 v2 共用此并发限制与超时配置。

```toml
[sglang]
prepared_chat_models = "xopdsv4.1-l1-l3-ly"
# 仅在引擎配置了 bearer_token 时启用
# prepared_chat_bearer_file = "/run/secrets/sglang-prepared-bearer"

[routing.tokenize]
request_timeout = "30s"
total_timeout = "35s"
max_concurrency = 64
max_response_body_bytes = 16777216
```

若同时迁移到无凭据模式，先保留客户端凭据，在新版本准备端与执行端的配置中省略 `bearer_token`。确认所有目标均可无凭据访问后，再移除客户端凭据并重建客户端或重启 Frontend。回退到要求 Bearer 的旧引擎前，先恢复客户端凭据和对应的引擎配置。

模型名以逗号分隔。签名包从签发起最多 300 秒内可提交，要求各节点时钟同步。已运行的推理不受此 TTL 限制。

### 4. 升级、混部与回滚

自动计算指纹使用新的语义版本。线格式仍为 v2，相同的 MIME 和模型名无法保证新旧引擎互通。

1. 升级前保留旧镜像、原配置及旧版准备端与 P/D 的配对信息。可以并行部署时，先建立完整的新版本组再切流。只有一对 P/D 时，先从 Frontend 白名单移除该模型，排空在途请求后整组升级，确认能力匹配再恢复。
2. 混部时按能力分组。准备端、P 和 D 必须使用同一指纹版本，且实际指纹完全相同。以能力接口返回的完整指纹作为匹配依据，网关无需自行生成或硬编码指纹。旧包留在旧组执行。没有匹配的组合时，终止已选 Prepared Chat 的请求。执行端检测到指纹不匹配时返回 409，网关应刷新能力缓存，禁止透明重试或重新分词。
3. 回滚时先从 Frontend 白名单移除受影响的模型，等在途请求结束后再恢复旧版配套组件、旧配置及同版本 P/D 配对。旧版本可能仍依赖原配置中的指纹字段和凭据。确认旧组能力一致后再恢复白名单。新包不能转交旧组。

## 线格式与验收

二进制布局为 8 字节 `SGLPP002`、两个小端 u32（元数据长度和 token 数）、JSON 元数据、连续小端 u32 IDs（总长度 `16 + metadata_len + 4 * token_count`，无尾部 HMAC 签名）。元数据移除了冗余字段 `version`、`profile`、`source_sha256`、`count`，且 `sampling` 对象不再重复携带 `max_new_tokens`（消费端由顶层 `max_new_tokens` 还原）。AIgate 只读路由字段并原样转发，正文仍需作为敏感数据保护。

`continue_final_message` 续写时，完整历史仍参与模板渲染与编码。processor 在回复配置的 `previous_content` 中只保留该模型思考解析器会用到的起止标记，避免长回答在元数据中重复存储。仅对通过版本、签名和指纹校验的包，解析器仍支持读取含完整历史的同名字段。回复配置中的工具定义按输出解析器精简（`deepseekv4`/`deepseekv41` 仅保留工具名，`kimi_k3` 省略工具列表，`qwen3_coder` 及其他需要参数类型强转的解析器仅保留工具名与非字符串参数类型），元数据上限为 2 MiB。

### Rust 执行端的错误与计数

| 条件 | Rust 内部 HTTP 响应 |
| --- | --- |
| 已设置 `bearer_token` 且凭据缺失或错误 | 401 |
| 用户输入与输出预算超过执行节点的上下文 | 400 |
| 执行端与准备端的预处理指纹不匹配 | 409 |
| 上传超过对应 HTTP 接口的字节上限 | 413 |
| v2 包验签失败、结构损坏或签发区间非法 | 502 |
| v2 包已过期或签发时间领先执行端超过 3 秒 | 503 |
| 准备池或执行池容量耗尽 | 503，`error.code=overloaded`，`Retry-After: 1` |
| 等待 Core 接收请求超时 | 504 |

3 秒容差只用于 Rust v2 消费端判断签发时间。签名有效期仍须大于 0 且不超过 300 秒，到达过期时间即拒绝提交。网关有独立的校验与错误映射，仍需同步各节点时钟。表中错误均发生在发送 SSE 响应头之前。

执行端在接收 RID 后若因容量不足拒绝请求，`sglang:rust_http_rejected_total` 的 `generation` 通道和 `sglang:rust_request_outcomes_total` 的 `rejected` 各增加一次。包校验失败及等待提交超时计为 `error`。这些失败均不增加 `sglang:num_aborted_requests_total`。主动取消与客户端断连分别保留 `aborted` 和 `disconnected`。

### 验收步骤

- 同一版本和语义配置在不同目录、角色、rank 和桶下应给出相同指纹。变更所选模板或特殊 token 后重启，确认指纹改变。仅更改已废弃字段的值应无影响。使用旧组的有效签名包验证新组拒绝不匹配的指纹。
- 使用固定模型、模板和输入，比较旧 Chat 与 v2 的提示词 ID 摘要、数量、采样和停止条件。在相同输出帧下对照 JSON 和 SSE，包括 reasoning、工具、usage 和结束标记。
- 从 Frontend 日志确认 `prompt_tokens_source=prepared` 和 `tokenize_attempts=1`。检查一次 prepare、零次旧计数、一次 P 和一次 D 执行。按各节点 `/metrics` 的 `prompt`、`prompt_short`、`generation` 队列及拒绝量观察容量。
- 在真实 PD 节点验证 1、8、32 并发下短输入与 64K 至 512K 混合负载的 TTFT、CPU、内存及各 rank 请求分布。分别覆盖上传、等待首帧、流式过程的断连和单端拒绝，核查 RID 取消、队列与 KV 释放。
- 检查过期、篡改、指纹不符、预算越界和老版本 EPP。失败请求不得静默切回普通 Chat 或单独重放 P/D。

## 早期 v2 联调记录

以下记录针对当时的版本。自动指纹与可选 Bearer 的验收需要在目标版本上单独执行。

- Rust 库测试覆盖 sglang-processor 与 sglang-server。回放固定 Core 帧比较普通 Chat 与 v2 的 JSON 和 SSE，并检查 typed、思考、工具、logprobs、结构化输出、续写、上下文边界、签名和取消。
- 跨语言测试在隔离构建环境中用 Go 推理客户端调用两个真实 Rust HTTP listener，使用测试编码器与模拟 Core。非流式和流式各完成一个请求。准备所在端编码计数共 2，另一端为 0。这个测试覆盖 HTTP 和二进制协议，未运行实际 DCU 推理、KV 传输或真实负载订阅。
- AIgate 使用 Go 1.25.7 和临时替代的 OTLP SDK 验证业务逻辑，仓库依赖未变更。私有 SDK 不可用，日志导出用例 `TestTokenizeOTLPExportedRequestFields` 在此环境与基线均失败，需要在具备正式依赖的构建环境中复核。

## 代码位置

- [Rust v2 生成与还原](src/api_server/http/openai/prepared/v2.rs)、[内部路由与鉴权](src/api_server/http/openai/prepared.rs)、[共用准备流程](src/api_server/http/openai/prepare.rs)、[回归测试](src/api_server/http/openai/prepared/tests.rs)。
- 早期联调版本的 AIgate 仓库中，`internal/inference/prepared.go` 负责准备与校验，`internal/frontend/tokenize.go` 和 `dispatcher.go` 负责选路，`internal/routing/prepared.go` 校验候选与预算，`internal/inference/client.go` 负责执行与取消。
