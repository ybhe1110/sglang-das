# AIgate 与 SGLang Rust 的一次分词部署说明

本文说明 SGLang Rust 与 AIgate 独立 EPP 模式的对接。对外仍使用 `POST /v1/chat/completions`。引擎启用 Prepared Chat 后，EPP 自动发现模型能力。首次部署需要一起更新 Rust、EPP 和 Frontend。内嵌路由模式保留原行为。

如需在分词时估计可复用前缀，请参阅 [Mooncake L3 预查询](MOONCAKE_PREQUERY.md)。命中提示通过单一响应头 `X-SGLang-Cache-Hint: l3=<hit_tokens>` 传递（无命中信息或失败时省略），不写入 Artifact。

## 支持范围

| 请求 | 行为 |
| --- | --- |
| 支持 v2 的 Rust P/D、OpenAI Chat、纯文本、单个选择，输出上限可省略 | 使用 Prepared Chat v2，支持 JSON 和 SSE |
| 带图片等媒体、Anthropic、多个选择或模型未启用 v2 | 保留原路由与处理逻辑，沿用其限制 |
| 已选 v2 但无兼容节点、鉴权失败、Artifact 无效、过期或过载 | 返回错误，禁止自动重新分词或单边重放 |
| 旧版内部调用方 | 纯文本引擎保留 [Prepared v1](PREPARED_CHAT.md) 契约 |

每个成功的 v2 请求只对完整输入做一次编码。模板内辅助处理、停止词处理、输出反分词和用户主动重新发起的请求不计入这一次。没有跨请求缓存或分布式执行去重。

## 输出上限与选桶

普通 Rust 文本 Chat、Prepared v1 和 v2 都优先使用非空的 `max_completion_tokens`，其次取 `max_tokens`。显式值必须为正整数。两者都省略或为 `null` 时，符合条件的请求继续走 Prepare，Frontend 不补上限。

- **Prepare** 保留原始上限。v2 顶层 `max_new_tokens` 必须存在，值为正整数或 JSON `null`。v1 的对应字段为 `sampling.max_new_tokens`。准备端可能与执行端处于不同的上下文桶。
- **选桶时**，Frontend 在 Prepared 路由 RPC 中用 `max_new_tokens=0` 表示缺省，EPP 此时参考模型生效的 `output_budget`（含 `output_budget_overrides`）。显式指定时，EPP 用请求上限选桶。两种情况都优先选 P 和 D 扣除各自预留后能完整满足预算的最小可用桶，预算不足时回退最大可用桶。若所有已知兼容配对均无法让两端各保留至少 1 个生成 token，EPP 返回 400 `context_length_exceeded`。
- **执行时**，Rust 各端计算 `剩余空间 = context_length - 输入 token 数 - num_reserved_tokens`。指定上限时最多生成 `min(用户上限, 剩余空间)`，缺省时可用全部剩余空间。执行端只调整采样参数，保留完整输入和原始 Artifact。例如剩余 104,482 tokens、请求 `max_tokens=128000` 时，生成上限收缩为 104,482。

## 请求路径

启用 [Optimistic PD](OPTIMISTIC_PD.md) 时，步骤 4 和 5 改为先选 P 并向它派发，
收到 P 的 READY 后再选择和派发 D。P 走 SSE，D 保持原始 `stream`，两端复用同一份计划。

1. Frontend 检查请求和模型目录中的能力，通过 gRPC `SelectTokenizeEndpoint(prefer_prepared_v2=true)` 请求准备节点。单桶、关闭旧计数选路时也执行。准备端可以是 P 或 D。
2. Frontend 使用普通 Chat 的请求整理逻辑，应用 thinking、日期、续写与流式 usage 默认值，去除由网关管理的 RID 和 PD 字段，冻结最终 JSON。只调用一次 `POST /internal/v1/chat/prepare`，用 `Accept: application/vnd.sglang.prepared-chat.v2` 协商。
3. Rust 复用普通 Chat 的模板渲染、processor 或 typed 适配、参数归一化和响应设置。在 `prompt-prepare` 或短请求池生成无签名二进制 Artifact。此时不绑定执行 rank，也不按准备节点的上下文截断输入。AIgate 校验帧长、预算、流式标记与有效期。
4. Frontend 将输入数量与可选的输出上限传给 EPP 的 `SelectRoute`。P/D 必须同上下文桶、同传输组、同引擎组。EPP 按上述规则选桶，保留负载和准入检查。路由 RPC 切换 EPP 时沿用已准备结果。
5. 传统模式下 Frontend 向 P/D 并行发送同一份二进制正文到 `POST /internal/v1/chat/completions/prepared`，以相同的 v2 MIME 作为 Content-Type。`X-SGLang-Execution` 精简为：Prefill 携带 `rid`、`bootstrap_host`、`bootstrap_port`、`bootstrap_room`、`bootstrap_pair_key` 及可选 `uncached_tokens`（5–6 字段）；Decode 携带 `rid`、`bootstrap_host`、`bootstrap_port`、`bootstrap_room`、`bootstrap_pair_key`、`disagg_prefill_dp_rank`（6 字段）。不再传递 `routed_dp_rank`、`cache_status`、`decode_tp_size` 或任何进程实例 ID。
6. Rust 在上传阶段预留原 RID 的取消票据。执行端验证帧结构、有效期、指纹、词表、目标上下文与 PD 信息，按自身 rank 自动补齐 `routed_dp_rank`（P 同时补齐 `disagg_prefill_dp_rank`），按普通 Chat 的处理分支构造响应器。用已有 input_ids 提交 Core 和 Python Scheduler，跳过完整提示词渲染和编码。AIgate 沿用 P 确认、D 输出、断连和 `/abort_request` 逻辑。取消使用执行 RID，已结束的一端不用重复取消。

普通 Chat 与 v2 都受现有网关字段策略约束。例如早期联调版本 AIgate 的 `requestBody` 会移除 `response_format`，Rust 直连支持该字段并不代表通过网关可以透传。工具和思考输出要求正确配置相应的解析器。相同配置和 Core 输出帧应产生相同响应语义，动态 ID、时间戳、硬件和并行调度导致的采样差异需要分别评估。

## 启用与回滚

### 1. 升级 Rust 并准备配置

给可互通的所有 P/D 挂载只读配置。以下 JSON 采用默认的无 Bearer 模式；Artifact 不再做 HMAC 签名，不再需要 `artifact_key` 或 `key_id`（旧配置中的这些字段会被自动忽略以便平滑升级）。

```json
{
  "profile": "dsv41-text",
  "allow_text_on_multimodal": true,
  "short_prompt_workers": 0
}
```

- `profile` 可选，默认 `"default"`。旧配置中残留的 `artifact_key`、`key_id`、`preprocess_fingerprint` 均接受并忽略。
- 多模态模型需要显式允许文本路径。此时只允许纯文本请求使用 v2，含媒体请求仍走原路径。纯文本模型可省略 `allow_text_on_multimodal`。关闭自动截断，保留 tokenizer 初始化，不配置 `preferred_sampling_params`。
- 容器内设置环境变量，启动参数按每个 listener 的 CPU 预算调整。

```bash
export SGLANG_RUST_SERVER=1
export SGLANG_RUST_PREPARED_CHAT_CONFIG=/run/secrets/prepared.json
# 追加到现有启动命令的示例参数
# --rust-prompt-prepare-workers 4 --rust-prompt-prepare-capacity 16
```

#### 预处理指纹

Rust 在启动时根据实际加载的内容计算 `fingerprint`。能力发现、签发和执行校验都复用该值，请求期间无需重读文件或重新计算指纹。更换 tokenizer、模板或相关配置后，重启受影响的引擎并重新发现能力。

- 指纹覆盖 tokenizer 内容、特殊 token、实际选中的模板及渲染器、处理器版本和影响请求语义的设置，包括默认采样、模板参数和解析器。
- DeepSeek V4.1 的 `--dsv41-prompt-encoder` 也参与指纹计算。使用 1214 权重和分段编码时，准备端、P 和 D 端统一指定 `--dsv41-prompt-encoder fastokens-segmented`。从启用自动截断的部署切换到 Prepared Chat 时，先移除 `--allow-auto-truncate`，再设置 `SGLANG_RUST_PREPARED_CHAT_CONFIG`。
- 本地挂载路径、P/D 角色、rank 和上下文桶大小不参与指纹。网关仍要分别校验上下文预算、实例身份和 KV 传输兼容性。
- 部署无需生成摘要。为兼容旧配置，新引擎接受 `preprocess_fingerprint` 但忽略其值。关键内容加载或计算失败时，引擎不宣告 Prepared Chat 兼容能力，也不会使用旧值兜底。

#### HTTP Bearer 鉴权

Rust 启动时读取配置。未设置 `SGLANG_RUST_PREPARED_CHAT_CONFIG` 时，Prepared Chat 关闭，三个内部端点返回 404。启用该功能后，`bearer_token` 控制这三个端点的 HTTP 鉴权，v1 和 v2 共用同一规则。

| 引擎配置 | 调用方行为与结果 |
| --- | --- |
| 省略 `bearer_token`（默认） | 调用 `GET /internal/v1/chat/capabilities`、`POST /internal/v1/chat/prepare` 和 `POST /internal/v1/chat/completions/prepared` 无需 `Authorization`，即使传入也不校验。 |
| 设置有效的 `bearer_token` | 每次调用都要发送 `Authorization: Bearer <bearer_token>`，缺失或错误返回 401。原有带凭据的配置升级后仍执行鉴权。 |
| 值为 `null`、空字符串、非字符串或不符合要求 | 引擎拒绝启动。要关闭校验，删除整个字段再重启。 |

要启用鉴权，在上面的 JSON 中加入 `"bearer_token": "<独立随机凭据>"`，把占位符替换为至少 32 字节、无空白的可打印 ASCII 字符串。

**省略 Bearer 后，任何能访问引擎端口的调用方均可请求准备包并提交推理。** 将这些端点限制在可信网络内，保护传输通道，不记录密钥、执行头或提示词。两种模式均保留有效期、预处理指纹和上下文预算校验。

#### 准备线程与容量限制

`short_prompt_workers` 默认为 0。设为 1 时，上例为短请求保留 1 个线程及 1 个槽，其他请求使用 3 个线程及 15 个槽。短请求要求已知 Content-Length 且不超过 32 KiB。预留数须小于总线程数和总容量。D 有 8 个 listener 时要按 8 倍核算，不能直接照搬 P 的配置。容量耗尽时在推理前拒绝。超长输入需留意请求 JSON 上限 8 MiB、元数据 256 KiB、最多 1,048,576 个 ID 和执行头 4096 字节。

### 2. 升级 EPP 并检查发现结果

EPP 读取 direct_rank_v2 节点主端口 `/server_info.prepared_chat_v2`，把能力复制给本节点各 rank，无需向其他 rank 探测。替换以下示例地址，检查同组准备端、P、D 的指纹是否完全一致。脚本在缺少能力、单台节点上报的两个上下文长度不一致或节点间指纹不匹配时返回非零状态。各节点可以属于不同的上下文桶。各 listener 需使用一致的预处理配置。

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

### 3. 配置 Frontend

Frontend 根据模型目录自动选择协议。部署前确认所用 AIgate 版本支持 v2 和可选 Bearer。无凭据时应省略 `model_routing.prepared_chat.bearer_file` 和内部 `Authorization` 请求头，禁止转发用户的同名头。开启鉴权时，文件仅包含原始凭据，不含 `Bearer ` 前缀。超时示例考虑长输入，需根据准备耗时与网关总超时校准。旧计数和 v2 共用此并发限制与超时配置。

```toml
# 仅在引擎配置了 bearer_token 时启用
# [model_routing.prepared_chat]
# bearer_file = "/run/secrets/sglang-prepared-bearer"

[routing.tokenize]
request_timeout = "30s"
total_timeout = "35s"
max_concurrency = 64
max_response_body_bytes = 16777216
```

若同时迁移到无凭据模式，先保留客户端凭据，在新版本准备端与执行端的配置中省略 `bearer_token`。确认所有目标均可无凭据访问后，再移除客户端凭据并重建客户端或重启 Frontend。回退到要求 Bearer 的旧引擎前，先恢复客户端凭据和对应的引擎配置。

Artifact 从签发起最多 300 秒内可提交，要求各节点时钟同步。已运行的推理不受此 TTL 限制。

### 4. 升级、混部与回滚

旧 Rust Prepare 要求显式正数上限，旧执行端无法读取 `max_new_tokens: null`。Rust 适配器源码参与 `fingerprint` 计算，本次更新也会改变指纹。需要配套升级 Frontend、EPP、准备端和 P/D。相同的 v2 MIME 和模型名无法保证新旧引擎互通。

1. 升级前保留旧镜像、原配置及旧版准备端与 P/D 的配对信息。可以并行部署时，先建立完整的新版本组再切流。只有一对 P/D 时，先暂停该模型的新流量，排空在途请求后整组升级，确认能力匹配再恢复。
2. EPP 不按指纹隔离候选。部署时隔离新旧流量，保证同组准备端、P 和 D 的指纹一致。执行端检测到指纹不匹配时返回 409，禁止透明重试或重新分词。
3. 回滚时先暂停受影响模型的新流量，等在途请求结束后再恢复旧版配套组件、旧配置及同版本 P/D 配对。旧版本可能仍依赖原配置中的指纹字段和凭据。确认旧组能力一致后再恢复流量。新包不能转交旧组。

## 线格式与验收

二进制布局为 8 字节 `SGLPP002`、两个小端 u32（元数据长度和 token 数）、JSON 元数据、连续小端 u32 IDs（总长度 `16 + metadata_len + 4 * token_count`，无尾部 HMAC 签名）。元数据移除了冗余字段 `version`、`profile`、`source_sha256`、`count`，且 `sampling` 对象不再重复携带 `max_new_tokens`（消费端由顶层 `max_new_tokens` 还原）。AIgate 只读路由字段并原样转发，正文仍需作为敏感数据保护。

`continue_final_message` 续写时，完整历史仍参与模板渲染与编码。processor 在回复配置的 `previous_content` 中只保留该模型思考解析器会用到的起止标记，避免长回答在元数据中重复存储。仅对通过版本和指纹校验的包，解析器仍支持读取含完整历史的同名字段。元数据上限仍为 256 KiB，超大的工具定义等字段仍可能超限。

### Rust 执行端的错误与计数

| 条件 | Rust 内部 HTTP 响应 |
| --- | --- |
| 已设置 `bearer_token` 且凭据缺失或错误 | 401 |
| 完整输入加本端预留后无生成空间，或 `min_tokens` 大于收缩后的上限 | 400 |
| 执行端与准备端的预处理指纹不匹配 | 409 |
| 上传超过对应 HTTP 接口的字节上限 | 413 |
| v2 包缺少 `max_new_tokens`、结构损坏或签发区间非法 | 502 |
| v2 包已过期或签发时间领先执行端超过 3 秒 | 503 |
| 准备池或执行池容量耗尽 | 503，`error.code=overloaded`，`Retry-After: 1` |
| 等待 Core 接收请求超时 | 504 |

3 秒容差只用于 Rust v2 消费端判断签发时间。Artifact 有效期仍须大于 0 且不超过 300 秒，到达过期时间即拒绝提交。网关有独立的校验与错误映射，仍需同步各节点时钟。表中错误均发生在发送 SSE 响应头之前。

执行端在接收 RID 后若因容量不足拒绝请求，`sglang:rust_http_rejected_total` 的 `generation` 通道和 `sglang:rust_request_outcomes_total` 的 `rejected` 各增加一次。包校验失败及等待提交超时计为 `error`。这些失败均不增加 `sglang:num_aborted_requests_total`。主动取消与客户端断连分别保留 `aborted` 和 `disconnected`。

### 验收步骤

- 同一版本和语义配置在不同目录、角色、rank 和桶下应给出相同指纹。变更所选模板或特殊 token 后重启，确认指纹改变。仅更改已废弃字段的值应无影响。使用旧组的有效 Artifact验证新组拒绝不匹配的指纹。
- 使用固定模型、模板和输入，比较旧 Chat 与 v2 的提示词 ID 摘要、数量、采样和停止条件。在相同输出帧下对照 JSON 和 SSE，包括 reasoning、工具、usage 和结束标记。
- 从 Frontend 日志确认 `sequence_routing_state=prepared_v2` 和 `tokenize_attempts=1`。仅显式指定上限时应有 `prepared_max_new_tokens`。检查一次 prepare、零次旧计数、一次 P 和一次 D 执行。按各节点 `/metrics` 的 `prompt`、`prompt_short`、`generation` 队列及拒绝量观察容量。
- 在真实 PD 节点验证 1、8、32 并发下短输入与 64K 至 512K 混合负载的 TTFT、CPU、内存及各 rank 请求分布。分别覆盖上传、等待首帧、流式过程的断连和单端拒绝，核查 RID 取消、队列与 KV 释放。
- 验证省略上限、双 `null`、超额预算收缩、输入无剩余空间和显式 0。检查过期、损坏、指纹不符及旧版 EPP。失败请求不得静默切回普通 Chat 或单独重放 P/D。

## 早期 v2 联调记录

以下记录针对当时的版本。自动指纹与可选 Bearer 的验收需要在目标版本上单独执行。

- Rust 库测试覆盖 sglang-processor 与 sglang-server。回放固定 Core 帧比较普通 Chat 与 v2 的 JSON 和 SSE，并检查 typed、思考、工具、logprobs、结构化输出、续写、上下文边界、签名和取消。
- 跨语言测试在隔离构建环境中用 Go 推理客户端调用两个真实 Rust HTTP listener，使用测试编码器与模拟 Core。非流式和流式各完成一个请求。准备所在端编码计数共 2，另一端为 0。这个测试覆盖 HTTP 和二进制协议，未运行实际 DCU 推理、KV 传输或真实负载订阅。
- AIgate 使用 Go 1.25.7 和临时替代的 OTLP SDK 验证业务逻辑，仓库依赖未变更。私有 SDK 不可用，日志导出用例 `TestTokenizeOTLPExportedRequestFields` 在此环境与基线均失败，需要在具备正式依赖的构建环境中复核。

## 代码位置

- [Rust v2 生成与还原](src/api_server/http/openai/prepared/v2.rs)、[内部路由与鉴权](src/api_server/http/openai/prepared.rs)、[共用准备流程](src/api_server/http/openai/prepare.rs)、[回归测试](src/api_server/http/openai/prepared/tests.rs)。
- 早期联调版本的 AIgate 仓库中，`internal/inference/prepared.go` 负责准备与校验，`internal/frontend/tokenize.go` 和 `dispatcher.go` 负责选路，`internal/routing/prepared.go` 校验候选与预算，`internal/inference/client.go` 负责执行与取消。
