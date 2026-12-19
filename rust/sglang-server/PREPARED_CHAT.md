# Rust 一次分词初版设计与接入记录（2026-11）

> 当前的 Rust 和 AIgate 联合部署请参阅 [Prepared Chat v2](PREPARED_CHAT_V2.md)。

> 本文保留初版设计和当时的验证记录。2026-12-11 已合入 HTTP utility 后续改动，
> 当前字段、P 实例校验、准备阶段取消、schema v1.2 及 AIgate 修改清单请以
> [单次分词对接文档](AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md) 为准；
> 本次测试结果见 [合并验证记录](SINGLE_TOKENIZATION_MERGE_VALIDATION.md)。

基线：`codex/rust-http-utility-aigate`，`bf9e34f8dc`。实现分支：
`codex/rust-aigate-single-tokenization`。

本次实现 SGLang Rust 服务端的准备/消费协议。AIgate 仓库仅做源码核查，未修改。
附件评审稿作为设计参考；其中独立 Prompt Service 部署、分布式 attempt owner、
cancel fence、incarnation 与 KV contract 是后续系统工程，不能视为本次已经实现。

## 已实现路径

```text
AIgate 冻结最终 Chat JSON（含明确输出 token 预算）
  → POST /internal/v1/chat/prepare
  → prompt-prepare 独立 OS worker：原 prepare_chat → 模板 + 完整输入编码
  ← 二进制 PreparedPrompt：元数据、u32 IDs、HMAC
  → 按 count + profile + fingerprint 选择兼容 P/D
  → 同一 artifact 并发 POST 到 P、D 的 /internal/v1/chat/completions/prepared
  → 校验 → GenerateRequest{text:None,input_ids:Some(ids)}
  → Core/Intake 的 AlreadyTokenized 分支 → 原 Scheduler/KV/Decode
  ← 原 ChatReply 的 JSON 或 SSE（输出增量反分词仍保留）
```

“一次”指正常成功链路完整 prompt 准备一次。stop 辅助字符串可能独立编码；
P/D 消费路径不调用 codec.encode、不渲染模板。artifact 内带归一化后的 sampling、
模板 stop、stop window、reasoning parser/起始状态、stream/usage/service tier。
消费端重建并验证 sampling；继续使用原 ChatReply，避免改成原生 `/generate` 的输出格式。

第一版范围：纯文本模型、一个 prompt、`n=1`、明确正数 `max_tokens` 或
`max_completion_tokens`；支持非流式和 SSE。请求 model 必须与准备端的
served_model_name 完全一致。messages 仅允许文本 content 和
system/developer/user/assistant role。tools、tool history、多模态、logprobs、
response_format、LoRA/session 等未获准字段明确 400，不能失败后偷偷重分词。
reasoning 复用现有 Rust 的处理语义，逐模型 Python/Rust parity 仍需真实模型验收。

prepare 可以在 PD 实例上、尚未选定 bootstrap 地址时执行。它不按准备实例的
context bucket 拒绝长 prompt；实际 P/D 必须分别验证输入、输出预算和 reserved slots。
未填输出预算会 400，以免不同 bucket 各自推导不同输出上限。
任何 prepared 实例都必须关闭 auto-truncate，IDs 与输出预算不会静默缩短。

## 启用与认证

默认不启用，不创建 prompt worker；内部端点返回 404。
设置 `SGLANG_RUST_PREPARED_CHAT_CONFIG=/secure/prepared-chat.json` 后启用。
该变量已登记于 `python/sglang/srt/environ.py`；Rust 在启动 HTTP workers 时读取一次。
配置错误会导致启动失败。以下示例省略可选的 HTTP 凭据。

```json
{
  "profile": "deepseek-text-v1",
  "preprocess_fingerprint": "部署流程计算的64位十六进制SHA256摘要",
  "artifact_key": "准备端和消费端共享的独立随机HMAC密钥，至少32字节"
}
```

上例是格式说明，需替换占位值。密钥文件仅对服务账户可读，不进入 Git 或日志。
必填的 `artifact_key` 仅由准备端和消费端共享。HTTP 鉴权设置不影响 HMAC、有效期、指纹和 P/D 身份校验。

- 省略 `bearer_token` 时，以下三个端点默认不检查 `Authorization`。任何能访问这些端点的调用方都可以取得签名包并请求推理。将访问限制在受控网络内并启用 TLS。
- 显式配置有效的 `bearer_token` 后，三个端点都要求 `Authorization: Bearer <bearer_token>`，旧配置升级后继续生效。仅将 HTTP 凭据交给 AIgate。
- 凭据须为至少 32 字节的无空白可打印 ASCII 字符串，且与 `artifact_key` 不同。推荐使用随机 hex 或 base64url。显式传入 `null`、空串或其他无效值会导致启动失败。要关闭鉴权，删除该字段并重启。

这是单一内部信任域配置，没有多租户签名或多 key_id 轮换；不同租户信任域应隔离部署。

`preprocess_fingerprint` 是部署系统对**不可变预处理 manifest**的摘要，必须覆盖
实际加载的 tokenizer 文件/特殊 token、模板内容、模型 revision、处理器实现版本等。
引擎不会重新读取这些文件来证明摘要正确，不能把任意固定字符串当作内容校验。
本实现将该摘要、profile、模型名/revision/weight version、vocab/BOS、默认 sampling、
模板 selector/kwargs、parser、默认 usage、协议 schema 与 Cargo.lock 再一起计算最终 fingerprint。
指纹计算递归排序 JSON 对象的 key，保留数组顺序，避免 HashMap 或嵌套对象插入顺序
导致相同配置在不同进程产生不同指纹。
部署必须同步该 manifest 与代码版本；修改准备语义时更新 manifest/schema。
context length、PD role 和 DP rank 不入该语义指纹，以支持同模型多桶。
该指纹不代表 KV dtype、page size 或传输布局兼容；KV 兼容性仍由路由/传输契约负责。

当前基线其他 Rust HTTP 路由尚未实现统一 API-key 中间件。可选的 Bearer 校验仅覆盖以下三个端点，旧管理路由仍需网络隔离。

## HTTP 协议 v1

| 操作 | URL | 请求 | 成功响应 |
|---|---|---|---|
| 能力发现 | GET `/internal/v1/chat/capabilities` | 无正文，按配置发送 Bearer | JSON：profile、fingerprint、context_length、num_reserved_tokens、限制、能力 |
| 准备 | POST `/internal/v1/chat/prepare` | `application/json`，冻结后的 Chat 请求 | `application/vnd.sglang.prepared-chat.v1` |
| 执行 | POST `/internal/v1/chat/completions/prepared` | 上述二进制正文 + `x-sglang-execution` | 原 OpenAI Chat JSON 或 `text/event-stream` |

二进制正文不含 JSON token 数组，也不使用 base64：

| 偏移/长度 | 内容 |
|---|---|
| 0 / 8 | ASCII `SGLPP001`，包括版本 |
| 8 / 4 | `metadata_length`，uint32 little-endian |
| 12 / 4 | `token_count`，uint32 little-endian |
| 16 / metadata_length | UTF-8 JSON Metadata |
| 随后 / token_count × 4 | 连续 uint32 little-endian token IDs |
| 最后 / 32 | 对此前全部字节的 HMAC-SHA256 |

Metadata 包括 version、profile、fingerprint、精确原始请求字节的 source_sha256、
issued_at/expires_at、count、sampling、stop_str_max_len、reply。
sampling 使用独立、双向可序列化的 `PreparedSampling`：显式输出预算、min tokens、
temperature/top_p/top_k/min_p、三项 penalty、seed、ignore_eos、stop/stop_token_ids。
不能直接序列化 Scheduler 的 `SamplingParams`：其内部字段会被序列化，却在反序列化时
因 `skip_deserializing` 与 `deny_unknown_fields` 被拒绝。消费端恢复受支持字段后重新校验，
保留 greedy 归一化、模板 stop 以及签名元数据中的 stop window。
`count == token_count == len(ids)`；HMAC 同时绑定头、元数据和 IDs，包含 source hash。
不要求 AIgate 反序列化整个 ID 数组；只解析固定头及小 JSON 元数据，其余字节原样转发。
消费引擎先验 framing 和 HMAC，再解析元数据、验证 fingerprint/TTL/count/词表/预算。
不依赖本机字节序，不使用未对齐指针强转，不信任远端 count 做无界分配。

限制：输入 JSON ≤8 MiB；元数据 ≤256 KiB；IDs ≤1,048,576；
artifact ≤4,456,496 字节（16 + 262144 + 4×1048576 + 32）；TTL 300 秒。
prepare 默认 1 个 worker、4 个在途槽，独立于普通 utility 和生成准备队列。
独立线程和队列仍共享进程 CPU/内存资源，不代表物理核心独占。
响应字节持有槽位直到发送/丢弃；取消已开始的 CPU 工作不会提前释放槽位。
执行在生成准备 worker 校验，binary 上传也按 artifact 上限流式限额，避免在 HTTP loop 解析大数组。
引擎时钟需同步，签发时间晚于消费端当前时间会拒绝。
消费完成后、向 Core 交付前再次检查 TTL；Core 队列等待最多 60 秒，并按剩余 TTL 秒数
进一步缩短。超时丢弃提交 future，沿用 Core 的取消/注销守卫。这个期限约束 HTTP→Core
交付，不是 Scheduler/GPU 执行 deadline，也不证明 P/D 另一端已经收尾。

错误码包括 disabled 404、启用 Bearer 后凭据缺失或错误 401、非法/过期 artifact 400，profile/fingerprint 不匹配 409，
上传超限 413，队列耗尽/不可用 503，准备或 Core 提交超时 504。
Core 提交失败时，即使 `stream=true` 也返回普通 JSON HTTP 错误和真实状态码；
提交成功后的输出和错误沿用现有 Chat/SSE 语义。

2026-11-29 修复后的语义 schema 为 `sglang-prepared-text-chat-v1.1`，二进制 framing、
MIME 和 Metadata version 仍为 v1。采样元数据及 fingerprint 已变化，旧 artifact 不兼容；
应同步更新准备端和消费端，清理网关中的旧 artifact，重新 prepare。不得在消费端通过
回退到 Chat JSON 重分词来掩盖版本不匹配。详细问题与验证结果见
[分支审计记录](PREPARED_CHAT_AUDIT.md)。

执行信封放在 ≤4096 字节的 `x-sglang-execution` JSON header，禁止未知字段：

```json
{
  "rid": "logical-42-attempt-1",
  "bootstrap_host": "10.0.0.10",
  "bootstrap_port": 8998,
  "bootstrap_room": 123456,
  "bootstrap_pair_key": "本attempt的新随机pair-key",
  "decode_tp_size": 8,
  "routed_dp_rank": 0,
  "disagg_prefill_dp_rank": 0
}
```

非 PD 只需 rid；rid 限 1..128 字符的 ASCII 字母/数字/`-`/`_`。
PD 必须提供有效 host/port/room/pair key。大 room 使用 int64 JSON 整数，Go 不能先解成
float64。routed_dp_rank 必须匹配被访问监听端；disagg_prefill_dp_rank 归 P，不能混用。
P/D artifact 完全相同；执行头的 routed_dp_rank 可以因目标监听端不同而不同。
P/D 同一次 attempt 使用相同 rid、room、pair key。该头由受信任的 AIgate 构造，
不在 artifact MAC 内；上游普通用户的同名 header 必须清除，不能透传。

## AIgate 需要改哪些

已核查本机 `C:/Users/ybhe2/DCU/code/aigate/AIgate` 的以下现有实现。

| 文件/现有入口 | 所需修改 |
|---|---|
| `internal/session/session.go: Request` | 增加不可变 PreparedArtifact：`[]byte`、count、profile、fingerprint、source hash、expires_at；生命周期随 Session/Response Body；保留冻结的 `PreparedEngineJSON` 到完成校验 |
| `internal/inference/tokenize.go: PrepareRequest/Tokenize/decodeTokenizeCount` | 在 legacy/prepared 选择后，prepared 调用 `/internal/v1/chat/prepare`；严格限制响应读取长度；核对 MIME、magic、长度、count、source hash、能力指纹及有效期；保存全部正文，不再只返回 uint64 count |
| `internal/frontend/tokenize.go: callRouteWithTokenize` | 将“准备”与“多桶才计数”解耦；支持的单桶请求也准备一次；在准备前做 profile 白名单；prepare 成功后禁止重写 messages、kwargs、sampling 或再次 `/v1/tokenize` |
| `internal/routing/tokenize.go`、路由注册、`router.proto` | 注册协议版本/profile/fingerprint/context/KV 兼容能力；准备端与候选 P/D 的语义指纹必须一致，按 `count + 输出预算 + reserved` 选择可用 bucket；不能只比较 model 名 |
| `internal/inference/client.go: Dispatch` | prepared 分支将同一个 `[]byte` 分别作为 P/D 的 Body（各自 bytes.Reader）；使用新 URL/MIME，不再 json.Marshal artifact；rid/bootstrap/pair/rank 移入执行头；`execute` 不能硬编码 `application/json` |
| `internal/inference/client.go: requestBody/execute` | 避免 prepared 再调用旧 requestBody；保留原 JSON/SSE 响应解析；生成本次 attempt 的有限执行头并清除外部同名头；仅在引擎配置凭据时发送内部 Bearer，否则省略 Authorization |
| `internal/inference/abort.go` + attempt owner | 任一端失败/断连/deadline，向原 P/D 定向取消并关闭 D Body，记录两端收尾状态；不能只 cancel Go context；未实现可靠收尾前关闭透明重试 |

特别注意：现有 `Tokenize` 会剥离 `stream_options` 并强制 `stream=false`。
新 prepare 调用必须保留最终的 stream/stream_options，否则 artifact 中的回复模式会错误。
rid/bootstrap/rank 等执行字段应在冻结 B **之前**移到执行信封；源 hash 计算对象必须
正是提交 prepare 的字节。模板动态日期等默认值只在此次冻结时物化一次。

解析固定头的 Go 核心形状：

```go
if len(data) < 48 || len(data) > 4456496 || string(data[:8]) != "SGLPP001" { return errBadArtifact }
metaLen := uint64(binary.LittleEndian.Uint32(data[8:12]))
count := uint64(binary.LittleEndian.Uint32(data[12:16]))
if metaLen > 262144 || count == 0 || count > 1048576 ||
    uint64(len(data)) != 16+metaLen+4*count+32 { return errBadArtifact }
// json.Unmarshal(data[16:16+metaLen], &meta)，检查 count/source/profile/fingerprint/TTL。
// artifact 验签由引擎负责；AIgate 经可信 TLS 接收并保存原始 data。
// bytes.NewReader(data) 可各创建一个给 P/D，禁止修改底层 data。
```

IDs 线上按 u32 是容量/解析优化；SGLang 内部仍为 `Vec<i64>`。消费入口做一次线性
解包扩宽，然后复用已有 Rust→Python Scheduler 的 Buffer/NumPy 通道，**不是端到端零拷贝**。
无需为了 HTTP 二进制 IDs 修改 tokenizer 算法、attention kernel、Scheduler 输入语义或 GPU KV 数据布局。
如果未来要求 uint32 一路传到 Python，则需另审 `message/buffers.rs`、wire、PyO3/NumPy dtype
和 Python 接收端；这不是实现一次分词的前置条件。

## PD 生产部署还缺的契约

本次复用既有 bootstrap/pair key、CoreCall 取消、KV 传输逻辑。没有新增“取消先于准入”的
持久 fence，没有目标 incarnation 校验，没有将 artifact digest 强制传播到 KV 接收边界，
没有证明 HTTP abort 200 等价于 GPU/KV released。artifact MAC 只保护输入，不解决这些问题。

完整 PD 生产方案仍需：AIgate PairAttemptOwner、原实例定向双端取消及收尾证明；
Core/Admission 的 attempt fence；wire/Python io_struct/KV metadata 中的配对 contract
（输入摘要、有效采样预算、模型/LoRA/KV 配置、attempt/incarnation），在实际 KV 接收处验证。
仅在未发送任何下游响应、旧 attempt 已确认结束且 artifact 有效时，才允许用全新
rid/room/pair nonce 有限重试。现版本能力接口明确 `transparent_retry:false`。
多模态/EPD 还需媒体特征、占位符展开、位置元数据、有效长度及 feature lease，不能只传 IDs。

<a id="pd-workers"></a>

## P、D 线程池配置建议

以下是 64 并发、64K～512K 混合输入的首轮压测起点。假设 AIgate 把
`/internal/v1/chat/prepare` 发到一个 P 端口，再向 P 和 D 并发提交相同的
artifact。D 有 8 个 DP 监听端口，表中的数字均按**单个端口**计算。

P、D 都需部署本分支配套的 Python 代码和 Rust 扩展，设置
`SGLANG_RUST_SERVER=1`，并通过 `SGLANG_RUST_PREPARED_CHAT_CONFIG` 指向上文
的配置文件。只增加线程参数不会开启协议。下表中的参数追加到各自的
`sglang serve` 命令，已有同名参数直接替换。

| 参数 | P | D 每个端口 | 作用 |
| --- | ---: | ---: | --- |
| `--tokenizer-worker-num` | 1 | 1 | 未指定普通预处理或核心分词线程数时使用的默认值 |
| `--rust-http-workers` | 4 | 2 | HTTP 运行时线程 |
| `--rust-chat-prepare-workers` | 8 | 2 | 普通 Chat 和 prepared 执行校验，对应 64 和 16 个 generation 在途槽 |
| `--rust-tokenizer-workers` | 2 | 1 | 核心文本编码，已有 input_ids 的执行请求跳过此池 |
| `--rust-prompt-prepare-workers` | 8 | 1 | 分别处理多个 prepare 请求，单个提示词仍按原方式完整分词 |
| `--rust-prompt-prepare-capacity` | 64 | 4 | prepare 总在途槽，包括上传、排队、执行和仍被持有的响应 |
| `--detokenizer-worker-num` | 1 | 4 | 反分词 |

不指定新参数时，普通 Chat 和核心分词沿用 `--tokenizer-worker-num`。
HTTP 线程数默认为 4、原分词和反分词参数三者的最大值。
启用协议后 prepare 默认 1 个线程、4 个槽位。只调线程数时，默认槽位为
`max(4, prompt 线程数)`。显式设置较小容量将限制实际并行度。
`/v1/tokenize` 仍由 `SGLANG_RUST_UTILITY_WORKERS` 和
`SGLANG_RUST_UTILITY_CAPACITY` 单独控制。

按默认 utility 配置及纯文本模型估算，P 前端预算为 27 个逻辑 CPU，D 每端口
14 个，另留调度器核心。可用 CPU 较少时线程会共享前端核心。64 个 8 MiB
请求同时上传时仅请求体就可能占用 512 MiB，另需考虑解析、编码及响应内存。
如果 AIgate 实际把 prepare 发往 D，应按该端口收到的请求量调整 D 的 prompt 池。
这些槽位只控制 HTTP 准入，推理并发还取决于调度器和 KV 容量。

压测时按 DP rank 观察 `sglang:rust_http_in_flight` 和
`sglang:rust_http_rejected_total` 的 `lane="prompt"`、`lane="generation"`。
前者用于定位准备端拥塞，后者用于定位执行端拥塞。结合 CPU、内存和首 token
延迟判断是否继续增加 worker。协议内容、签名和兼容指纹不受线程数影响。

## 验证与验收

新增 Rust 测试位于 `src/api_server/http/openai/prepared/tests.rs`：准备后双消费者的
IDs 一致、consumer 不再 encode、stop 保留、HTTP unary/SSE、认证、篡改/截断/额外字节、
过期/指纹失配、非法 IDs/count、DP 执行元数据及上下文超限；本次再补充采样往返、
指纹对象顺序、凭据隔离、reserved tokens 分桶边界、流式提交错误码、队列超时与取消注册回收。

```bash
cd rust
cargo test --locked -p sglang-server --lib api_server::http::openai::prepared
cargo test --locked -p sglang-server --lib api_server::http::work
cargo test --locked -p sglang-server --lib api_server::http::openai::chat
```

2026-11-28 本机验证：修改的 6 个 Rust 文件通过 `rustfmt --check` 和 Rust
语法树解析；Python 环境变量文件通过 AST 解析；Cargo.toml/Cargo.lock 通过 TOML
解析；`git diff --check` 通过。恢复了本机缺失的 Rust 1.92 编译器 DLL，但
`cargo check --tests --offline --locked` 因缓存缺少 `tonic-prost-build` 停在依赖解析；
在线 `cargo check --tests --locked` 在下载 `prost-reflect` 索引时连接超时。
尝试连接的 Linux 构建机也超时。**尚未完成 Rust 类型/编译检查、Rust 单测及真实推理测试**。
新增测试是待运行的验证代码，不能记为通过。

2026-11-29 审计验证：独立 Rust harness 引用本仓库真实 `sampling/types/regex/environ`
模块，并抽取本次生产协议实现，实际运行 **46 项测试全部通过**（5 项审计测试、
41 项被引用模块的已有测试）。配置/HTTP 响应/回复类型使用最小边界替身，未运行 HTTP
路由、完整 Core 或真实 tokenizer；因此这些结果不等同于上述完整服务端测试通过。
依赖下载已推进，但本机完整构建仍在原生依赖阶段受阻：MSVC 缺少 `link.exe`，GNU
工具链在 `ring` 构建时缺少 `gcc.exe`。完整 Rust HTTP 回归和 GPU/PD 验收尚未完成。

上线前需要真实模型/PD 验证：一次 prepare，P/D 完整输入 encode=0，最终入队 IDs 一致；
对照旧路径的 content/reasoning/finish/usage/stop、长输入 bucket 边界；队列过载、慢上传/
慢响应、SSE 断连、单端失败、实例重启、TTL 与模板升级；记录 CPU、TTFT、SSE p99、RSS
及两端请求/KV 回收。没有实测性能倍数结论。
