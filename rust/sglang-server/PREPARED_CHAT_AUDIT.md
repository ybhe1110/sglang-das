# 一次分词分支审计与修复记录

> 本文为 2026-11-29 的历史审计。合入后续 HTTP 改动的当前协议见
> [AIgate 单次分词对接](AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md)，
> 新一轮验证见 [合并记录](SINGLE_TOKENIZATION_MERGE_VALIDATION.md)。

日期：2026-11-29。分支：`codex/rust-aigate-single-tokenization`。
审计对象：首次实现提交 `77fa662713`，并追踪其调用的 Chat、Sampling、HTTP worker、
Core 提交与取消路径。本文记录已确认的问题，不代表整个服务端已完成安全认证。

结论：原提交存在编译阻断和合法 artifact 无法消费的功能阻断，不能直接用于上线。
以下 7 类问题已在本分支修复；完整服务端构建、HTTP 集成测试及真实 PD 推理仍待验证。

## 已修复的问题

| 优先级 | 问题与触发条件 | 影响 | 修复 |
|---|---|---|---|
| P1 | 指纹 `json!` 直接使用 `DefaultSamplingParams`，但该类型没有实现 `Serialize` | 编译器无法满足序列化 trait 约束；即使不开启功能，也不能规避编译 | 显式构建 temperature/top_p/top_k/min_p/repetition_penalty 标量对象，不修改共享配置类型 |
| P1 | Metadata 直接携带 `SamplingParams`；该类型的内部字段参与序列化，却被其严格反序列化器拒绝 | 正常签发、签名正确的 artifact 也会在消费时返回 400 | 引入独立 `PreparedSampling` 对称传输类型，恢复后重新 normalize/verify，保留 greedy、stop、seed、预算等语义 |
| P1 | 指纹直接哈希含 HashMap 的 JSON；workspace 启用了 `preserve_order` | 相同配置可因进程随机哈希顺序、嵌套对象插入顺序而产生不同指纹，P/D 错误返回 409 | 递归排序对象 key，保持数组顺序；同时补入遗漏的 chat template selector，显式绑定新的语义 schema |
| P1 | `stream=true` 被传给提交阶段的错误包装器，即使尚未发送响应头 | Core 不可用/过载被包装为 HTTP 200 SSE，AIgate 可能误判为成功或已提交 | 在 prepared 的 Core 提交阶段强制使用真实 HTTP 错误状态；成功提交后的 SSE 语义保持原实现 |
| P1 | HTTP worker 的 60 秒限时仅覆盖上传与 CPU 准备，未覆盖后续 Core 队列等待 | 堵塞提交可长期占住 ingress 槽位及 IDs，甚至在 artifact 已过期后继续等待交付 | 交付前重查 TTL，Core 提交等待限制为 `min(60 秒, 剩余 TTL 秒数)`；超时返回 504，丢弃 future 触发现有取消/注销守卫 |
| P2 | 配置允许 Bearer 与 HMAC key 相同，且允许空格/控制字符 Bearer | 共用密钥时，持有 HTTP 凭据的一方也持有签发能力；部分凭据无法通过 HTTP header 正常发送 | 启动拒绝相同密钥；Bearer 限定为无空白的可打印 ASCII；测试使用两个不同的凭据 |
| P2 | capabilities 返回 context length，却没有 reserved token 数量 | AIgate 不能只依据能力接口正确计算 bucket 边界，选中的引擎可能拒绝预算 | 增加 `num_reserved_tokens`；路由检查 `count + max_new_tokens + num_reserved_tokens <= context_length`，引擎仍独立复查 |

### 采样协议为什么必须单独定义

`message/sampling.rs` 中 `SamplingParams` 的 `stop_strs`、`is_normalized` 等内部字段带有
`skip_deserializing`，结构体同时带 `deny_unknown_fields`。这不是“忽略内部字段后再归一化”：
这些字段从其可反序列化字段集合中被排除，自己序列化出来的 JSON 会触发 unknown field。
独立 Rust 测试已使用真实 `SamplingParams` 复现该问题。

修复没有放宽公共采样输入的严格校验，避免外部请求伪造 `is_normalized` 等管线状态。
`PreparedSampling` 只包含当前文本 profile 可产生的有效字段；消费者重建内部类型，
重新执行已有校验，并恢复已签名的 stop window。新增回归还比较正常 Chat 路径与
prepare/consume 路径的完整采样对象，覆盖 temperature=0 的 greedy 归一化。
未来扩展 tools、grammar、logprobs 等能力时，必须同步评审此传输类型，不能只扩大请求白名单。

### 超时修复的实际边界

Core 的 `generate` 在等待 intake 队列前建立 Generation/RuntimeCall 守卫。
超时丢弃等待 future 后，复用守卫的取消与注册清理逻辑，不额外构造一个可能取消新请求的
公共 rid abort。新增回归把 intake 队列填满，再验证第二个提交返回 504、未进入队列，且
不再留在取消注册表中。

这里的“提交成功”指 Core 接收了待处理事件，不代表 Scheduler 已接受或 GPU 已执行。
TTL 使用现有秒级时间戳；队列限时不等于精确的跨节点执行 deadline。已入 Core 队列后的
等待、流式输出及 P/D 对端回收，需要独立的端到端 deadline/attempt 协议。

## 已检查的协议边界

- 验签前先验证 magic、正文长度、metadata 长度及 ID count 上限；长度运算受固定上限约束。
- HMAC 覆盖头部、元数据及所有 IDs；元数据解析和 IDs 扩宽在验签之后进行。
- ID 使用固定宽度 little-endian u32，消费时扩宽为 i64，并校验词表与本实例上下文预算。
- 消费路径构造 `text: None, input_ids: Some(ids)`，不调用模板渲染或完整 prompt 编码。
- MIME、上传字节、执行头长度、执行字段白名单、rid 格式、PD 必填项及入口 DP rank 均有检查。
- 该功能默认关闭；内部能力、prepare、consume 三个端点都要求 Bearer。

这些检查没有发现本次新增的无界 count 分配、未对齐指针读取或验签前 token 消费路径。
这只是本次源码审计范围内的结论，不是对所有输入和底层依赖无漏洞的保证。

## 验证结果

| 验证 | 结果及边界 |
|---|---|
| 独立 Rust 协议 harness | **46 passed, 0 failed**：5 项审计测试 + 41 项真实 sampling/types/regex/environ 模块已有测试 |
| 5 项审计测试 | 原采样 JSON 自读失败复现；新采样完整往返；嵌套对象顺序稳定且数组顺序敏感；默认参数/模板变化影响指纹；二进制签名往返及篡改、过期、指纹不匹配拒绝 |
| 服务端回归代码 | 在 `src/api_server/http/openai/prepared/tests.rs` 增加 6 项回归：采样 parity、指纹、流式 503、队列超时注销、凭据隔离、reserved tokens 能力及预算边界；**尚未完整编译或运行** |
| 完整构建 | 未通过环境前置条件：本机 MSVC 缺 `link.exe`；补充的 GNU Rust 工具链在原生依赖 `ring` 构建时缺 `gcc.exe` |
| 真实模型 / P/D / 性能 | 未运行，不能给出准确率、无泄漏、吞吐或 TTFT 改善结论 |

本机 harness 位于 `C:\tmp\sglang-prepared-audit\harness`，日志位于
`C:\tmp\sglang-prepared-audit\harness-test.log`。它引用仓库的真实采样等模块，抽取
`PreparedConfig`、`PreparedSampling`、Metadata、编解码及 ID 校验的生产实现；
配置、HTTP Response 和 PreparedReply 使用最小边界替身。因此它能验证协议与采样逻辑，
不能替代完整 HTTP/Core/Chat 模块的类型检查和集成测试。该临时验证工程不进入产品源码。

在具备项目原生依赖的 Linux 开发环境，仍需运行：

```bash
cd rust
cargo check --locked -p sglang-server --tests
cargo test --locked -p sglang-server --lib api_server::http::openai::prepared
cargo test --locked -p sglang-server --lib api_server::http::work
cargo test --locked -p sglang-server --lib api_server::http::openai::chat
```

之后按 [接入文档](PREPARED_CHAT.md) 的验收清单运行真实 tokenizer 与 P/D 对照测试。

## 未由本次修复解决的系统风险

1. **预处理 manifest 仍由部署系统声明。** 引擎没有重算实际 tokenizer/template 文件摘要；
   错配文件却复用旧 manifest 时，哈希无法代替内容一致性证明。部署需绑定不可变文件及实现版本。
2. **没有跨节点持久 attempt fence、incarnation 或 KV contract。** 不能证明迟到请求、实例重启、
   单端失败后旧 KV 已回收；`transparent_retry` 必须保持 false，直到完成可靠的双端收尾契约。
3. **artifact 在有效期内可重用。** 签名证明内容来自共享密钥持有者，不提供 exactly-once 或
   分布式防重放；AIgate 必须为每次 attempt 分配新的执行标识，并统一管理两端生命周期。
4. **旧 Rust HTTP 路由没有因此获得统一认证。** Prepared 专用 Bearer 只覆盖三个新端点。
   当前部署仍需限制整个监听端口的可达范围，尤其是已有控制类路由。
5. **Python/Rust 模板 parity 和完整 PD 推理未验收。** 当前 profile 明确拒绝 tools/MM/LoRA 等
   不支持语义；不能把能力限制解释为已支持，也不能在失败时悄悄回退到引擎二次分词。

## 升级注意

修复改变了 sampling 元数据结构及语义 fingerprint，schema 标识更新为
`sglang-prepared-text-chat-v1.1`；二进制 framing 和 MIME 仍为 v1。
准备端与消费端需同步升级，清理旧缓存并重新 prepare；混用旧 artifact 会被拒绝。
两个密钥必须不同，旧的共用密钥配置现在会在启动时明确报错。
AIgate 需要读取新增的 reserved token 能力字段，并处理真正的 HTTP 503/504。
本次没有修改独立 AIgate 仓库。
