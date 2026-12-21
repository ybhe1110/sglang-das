# 分词阶段的 Mooncake L3 前缀预查询

Rust HTTP 服务可以在分词时查询 Mooncake 对象是否存在，为 AIgate 提供连续可复用的前缀长度估计。该功能默认关闭。它复用现有客户端的 `batch_is_exist`，不读取 KV 数据，不进入调度队列，也不改变 Prepared Chat v2 的签名内容和执行逻辑。

## 部署

从同一版本构建 SGLang Python 包和 Rust `_server` 扩展。先确认 Prefill 已通过 HiCache 或 DirectLinker 接入 Mooncake L3。仅设置 `--disaggregation-transfer-backend mooncake` 只能启用 PD 传输。

同一推理副本的所有分片需要使用同一个 Mooncake Master。启动时按 CP、TP 和 PP 汇总实际存储键布局，同步检查角色、租户、逻辑页、存储分组、bigram 模式与超时。所有 Rust rank 都需运行同一版本，包括关闭预查询的 rank。连接地址与 Master 一致性由部署方保证。

在 Prefill 或普通 Worker 的每个 rank 上统一设置以下变量并重启。

```bash
export SGLANG_RUST_SERVER=1
export SGLANG_ENABLE_MOONCAKE_PREQUERY=1
export SGLANG_MOONCAKE_PREQUERY_TIMEOUT_MS=50
```

兼容旧配置 `TOKENFLOW_MOONCAKE_PREQUERY` 和 `TOKENFLOW_MOONCAKE_PREQUERY_TIMEOUT_MS`，优先使用 SGLang 变量。回滚时显式设 `SGLANG_ENABLE_MOONCAKE_PREQUERY=0` 并重启。全部关闭时不创建查询线程，HTTP 响应沿用原格式。更换客户端或存储布局后也需要重启。

**AIgate 应把分词请求发给能访问目标 L3 的 P 或普通 Worker。** 开启预查询的 D 返回 `unavailable`。关闭时 D 不返回缓存提示。选择 D 做单分词的请求仍可正常执行，但拿不到 P 的 L3 估计。启用服务端提示不会自动改变网关的路由选择。

## HTTP 接口

单条文本调用 `POST /v1/tokenize` 或 `POST /tokenize` 时，响应在原有的 `count`、`tokens`、`max_model_len` 之外增加两个字段。以下示例仅列新增字段。

```json
{
  "cache_tokens": 6144,
  "cache_hit_info": {
    "backend": "mooncake",
    "scope": "l3",
    "estimated": true,
    "status": "ok"
  }
}
```

[Prepared Chat v2](PREPARED_CHAT_V2.md) 使用 `POST /internal/v1/chat/prepare` 和 `Accept: application/vnd.sglang.prepared-chat.v2`，从响应头读取提示。Prepared v1 的行为保持不变。

```http
X-SGLang-Cache-Scope: mooncake-l3
X-SGLang-Cache-Status: ok
X-SGLang-Cache-Tokens: 6144
```

| 状态 | 网关处理 |
| --- | --- |
| `ok` | 仅采信 0 到输入长度之间的数值。0 表示无可复用的完整前缀。可用输入长度减去估计值评估剩余计算量。 |
| `unavailable` | D、Elastic EP、无有效存储客户端、布局或 rank 配置不一致等情况。沿用原路由。 |
| `unsupported`、`limit`、`busy`、`timeout`、`error` | 输入不适用、超出查询限制、队列满、超时或存储异常。沿用原路由。 |

未知状态下 JSON 的 `cache_tokens` 为 `null`，v2 省略数值头。缺失或非法提示也按未知处理。网关应原样转交已签名计划，避免再次分词。缓存提示不得用于计费、跳过校验或截断输入。以推理结束时的 `usage.prompt_tokens_details.cached_tokens` 统计实际命中。

## 估计范围和开销

- 只在受信网络开放。网关应设定租户隔离字段，并保持分词与执行的模型、模板、工具、`extra_key`、`cache_salt` 及存储布局一致。不要将估计跨存储集群复用。
- 按 TreeCache 逻辑页逐页计算链式哈希，分组存储取组内末页摘要。查询全部必需物理分片，处理 SWA 等尾部窗口。普通请求预留最后一个 token，EAGLE 使用相邻二元组。要求从位置 0 返回输入 logprobs 的文本补全不会复用前缀。
- 只估算可在 Mooncake 查询到的连续前缀。不计入各 rank 的显存和 Host 缓存，也不区分 Mooncake 内部存储介质。淘汰、回读和重算会影响最终命中。
- 每个启用的监听器有一个查询线程和三个等待位置。HTTP 异步等待时释放编码线程，保留响应内存配额。查询队列满会降级，原有 HTTP 接入上限仍可能触发 503。
- 超时范围为 1～1000 ms，默认 50 ms，从 HTTP 处理开始计时，包含请求上传、排队、模板和分词耗时。分词本身不会被这个预算中断。长输入应观察 `timeout` 比例再调整预算。取消或超时会跳过后续查询，已发出的原生 RPC 可能继续运行。
- 查询上限为 1,048,576 个输入 token 和 262,144 个物理键。至多 4096 个待查 token 且至多 64 个键时合并查询。更大的请求先查首个对象，随后每批最多 512 个键。

## 验证

在仓库根目录运行 CPU 测试和 Rust 测试。

```bash
python test/registered/unit/rust_server/test_mooncake_prequery.py
(cd rust && cargo test --locked -p sglang-server --lib)
```

回环测试需要已安装的 Rust 扩展、Mooncake SDK 和原生分页哈希依赖。请仅在网络隔离的临时容器内运行。脚本会向本机测试 Master 写入随机前缀的测试对象，容器退出时销毁这些数据。

```bash
export MC_FORCE_TCP=1
mooncake_master --rpc_port=50051 &
master_pid=$!
trap 'kill "$master_pid" 2>/dev/null || true' EXIT
python rust/sglang-server/scripts/smoke_mooncake_prequery.py
python rust/sglang-server/scripts/smoke_mooncake_prequery.py --dcp
```

测试对照原生存储哈希与 Rust 预查询，验证空缓存、缺失分片、补齐分片、命名空间隔离、v2 头和原始 token 序列。该测试不加载模型权重。
