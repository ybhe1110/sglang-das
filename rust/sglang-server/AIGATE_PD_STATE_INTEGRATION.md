# AIgate 对接 SGLang Rust P/D 聚合目录

新增可选的 [rank 直连与负载订阅 v2](AIGATE_DIRECT_RANK_INTEGRATION.md) 已使用
独立 gRPC 订阅取代全池 collector。本文继续描述兼容的 collector v1，两种模式互斥。

版本：1.0 · 日期：2026-12-01 · 协议：`schema_version=1`

接收方：AIgate 的发现、Load Monitor、EPP 路由和 Frontend 推理链路维护者。

本次对接要求 AIgate **每组查询一个代表 rank 的目录，再向选中的 P、D rank 直接投递推理请求**。代表 rank 只汇集地址和负载，不转发其他 rank 的生成请求。AIgate 必须把目录中的身份和有效期贯穿到最终 HTTP 请求。

SGLang 协议基线为 `codex/rust-http-utility-aigate` 的 `bd364f95e2edbceafa678c4af980a55406ae6551`。下文的 AIgate 文件和既有函数以 `c88c0f0f778e21e8f244352d422f8c0aaf8b3a76` 为定位基线；标注“新增”的函数是接入设计，不表示已发布能力。**本文为待实施对接要求，未执行 AIgate 测试，验收项均待验证。**

## 1. 范围与职责

| 参与方 | 职责 |
|---|---|
| 每个 SGLang scheduler HTTP owner | 提供自己的真实监听地址、全局 DP rank、进程实例和负载；后台报告器异步上报。 |
| SGLang 代表 rank（collector） | 校验部署清单与成员租约，缓存完整目录，按单调时钟计算样本有效期。 |
| AIgate EPP | 单源轮询，校验完整响应，建立逐成员候选和负载，选择同组 P/D。 |
| AIgate Frontend | 接收完整路由身份，分别编码 P/D 请求，直接连接两个成员，维持流式返回和取消语义。 |
| 部署维护方 | 分配模型与 group 的映射、完整成员清单及 collector 地址，持久化扩缩容 revision，协调 EPP/Frontend 升级。 |

接口方向如下：

```mermaid
flowchart LR
    P["P rank"] -->|"登记与负载报告"| C["collector 角色，由代表 rank 承担"]
    D["D rank"] -->|"登记与负载报告"| C
    E["AIgate EPP"] -->|"GET /v1/dp_state"| C
    E -->|"gRPC 完整路由身份"| F["AIgate Frontend"]
    F -->|"P 推理请求"| P
    F -->|"D 推理请求"| D
```

本版按 HTTP 推理接入；`grpc_address` 仅保留为成员元数据。原生推理 gRPC 的实例校验不在本次范围。collector 为配置指定的单点，本版不要求自动选主。SGLang 开关为 `--dp-state-config`，且须启用已有 Rust server 模式；HTTP rank 与 KV-transfer attention DP rank 必须一致。

## 2. 启用方式与调用接口

### 2.1 AIgate 显式选择聚合模式

建议新增以下能力标识，AIgate 需实现解析。示例仅为 Pod 元数据片段：

```yaml
metadata:
  labels:
    aigate.iflytek.com/model-id: dsv41-example
    aigate.iflytek.com/serving-mode: disaggregated
    aigate.iflytek.com/transfer-group: pd-example
  annotations:
    aigate.iflytek.com/dp-state-address: "10.0.0.1:30000"
```

- `dp-state-address` 为建议新增 annotation，值可为明确的 `host:port` 或 `self`；`self` 必须通过当前 Pod 的真实 HTTP 端口解析，动态端口未发布时不能猜测默认端口。
- 每个 model/group 仅允许一个 collector；同一 collector/group 的多个模型别名共享一个轮询任务。轮询的数量以 **每个 EPP 进程**为单位，不要求多个 EPP 全局合并。
- collector 种子按新能力分支解析，不依赖旧 `parsePod` 对单个 prefill/decode 推理 Pod 的角色、bootstrap annotation 要求。角色和 bootstrap 地址来自目录成员行。
- 目录不含 `model_id`。模型归属由种子配置提供，`group_id` 必须与配置一致；不同模型别名共享组前须由部署方确认模型等价，不能仅凭相同地址合并模型。
- 同组成员不得再经旧 Pod 发现、multiport 展开、reporter 订阅或 `/v1/loads` 路径重复加入。新模式启用后，目录失败不能隐式回退旧协议。

### 2.2 健康检查配置

本次对接使用 `/health`。基线 AIgate 的 `config/epp.toml` 与 `internal/config/defaults.go` 默认使用 `/health_generate`，需在此部署显式覆盖，并核对实际加载的配置：

```toml
[health_probe]
path = "/health"
```

`/health` 成功不能代替成员负载的 freshness 校验；collector 的健康也不能代表全部成员健康。聚合成员的主要可选依据是其目录行状态和 TTL，不以向每个 rank 发生成健康请求来补充采样。

### 2.3 接口清单

| 接口 | 调用方 → 被调方 | AIgate 要求 |
|---|---|---|
| `GET /v1/dp_state` | EPP → collector | 新增的唯一周期性目录/负载查询；无请求体。 |
| `GET /health` | 健康探测方 → 对应 listener | 使用已有健康语义；不得改用 `/health_generate`。 |
| `POST /v1/chat/completions` | Frontend → 选中的 P 和 D | 两份请求分别发送，见第 5 节。 |
| `POST /v1/completions` 或 `/generate` | 使用这些协议的 Frontend → P/D | 同样携带 rank、共享配对字段和各自实例 header；native 请求的采样参数仍遵循 native schema。 |
| `POST /v1/tokenize` | Frontend → 选中的计数成员 | 携带所选实例 header，保持既有 tokenization 协议；不是 P/D 配对生成。 |
| `POST /abort_request` | Frontend → 已派发的 P/D | 使用该次派发的 RID、实际地址和原实例 header，不能重新选另一成员来取消。 |
| `POST /internal/dp_members` | SGLang publisher → collector | 内部登记，AIgate 不调用。 |
| `PUT /internal/dp_reports` | SGLang publisher → collector | 内部负载报告，AIgate 不代替 scheduler 报告。 |
| `PUT /internal/dp_topology` | 部署维护方 → collector | 扩缩容 CAS；AIgate 只消费结果，不自行修改成员清单。 |

collector 的目录/内部接口仅在代表 listener 暴露；请求其他 rank 得到 404 不代表其推理接口不存在。接口沿用部署内可信网络边界；membership token 用于隔离登记代次，不是公网鉴权机制。

## 3. 聚合目录字段契约

### 3.1 查询与顶层字段

```http
GET /v1/dp_state HTTP/1.1
Host: 10.0.0.1:30000
Accept: application/json
Cache-Control: no-cache
```

成功为 HTTP 200、JSON body，服务端设置 `Cache-Control: no-store`。不使用缓存代理结果或 304 来延长成员寿命。

下表字段均由 SGLang 输出。整数字段必须保留精度，Go 使用对应整数类型或 `json.Number`，不能先解为 `float64` 再转 revision/seq。

| 字段 | JSON 类型 | 约束与语义 |
|---|---|---|
| `schema_version` | integer / u32 | 当前必须为 1；未知版本拒收。 |
| `group_id` | string | 非空、≤256 UTF-8 字节且无控制字符，必须与 seed 指定组完全相同。 |
| `collector_epoch` | string | 本次 collector 进程的 UUID；重启改变。它不是可排序的时间戳。 |
| `deployment_revision` | integer / u64 | ≥1，部署维护方分配；同一组不允许倒退，即使 epoch 改变。 |
| `topology_revision` | integer / u64 | ≥1，在同一 epoch 内随成员实例或授权清单变化递增。 |
| `report_revision` | integer / u64 | ≥0，在同一 epoch 内每接受一个新样本递增；不能用作单成员样本序号。 |
| `expected_members` | integer | 1–1024，当前清单成员数。 |
| `complete` | boolean | 全部期望成员已登记且登记租约有效；**不等于全部 ready**。 |
| `members` | array of Member | 数组长度必须等于 `expected_members`；包含 warming/stale/draining 成员，顺序不具有 rank 含义。 |

`complete=false` 时目录仍须包含全部期望成员。允许从其中 fresh/ready 的成员组成完整 P/D 对；不可因 complete=false 删除整组，也不可因 complete=true 跳过逐行检查。

### 3.2 Member 字段

| 字段 | 类型 | 约束与 AIgate 用途 |
|---|---|---|
| `engine_id` | string | 非空、≤256 UTF-8 字节且无控制字符；与 role、rank 组成主键。 |
| `role` | string | 仅 `prefill` 或 `decode`。 |
| `global_dp_rank` | integer | 0–2147483647；必须保留真实全局 rank。 |
| `http_address` | string | 真实推理 `host:port`，不带 scheme/path；IPv6 为 `[addr]:port`。整组 HTTP 地址唯一，端口 1–65535，禁止 wildcard 地址。 |
| `grpc_address` | string 或 null | 可选真实 gRPC 地址；本次不用于推理发送或健康检查。 |
| `bootstrap_address` | string 或 null | P 必须等于该行 `http_address`；D 必须为 null。 |
| `context_length` | integer / u64 | >0，该成员实际上下文容量；不能复制代表 rank 的值到全组。 |
| `source_instance_id` | string 或 null | scheduler 进程 UUID；按不透明字符串保存，≤256 UTF-8 字节且无控制字符；未登记时 null；有样本时必须非空。 |
| `sample_seq` | integer / u64 | 同一进程的新样本严格递增；无样本时 0。 |
| `sample_age_ms` | integer / u64 或 null | 样本当前年龄，单位毫秒，含服务端传输预算；无样本时 null。用于诊断，不用于与网关墙钟相减。 |
| `remaining_ttl_ms` | integer / u64 | 当前剩余有效时间，0–300000 毫秒；新鲜候选必须 >0。 |
| `status` | string | `warming`、`ready`、`stale`、`draining`，见状态表。 |
| `load` | object 或 null | 本成员样本；无样本时 null。有样本时须满足下节必填项。 |

唯一主键为 `(group_id, engine_id, role, global_dp_rank)`；一个 member 的地址不能由 `base_port + global_dp_rank` 生成。进程身份为主键加 `source_instance_id`，缓存版本还必须带 `collector_epoch`。

| status | seq / instance / load | TTL | 能否新选路 |
|---|---|---|---|
| `warming` | seq=0，age/load=null；instance 可为 null 或已登记 UUID | 0 | 否 |
| `ready` | seq>0，instance 非空，age 和 load 非空 | >0 | 网关本地截止时间未到且版本匹配才可选 |
| `stale` | 保留最后样本和实例 | 0 | 否 |
| `draining` | 保留最后样本和实例 | 0 | 否；已派发请求按既有结束/取消规则处理 |

### 3.3 load 必填字段

以下字段在非 warming 行中必须出现，缺失、null 或类型错误不能按零负载补齐。计数是非负整数且不超过 i64 最大值；容量严格为正；浮点指标有限且非负。比例字段不在本协议中额外强制 ≤1。

| 字段 | 类型 / 单位 | 语义与匹配规则 |
|---|---|---|
| `dp_rank` | integer | 等于外层 `global_dp_rank`。 |
| `timestamp` | number / Unix 秒 | scheduler 采样墙钟，仅诊断；不作为 TTL 或序号。 |
| `num_running_reqs` | integer / 请求 | 运行中请求数。 |
| `num_waiting_reqs` | integer / 请求 | 等待请求数。 |
| `num_waiting_uncached_tokens` | integer / token | 等待请求中尚未命中缓存的输入 token 数。 |
| `num_used_tokens` | integer / token | 当前占用的 token 槽位统计。 |
| `num_total_tokens` | integer / token | LoadSnapshot 的总 token 压力统计，包含其定义的等待/预分配部分；不是模型 context_length。 |
| `max_total_num_tokens` | integer / token | >0，该成员的 token 容量。 |
| `max_running_requests` | integer / 请求 | >0，该成员的运行请求容量。 |
| `token_usage` | number | 当前 token 使用指标，保留上报值。 |
| `gen_throughput` | number / token·s⁻¹ | 当前生成吞吐指标。 |
| `cache_hit_rate` | number | 缓存命中比例指标。 |
| `utilization` | number | scheduler 使用率指标，保留上报值。 |
| `disaggregation` | object | 必须包含 `mode`。 |
| `disaggregation.mode` | string | 等于外层 role，不能把 P 的 load 挂到 D 地址。 |

`num_active_tokens`、`num_prealloc_ready_tokens`、`total_prefill_uncached_tokens`、`total_prefill_busy_us`、`decode_moments` 及 memory/queues 等嵌套信息可随 LoadSnapshot 附带。AIgate 可以按既有能力消费或忽略这些扩展字段；不能因为只列了上述必填项而拒绝正常附加指标。`total_prefill_*` 是累计量，只有新 seq 才能用于派生吞吐；不能把重复 GET 当作新的采样窗口。

### 3.4 完整目录响应示例

示例组仅有 P3 和 D5 两个成员；地址与模型均为说明用途。D5 所在节点的本地 listener offset 为 1，因此地址是 `10.0.0.3:30001`。P1+D8 的九成员 fixture 另见 [`tests/fixtures/dp_state/p1d8.json`](tests/fixtures/dp_state/p1d8.json)。

```json
{
  "schema_version": 1,
  "group_id": "pd-example",
  "collector_epoch": "11111111-1111-4111-8111-111111111111",
  "deployment_revision": 1,
  "topology_revision": 3,
  "report_revision": 2,
  "expected_members": 2,
  "complete": true,
  "members": [
    {
      "engine_id": "prefill-engine-a", "role": "prefill", "global_dp_rank": 3,
      "http_address": "10.0.0.1:30000", "grpc_address": null,
      "bootstrap_address": "10.0.0.1:30000", "context_length": 32768,
      "source_instance_id": "33333333-3333-4333-8333-333333333333",
      "sample_seq": 1, "sample_age_ms": 400, "remaining_ttl_ms": 4600,
      "status": "ready",
      "load": {
        "dp_rank": 3, "timestamp": 1796083200.0,
        "num_running_reqs": 0, "num_waiting_reqs": 0,
        "num_waiting_uncached_tokens": 0, "num_used_tokens": 0,
        "num_total_tokens": 0, "max_total_num_tokens": 32768,
        "max_running_requests": 64, "token_usage": 0.0,
        "gen_throughput": 0.0, "cache_hit_rate": 0.0, "utilization": 0.0,
        "disaggregation": {"mode": "prefill"}
      }
    },
    {
      "engine_id": "decode-engine-b", "role": "decode", "global_dp_rank": 5,
      "http_address": "10.0.0.3:30001", "grpc_address": null,
      "bootstrap_address": null, "context_length": 32768,
      "source_instance_id": "55555555-5555-4555-8555-555555555555",
      "sample_seq": 1, "sample_age_ms": 500, "remaining_ttl_ms": 4500,
      "status": "ready",
      "load": {
        "dp_rank": 5, "timestamp": 1796083199.9,
        "num_running_reqs": 0, "num_waiting_reqs": 0,
        "num_waiting_uncached_tokens": 0, "num_used_tokens": 0,
        "num_total_tokens": 0, "max_total_num_tokens": 32768,
        "max_running_requests": 64, "token_usage": 0.0,
        "gen_throughput": 0.0, "cache_hit_rate": 0.0, "utilization": 0.0,
        "disaggregation": {"mode": "decode"}
      }
    }
  ]
}
```

### 3.5 轮询与边界处理

建议初始轮询间隔 200 ms、单次超时 1 s，每个 collector/group 同时最多一个请求；触发式刷新合并到同一任务。以上为 AIgate 建议值，应做可配置项，不能与 SGLang publisher 的请求超时混为一谈。

限制完整响应体大小并在超限时整次拒收。建议默认 4 MiB，允许按组规模调整至 16 MiB；1024 成员且每份 load 接近 8 KiB 时，4 MiB 不足，部署时必须提高限额。写接口的 1 MiB 限制不代表 GET 响应上限。反序列化前限制 bytes，之后校验成员数、字段和值。

目录超时、非 200、非法 JSON、缺必填字段、重复身份/地址、组不匹配、未知 schema/status 或超限时：不发布任何部分更新；旧样本保持原截止时间。HTTP 404 在已启用聚合模式时是 collector 配置/能力错误，不触发逐 rank fallback。

## 4. 缓存、版本与选路规则

### 4.1 TTL 与重复样本

令 `t_start` 为 EPP 发起 GET 的本地单调时钟，`t_now` 为使用样本的时刻：

```text
candidate_deadline = t_start + remaining_ttl_ms
same_sample = (group, member_key, collector_epoch, source_instance_id, sample_seq)
if same_sample was seen:
    deadline = min(previous_deadline, candidate_deadline)
else:
    deadline = candidate_deadline
fresh = status == ready AND t_now < deadline
```

不能在响应返回后使用 `now + sample_ttl_ms`；也不能用成员 timestamp 与 AIgate 墙钟作差。SGLang 已扣除采样年龄和发布传输预算，AIgate 只需保守扣除本次查询的时间。

例如 0 ms 发起查询，120 ms 收到 `remaining_ttl_ms=1000`，本地截止时间为 1000 ms，剩余最多 880 ms。700 ms 再查询同一 seq，即使响应仍宣称 TTL=1000，也不能把截止时间推迟到 1700 ms。

同一采样身份下，payload 必须按 JSON 语义一致（字段顺序差异不构成新样本，整数精度不能损失）。重复样本不重置 `PreAuth`、不清空队列预扣、不重新计算累计指标差分。临时删除/重建 load store、增加模型别名、无关成员扩缩容，也必须保留该样本第一次已知的截止时间。过期后同一 seq 不能重新变 fresh。

### 4.2 版本与异常更新

| 情况 | 处理要求 |
|---|---|
| 同 epoch，topology/report revision 倒退 | 拒绝整次视图，保留旧截止时间。 |
| 同 topology revision，成员集合/地址/context/实例变化 | 拒收。TTL 和 status 随时间变化不属于目录变化。 |
| 新成员实例、地址变更或增删成员 | 必须伴随 topology revision 推进；有新实例才可接受从较小 seq 开始。地址变更按重新登记处理。 |
| 同实例 seq 变小 | 拒收。 |
| 同实例同 seq，但 load 改变 | 拒收，不能用新的查询序号覆盖它。 |
| 同 epoch 出现更大 seq，但 report revision 未推进 | 拒收；report revision 可以因其他成员更新而增加。 |
| collector epoch 改变 | 不比较跨 epoch 的 topology/report 数值；完整验证新视图后整体切换，不能把旧 epoch 的一侧成员与新 epoch 的另一侧配对。 |
| 旧 epoch 响应晚到 | 以轮询任务代次和退休 epoch 记录拒收。任务停止/种子 UID 改变后，旧任务无权发布结果。 |
| 新 epoch 带更小 deployment revision | 拒收，要求部署方恢复正确清单。 |
| 部分成员未 ready 或过期 | 只排除这些成员；组内仍有新鲜兼容 P/D 时可选。 |

epoch 是随机身份，不自带先后顺序。EPP 应从唯一配置源串行查询、在成功切换后保留退休 epoch，防止异步旧任务覆写。collector 地址不得指向同时服务不同 epoch 的无协调负载均衡池；此协议不提供多主判定。

### 4.3 目录与负载保持一致

一次有效响应先完整校验，再构造全部成员和负载，最后发布。路由 Endpoint 和对应 Load Snapshot 均携带 `engine_id/global_dp_rank/source_instance_id/collector_epoch/topology_revision`。地址、组和 role 同时匹配才可组合。

若发现、Load Monitor 和 Engine 不能一次原子替换，`candidates` 必须拒绝版本不一致的中间态。tokenize 的端点选择、admission 诊断和触发式 pull 同样遵守该规则。底层按物理地址复用负载时，多模型别名共享同一个预扣状态；同地址新实例不能继承旧负载和额度。

已有 route 在派发前发生成员重启时，最后一道校验是 SGLang 的 `X-SGLang-Instance-ID`。collector epoch/topology revision 是 AIgate 内部视图一致性字段，当前 Rust 不要求把它们作为 HTTP header 发送。

### 4.4 模型登记与瞬时负载状态分离

在已取得合法 P/D 目录、模型配置仍存在的前提下，单次查询失败、成员 warming 或全组负载短暂过期不应反复删除/重建 model-id 注册。保持模型发现关系，在选路时返回既有“无新鲜 P/D 候选”错误，例如 `no_fresh_pd_group_load`，避免把暂时不可用误报为 `model_not_found`。真正删除模型/种子配置时才按配置注销。首次启用和 EPP 自身重启仍须等待初始合法目录与既有注册流程完成，不能承诺启动瞬间即可访问。

## 5. P/D 推理请求与辅助请求示例

### 5.1 字段映射

以下对应第 3.4 节同一视图的 P3/D5。示例 model `dsv41-example` 必须替换为后端实际接受的 `served_model_name`；外部 model-id 的映射沿用 AIgate 现有模型配置。

| 字段 | P 请求 | D 请求 | 要求 |
|---|---|---|---|
| 目标地址 | `10.0.0.1:30000` | `10.0.0.3:30001` | 直接使用各自 http_address。 |
| `routed_dp_rank` | 3 | 5 | 必填整数，各自的全局 rank；不发送冲突的 `data_parallel_rank` 别名。 |
| `disagg_prefill_dp_rank` | 3 | 3 | 必填，都是选中 P 的全局 rank。 |
| `bootstrap_host` | `10.0.0.1` | 同 P | 从 P bootstrap_address 解析的 host，无 scheme；IPv6 host 不带方括号。 |
| `bootstrap_port` | 30000 | 同 P | 明确填入选中 P 的实际 HTTP port，不回退到固定 8998/基础端口。 |
| `bootstrap_room` | 731001 | 731001 | 同一配对尝试共享，使用正整数并避免在途复用；Rust 接受非负 i64，AIgate 建议保持已有正 31-bit 分配策略。 |
| `bootstrap_pair_key` | 同一随机 key | 同 P | 每次新配对尝试生成，建议 128-bit 随机数编码为 32 个 hex 字符；Rust 要求非空 ASCII、≤128 字节、无控制字符。 |
| `rid` | `pd-example-0001` | 同 P | 统一请求身份，供取消与追踪使用。 |
| `n` | 1 | 1 | PD 每 prompt 单 choice。 |
| `X-SGLang-Instance-ID` | P instance UUID | D instance UUID | AIgate 必填，值来自各自成员行，不能复用 P 的 header 给 D。 |

模型输入、工具/多模态 content、采样参数在两份请求中保持业务一致。分别编码请求体不意味着再次 tokenization；复用已准备的输入，仅注入本次选择的路由字段。所有路由字段均由 AIgate 覆写，不能信任终端用户提供的 rank、bootstrap、pair key 或实例 header。

### 5.2 发往 P3 的请求

```http
POST /v1/chat/completions HTTP/1.1
Host: 10.0.0.1:30000
Content-Type: application/json
X-SGLang-Instance-ID: 33333333-3333-4333-8333-333333333333

{
  "model": "dsv41-example",
  "messages": [{"role":"user","content":"请只回答 OK"}],
  "max_tokens": 128, "n": 1, "stream": true,
  "rid": "pd-example-0001",
  "routed_dp_rank": 3,
  "disagg_prefill_dp_rank": 3,
  "bootstrap_host": "10.0.0.1",
  "bootstrap_port": 30000,
  "bootstrap_room": 731001,
  "bootstrap_pair_key": "a09d1f0439664c4e83dc4b87656c8b23"
}
```

### 5.3 发往 D5 的请求

```http
POST /v1/chat/completions HTTP/1.1
Host: 10.0.0.3:30001
Content-Type: application/json
X-SGLang-Instance-ID: 55555555-5555-4555-8555-555555555555

{
  "model": "dsv41-example",
  "messages": [{"role":"user","content":"请只回答 OK"}],
  "max_tokens": 128, "n": 1, "stream": true,
  "rid": "pd-example-0001",
  "routed_dp_rank": 5,
  "disagg_prefill_dp_rank": 3,
  "bootstrap_host": "10.0.0.1",
  "bootstrap_port": 30000,
  "bootstrap_room": 731001,
  "bootstrap_pair_key": "a09d1f0439664c4e83dc4b87656c8b23"
}
```

两份请求并发派发，保持既有 P 确认/D 输出的处理方式；对用户返回 D 的生成结果或流。非流式场景将两份 body 的 `stream` 同时改为 false。

若采用 `/v1/completions`，将模型输入换成 `prompt`，保留上表同样的 PD 字段。native `/generate` 使用 `text`/`input_ids` 与 `sampling_params` 的既有 schema，不能直接复制 chat 的 `messages` body。

### 5.4 计数与取消

`/v1/tokenize` 沿用已准备的模型输入和格式化参数，并携带计数目标的实例 header；不携带 bootstrap 配对字段，不把计数结果发送到任意其他模型。计数目标同样来自有效目录，不能绕过过期/版本检查。

对 D5 的取消示例如下；若 P 仍有未完成派发，按同一 RID 对原 P 地址发送，并换成 P 的实例 header。

```http
POST /abort_request HTTP/1.1
Host: 10.0.0.3:30001
Content-Type: application/json
X-SGLang-Instance-ID: 55555555-5555-4555-8555-555555555555

{"rid":"pd-example-0001","abort_all":false}
```

取消应使用独立、有上限的清理 context，以便用户 context 已结束时仍能发出。HTTP 200 表示取消处理器已接收，不等于 KV 资源已经释放。重启后收到实例 409 时不得改成新实例或 `abort_all=true` 重发。

### 5.5 错误、重选与重试

| 情况 | 服务端/网关行为要求 |
|---|---|
| 期望实例与 listener 不同 | Rust 在请求体准备前返回 409，见下方 JSON；更新目录后重新选择，不删除 header 绕过校验。 |
| routed rank 错误，或 P 的显式 prefill rank 不同 | Rust 返回 400；视为路由/编码错误，不能当作普通负载不足反复重试。 |
| 正文、图片或工具字段本身非法 | 按既有 4xx 错误归类向上反馈，不能通过更换 rank 掩盖输入错误。 |
| 某个角色已发出而对端失败/超时 | 保留既有配对取消语义，对已派发侧清理；不得留下半对请求。 |
| 已向用户输出 D 流后失败 | 不透明重放整次推理；沿用现有流式错误与取消处理。 |
| 对结果不确定的网络失败准备重试 | 先按既有规则确认可重试/清理前次尝试，重新取有效路由，为新尝试分配新 room 与 pair key；不能将旧 P 尝试和新 D 尝试混配。 |

实例不匹配的当前响应为：

```json
{"error":{"code":"dp_state_conflict","message":"selected scheduler instance is no longer serving"}}
```

不能把 409 当作成功响应或直接修改旧请求的 instance header。Rust 为旧 HTTP 客户端保留了“不带 header 时不比较实例”的行为，因此新 AIgate 必须自己强制携带该字段。EPP/Frontend 应协调升级；启用聚合能力的模型若 RPC 元数据缺失，应拒绝该路由，不按 legacy 路径发送。该模型的必需能力须通过两端可见的配置或版本协商确定，不能仅因 `dp_identity` 缺失就将它判为 legacy。

## 6. AIgate 文件和函数修改清单

以下路径相对于 AIgate 仓库根目录。建议按发现 → 负载 → 路由/RPC → HTTP 发送顺序实现。

| 文件 | 函数或类型 | 具体修改 |
|---|---|---|
| `internal/discovery/kubernetes.go` | `KubernetesRuntime`、`Run`、`publishLocked`、`samePod` | 持有组级 worker/cache；随配置/种子代次启动、取消、回收 worker；annotation 变化须触发 reconcile；整组校验后发布，发布失败不能忽略错误。 |
| `internal/discovery/topology.go` | `snapshotFromPods`、`parsePod`、`LoadMonitorBackends` | collector 种子走独立解析路径；members 扩展为真实 P/D Endpoint；剔除同组 legacy/multiport 重复来源；向 Load Monitor 传递 collector 源和成员版本。 |
| `internal/discovery/engine_info.go` | `startEngineInfoLocked`、`engineInfoLoadReady` | 聚合路径从 member 读取 context_length，不等待代表 Pod 的 load/server_info 来定义全组 context。 |
| `internal/discovery/registration.go` | `RegistrationHandle.ReplaceModelIDs`、`Registrar.reconcile` | 沿用既有注册流程；与 `publishLocked` 配合，区分配置删除和短暂无 fresh load，避免负载波动引起 model-id 注册抖动。 |
| `internal/discovery/dp_state.go`（新增） | `dpSeeds`、`runDPState`、`pollDPState`、`fetchDPState`、`advanceDPView`、`dpSnapshot`（建议命名） | 单源轮询、别名去重、限流/限体积、代次隔离、epoch/revision/TTL 校验与目录扩展；记录重复样本的首次截止时间。 |
| `internal/dpstate/protocol.go`（新增） | `View`、`Member`、`Identity`、`Decode`（建议命名） | 明确类型/nullable 字段；完整验证 schema、group、身份、端口、容量和状态；区别缺字段与零值，整数不经 float64。 |
| `internal/loadmonitor/monitor.go` | `Monitor`、`Reconcile`、`Snapshot` | 区分 legacy 和 collector 源，同物理地址禁止多个不一致来源；聚合模式不创建 per-rank pull/subscription；读取一致快照。 |
| `internal/loadmonitor/pull.go` | `TriggerPull`、`runPull`、`pullAndPublish`、`parseLoadsResponse` | 组成员触发刷新时合并到 collector；不可把 GET 次数生成的 sequence 或合成 source ID 用于聚合成员；已有 rank 校验可复用，不能复用其刷新 TTL 的逻辑。 |
| `internal/loadmonitor/dp_state.go`（新增） | `ValidateDPState`、`ApplyDPState`、`SetDPStateTrigger`（建议命名） | 完整解析所有行后统一提交；使用成员自己的 instance/seq/deadline；同 seq 幂等；拒绝旧实例、旧 revision 和改 payload。 |
| `internal/loadmonitor/{report,store,snapshot}.go` | `validatedReport`、`endpointValues.applyReport`、`Monitor.PreAuth`、`Backend`、`EndpointSnapshot`、`snapshotAt` | 持久保存 DP identity 与样本身份；只有新样本替换负载和预扣；同样本可推进目录版本但不延期/重置额度；instance 更换清理旧状态。 |
| `internal/routing/types.go` | `Endpoint`、`SelectedEndpoint` | 增加 DP identity 和完整 bootstrap_address；保留明确 collector 能力/来源，不通过 rank 是否为 0 判断新旧协议。 |
| `internal/routing/engine.go` | `candidates`、`selected`、`Select`、`ReplaceSnapshot`、`RoutableModelIDs` | 核对目录与 load 版本再选路，P/D 来自同一组视图；向 SelectedEndpoint 复制元数据；不把地址 ordinal 当 global rank；配置可路由性与此刻 freshness 分开判断。 |
| `internal/routing/tokenize.go` | `SelectTokenizeEndpoint` | 聚合成员必须 fresh 且 identity 匹配；不能只依赖旧 Healthy 标记。 |
| `internal/routing/admission_load.go` | `admissionEndpointWithLoad`、`endpointLoadSnapshot` | 诊断显示真实 rank、instance、seq 和 deadline；目录/负载不匹配时标记不可用，不展示为 fresh。 |
| `internal/proto/router/v1/router.proto`、`router.pb.go` | `SelectedEndpoint`、新增 `DPMemberIdentity` | 以新增字段扩展协议并重新生成代码，保留既有字段编号；推理和 tokenize RPC 共用的 SelectedEndpoint 均覆盖。 |
| `internal/routerserver/server.go` | `selectedProto`、`decisionProto`、`SelectTokenizeEndpoint` | 将完整身份与 bootstrap_address 写入 protobuf；不在 RPC 转换时丢 rank/instance。 |
| `internal/frontend/dispatcher.go` | `validateDecision` | 对聚合模式检查双侧身份、角色、组、epoch、topology 和 P bootstrap；将字段复制到内部 SelectedEndpoint，缺失则报无效路由。 |
| `internal/frontend/tokenize.go` | `validTokenizeDecision`、`observeTokenizeAttempt` | 计数端点同样校验并传递 instance，防止辅助请求绕过边界。 |
| `internal/inference/client.go` | `Client.Dispatch`、`send`、`requestBody` | 从一次准备的业务输入派生 P/D 两份 body；覆写本侧 routed rank、共同 P rank/配对字段；send 设置本侧实例 header。 |
| `internal/inference/tokenize.go` | `Client.Tokenize` | 传递所选计数实例 header，保留既有超时与输入准备语义。 |
| `internal/inference/abort.go` | `newUpstreamRequest`、`abortRequest` | 派发时保存原 endpoint、RID 和 instance；取消不重新选择成员。 |
| `config/epp.toml`、部署配置、`internal/config/defaults.go` | `[health_probe]`、`defaultRouter` | 此部署明确使用 `/health`；若保留全局旧默认，部署配置必须覆盖并可观测。聚合模式还须确保 Load Monitor 已启用。 |
| `internal/enginecontract` 及配置说明 | annotation 常量/发现能力约定 | 定义新增能力 annotation，明确 group、collector、模型别名与旧发现路径互斥。 |

### 6.1 EPP 到 Frontend 的 protobuf 建议

基线 SelectedEndpoint 的 1–3 号字段已使用，建议新增 4/5；落地时再次检查目标分支是否占用。JSON 中的 `source_instance_id` 在该建议 protobuf 中映射为 `instance_id`，转换函数须明确这一映射。

```protobuf
message DPMemberIdentity {
  string engine_id = 1;
  int32 global_dp_rank = 2;
  string instance_id = 3;
  string collector_epoch = 4;
  uint64 topology_revision = 5;
}

message SelectedEndpoint {
  string address = 1;
  string role = 2;
  optional uint32 bootstrap_port = 3;
  DPMemberIdentity dp_identity = 4;
  optional string bootstrap_address = 5;
}
```

`group_id` 继续通过 `DisaggregatedRoute.transfer_group` 承载。legacy Endpoint 可以没有 dp_identity；聚合能力开启时 P/D 两侧必须都有。零号 rank 是合法值，判断存在性应依赖 message presence 和必填身份字段，而不是 `global_dp_rank != 0`。

未来生成代码使用仓库既有 `make generate` 流程；本文交付不执行生成、编译或 AIgate 测试。

## 7. 验收标准

以下是后续实施的验收用例，**当前状态全部为待执行**。第一阶段使用 1P1D，不需要压测；P1+D8、跨节点和非零 P rank 是对协议覆盖的后续门槛，不替代第一阶段。

| 编号 | 场景与操作 | 通过标准 | 应保留证据 |
|---|---|---|---|
| A01 | 1P1D 启用聚合模式 | 两行身份、地址、role、context 正确；仅本组 collector 被周期查询；成员不再单独拉 `/v1/loads`。 | 一份 GET 响应、EPP 查询计数与候选快照。 |
| A02 | 连续执行 `/health`、一次非流式、一次流式生成 | 健康检查不调用 `/health_generate`；输出成功；P/D 同 RID、room、pair key；流有正常结束。 | 探测路径、请求元数据、响应状态与结束标记。 |
| A03 | EPP→Frontend RPC 往返 | engine/rank/instance/epoch/topology/bootstrap 原值保留；缺失或 P/D 版本不一致在发送前失败。 | RPC 序列化回环和发送捕获。 |
| A04 | P1+D8，只配置一个 collector，强制选 D5 | 目录恰含 9 个期望成员；每 EPP 只有一个组轮询任务；D 请求仅到 D5 真实端口，代表 P 不代理 D。 | 九行响应、worker 数、P/D 目标记录。 |
| A05 | 只增大 D5 的等待负载并发布新 seq | D5 对应负载与选择依据更新；其他成员原负载、seq 和预扣不被重置。不能要求随机策略一定降低某次选择结果。 | 修改前后逐成员快照与选路依据。 |
| A06 | 两个 D 节点分别从本地 30000 开始 | global rank 不冲突，地址按清单取值；例如 D5 可正确到第二节点 30001。 | 清单、目录、实际 HTTP 目的地址。 |
| A07 | 重复返回同一 seq，并先做两次 PreAuth | 预扣不清零；截止时间不后移；到期后同一 seq 不再可选。 | 单调时钟、seq、deadline、预扣前后数值。 |
| A08 | 暂停 scheduler 采样但保留 publisher/租约续期 | 原 TTL 到期后该成员 stale；租约/网络存活不能维持 fresh；其他成员仍更新。 | 采样暂停时间、租约/seq、到期后的候选。 |
| A09 | 成员重启并复用地址，延迟旧登记/报告/选择 | 新 instance 首样本前 warming；旧 token/instance 不能覆盖新状态；旧选择 HTTP 409；新选择携带新实例。 | 重启前后 identity、冲突响应和恢复请求。 |
| A10 | collector 断开、重启，再释放旧任务响应 | 旧样本按原 TTL 失效；新 epoch 重新登记后可恢复；旧 epoch/任务不能覆盖；无 per-rank fallback。 | epoch、任务代次、TTL 与恢复时间。 |
| A11 | CAS 扩缩容/改地址并同时选路 | 清单完整替换；被删成员不用于新选择；未变样本不续期；无新目录配旧 load；低 deployment revision 拒收。 | CAS revision、选路快照、拒收记录。 |
| A12 | 非零 P3 配 D5 | 两份 routed rank 分别为 3/5，prefill rank 均为 3；bootstrap 指向 P3 实际 HTTP；pair key/RID/room 一致。 | 第 5 节字段逐项比对。 |
| A13 | 用户取消、单侧失败、超时及 deferred KV release | 清理发送到原端点且携带原实例；无孤立半对请求；已有资源释放策略仍有效，不能仅凭 abort 200 判定 KV 已释放。 | 两侧取消、终态、队列/资源回收观测。 |
| A14 | 输入未知 schema、缺字段、重复地址/身份、超大 body、角色不匹配、seq/revision 倒退 | 整次拒收，无部分发布；旧 deadline 不延长；错误原因可定位到 collector/group/member。 | 每类输入、拒收日志、前后候选。 |
| A15 | 多模型别名共享 collector；新增/移除别名 | 单源轮询不倍增；底层相同物理成员的负载/预扣保持一致；删除别名不使其他别名重新获得旧样本的完整 TTL。 | 查询计数、各模型映射、deadline/预扣。 |
| A16 | 聚合能力关闭，或 legacy 组与新组并存 | legacy 功能保持原语义，新组不被旧路径重复展开；旧 Frontend 未升级时不开启新能力。 | 配置、发现结果和兼容性记录。 |
| A17 | 文本、图片 content parts、工具调用输入 | 两份请求的业务输入保持一致，route 字段不由用户覆写；成功/输入错误归类符合既有接口。 | 脱敏请求结构、响应与错误归类。 |
| A18 | 初始注册完成后，冻结样本/短时断开 collector，再恢复；另行删除模型配置 | 前两种情况保持 model-id 登记，无 fresh 候选时返回对应可用性错误；恢复后请求成功，不出现由注册抖动引起的 404。真实配置删除正常注销。 | model-id 注册历史、网关错误码、恢复请求。 |

所有正确性验收要求为零例错误路由、零例过期样本复活、零例旧实例覆盖。freshness 必须在选择时判断，不等待下一次后台轮询才失效。记录观测到的恢复耗时，但本文不预设未经测量的延迟/吞吐 SLA。

完成对接的交付物应包括：AIgate 代码与生成后的 protobuf、有效部署配置、上述用例证据和未通过项清单。采集路由字段即可，日志不必保存完整用户 prompt 或图片数据。

## 8. SGLang 内部写接口参考

这些接口用于理解状态如何变化，不属于 AIgate 的日常调用职责。三个写接口成功均为 HTTP 200；领域冲突为 409，JSON 解析/字段类型错误沿用 HTTP JSON 提取器的 4xx，超过 1 MiB 写请求体为 413。

| 接口 | 请求字段 | 成功响应与语义 |
|---|---|---|
| `POST /internal/dp_members` | `group_id:string`、`collector_epoch:string`、`deployment_revision:u64`、`member:MemberSpec`、`source_instance_id:string`，全部必填 | `collector_epoch`、`membership_token`、`registration_ttl_ms`。同实例续租不刷新 sample；新实例清空旧 sample 并推进 topology。 |
| `PUT /internal/dp_reports` | `group_id`、`collector_epoch`、`member:MemberKey`、`membership_token`、`source_instance_id`、`sample_seq:u64`、`sample_age_ms:u64`、`load:object`；`draining:bool` 可省略，默认 false | `{"accepted":true}` 为新样本；同 seq 且相同 payload/draining 为 `{"accepted":false}`，不续 TTL。 |
| `PUT /internal/dp_topology` | `collector_epoch:string`、`expected_deployment_revision:u64`、`topology:{deployment_revision:u64,members:MemberSpec[]}`，全部必填 | 返回完整 GroupView。CAS 匹配且新 deployment revision 更大才接受。移走/更改代表成员须重新配置并重启。 |

`MemberKey` 只含 `engine_id`、`role`、`global_dp_rank`。`MemberSpec` 再含 `http_address`、可空 `grpc_address`、可空 `bootstrap_address` 和 `context_length`，没有样本字段。所有元数据须与部署清单匹配。

默认 SGLang sample interval 为 200 ms、sample TTL 为 5000 ms、publisher 请求超时及传输预算均为 300 ms、登记租约为 30000 ms。collector 截止时间为 `receive_time + max(0, sample_ttl - sample_age - transport_budget)`，登记续租与负载续期分离。

部署维护方先持久化完整新清单再做 topology CAS；运行中的 collector 不会自动重读磁盘。重启从持久化清单创建新 epoch。单次网络失败不等于成员已从授权清单删除。

## 9. 代码与协议依据

- SGLang JSON 类型、成员与 TTL：[`dp_registry.rs`](src/api_server/core/dp_registry.rs) 的 `MemberSpec`、`GroupView`、`Registry::{register,report,view,replace_topology}`、`validate_load`。
- HTTP 路由、错误和实例比较：[`dp_state.rs`](src/api_server/http/dp_state.rs) 的 `routes`、`fence`。
- rank 和 pair key 校验：[`config.rs`](src/message/config.rs) 的 `check_pd_ingress`、[`pd_routing.rs`](src/api_server/http/openai/pd_routing.rs) 的 `PDRoutingFields::normalize`。
- 完整 SGLang 修改与配置说明：[`DP_STATE_AIGATE.md`](DP_STATE_AIGATE.md)。
- AIgate 第 6 节所列路径/函数均供实现定位；新增能力的最终完成状态以 AIgate 后续提交与验收证据为准。
