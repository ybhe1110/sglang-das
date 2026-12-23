# Rust P/D 单源目录：实现与 AIgate 接入要求

状态：2026-12-01。SGLang 实现受 `--dp-state-config` 开关控制；未启用时不启动汇集与报告器。AIgate 适配尚未联调，按用户要求暂不执行 AIgate 测试。本文不是线上部署完成报告。

## 1. 对附件第 10–14 节的判断

方案能解决“一个 Pod 中多个 Rust rank 只有一个地址被发现、全局 DP rank 与本机端口偏移混淆、网关无法取得全部 P/D 负载”这类适配问题，前提是 **SGLang 和 AIgate 同时遵守以下契约**：

1. 每个 scheduler HTTP owner 报告自身全局 rank、真实监听地址和自身负载。代表 rank 仅提供目录缓存，不代理生成请求。
2. AIgate 每组只轮询一个 `/v1/dp_state`，从同一视图构造目录与逐 rank 负载，再向选中的 P、D 地址分别发送请求。
3. 重复查询不算新采样；不能刷新旧样本的 TTL，也不能抹掉本地 PreAuth 预扣。
4. P、D 由监听地址选定，可选用 `routed_dp_rank` 校验本端。D 携带选中 P 的 `disagg_prefill_dp_rank`，room、pair key、RID 必须匹配。时序见 [Optimistic PD](OPTIMISTIC_PD.md)。
5. 可选的 `X-SGLang-Instance-ID` 用于校验显式指定的实例；AIgate HTTP 请求不再发送此头，P 身份仍保存在 PD 请求体中。

单独安装本次 SGLang 改动不会使现有 AIgate 自动识别多个 rank。此方案也不是模型注册逻辑、冷启动预热或多模态处理的替代方案。代表 rank 故障会影响目录刷新；本版没有自动选主或高可用接管。

## 2. SGLang 实际修改

以下路径相对于仓库根目录。小范围的 `AppState` 测试夹具调整未逐一列出。

| 文件 | 函数/类型 | 修改内容 |
|---|---|---|
| `python/sglang/srt/arg_groups/fields/serving.py` | serving 配置字段 | 新增 `dp_state_config`，对应 `--dp-state-config`。默认关闭。 |
| `python/sglang/srt/arg_groups/serving_hook.py` | `handle_deprecated_args` | 提前读取、校验 JSON；要求启用 Rust server。 |
| `python/sglang/srt/rust_server/dp_state.py` | `read_config`、`build_config`、`member_for`、`bootstrap_address` | 校验完整部署清单、成员唯一性、地址、预算；按本机真实端口和全局 rank 找成员；每次进程启动生成新 UUID。 |
| `python/sglang/srt/rust_server/server.py` | `RustServer.launch`、`dp_load_due`、`publish_dp_load`、`wait_request` | 将配置传给 Rust；仅 scheduler 采样；编码年龄后写入有界槽；空闲时按采样间隔唤醒。监听端口仍按 node-local offset 计算。 |
| `python/sglang/srt/rust_server/config.py` | `_build_server_args` | 将已解析的目录配置传入 PyO3。 |
| `python/sglang/srt/managers/scheduler.py` | `publish_load_snapshot` | 委托独立发布模块，保留 scheduler 对队列/预算的所有权。 |
| `python/sglang/srt/managers/scheduler_components/load_publication.py` | `publish_load_snapshot` | 一次采样复用给 SHM/ZMQ 与目录发布；writer 缺失或写失败不阻断目录发布。采样失败不伪造零负载。 |
| `rust/sglang-server/src/lib.rs` | `Server.publish_dp_load` | PyO3 入口，解析/校验后替换最新样本；不在 scheduler 线程做网络 I/O。 |
| `rust/sglang-server/src/utils/dp_reporter.rs` | `SampleSlot::{publish,run,registration,send}` | 单槽合并、递增序号、原始采样年龄、超时/有限退避、租约续期、重新登记；仅本 rank ready 后发送负载。停机尽力发送 draining。 |
| `rust/sglang-server/src/api_server/core/dp_registry.rs` | `Registry::{register,report,view,replace_topology}` | 完整成员缓存、实例与 token 隔离、序号幂等、单调时钟 TTL、拓扑 CAS、旧实例墓碑。GET 不触发采样或 collective。 |
| `rust/sglang-server/src/api_server/http/dp_state.rs` | `routes`、`view`、`register`、`report`、`topology`、`fence` | 新增四个 HTTP 接口；1 MiB 写请求限制；目录 `Cache-Control: no-store`；请求体处理前校验期望实例。 |
| `rust/sglang-server/src/utils/runtime.rs` | `start`、`Runtime.dp_samples` | 启动前核对配置、实际端口、角色和 rank；随 runtime 启停后台报告器。 |
| `rust/sglang-server/src/api_server/http/app.rs` | `serve` | 仅代表 rank 挂载目录写/读接口；所有 HTTP listener 安装实例校验。 |
| `rust/sglang-server/src/message/config.rs` | `ServerArgs`、`check_pd_ingress` | 增加配置；校验本机路由 rank，P 还校验显式 prefill rank。 |
| `rust/sglang-server/src/api_server/http/openai/pd_routing.rs` | `PDRoutingFields::normalize` | 统一 pair key 标量/列表规范化、长度和广播内存限制。 |
| `rust/sglang-server/src/api_server/http/openai/{chat,completions}.rs` | `prepare_chat`、`completions` | 透传每个 prompt 的 pair key；校验 P/D rank。completions 保留调用方 RID，并限制 PD 为每 prompt 一个 choice。 |
| `rust/sglang-server/src/api_server/http/native_api.rs` | generate 处理 | 对 native HTTP 请求执行相同 rank 校验。 |
| `python/sglang/srt/disaggregation/common/conn.py` | `CommonKVManager.register_to_bootstrap` | 启用新模式后，P 的 TP/CP 参与者注册到其所属 P leader 的真实 HTTP `/route`。 |
| `python/sglang/srt/disaggregation/prefill.py` | `PrefillBootstrapQueue.create_sender` | 使用请求显式 `bootstrap_port`，避免回退到所有 P 共用的基础端口；再次核对选中 P rank。 |

现有多 P rank 启动时的 KV topology `all_gather_object` 保留：各 HTTP owner 将完整 KV 拓扑登记到自己的 bootstrap registry，满足既有 registry 完整性检查。本次新增的负载报告和目录 GET 不触发 all-gather；不能把它描述成启动过程完全没有 collective。

限制：当前要求 HTTP listener 的全局 rank 与 KV-transfer 的 attention DP rank 相同。不满足时显式拒绝启动此功能，不能据此宣称已支持所有非 attention-DP 组合。gRPC 地址可以登记，但此版 AIgate 接入要求走 HTTP；实例 fencing 未扩展到原生推理 gRPC。

## 3. 部署配置

每个节点挂载一份 JSON，用 `--dp-state-config /etc/sglang/pd-state.json` 启用；仍须启用已有 `SGLANG_RUST_SERVER` 开关。`topology`、`group_id` 和 `collector_key` 在组内一致；`engine_id`、`advertise_host` 属于本节点引擎。所有实际成员都必须写入清单，不从一次 GET/失败推测扩缩容。

以下是 P rank 3 + D rank 5 的最小协议示例，地址仅为示意：

```json
{
  "group_id": "pd-test",
  "engine_id": "p",
  "advertise_host": "10.0.0.1",
  "collector_url": "http://10.0.0.1:30000",
  "collector_key": {"engine_id":"p", "role":"prefill", "global_dp_rank":3},
  "topology": {
    "deployment_revision": 1,
    "members": [
      {"engine_id":"p", "role":"prefill", "global_dp_rank":3,
       "http_address":"10.0.0.1:30000", "grpc_address":null,
       "bootstrap_address":"10.0.0.1:30000", "context_length":32768},
      {"engine_id":"d", "role":"decode", "global_dp_rank":5,
       "http_address":"10.0.0.3:30001", "grpc_address":null,
       "bootstrap_address":null, "context_length":32768}
    ]
  }
}
```

D 节点将 `engine_id` 改为 `d`、`advertise_host` 改为 `10.0.0.3`。D5 在这个例子中是本节点第二个 listener，因此端口是 30001，**不能按 global rank 推算成 30005**。清单的 context 必须与模型实际配置相等。P 的 bootstrap 地址必须等于该 P 的 HTTP 地址；D 不提供 bootstrap 地址。

可选预算（毫秒）：`sample_interval_ms=200`、`sample_ttl_ms=5000`、`request_timeout_ms=300`、`transport_budget_ms=300`、`registration_ttl_ms=30000`。要求 transport budget ≥ request timeout，sample TTL > interval + transport budget，registration TTL > sample TTL。请求超时后按上限 2 秒退避（若配置的采样间隔本身更大，则不短于采样间隔）。

采样线程忙于一次长时间 kernel/forward 时不会由网络线程捏造新样本；这可能导致 TTL 到期而暂时不可选。生产 TTL 应依据最长无采样区间设置，并通过验收确认。

## 4. HTTP 与有效期契约

### 成员与租约

主键为 `(engine_id, role, global_dp_rank)`，组由 `group_id` 确定。地址必须为带端口的可达 `host:port`，IPv6 使用 `[addr]:port`，不接受 wildcard bind 地址。最大 1024 个成员，写请求体最大 1 MiB，每份 load 最大 8 KiB。

`POST /internal/dp_members`：

```json
{
  "group_id":"pd-test", "collector_epoch":"GET 返回的 epoch",
  "deployment_revision":1,
  "source_instance_id":"scheduler-process-uuid",
  "member":{
    "engine_id":"d", "role":"decode", "global_dp_rank":5,
    "http_address":"10.0.0.3:30001", "grpc_address":null,
    "bootstrap_address":null, "context_length":32768
  }
}
```

返回 `collector_epoch`、`membership_token`、`registration_ttl_ms`。元数据须与授权清单完全一致。同实例续租不改变 token、不刷新负载；新实例更换 token、清除旧样本并推进 topology revision。旧实例登记及报告不能复活被替换的成员。墓碑有硬上限，满时拒绝变更，不静默遗忘旧实例。

### 负载报告

`PUT /internal/dp_reports` 字段：`group_id`、`collector_epoch`、`member`（仅主键三字段）、`membership_token`、`source_instance_id`、`sample_seq`、`sample_age_ms`、`load`、可选 `draining`。

- `sample_seq` 在同一 scheduler 进程内严格递增，不是 GET 次数。重复的相同 seq + payload 返回 `{"accepted":false}`，不刷新 TTL；旧 seq 或同 seq 改 payload 返回 409。
- `sample_age_ms` 从 scheduler 真正采样时刻开始，包含编码、等待及重试。collector 再扣除 transport budget，按自身单调时钟设置截止时间：`now + max(0, sample_ttl_ms - sample_age_ms - transport_budget_ms)`。
- load 必填：`dp_rank`、`timestamp`、`num_running_reqs`、`num_waiting_reqs`、`num_waiting_uncached_tokens`、`num_used_tokens`、`num_total_tokens`、`max_total_num_tokens`、`max_running_requests`、`token_usage`、`gen_throughput`、`cache_hit_rate`、`utilization`、`disaggregation.mode`。rank/role 必须与主键一致；容量为正，计数非负，浮点数有限且非负，唯一例外是 `utilization=-1`，表示不可用/不适用（Python Prefill 的正常上报值）。`utilization` 可大于 1；不允许其他负数、字符串、布尔值或缺失值。其余 LoadSnapshot 字段可附带。
- 过期负载保留为 stale，不删除授权成员。网络报告线程存活不能代替 scheduler 新采样。

### 原子目录

`GET /v1/dp_state` 返回 `schema_version=1`、`group_id`、`collector_epoch`、`deployment_revision`、`topology_revision`、`report_revision`、`expected_members`、`complete`、`members`。

每行包括成员元数据，以及 `source_instance_id`、`sample_seq`、`sample_age_ms`、`remaining_ttl_ms`、`status`、`load`。完整可执行示例在 `tests/fixtures/dp_state/p1d8.json`，含非零 P rank、跨节点 D rank 和相同本地端口偏移。

- `complete=true` 仅表示全部期望成员均已登记且登记租约有效，**不表示全部 ready**。
- `warming`：尚无样本，seq=0、age/load=null、TTL=0。
- `ready`：租约有效且样本未过期、非 draining。
- `stale` / `draining`：不可选，TTL=0；保留原样本用于诊断。
- topology revision 在实例或清单变化时推进；report revision 仅在接受新样本时推进。TTL 流逝、查询与重复报告不推进这些计数。
- collector 每次重启生成新 epoch；不同 epoch 的 revision 不可数值比较。健康检查使用 **`/health`**，不使用 `/health_generate`。

### 扩缩容

`PUT /internal/dp_topology`：

```json
{
  "collector_epoch":"当前 epoch",
  "expected_deployment_revision":1,
  "topology":{"deployment_revision":2,"members":["这里放完整的新 MemberSpec 对象数组"]}
}
```

上例仅说明外层结构，members 必须替换为真实对象。服务要求 CAS 匹配且 deployment revision 严格增加。未变成员保留样本与截止时间；删除/改地址的成员退出，新增成员 warming。移走或改变代表成员须重新配置并重启，不能通过此接口原地迁移代表。

运维应先持久化新的完整部署清单，再执行 CAS；运行中的 collector 不会自动重读磁盘。重启时从已持久化的 revision 恢复成员，生成新 epoch。若错误地重启到旧 revision，AIgate 应拒绝倒退的部署清单。

这些接口沿用部署内部可信通信边界，没有新增 API-key 认证；应仅对组内引擎及 AIgate 开放。membership token 用于实例/租约隔离，不是对不可信网络的鉴权替代。

## 5. AIgate 必须完成的适配

供 AIgate 团队独立交接的完整字段、P/D 请求示例和验收标准见 [AIgate 对接文档](AIGATE_PD_STATE_INTEGRATION.md)。

下面为交接要求；本次不把 AIgate 草稿视为已验证实现。

| AIgate 文件 | 函数/修改位置 | 必须达到的行为 |
|---|---|---|
| `internal/discovery/kubernetes.go` | `KubernetesRuntime.Run`、`publishLocked` | 为组建立一个目录轮询任务；种子 UID/地址变更时取消旧任务，拒绝其晚到结果。发布目录、负载与路由的版本须一致。 |
| `internal/discovery/topology.go` | `snapshotFromPods` / 目录扩展路径、`LoadMonitorBackends` | 种子不是完整推理成员表。从 members 构造每个 P/D Endpoint，保留 global rank、实例、HTTP/bootstrap、context；删除不在新清单中的成员。 |
| `internal/discovery/engine_info.go` | `startEngineInfoLocked` | 目录成员的 context 从成员行读取；不能只取代表 rank 的 `/server_info` 并复制给全组。 |
| 建议新增 `internal/dpstate/protocol.go`、`internal/discovery/dp_state.go` | 解码、组轮询、版本校验 | 严格校验 schema/group/数量、唯一身份和地址、字段、大小上限、状态与容量；相同 collector+group 的多个模型别名复用一次轮询。 |
| `internal/loadmonitor/{monitor,pull,store,snapshot,report}.go` | `Reconcile`、`TriggerPull`、`applyReport`、Snapshot | 聚合模式禁用逐 rank `/v1/loads` 轮询；一行对应真实 rank，不压成 rank 0。重复 seq 保留 PreAuth 和第一次获知的截止时间；新 seq 才替换负载。 |
| `internal/routing/{types,engine,tokenize,admission_load}.go` | Endpoint/SelectedEndpoint、`candidates`、`SelectTokenizeEndpoint` | 仅选 ready 且未过期成员。目录与负载的 engine/rank/instance/epoch/topology revision 必须匹配，tokenize 与诊断也不能绕过。 |
| `internal/proto/router/v1/router.proto`、生成的 `.pb.go` | `SelectedEndpoint` 扩展 | EPP→Frontend 必须传递 engine_id、global_dp_rank、source_instance_id、collector_epoch、topology_revision、bootstrap_address；重新生成 protobuf。只改内部 Go struct 会在 RPC 边界丢字段。 |
| `internal/routerserver/server.go`、`internal/frontend/dispatcher.go` | `selectedProto`、路由结果解码 | 两端保留并校验上述元数据；P/D 必须属于同一组视图，不能组合不同 epoch/topology 的候选。 |
| `internal/inference/client.go` | `Dispatch`、`send` | 分别编码 P/D 请求；共享 RID/room/pair key 和原 P 身份，不发送实例 header。 |
| `internal/frontend/tokenize.go`、`internal/inference/{tokenize,abort}.go` | 辅助请求发送 | tokenize、abort 不发送实例 header；取消保持原端点和原 RID。 |

建议显式能力开关：在 collector 种子 Pod 上设置 `aigate.iflytek.com/dp-state-address: "self"` 或真实 `host:port`，并保留现有 model-id、disaggregated、transfer-group 标签。它是本次适配提案，不是现有 AIgate 已发布能力。每个 model/group 只允许一个 collector。成员 Pod 不能同时按旧路径作为同组候选重复登记。

AIgate TTL 必须从 GET **请求开始时刻**计算保守上界 `query_started + remaining_ttl_ms`，不能从响应处理完再加完整 TTL。同一 epoch/instance/seq 后续响应即便给出更大 TTL，也取第一次已知截止时间的最小值。网络失败、重复 GET、暂时清除/重建 load store 都不能延长它。切换 epoch 要保留旧 epoch 墓碑，拒绝旧响应；清单 deployment revision 不倒退。同 epoch 下拓扑、报告序号不倒退，同 seq 改 payload 拒收。

一次目录整体校验失败时，不发布部分新目录；旧样本仅在原有效期内可用。directory 与 load 更新之间若不能做到跨组件原子交换，选择时的版本一致性检查必须拒绝中间态。显式启用后超时不回退旧 `/v1/loads`。

### P3 / D5 发送契约

| 字段 | 发往 `P_HTTP` | 发往 `D_HTTP` |
|---|---|---|
| `routed_dp_rank`（可选校验） | 3 | 5 |
| `disagg_prefill_dp_rank` | 3 | 3 |
| `bootstrap_host` / `bootstrap_port` | 选中 P 的 HTTP host/port | 同左 |
| `bootstrap_room` | 同一 room | 同一 room |
| `bootstrap_pair_key` | 每次派发生成的同一非空 key | 同一 key |
| `rid` | 同一请求身份 | 同一请求身份 |
| `X-SGLang-Instance-ID` | 不发送 | 不发送 |

显式携带的实例头不匹配时，在请求体准备/admission 之前返回 HTTP 409；缺少此头不再拒绝。AIgate 生成、tokenize 和取消均不发此头，按原地址和原 RID 取消，保留 PD 请求体中的 P 身份、rank 和 pair key。无头请求不具备 D 重启与 HTTP 入队之间的进程代次栅栏；选路仍必须使用有效目录和新鲜负载。升级时先部署可选实例头的 Rust，再升级 Frontend。

## 6. 重启、故障与验收

| 事件 | 预期结果 |
|---|---|
| 单个 scheduler 不再采样 | 该 rank 按原 TTL stale，其余成员继续独立更新。 |
| 相同报告重传/GET 反复返回旧值 | seq、到期时间与 PreAuth 不被刷新。 |
| 成员重启并复用地址 | 新 UUID 登记后旧 token/instance 被拒；新样本前 warming；旧选择的 HTTP 请求 409。 |
| collector 重启 | 新 epoch；旧 token/报告失败；成员有限退避后重新登记。原已缓存负载仅存活到原截止时间。 |
| 扩缩容/改地址 | 完整清单 CAS；未变成员保留原到期时间，新成员 warming，删除成员不可选。 |
| 正常停机 | 尽力报告 draining；网络来不及发送时依靠原 TTL 退出。 |

建议按以下顺序验收，不需要先做压测：

1. SGLang 单元与 CPU 配置测试；核对开关关闭时既有路径不变。
2. 1P1D 小规模部署，只检查 `/health`，观察目录首个 ready 样本。执行一次非流式、一次流式、一次取消；确认 P/D RID、room、pair key 一致。
3. P1+D8 仅配置一个 collector 种子。目录必须含 9 行；选中 D5 时 D 请求仅到其真实端口；只改变 D5 排队量，其余成员负载不随之改变。
4. 跨节点 D 测试：两个节点都从本地 30000 开始，global rank 保持唯一，端口不按 global rank 相加。
5. 冻结单个 publisher / 暂停 scheduler 但保留网络线程，重复 GET，确认成员仍到期；至少两次选择后的 PreAuth 不被旧 seq 清零。
6. 重启成员并延迟旧报告；检查旧登记、旧 token、旧选择均被拒。重启 collector 后验证重新登记与模型访问恢复。
7. 选择非零 P rank；核对上表所有字段、实际 bootstrap `/route`，覆盖 deferred decode KV release、流式和取消。
8. 并发扩缩容与选路；不得出现新目录配旧实例负载。超时/非法响应仅使原样本按时失效，不回退到逐 rank 拉取。

新功能尚未在 DCU 集群实施上述 1P1D/P1D8 验收，也未重新构建或发布生产镜像。AIgate 单元、集成和线上验证仍待后续执行。

## 7. 本次实际验证记录

- 在 33.135 的隔离 Docker 构建目录中，以 Rust 1.92.0 执行 `cargo test --release -p sglang-server --lib --jobs 16 -- --test-threads=4`：**387 passed，0 failed**。release 优化级别设为 0 以缩短测试编译；这不是性能测量。
- 新增用例覆盖完整九成员目录与 D5 独立更新、GET/重传/续租不续样本寿命、旧实例/旧 epoch 拒收、拓扑 CAS 与删除重加墓碑、坏负载/冻结样本、地址冲突、跨语言 JSON fixture、有界最新样本槽、HTTP 体积限制/实例校验、pair-key 规范化、P3/D5 入口 rank 核验。
- 3 项新增 Python 纯逻辑用例通过隔离运行，直接执行本分支的 `dp_state.py` 和 `load_publication.py`，覆盖 writer 缺失/失败、采样异常、频率、采样年龄起点和全局 rank/本地端口。隔离运行将重型 `CustomTestCase` 基类替换为标准库 `unittest.TestCase`，未替换被测生产函数。
- 常规 Python pytest（新增用例、既有 DP ports、load snapshot backends）在 **收集阶段**被基础镜像无 GPU / LightOp 运行时导入阻塞，未获得这三组常规测试的通过结果。所有改动 Python 文件已通过语法解析。
- Rust 代码已通过 rustfmt，Git diff 无空白错误。
- AIgate 测试首次尝试未进入编译，因私有 Go SDK 无认证而停止；之后按用户指示暂停。不得把 AIgate 草稿、共享 fixture 或以上 Rust 测试计作跨服务联调通过。
