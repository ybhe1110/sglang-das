# AIgate / Rust rank 直连与负载订阅 v2

实现分支：`codex/rust-http-utility-aigate`；日期：2026-12-08。

## 2026-12-11 P 实例身份改为可选

`disagg_prefill_instance_id` 在 chat、completions、原生 `/generate` 和 native gRPC
生成入口统一改为可选。省略或 JSON `null` 按未提供处理，保持 `None` 贯穿
processor、typed、IPC、Python Req 和重算 payload，不生成 UUID、不查询新身份补填。

显式提供时仍必须是非空、最长 256 字节的可打印 ASCII 字符串。空字符串、错误类型、
控制字符及超长值被拒绝；P 还检查它等于自身 `source_instance_id`。D 保存原 P 身份，
不与 D 自身 UUID 比较，也不为此新增远程身份探测。重算有原身份时继续使用该身份及
对应实例头；没有身份时不发送实例头，P 以同一可选规则接收。

此兼容不放宽 P/D rank、room、pair key、PD `n=1`、ready 或 v2 订阅身份/TTL 校验。
HTTP 取消仍在原目标端口按原公共 RID 执行；native gRPC 的 listener 实例 metadata
校验也不受影响。缺省 P 身份的请求不具备本字段提供的跨 P 重启隔离保证；能传递身份
的 AIgate 仍应在 P/D 两份请求中填写同一个选中 P 的 UUID。

## 2026-12-10 Prefill 负载发布与部署元数据排障

Python Scheduler 在 Prefill 上发布 `utilization=-1`，表示不适用。Rust 的共享
负载校验器原先要求全部浮点指标非负，导致 collector/v2 拒绝整份样本，并产生
`load sample: invalid load field utilization`。修复后原样保留 `-1`，也允许
大于 1 的有限过载估计；其他负数和非数字值仍被拒绝。身份、rank、容量与 TTL
校验不变。`/v1/loads` 的磁盘快照与 v2 发布相互独立，因此前者 200、Pod Running、
gRPC 握手及心跳成功，都不能证明 v2 已有可选路的新鲜样本。

当日集群排查还发现 EPP 镜像 `111c45f` 的发现门控先于负载门控拒绝了 P：
P 缺少 `aigate.iflytek.com/http-server-mode` 标签，D 为 `rust-http-v1`；
模型显示 `invalid or conflicting HTTP server modes`，P 的 metadata gate
同时报告缺少 `aigate.iflytek.com/bootstrap-port` 注解。这是独立于负载校验的
部署问题，不能通过修复 `utilization` 或关闭实例校验解决。

对该 EPP 版本，P/D Pod 模板都应声明
`aigate.iflytek.com/http-server-mode: rust-http-v1`，保留
`aigate.iflytek.com/routing-mode: direct_rank_v2`；P 模板补充
`aigate.iflytek.com/bootstrap-port: "30000"`（此单节点 P 的实际 HTTP 端口），
D 不加 bootstrap 注解。该值须与 P 的 `dp_listeners[].bootstrap_address`
一致；多 rank 或动态端口部署应以各选中 P listener 的发现结果为准。
临时修改 Pod 元数据后还须同步所属工作负载模板，否则重建会丢失。

恢复条件依次是：EPP metadata/topology gate 通过；P/D 的 v2 样本新鲜且状态
为 `READY`；之后才验证 Frontend 的真实流式/非流式生成和取消。CPU 回归已覆盖
P 的 `-1` 经真实 gRPC 发布、过期转 `STALE`、心跳不刷新样本、无效值不推进序号，
以及 AIgate 接收 `-1` 和断连失效；它不代替实际 DCU KV 传输验收。

## 2026-12-10 HTTP 实例头改为可选

AIgate 的生成、tokenize 和 `/abort_request` 均不再发送 `X-SGLang-Instance-ID`。
Rust 统一 HTTP 中间件不再要求此头；若其他调用方显式提供错误值仍返回 409。
Engine 未 ready 仍返回 503。`instance_fencing=true` 表示支持可选校验，不表示必填。
P/D 请求体仍保留各自 rank、同一 P rank/P UUID、rid、room 和 pair key；
P 校验自身 UUID/rank，D 将原 P 身份保留到重算。v2 订阅的完整身份/TTL 校验不变。
取消按原目标地址和原公共 rid 精确执行，不改选新端点、不用 `abort_all` 替代；
processor 和 typed 的准备阶段及执行阶段均使用同一取消生命周期。
无实例头的 D 请求不再具备选路到入队之间的进程代次栅栏，负载更新无法消除该时间窗口。
升级顺序为先 Rust、后停止发送实例头的 AIgate Frontend。

回归覆盖 processor/typed 两条路径、P/D 两种角色、无实例头的流式/非流式 chat、
准备期间及执行期间取消、相似 rid 隔离、错误 P 身份/rank 拒绝、ready 门控和
v2 订阅身份校验；AIgate 用真实 HTTP 测试服务覆盖两侧取消先于断连及过期负载拒绝。
这些 CPU 协议测试不替代 DCU 集群上的真实 KV 传输与取消后资源回收验证。

## 2026-12-10 发现契约与 DPC 优化

1. **完整信息只读节点主端口。** AIgate 向每个 Pod 的基础 HTTP 端口读取
   `/server_info`（`/get_server_info` 仍为旧别名）。主端口表示本节点
   `port_offset=0`，跨节点时不一定是全局 DP rank 0。完整接口继续使用本地
   非阻塞状态缓存，不自动 fanout。`routing_capabilities.rank_directory_version=1`
   表示 `dp_listeners[].identity` 提供各 rank 的完整启动身份。AIgate 不再逐 rank
   读取 `/server_info/rank` 或完整 `/server_info`；实例确认由已有 v2 订阅握手完成。
   地址目录没有完整身份的旧 Rust 会被新版 AIgate 明确拒绝，不回退逐 rank 探测。
   各 rank 完整接口保留兼容，`/server_info/rank` 只保留诊断缓存读取。全 DP 诊断仍需显式访问
   `/server_info/dp`；发现成功不等于可调度，调度仍要求 v2 流的 ready 和新鲜样本。
2. **`GET /v1/loads` 不要求实例请求头。** 它的响应本来就没有 instance ID，
   不新增此字段；若调用方主动携带错误 `X-SGLang-Instance-ID`，仍返回 409。
   Engine 尚未就绪仍返回 503。PD 请求体、重算和 v2 负载订阅的身份校验保留。
   此接口保持本 listener 的负载语义，不替代 AIgate v2 gRPC 订阅。
3. **上下文长度以 `context_length` 为准。** 它来自解析后的
   `ModelConfig.context_len`；`max_context_length` 是相同数值的兼容字段；
   `configured_context_length` 是启动配置记录，可能为 null，不能用作容量。
   AIgate 使用主端口有效 `context_length` 作为 Engine 配置，部署需保证各 rank 一致。单请求实际准入
   还受 `max_req_input_len`、保留 token 和输出预算约束；`max_total_num_tokens`
   是 KV 容量，不能替代模型上下文上限。
4. **8998 保留为旧 bootstrap 入口。** `disaggregation_bootstrap_port` 仍表示
   配置的兼容端口，仅 P leader 0 在它与 HTTP 端口不同时另行监听；D 不提供
   bootstrap。AIgate v2 使用选中 P 的 `bootstrap_address`（等于该 P 的 HTTP
   地址），不得用全局 8998 覆盖它。若部署没有旧客户端，可将兼容端口配置为
   P 基础 HTTP 端口，从而不额外开 8998；跨节点仍以广告地址为准。
5. **明确 P rank 优先，room 仅用于配对。** AIgate 在 EPP 选路后生成 room，
   向 P/D 写入同一个 `rid`、room、pair key、`disagg_prefill_dp_rank` 和 P UUID；
   两份 `routed_dp_rank` 分别对应 P/D，不要求 HTTP 实例头。D 优先使用明确的 P rank，
   不要求 `room % P_DP == P_rank`。v2 缺少 P rank 时拒绝，P 同时校验所选 P rank
   等于自身；传统未明确指定 rank 的客户端才保留 room 取模规则。不能只传
   `routed_dp_rank`，也不能把 D rank 当成 P rank。

社区复用范围：

- [#46637](https://github.com/sgl-project/sglang/pull/46637) 的 api.v1
  `deployment_info.node_listeners`，包括 proto、Python/Rust 类型、JSON 合约和
  gRPC 映射。每项为 `port_offset/dp_rank/http_port/grpc_port`，仅代表本节点，
  不带 IP、UUID 或 TTL；结合节点 IP 使用。v2 从已有预绑定目录生成它，
  `rust_server_endpoints` 同样由该目录生成 `{dp_rank, endpoint}`（HTTP JSON
  元数据，不属于 api.v1 proto），不另加 WORLD collective 或未鉴权 peer 控制接口。
  AIgate 的实例校验和 v2 TTL 不能由这些标准地址字段替代。
- 同步 [#45996](https://github.com/sgl-project/sglang/pull/45996) 的非 v2 plain-DP
  端口偏移修复，使标准表与实际端口一致；v2 仍拒绝 plain DP，不扩大支持范围。
- [#55238](https://github.com/sgl-project/sglang/pull/55238) 的有界 ZMQ poll，空闲
  上限 100ms，ZMQ load owner 上限 20ms，并按 watchdog 缩短。空闲超时后继续
  drain，持续请求期间也检查 drain；保留 DPC 的启动、健康和负载职责。
- 保留预绑定 FD、固定端口冲突即失败、全 WORLD 有界启动、generation 和实例栅栏、
  公共 rid 的精确取消；不引入社区的全 rank 取消广播。

配套 AIgate 代码：`AIgate-rust-v2` 仓库的 `codex/merge-rust-v2` 分支，
`internal/discovery/direct_rank.go`。先部署新版 Rust 后，旧 AIgate 仍可读完整接口；
AIgate 更新后每轮只读节点主端口，不再逐 rank HTTP 探测。新 AIgate 要求身份目录版本 1，
所以本次发现协议的升级顺序为先 Rust、后 AIgate。订阅和 PD 请求体身份校验继续保留。

移除逐 rank 身份探测后的回归：Rust server 430 项、api-types 契约 21 项通过（网络用例串行运行，
避免测试临时端口竞争）；PD CPU 文件 4 项通过，包含显式 P rank 覆盖 room
取模及原实例重算校验。AIgate 的 discovery/routing/dpstate/loadmonitor 包和
inference 的 DP 请求用例通过 race 检查，使用隔离 modfile 的私有日志 SDK 替身。
前一轮 DPC 4 个 drain/poll 源码隔离测试通过，忙轮询旧实现失败；节点表的 attention DP、
CP/PP、plain DP、无 gRPC 和 IPv6 场景通过源码隔离检查。普通 Python 端口/DPC
测试文件在此 CPU 环境无法完成导入，受 hyhal/LightOp 初始化限制；隔离检查
不替代这两个完整测试文件，也不替代真实 DCU 上的启动、KV 传输和性能验收。

## PD 回退与权重检查兼容性修复

- AIgate 在 P、D 两份请求中写入相同的 `disagg_prefill_instance_id`，取自选中 P 的
  `source_instance_id`，覆盖用户同名输入。AIgate 不再发送 HTTP 实例头。
- v2 生成入口允许缺省该字段；提供时 P 校验它与自身身份一致。字段经 Rust 原生/OpenAI/gRPC
  请求、位置编码 IPC、Python Req 和回退 payload 原样保留。D 重算 `/generate` 使用
  原 P UUID 作为 `X-SGLang-Instance-ID`，不刷新 UUID、不跟随重定向。旧 P 重启后
  拒绝携带旧身份的请求，正常 P 则可继续重算。缺省身份的请求以 `None` 保留到重算，
  不发送重算实例头，也不具备这一跨代隔离保证。
- `/weights_checker` 在 v2 模式按 Engine 固定目录查询全部 `/weights_checker/rank`，
  每次子请求和响应都校验对应实例。Scheduler 仅在收到该请求的 attention TP/CP
  组内汇总；HTTP 层按物理 rank 排序并生成完整 `per_engine_checksum`。
  不增加每轮调度的跨 DP 同步。任一 rank 缺失、身份变化、结果不完整或超时返回 503。
  fanout 并发上限 16，总等待上限 300 秒；本地接口返回 `scope=rank` 与
  `per_rank_checksum`，完整接口返回 `scope=engine`。
- 没有 v2 Engine 目录的旧 Rust DP 模式对 `/weights_checker` 返回 501，避免进入
  不完整 TP 通信。单 DP 的原有接口保持原行为。

身份字段已存在于 proto 与生成绑定中，无需变更字段编号。2026-12-11 起可先升级
兼容缺省身份的 Rust，再让 AIgate 补齐身份传递；更早的严格版本仍会拒绝缺省身份。

回归入口：`test/registered/unit/disaggregation/test_rust_pd_control_cpu.py`（真实 HTTP
及 2/4 进程 Gloo），Rust `api_server::http::weights`、`message::io_struct`、
`message::request`、`utils::load_stream` 测试，以及 AIgate inference 的 direct-rank 测试。

本补丁验证：server 401 项、API JSON 合约/一致性 21 项通过；CPU 文件 3 项通过
（包含 DP-only、CP+DP 的 2/4 进程 Gloo 场景）。两个故障回归均确认旧代码失败。
真实 PyO3 监听器及请求/响应 ring 验证了重算成功、同端口 P 重启后拒绝旧身份、
两个 D rank 的完整权重摘要及缺失 rank 的 503；该联调使用 CPU 模拟调度输出，
不包含 HCU kernel 或实际 KV 传输。AIgate inference/upstreamerror/frontend 三包
race 检查通过，仍使用隔离的临时 OTLP SDK 替身，不替代真实 SDK 的验收。

本文描述本仓库实现的 opt-in 模式。AIgate 配套 Go 实现位于上述独立仓库，
部署时必须具备下列 v2 对接能力。未配置 `--rust-routing-config` 时保留原行为；
`--dp-state-config` collector v1 与本模式互斥。v2 没有全池 collector、
collector epoch 或服务器之间的运行期全表同步。

## 1. 部署与端口

一个 Engine 是一个固定 TP×PP WORLD；attention DP 的每个 leader 拥有一个
Rust HTTP listener 和一个 native gRPC listener。CP/TP followers 不开 HTTP。
目前支持 Linux、固定成员、P/D 分离；普通 `--dp-size > 1` 复制模式和 elastic EP
不支持此启动协议。使用 `--attn-dp-size` 表达 attention DP。

以每个 Engine 独占一台 8 卡节点、TP8/PP1 为例：

| 服务 | 并行方式 | 每个 Engine 的 HTTP | 每个 Engine 的 gRPC | bootstrap |
|---|---|---|---|---|
| P，6 个 Engine | CP8 + EP8，attention DP1 | `P_IP:30000` | `P_IP:31000` | 同一 HTTP 地址；另保留 leader 0 的 8998 兼容监听 |
| D，4 个 Engine | attention DP8 + EP8 | `D_IP:30000..30007` | `D_IP:31000..31007` | 无 |

合计 6 个 P 和 32 个 D 候选。AIgate 在兼容模型/传输协议的同一 `group_id`
内选取 P/D，分别直连。EP 的 rank 数不额外增加 HTTP listener。
跨节点 Engine 的端口偏移是**节点内 leader 序号**，身份仍使用全局 DP rank；
例如 DP8 分在两节点时，第二节点 rank 4..7 使用其本机 30000..30003。
同机多个 Engine 需要各自不重叠的 HTTP、gRPC、控制和内部端口段。

每个 Engine 另需一个启动协调端口，例如 node 0 的 `32000`。它只服务该次
Engine 启动，既不汇总负载，也不负责 P/D 配对。所有成员均需能访问它。
端口保持固定；**本实现不自动换端口**。

每个节点提供一个 JSON 文件，同一 Engine 各节点的 `engine_id`、
`engine_generation`、`startup_address`、`startup_token` 相同；
`advertise_host` 使用该节点可直达的 IP，不能是 `0.0.0.0`。

```json
{
  "schema_version": 2,
  "group_id": "model-pool-a",
  "engine_id": "decode-0",
  "engine_generation": "REPLACE_WITH_UNIQUE_LAUNCH_UUID",
  "advertise_host": "10.0.2.10",
  "startup_address": "10.0.2.10:32000",
  "startup_token": "REPLACE_WITH_RANDOM_SHARED_SECRET_AT_LEAST_32_CHARS",
  "bind_timeout_s": 30,
  "startup_timeout_s": 900,
  "sample_interval_ms": 200,
  "sample_ttl_ms": 5000,
  "max_subscribers": 64
}
```

在原本已验证的模型/通信/PD 启动命令上增加：

```bash
SGLANG_RUST_SERVER=1 python -m sglang.launch_server \
  --model-path /models/MODEL \
  --host 0.0.0.0 --port 30000 --grpc-port 31000 \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 \
  --disaggregation-mode decode \
  --rust-routing-config /etc/sglang/decode-0.json
```

上述只展示 D 的路由相关参数；实际模型、attention/EP 后端及网络参数沿用部署配置。
P 使用已验证的 CP8/EP8 命令和自己的配置文件。每次整组重启必须重新生成
`engine_generation` 与 token；每个 listener 的 `source_instance_id` 由进程生成。
这些运行期 JSON 不应提交到仓库。HTTP/gRPC listener 沿用现有部署内部网络边界；
`source_instance_id` 是实例栅栏，不是鉴权密钥。

## 2. 端口冲突与有界启动

1. launcher node 0 绑定启动协调端口，失败立即报错。
2. 每个 scheduler 在构造 Scheduler、加载模型和 GPU collective 之前，检查本节点
   HTTP/gRPC/bootstrap 整段是否溢出或重叠，并检查控制、分布式初始化、TCP IPC、
   已启用的 KV/replay/load 发布端口。实际 API socket 绑定后保持打开。
3. 所有 WORLD rank（包括无 listener 的 CP/TP/PP followers）完成 `bound` 握手，
   目录必须包含且只包含全局 DP rank 0..N-1，才能进入模型初始化。
4. Rust 复制这些已打开的 FD，Python 再释放自己的 FD；没有“探测后关闭、稍后重绑”窗口。
5. 所有 rank 初始化完成后才设置 `engine_ready`；负载流还要求本 rank 的 native
   warmup 完成及存在新鲜 Scheduler 样本。发现接口在此之前可读，生成接口返回 503。

任意监听绑定失败会关闭该 rank 已绑定的其他 socket，并向协调服务发布失败。
其余 rank 在独立控制通道观察失败，退出启动并终止各自 launcher 的子进程。
协调服务不可达、缺 rank 或模型初始化卡住，受 bind/startup deadline、watchdog
及 launcher 总等待超时约束。不能承诺操作系统不可中断的驱动调用立即退出，
部署管理器仍应对进程组设置最终终止期限。

不能在同一 generation 内单独替换 rank 后继续启动；应重新启动整个 Engine。
启动控制服务不是运行期 HA 组件。运行后故障由每个 rank 的样本 TTL/断流以及
现有进程 watchdog 处理；恢复以新的 generation/instance 重新发现。

## 3. 发现与身份

AIgate 先访问每个节点基础 HTTP 端口的 `GET /server_info`。新字段包括：

```json
{
  "routing_capabilities": {
    "schema_version": 2,
    "routing_mode": "direct_rank_v2",
    "direct_rank_http": true,
    "instance_fencing": true,
    "load_monitor_versions": [2],
    "rank_directory_version": 1,
    "dp_state_schema_versions": []
  },
  "listener_identity": {
    "group_id": "model-pool-a", "engine_id": "decode-0",
    "engine_generation": "launch-uuid", "role": "decode",
    "global_dp_rank": 0, "source_instance_id": "process-uuid"
  },
  "dp_listeners": [
    {"dp_rank": 0, "url": "http://10.0.2.10:30000",
     "grpc_address": "10.0.2.10:31000", "bootstrap_address": null,
     "identity": {"group_id": "model-pool-a", "engine_id": "decode-0",
                  "engine_generation": "launch-uuid", "role": "decode",
                  "global_dp_rank": 0, "source_instance_id": "process-uuid"}}
  ],
  "load_monitor": {
    "schema_version": 2, "transport": "grpc",
    "service": "sglang.router.loadmonitor.v2.LoadMonitorService",
    "address": "10.0.2.10:31000", "sample_interval_ms": 200,
    "sample_ttl_ms": 5000, "engine_ready": true
  }
}
```

示例目录缩写为一个条目；真实 DP8 返回八个。每项 `identity` 来自启动协调器的
固定成员表，包含 group、engine、generation、role、rank 和各自的 source instance ID。
AIgate 验证完整身份、地址范围及主端口自身条目后直接建立订阅，不再逐 rank HTTP
探测。订阅握手仍检查预期身份，迟到或重启后的旧目录不能跨实例接收负载。
不能把 seed 的实例身份套给其他 rank；模型/上下文采用主端口的 Engine 配置。
发现的监听地址必须通过 AIgate 的部署地址允许列表，不能盲目连接任意地址。
该发现接口在 v2 不同步调用 Scheduler，因此模型线程停顿不会阻塞发现。
动态内部状态由 Scheduler 定期发布到有界缓存；`internal_states` 保留最近快照，
`startup_time` 保留启动耗时。新增 `runtime_state_cache` 标明 `available`、`age_ms`、
`ttl_ms` 和 `warming/fresh/stale`；尚未发布时 `internal_states=[]`，不会把空对象
伪装成完整状态。缓存过期仍可诊断，但不参与可选路判定。

## 4. gRPC Monitor v2

协议源：[`proto/sglang/router/loadmonitor/v2/load_monitor.proto`](../../proto/sglang/router/loadmonitor/v2/load_monitor.proto)。
v1 客户端不能直接复用其帧。Go 代码应由该 proto 重新生成到 `internal/proto/loadmonitor/v2`。
每个 stream 只订阅一个 rank；独立采样不依赖 KV events 或 `--load-publish-endpoint`。

1. 首帧 `RegisterRequest` 携带完整 `expected_identity`、router_id、唯一 probe_id。
   身份不匹配返回 `FAILED_PRECONDITION`。首帧超时 5 秒；订阅数满返回
   `RESOURCE_EXHAUSTED`。可请求比采样频率更慢的报告，间隔不得超过 sample TTL/2。
2. `RegisterResponse` 回显身份/probe_id，并返回 report interval、lease TTL、
   renew_after、sample TTL 以及服务器单调时钟 tick。默认 lease 为 15 秒。
3. AIgate 在 renew_after 内发送 `KeepAlive`，使用新 probe_id；ACK 只续连接租约并
   提供时钟锚点，**不刷新 Scheduler 样本**。连接断开或租约到期即从候选移除。
4. `LoadReport` 包括实例身份、单实例递增 sample_seq、原始 sample_tick_ms、TTL
   及强类型负载字段。调度线程真正采样时才推进序号。重连可收到同一序号的缓存
   样本；其采样时间保持原值。旧序号不能覆盖新值，相同序号不能延长有效期。
5. `WARMING / READY / STALE / DRAINING` 是服务状态。state_seq **只在当前 stream
   内有效**，重连重置。READY 还不足以选中：必须同时有当前实例的新鲜负载。
6. 每 rank 仅保存最新样本；每订阅使用有界输出和租约超时，慢消费者不能形成
   无界历史队列。客户端用 full-jitter 指数退避重连，并限制每 Engine 的并行 probe。

跨机不依赖 wall clock 同步。AIgate 为每次 Register/KeepAlive 记录本机单调发送时间
`t0`，按回显 probe_id 配对 ACK 中的 `server_tick_ms = s0`，对样本 tick `s` 计算：

```text
conservative_expiry = t0 + (s - s0) + sample_ttl - safety_margin
```

这里差值为有符号数。使用请求发送时刻，能保守扣除网络往返/排队延迟，避免把延迟
送达的样本变新。建议锚点最多使用 10 秒、margin 至少覆盖时钟量化与允许的漂移
（例如 50ms）；超出部署的漂移假设时停止选中并重新握手。断流立即失效，不能用
keepalive 到达时间重新计样本 TTL；重复 sample_seq 也不能重新延长期限。

## 5. AIgate 需要同步修改的接口与逻辑

| 模块 | 必须完成的改动 |
|---|---|
| 配置/发现 | 只从每节点基础端口发现；要求 routing_mode/rank_directory_version；检查目录完整身份、统一 Engine 代次、允许地址及主端口自身条目；不发 peer HTTP 探测。 |
| Load Monitor | 新增 v2 stub、双向 stream、身份握手、轻量 keepalive、时钟锚点、样本 seq/TTL、订阅数上限与错峰重连；v1 保持独立。 |
| 候选缓存 | key 至少包含 group/engine/generation/role/global rank/instance；新 generation 替换旧 Engine，拒绝迟到旧连接写入；断流、STALE、DRAINING 即摘除。 |
| EPP 选路 | 从整个兼容 group 选 P 与 D，各自使用当前 rank 的负载；v2 不要求两个独立 Engine 具有相同 generation，也不套用 collector_epoch 相等条件。 |
| EPP → Frontend | 路由结果带 mode、P/D 各自完整身份、HTTP URL、P bootstrap URL、全局 rank，以及有界有效期；跨进程不要直接转发本机单调时钟绝对值。 |
| Frontend HTTP | 不发送 `X-SGLang-Instance-ID`；保留 routed_dp_rank、disagg_prefill_dp_rank、disagg_prefill_instance_id、bootstrap_room 和 P bootstrap 地址。错误 rank/P 身份返回 4xx，显式携带错误实例头仍返回 409，Engine 未 ready 返回 503。 |
| Frontend gRPC | native Generate/Detokenize/Abort 使用 metadata `x-sglang-instance-id`，并保持 rank 校验；Monitor 的 identity 在 Register 帧中校验。 |
| 失败/取消 | 409/503 触发摘除及重新发现；只按既有 PD 安全重试规则重试，已发送 token/已启动 KV 传输时不能盲目重放；取消仍使用原地址和原 rid，不携带实例头。 |

P bootstrap 与 P HTTP 共用实际 listener。兼容的 8998 不应作为所有 P/rank 的固定
地址写死到 AIgate。KV 数据传输仍使用 SGLang backend 协商的地址，不经负载流转发。
多 EPP 实例各自订阅即可，不引入共享 collector 单点；服务发现/部署清单本身的
持久化与 HA 仍由 AIgate/部署平台负责，不能把此进程内目录当作持久化注册中心。

## 6. 验证与上线边界

AIgate 的对应实现位于 `codex/direct-rank-v2-aigate`，启用说明见其
`docs/direct-rank-v2.md`。EPP 和 Frontend 都需升级；Pod 使用
`aigate.iflytek.com/routing-mode: direct_rank_v2` 显式选择新协议，逐 rank 核验身份，
订阅 v2 并通过路由响应传播剩余样本期限。原有 collector 适配单独保留。

开启 metrics 时每个 rank 提供 `/metrics/rust`，仅返回本 rank 的 Rust HTTP
计数；节点基础端口 `/metrics` 汇集同 Engine、同节点的全部 rank，并只合并一次
Python multiprocess 指标。拉取携带目标 rank 的实例头，验证返回实例，整体限时
1 秒、并发上限 16；缺失 rank 的 `sglang:rust_http_metrics_rank_up` 为 0。
Prometheus 仍只抓每个节点的基础端口。v2 的 `rust_http_metrics_scope=node`；
没有 v2 目录的旧模式仍标记 listener scope，可分别抓 `/metrics/rust` 获取各 rank。

新增 CPU 用例覆盖真实 socket 保留与回滚、节点内偏移、CP leader、跨 rank 失败、
generation 栅栏、启动期限；Rust 用例覆盖实际 HTTP/gRPC discovery/Monitor、实例
校验、样本老化、订阅上限和 FD 接管。此类测试不等同 HCU 多机 PD 推理验收。

2026-12-08 验证记录：

- Linux CPU 容器中 `cargo test --release --locked -p sglang-server -p sglang-api-types --lib`：
  server 397 项通过，API types 编译通过；原生扩展构建通过。
- 当时通过 PyO3 加载新扩展验证了 socket FD 接管、ready 门控和端口释放；
  当时“缺失实例头返回 409”的验收已被 2026-12-10 可选实例头契约替代。
- 新增启动协议 10 项测试在 Windows 和 Linux 的轻量 CPU harness 中通过。
  harness 仅隔离 package 初始化及 `CustomTestCase` 的 GPU 依赖，运行实际生产
  routing/startup 模块、真实 TCP 连接和原测试断言。
- 标准 pytest 对 `test_dp_state.py`、`test_rust_server_dp_ports.py`、新增测试的整包
  收集受测试容器无 HCU 设备及 LightOp/ROCM_HOME 环境阻塞，未宣称完整 Python
  集成测试通过；需在项目 HCU 测试镜像中补跑。

- 后续修复验证：AIgate 与两个真实 Rust CPU listener 的 HTTP 发现、gRPC v2
  订阅、完整实例校验通过；停止发布后连接仍续租，两个 rank 的样本均按期失效。
  原生扩展同时验证 `server_info` 缓存恢复和基础端口包含 rank 0/1 的 Rust 指标。
- AIgate 七组相关包通过 race 检查；私有 OTLP SDK 无下载权限，隔离验证通过临时
  modfile 替换该日志 SDK 边界，并排除依赖真实 SDK 导出的测试。正式 go.mod 未改。
  Python 发布路径新增用例及原有用例共 4 项在轻量 CPU harness 通过。

上线前仍需使用真实 OTLP SDK 完成 AIgate 全量测试，并在真实 P CP8/EP8 + D DP8/EP8 环境验证生成/流式/
取消/KV 回收；注入 D rank 端口占用、启动中 kill rank、运行中 freeze scheduler、
网络断开和同端口整组重启，确认不选中旧实例且不存在无限等待。
