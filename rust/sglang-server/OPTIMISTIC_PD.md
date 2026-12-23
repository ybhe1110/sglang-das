# AIgate 直连模式下的 Optimistic PD

单分词分支通过 `baf8ccc56a` 合入 `codex/rust-optimistic-pd` 到 `77e5fd9c09` 的功能。
默认关闭。调度和 KV 交接由本仓库的 Scheduler、Mooncake 和 PyO3 扩展完成。

## 单分词时序

沿用 [Prepared Chat v2](PREPARED_CHAT_V2.md) 的配置、二进制正文和执行头。
P、D 及准备节点需要部署同一版本的 Python 和 Rust 扩展。仅升级引擎不会改变网关的派发时序。

1. AIgate 确认 P、D 的 `/server_info` 都上报 `routing_capabilities.optimistic_pd=true`，
   并启用按 READY 选 D 的策略。仅设置 `--optimistic-prefill-attempts` 不会开启 READY。
2. 调用一次 `/internal/v1/chat/prepare`，保留原请求的 `stream`。准备阶段无需选定 P 或 D。
3. 向 P 的 `/internal/v1/chat/completions/prepared` 发送原始二进制计划和 P 执行头。
   直接路由时使用选中 P 的 HTTP 地址作为 bootstrap 地址。P 可以携带 `uncached_tokens`。
   即使客户端要求 JSON，启用解耦的 P 也在自己的 SSE 流中先返回 READY。
4. 网关核对 RID、room、源地址和 P rank。向 D 的同一路径转发同一份正文，复用 RID、room、
   地址和 pair key，去掉 `uncached_tokens`，添加 READY 中的 `disagg_prefill_dp_rank`。
   D 按原计划返回 JSON 或 SSE。网关继续消费 P 流，直到终止或主动取消。
5. 传统模式继续并发派发 P 和 D。切换前确保网关支持对应的 P 响应类型和调度方式。

## 启动和回退

在正常的 SGLang 构建环境中，从仓库根目录重新构建。已有环境如果同时依赖其他
Rust 扩展，沿用原有的完整构建命令。下面的命令只筛选 `_server` 扩展。

```bash
SGLANG_BUILD_RUST_EXTS=_server python -m pip install --no-build-isolation -e ./python
python -c "from sglang.srt.rust_extensions import _server as m; print(m.Server.push_prefill_ready, m.Server.publish_http_load)"
```

Python 代码和编译出的扩展需要来自同一提交。下面给出两台主机的示例，需按现有模型添加
TP、DP、网卡等参数。每个进程组在本机配置能被 AIgate 和对端访问的 `POD_IP`，
也可直接使用可达的本机 IP 作为 `--host`。若设置 `LOCAL_IP`，其优先级高于 `POD_IP`。

```bash
# P 主机
SGLANG_RUST_SERVER=1 SGLANG_DISAGG_STAGING_BUFFER=0 python -m sglang.launch_server \
  --model-path "$MODEL" --host 0.0.0.0 --port 30000 \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port 19098 --disaggregation-decode-allocation-policy early \
  --optimistic-pd end --kv-ttl-ms 5000 --enable-metrics

# D 主机
SGLANG_RUST_SERVER=1 python -m sglang.launch_server \
  --model-path "$MODEL" --host 0.0.0.0 --port 30000 \
  --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
  --disaggregation-decode-allocation-policy early --optimistic-pd end --enable-metrics
```

- P 使用 Mooncake、PP=1、early 分配、固定角色，并关闭 staging。原有
  `--optimistic-prefill-attempts` 无需调大。原有 `prefill_complete` 分配方式与该模式互斥。
- P 的 `start` 在首个 extend 分块执行前发 READY，`end` 在最后一个 extend 分块执行前发出。
  单分块的两者触发点相同。D 配置该选项会要求请求提供 P rank，D 不发 READY。
- 调度器仍统一检查容量并做 TP/CP 一致性投票。需要先分配远端隐藏状态、或当前
  HiCache 写入策略不支持提前计算时，先在 bootstrap 队列发 READY，再等 D 注册。
  同一请求回撤重试保留已通知标志。普通非流式 P 请求、假请求和已中止请求不发 READY。
- `--kv-ttl-ms` 默认 5000，只有预填充计算完成且仍在等 D 注册时才开始计时。0 关闭此项，
  原有 bootstrap 超时仍生效。所有目标注册完成后取消计时。迟到的注册与超时判定共用
  Mooncake 的源端生命周期锁，超时进入原有失败清理流程，不能提前释放仍在传输的内存。
- 要回退，先把 AIgate 切换到先配对、并发发送 P/D 的路径，再移除两端的
  `--optimistic-pd`。仅关闭 P 开关会使等待 READY 的网关超时。

## 单机和多机发现

HTTP v1 的 `GET /server_info` 返回 `dp_listeners[]`，包含全局 `dp_rank` 和
`url`。P 还返回 `bootstrap_address`。T 是 P 上实际配置的 bootstrap 端口，示例为
19098。P 每个有监听器的节点仅一个本地 leader 额外监听 T，T 已是本地 HTTP 端口时复用。
注意力 DP 各进程在原有 `PUT /route` 注册阶段汇总并行拓扑，重复注册同一坐标不会增加
完成数。多节点通过启动组内的 Store 交换各监听器的地址，本机偏移可以从零重用。
独立的多机 system DP 副本没有共同的 Store，需要分别登记引擎，不能把它们拼成一个目录。

- v1 按选中 P 的 host 与 `bootstrap_address` 中的 T 组装两份请求。旧端没有顶层目录时，
  读取 `deployment_info.disaggregation_bootstrap_port`。D 的端口只决定接收请求的 D rank。
- 逐 listener 读取 `GET /v1/loads`，使用顶层 `global_dp_rank` 标识全局 rank。
  本地 `loads[0].dp_rank` 为 0。多机无 SHM 时沿用调度器的 MessagePack 快照，
  样本缺失或过期返回 503。需要预算时使用 `?include=dp_budget`。
- 直接路由 v2 和 collector 使用所选 P 的实际 HTTP 注册地址。
  不得用 v1 的 T 覆盖 v2 地址。

## 请求时序

1. AIgate 给目标模型启用 `optimistic_pd_models`。先选 P，例如全局 rank 2，
   向其 listener 发流式 `POST /v1/chat/completions`。无论客户端是否流式，P 请求都要
   设置 `stream=true`。两端使用同一个模型、消息、`rid`、`bootstrap_host`、
   `bootstrap_port`、非负 63 位 `bootstrap_room` 和由 16 个随机字节生成的十六进制
   `bootstrap_pair_key`。新配对使用新 room 和 key。
2. P 由实际 KV manager 确定源 rank。P 请求可选带 `disagg_prefill_dp_rank=2` 进行校验。
   P 和 D 的 `routed_dp_rank` 都可省略，提供时只校验本端监听器，错配返回 400。
   直连请求无需再由 DP Controller 分配目的 rank。
3. P 的流按下列格式返回控制事件。Rust 使用内部请求 ID 和 room 匹配一次性通知，
   只向客户端暴露原始 RID。该事件不会进入文本、推理或工具解析器。

```text
event: READY
data: {"event":"READY","rid":"pd-wire-chat-99dfba8203","bootstrap_room":1834135000467572237,"bootstrap_host":"26.5.37.102","bootstrap_port":19098,"disagg_prefill_dp_rank":2,"meta_info":{"id":"pd-wire-chat-99dfba8203"}}

```

4. AIgate 校验 READY 的 RID、room、地址和 P rank 后，在同一传输组和桶里选 D，例如
   rank 1。请求发往 D1 的 URL，正文保留 `disagg_prefill_dp_rank=2`。D 按 P rank 和
   CP/TP/PP 坐标查询 worker，即使 room 取模不同也使用显式源。D 的 `stream` 跟随客户端。
5. READY 表示可以选 D，KV 传输和 P 最终响应仍在进行。网关并行消费 P 原流至结束及 D 响应，
   只把 D 的结果交付客户端。取消时向原监听器发 `POST /abort_request`，传入原 RID 和
   `abort_all=false`。选点、等待超时、是否提前向客户端交付 D 首帧由网关负责。

## 验证和监控

```bash
(cd rust && cargo test --locked -p sglang-server --lib)
python -m pytest -q test/registered/unit/disaggregation/test_optimistic_pd_cpu.py \
  test/registered/unit/disaggregation/test_prefill_bootstrap_rid_align.py \
  test/registered/unit/disaggregation/test_rust_pd_control_cpu.py

# 需要两端实际拥有以下 rank。参数为用于发现的地址，端口不含协议前缀。
python rust/probe_pd_chat.py --prefill "$P_IP:30000" --decode "$D_IP:30000" \
  --model "$SERVED_MODEL" --prefill-rank 2 --decode-rank 1 --stream
```

去掉 `--stream` 验证 D 的 JSON 返回，用 `--default` 验证传统并发配对。
`rust/probe_pd.py` 覆盖原生 `/generate`。这些脚本直接模拟网关和引擎间的交互，
不会更改实际 AIgate 配置。实际 Mooncake 传输仍需在具备模型和互联设备的环境联调。

启用指标后关注 `sglang:prefill_waiting_for_decode_tokens`、
`sglang:prefill_decode_registration_wait_seconds`、
`sglang:decode_kv_alloc_to_first_forward_seconds`。P 的等待时间与原有
`sglang:kv_transfer_latency_ms` 分开统计。若等待持续增长，按请求 RID 核对网关是否消费
READY、D 是否命中同组、T 是否可达，以及 `/route` 是否已收齐全部唯一坐标。
