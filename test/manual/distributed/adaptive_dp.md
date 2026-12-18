# Adaptive DPC 复测指南

先升级 P 侧 Python Mooncake Bootstrap 服务和所有 P worker，再升级 D 侧，仅在 D 侧开启 adaptive。保留原有 P 侧路由策略，确保 Router 对每次尝试生成唯一的 `bootstrap_pair_key`，同一次尝试的 P 和 D 使用相同的 key 和 room。所有 D 节点使用同一版本和启动参数并校准时钟。策略需要 Python DPC 和多个固定 DP rank。显式指定 `routed_dp_rank` 的请求仍计入预扣，目标不可准入时返回 503，不能改派。

异步多模态编码接收可能在 Scheduler 确认前重排请求。多 rank 的 `--language-only` 部署需使用 `--encoder-transfer-backend zmq_to_tokenizer` 以保持 ACK 顺序。这个限制不涉及 P/D 之间的 KV 传输后端。

在原启动命令中替换负载均衡参数，以下数值为默认值。

```bash
--load-balance-method adaptive \
--adaptive-dp-wait-ms 20 \
--adaptive-dp-queue-size 64 \
--adaptive-dp-stale-ms 2000
```

## 调度边界

- Scheduler 在处理完一批输入和请求完成后发布带 ACK 的绝对快照，完全空闲时沿用已有的强制发布路径。通过现有 SHM 或 ZMQ 通道传输。DPC 在队列非空时约每 2 ms 读取一次，空队列时也会轮询。快照可以合并或丢失中间状态。
- 同时检查源时间和本地接收时间。对新鲜、活跃、资源满足的 rank 优先选真正空闲者。忙 rank 先比较有效请求数，等待远端写入结束或卸载的 rank 增加一个请求的调度权重。同等负载下结合 Ready 和预计完成时间排序，同分轮转。历史输出和 Decode 时延只用于估算，仍需在 DCU 上标定。
- 每个 rank 最多保留 4096 个未确认 Ticket。按页计算 Full/SWA 预扣，逐笔扣请求和元数据槽，另保留单个请求所需的最大额外增长空间。共享池按当前可用字节和空洞保守估算。只有连续 ACK 才能移交预扣，已确认的 Prealloc 由 Scheduler 继续计入资源预算。最终由 Scheduler 分配。
- 仅暂存未绑定的普通请求，队列同时限制请求数和总输入 ID 数（1,048,576）。容量恢复时允许后面可以满足准入的小请求先走，不重置前面请求的等待期限。指定 rank、带会话或多模态等需要立即处理的请求跳过暂存。健康检查继续走独立路径。取消未派发请求会直接回复原 tokenizer worker，已绑定请求沿用原有广播取消和 KV 回收。
- ACK 只移交请求所有权。收到 ACK 但缺失容量时，该 rank 暂停准入，直至同一次发布带回有效容量。指定 rank、超时和队列满均不能绕过此限制。
- 已正常上报后停更或源时间过期的 rank 保留最后已知负载。有新鲜且可准入的候选时，优先使用这些候选。启动期缺少反馈或源时钟偏差时仍允许有限探测，每个非新鲜 rank 最多一个未确认请求，包含指定 rank 的请求。无可选目标时返回 503。
- 可立即派发的新请求不占 FIFO，只有真正入队才检查容量压力。序列化失败或 ZMQ 明确拒收时回滚 Ticket，当前请求返回 503。发送结果不确定时保留 Ticket、隔离目标 rank，并在同一工作通道上发送对账消息，最多发送 8 次。原请求不重放。ZMQ 上下文终止等进程级错误沿用故障退出路径。
- Scheduler 代际变化或确认前缀不一致时隔离对应 rank。保留未确认账本，不重放旧请求。需要协调重启并行组恢复，DP Attention 的同步故障仍由部署方处理。
- 回退到原策略时恢复原 `--load-balance-method` 并重启。设 `--adaptive-dp-wait-ms 0` 仅关掉暂存，保留自适应选择。

## 反馈停更和发送异常

- 当至少一半活跃 rank 曾正常上报、随后失去有效反馈时，限制自主派发。每个仍可用的 rank 最多保留一笔未确认请求，派发后有效负载最多比最轻的失联 rank 多一条。没有合适候选时等待反馈恢复，超时返回 503。该策略用可用性换取对集中派发的保护。显式指定 rank 仍遵循指定目标及资源检查。
- 开启 Decode Radix Cache 时，Scheduler 额外发布受保护 Full KV 的数量。普通预算无法满足且有潜在可复用前缀时，每个反馈新鲜且没有未确认请求、Prealloc 积压的 rank 最多接收一次探测。仍检查槽位、Metadata、SWA 和共享池预算，按完整输入记账。受保护页数只是上限，实际命中和分配由 Scheduler 判断。未命中时可能在该 rank 排队。
- 只读查询不会强制清空请求队列。暂停、缓存刷新、权重更新等状态变化仍使用调度屏障。Tokenizer 拒绝回复使用非阻塞发送，暂时失败后最多重试 6 次，最多暂存 256 条回复，重试不重复发起 P 侧取消。监控 `rejection_reply_failed`、`rejection_reply_pending` 和 `rejection_reply_dropped`，丢弃时需排查 Tokenizer 通道和客户端超时。
- 对账消息与原派发使用同一 rank 的 FIFO。已接收时按完整 RID 触发 Scheduler 原有终止流程，未接收时消费缺失序号并通知 P 侧取消。普通 Ticket ACK 可更新预扣，但只有同一代、同一轮次和序号的对账结果才能解除临时隔离。代际变化、前缀错误或一直未确认时保留隔离，需排查并协调重启。对账不证明 KV 已回收。
- DPC、Scheduler 的内部消息和快照字段有扩展。按实例整体更新，避免在同一并行组混用版本。

## PD 取消与资源释放

仅在 Mooncake Decode 收到有效配对信息时暂存 PD 请求。未绑定的请求取消或拒绝后，DPC 通过有界后台队列通知 P 的 `POST /cancel_unbound`。P 只向支持该协议的已注册 worker 转发。worker 检查进程标识和配对信息，允许取消先于源请求到达。早到记录上限为 16384 条，保留至少 300 秒。已发布接收地址的传输仍遵守原有 ABORT 和 Drain ACK 协议。

升级时先更新 P 的 Python Bootstrap 和所有 Mooncake worker，再更新 D。每个 P worker 在其本地地址额外绑定一个随机 TCP 端口（ZMQ REP），只需允许 P Bootstrap 在可信集群内访问。端口通过 P 侧注册上报，不对普通路由查询暴露。

只有所有已注册 worker 均确认记录了取消、且确认期间注册表没有变动，Bootstrap 才会返回带有 `X-SGLang-Cancel-Recorded: 1` 的 HTTP 202。仅有旧版 202、缓存满、worker 未确认或注册表变化均不计为成功。D 侧后台最多尝试 3 次，排队和网络重试合计限时 5 秒。最多排队 256 条，同一 P 地址和端口最多排队 128 条、并行 2 条，全局并行 4 条。同目标相同 room 与配对键的在途通知合并。失败、队列满、Rust Bootstrap 或缺少共享标识时仍需 Router 双端取消和 Bootstrap 超时兜底。取消确认不能代替 Drain ACK，也不保证已经回收 KV。

## DP8 对照实验

1. 固定硬件、模型、输入、采样和到达顺序，分别测试原策略、adaptive 等待 0 ms 和 20 ms。确认上游不强制指定 rank，保持 P 侧启动参数一致。
2. 空载启动后一次发出 8 条，控制 2 条长输出、6 条短输出。验证在 8 个 rank 均有容量、首批尚未完成的条件下各收到 1 条。随后在短请求结束时补发，保持 8 并发。另做高于 8 并发、KV 压力和客户端中断测试。
3. 查 DPC 日志 `Adaptive DP:`，按 30 秒窗口汇总。对比 `selected` 与 `pinned`，确认自主派发占比。观察 `fallback / selected`、`queued`、`cancelled`、`pending`、`unconfirmed`、`load_cv` 和 `rank_N`。窗口内未发生的事件可能没有对应键。停止流量并等待完成后，检查队列和未确认预算是否归零。
4. `avoidable_busy / selected` 仅表示按当时 DPC 看到的可准入状态选择忙 rank 的比例。`idle_with_ready` 按派发次数统计。`idle_feedback_us / idle_transitions` 是观测到的忙转闲快照从时间戳到读取的平均微秒数。`max_fresh_age_us` 只统计有效快照，结合 `stale_or_missing` 查看。以上计数无法证明真实空闲的持续时长，需与各 rank 原始状态和请求时间线对齐。
5. 同时对比 P99 TTFT、P99 TPOT、满足时延要求的请求吞吐、失败率及 P 侧 bootstrap 等待。若排队期间 P 侧等待或 TTFT 回退，先比较 0 ms 组，按实测调整等待阈值。

6. 记录派发时的 `fresh_rank_count`、`stale_rank_count`、`eligible_rank_count` 以及窗口内 `dispatch_max_min_gap` 峰值和 `partial_coverage_fallback`、`blocked_reject` 次数。检查 `unconfirmed_per_rank`、`deferred_per_rank`、`quarantine_per_rank` 和 `isolated`。分别在 DPC 未绑定、Prealloc、Transfer 时中断，核对 P 侧对应 room 结束，D 侧 KV、请求槽和元数据槽回到基线。注入丢失 Drain ACK 时验证不会提前复用地址。

7. 模拟 DP0 最后负载为 8、其余各为 1，停止 DP0 的发布超过 2 秒。其他 rank 可准入时，检查新请求不再等待 DP0。对照 `fallback_with_fresh_capacity`、`stale_dispatch_rank_N`、`dispatch_without_capacity` 和 `capacity_probe_failures`。前者可包含启动期探测，不能单凭 `avoidable_busy=0` 判定无倾斜。
8. 让 900K 请求等待，随后发送能直接准入的 160K 请求。检查长请求仍保留至资源恢复或原期限到达。关注 `early_queue_reject`、`send_rejected` 和 `send_uncertain`，最后一项需检查隔离的 rank。
9. 将 `prefill_cancel_enqueued` 与 `prefill_cancel_confirmed` 区分查看。后者仅计入已获全部 worker 确认的请求。`prefill_cancel_latency_us / prefill_cancel_confirmed` 为成功确认的平均微秒数，包含排队和重试。未入队或重试耗尽计入 `prefill_cancel_dropped`，其中未入队也计入 `prefill_cancel_unavailable`。异步结果可能跨 30 秒日志窗口。

10. 先让 DP8 全部上报，再让其中 7 个停止发布超过 2 秒，立即补入 8 条。验证不会全部流向唯一仍在上报的 rank。分别在 20ms 内恢复和不恢复，记录 `fresh_rank_ratio`、`dispatch_with_partial_coverage`、`single_eligible_dispatch`、`coverage_reject`。对比 `GetInternalStateReq` 和清缓存屏障触发的 `control_forced_reject`。
11. 对已接收和未接收分别注入发送异常，观察 `reconciled_bound`、`reconciled_missing`、`isolated_rank_N_ms`、`uncertain_ticket_rank_N_ms`。检查相同前缀的其他请求不受影响。结合真实缓存命中检查 `kv_prefix_probe` 与 `kv_conservative_reject`。对一个 P 实例注入慢响应，核对其他实例的取消仍能完成，观察 `prefill_cancel_queue_depth`、`prefill_cancel_oldest_ms`、`prefill_cancel_expired` 和 `prefill_cancel_timeout`。

在具备 SGLang 依赖的 Linux 测试环境，从仓库根目录运行 CPU 回归。

```bash
python -m pytest -q test/registered/unit/managers/{test_adaptive_dp,test_dp_budget,test_load_snapshot_backends,test_data_parallel_controller}.py
python -m pytest -q test/registered/unit/disaggregation/{test_paired_cancel_admission_cpu,test_pd_failure_protocol_cpu,test_source_drain_retirement,test_pd_pair_identity_cpu}.py
```
