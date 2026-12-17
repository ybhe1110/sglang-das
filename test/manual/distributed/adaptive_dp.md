# Adaptive DPC 复测指南

先只在 Decode 实例开启，保留现有的 PD、DP Attention、EP 和 P 侧路由配置。所有 D 侧节点使用同一版本和启动参数，校准节点时钟。策略需要 Python DPC 和多个固定 DP rank。已经由上游指定 `routed_dp_rank` 的请求仍按指定目标派发并预扣，绕过 DPC 的路径无法获益。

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
- 只对新鲜、活跃、资源满足的 rank 执行空闲优先和同分轮转。预扣包含未确认请求和输入长度。Decode 的请求槽、元数据槽、Full KV 和 SWA 预算按无前缀命中估算。实际分配和前缀复用由目标 Scheduler 决定。
- 忙 rank 先比较 Ready 和回退积压，再根据各阶段请求、历史输出长度、Decode step 统计和 KV 传输时延估算完成时间。输出长度按输入长度和输出上限分桶，每桶保留最近 64 个成功样本。样本不足时使用启发式估算。该分数只用于排序，未针对 DCU 的 EP 同步和上下文长度单独标定。
- 仅暂存未绑定的普通请求，队列同时限制请求数和总输入 ID 数（1,048,576）。容量恢复时允许后面可以满足准入的小请求先走，不重置前面请求的等待期限。指定 rank、带会话或多模态等需要立即处理的请求跳过暂存。健康检查继续走独立路径。取消未派发请求会直接回复原 tokenizer worker，已绑定请求沿用原有广播取消和 KV 回收。
- 队列满、等待到期、控制消息要求先处理前序请求、或关闭等待时，如果没有合适的容量反馈，按有效请求数、Token 数和轮转顺序回退到活跃 rank。没有活跃 rank 时返回 503。等待时间是 DPC 触发回退的阈值，不包括 IPC 阻塞和 Scheduler 排队。没有跨 rank 迁移已绑定 KV。
- 回退到原策略时恢复原 `--load-balance-method` 并重启。设 `--adaptive-dp-wait-ms 0` 仅关掉暂存，保留自适应选择。

## DP16 对照实验

1. 固定硬件、模型、输入、采样和到达顺序，分别测试原策略、adaptive 等待 0 ms 和 20 ms。确认上游不强制指定 rank，保持 P 侧启动参数一致。
2. 空载启动后一次发出 16 条，控制 4 条长输出、12 条短输出。先验证在 16 个 rank 均有容量、首批尚未完成的条件下各收到 1 条。随后在短请求结束时补发，保持 16 并发。另做高于 16 并发、KV 压力和客户端中断测试。
3. 查 DPC 日志 `Adaptive DP:`，按 30 秒窗口汇总。对比 `selected` 与 `pinned`，确认自主派发占比。观察 `fallback / selected`、`queued`、`cancelled`、`pending`、`unconfirmed`、`load_cv` 和 `rank_N`。窗口内未发生的事件可能没有对应键。停止流量并等待完成后，检查队列和未确认预算是否归零。
4. `avoidable_busy / selected` 仅表示按当时 DPC 看到的可准入状态选择忙 rank 的比例。`idle_with_ready` 按派发次数统计。`idle_feedback_us / idle_transitions` 是观测到的忙转闲快照从时间戳到读取的平均微秒数。`max_fresh_age_us` 只统计有效快照，结合 `stale_or_missing` 查看。以上计数无法证明真实空闲的持续时长，需与各 rank 原始状态和请求时间线对齐。
5. 同时对比 P99 TTFT、P99 TPOT、满足时延要求的请求吞吐、失败率及 P 侧 bootstrap 等待。若排队期间 P 侧等待或 TTFT 回退，先比较 0 ms 组，按实测调整等待阈值。

在具备 SGLang 依赖的 Linux 测试环境，从仓库根目录运行 CPU 回归。

```bash
python -m pytest -q test/registered/unit/managers/{test_adaptive_dp,test_dp_budget,test_load_snapshot_backends,test_data_parallel_controller}.py
```
