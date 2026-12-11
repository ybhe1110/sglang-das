# 单次分词分支合并与验证记录

日期：2026-12-11。

## 合并范围

- 目标：`codex/rust-aigate-single-tokenization`，合并前 `8827753a40`。
- 来源：`codex/rust-http-utility-aigate`，`b4164de251`。
- 共同基线：`bf9e34f8dc`。
- 使用保留双方历史的 merge。HTTP 分支已包含的 release/HCU、P/D 清理、CPU 前端隔离等
  后续修复一起保留；双方重复回移的修复按来源分支的新实现归并，不重复叠加旧逻辑。

保留 HTTP 分支的普通 Chat processor 路径、tools/多模态能力、P/D process identity 与
故障恢复、直接 rank 发现、gRPC Monitor v2、负载/指标聚合及诊断限额。
prepared 的文本能力边界单独维护，不随普通接口自动扩张。

六处文本冲突已解决：`prefill.py`、`openai.rs`、`chat.rs`、`work.rs` 及两个 P/D CPU 测试。
Prefill 清理使用包含 watchdog 的后续实现；HTTP 同时保留普通 prepare 和 binary prepared
模块、独立 prompt worker 与诊断 fanout 限额。

## 合并后补齐的衔接

1. prepared 使用新版 typed Chat 的模板/采样准备逻辑；准备时不要求已经选定 P/D，
   不受准备节点自己的 context bucket 限制，消费时分别验证预算。
2. 执行信封新增可选 `disagg_prefill_instance_id`，复用当前 P/D rank 与实例校验，
   并将 P 身份原样传入 `GenerateRequest`。
3. 在 binary 上传/排队验证前登记取消 ticket，提交时移交同一个 ticket 和内部 RID，
   处理准备期间取消并在提交前复查 Engine ready；保留真实 HTTP 503/504。
4. 保留预填充 `require_reasoning` 及采样的 `skip_special_tokens`、
   `spaces_between_special_tokens`，避免消费端重建时改变回复语义。
5. prepared 的过载使用当前 worker 错误格式及 `Retry-After`；拒绝上传时也使用 binary
   上限，避免退回普通生成 lane 的更大限额。
6. 语义 schema 升为 `sglang-prepared-text-chat-v1.2`；启用 prepared 时拒绝尚未纳入
   协议的 `preferred_sampling_params` 配置。framing/MIME 仍是 v1，旧 artifact 需重新准备。
7. 更新 prepared 测试的新版 `CoreConfig` / `AppState` 夹具。清理超时测试将新增的
   rank-startup 协调作为初始化边界隔离，继续执行真实 Scheduler try/except/finally，
   验证先通知父进程、再日志、再资源收尾的顺序。

## 已完成验证

在 Linux 构建机隔离的临时目录和现有 Rust 1.92 工具链容器中运行，没有启动 GPU 推理服务。
本机只有 Windows/Python，Rust 编译和最终 CPU 验证均以 Linux 结果为准。

| 检查 | 结果 |
|---|---|
| `sglang-server` 完整 library test suite | **458 passed，0 failed，0 ignored** |
| 上述 suite 中的 prepared 测试 | **17 passed**，包含新增的直接 rank/实例、reasoning/反分词状态、准入前取消回归 |
| `test_pd_failure_protocol_cpu.py` | **69 passed** |
| `test_source_drain_retirement.py` | **14 passed** |
| `test_prefill_unknown_cleanup.py` | **10 passed**，包括 Linux 进程退出测试 |
| 本次合并涉及的 Python AST | **210 个文件解析通过** |
| Cargo workspace/server manifests 与 lock | TOML 解析通过，测试使用 `--locked` |
| 手工合并/修改的 5 个 Rust 文件 | 经 Rust 1.92 `rustfmt --edition 2024` 格式化后编译测试；已回写相同文件 |
| Git whitespace / 冲突标记 | 相对 HTTP 来源的适配增量 `git diff --check codex/rust-http-utility-aigate` 通过，冲突已解决 |

Rust 实际命令（沿用构建机缓存的快速 CPU 验证配置，不代表性能构建）：

```bash
cd rust
PYO3_PYTHON=/usr/bin/python \
CARGO_PROFILE_RELEASE_OPT_LEVEL=0 CARGO_PROFILE_RELEASE_DEBUG=0 \
cargo test --release --locked -p sglang-server --lib --jobs 8 -- --test-threads=4
```

CPU 命令：

```bash
python test/registered/unit/disaggregation/test_pd_failure_protocol_cpu.py -q
python test/registered/unit/disaggregation/test_source_drain_retirement.py -q
python test/registered/unit/disaggregation/test_prefill_unknown_cleanup.py -q
```

首次完整测试发现提前保留的 ticket 与消费时新建 RID 不一致，返回 HTTP 500；
已修复为提交相同内部身份，最终完整 suite 全部通过。CPU 临时验证目录补齐源码依赖后，
最终三个套件均通过，未跳过失败用例。

对整个合并运行 whitespace 检查时，来源分支已有的 CRLF/末尾空行产生告警；
已核对这些告警与来源一致，本次保留其内容，只对适配增量要求无新增 whitespace 问题。

原始构建/CPU 日志保存在本机 `C:/tmp/codex-single-merge-20261211/`，
构建机同名 `/tmp/codex-single-merge-20261211/` 目录也保留记录。

## 验证边界与交付

本次没有修改 AIgate 仓库、发布镜像或执行真实模型/GPU/P/D 压测；不据此宣称 tokenizer
跨实现完全一致、双端 KV 已回收、准确率或性能已经验收。新增协议仍关闭透明执行重试。
AIgate 需要实施的字段、流程、兼容条件和联调清单均见
[AIgate 单次分词对接文档](AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md)。
