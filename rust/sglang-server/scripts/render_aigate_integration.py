#!/usr/bin/env python3
"""Build the offline AIgate integration guide. Requires Python-Markdown.

Run: python -m pip install Markdown
     python rust/sglang-server/scripts/render_aigate_integration.py
The Markdown contract is authoritative; diagrams are generated as inline SVG.
No JavaScript, font, image, or stylesheet is downloaded by the resulting HTML.
"""

from html import escape
from pathlib import Path
import re

import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md"
OUTPUT = SOURCE.with_suffix(".html")

COLORS = {
    "blue": ("#edf4ff", "#3b68b1"),
    "teal": ("#e9f7f3", "#167e71"),
    "amber": ("#fff6e5", "#b87916"),
    "purple": ("#f2effc", "#7662af"),
    "red": ("#fff0ee", "#bb534b"),
    "gray": ("#f3f5f8", "#68768a"),
}


class Diagram:
    def __init__(self, key, title, height, width=1440):
        self.key, self.title, self.width, self.height = key, title, width, height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="{key}-title" style="font-family:Segoe UI,Microsoft YaHei,sans-serif">',
                      f'<title id="{key}-title">{escape(title)}</title>',
                      '<defs>']
        for name, (_, stroke) in COLORS.items():
            self.parts.append(f'<marker id="{key}-{name}" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="{stroke}"/></marker>')
        self.parts.append('</defs>')
        self.parts.append(f'<rect width="{width}" height="{height}" fill="#fff" rx="16"/>')

    def text(self, x, y, lines, size=19, color="#24344c", weight=400, anchor="start", gap=29):
        if isinstance(lines, str):
            lines = [lines]
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">')
        for i, line in enumerate(lines):
            self.parts.append(f'<tspan x="{x}" dy="{0 if i == 0 else gap}">{escape(line)}</tspan>')
        self.parts.append('</text>')

    def box(self, x, y, w, h, title, lines=(), color="blue", href=None, size=19):
        bg, stroke = COLORS[color]
        if href:
            self.parts.append(f'<a href="{href}">')
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{bg}" stroke="{stroke}" stroke-width="1.6"/>')
        self.text(x + 20, y + 34, title, 22, stroke, 650)
        self.text(x + 20, y + 67, lines, size=size)
        if href:
            self.parts.append('</a>')

    def line(self, points, color="blue", dashed=False, arrow=True):
        stroke = COLORS[color][1]
        coords = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="9 6"' if dashed else ''
        marker = f' marker-end="url(#{self.key}-{color})"' if arrow else ''
        self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{stroke}" stroke-width="2.3" stroke-linejoin="round"{dash}{marker}/>')

    def note(self, x, y, text, color="gray", anchor="start", size=18):
        self.text(x, y, text, size, COLORS[color][1], 500, anchor)

    def finish(self):
        return "".join(self.parts) + '</svg>'


def architecture():
    """Return the end-to-end Prepared Chat architecture as inline SVG. No arguments."""
    d = Diagram("architecture", "AIgate → Rust HTTP → Python Scheduler → GPU/HCU 全链路", 1370)
    d.note(32, 34, "蓝色：请求 / 回复    绿色：推理 / KV    紫色：控制面    琥珀色：AIgate 待适配职责", size=20)
    d.box(32, 70, 250, 145, "① 业务客户端", ["OpenAI Chat JSON", "messages / stream", "max_completion_tokens"], "blue", "#contract-4")
    d.box(340, 70, 490, 145, "② AIgate Frontend / Session", ["模式白名单 → 冻结最终 JSON 字节", "保留 stream_options；固定输出预算", "新增：artifact 与双端 attempt 生命周期"], "amber", "#contract-9")
    d.box(890, 70, 518, 145, "EPP / ModelDirectory", ["现有：发现目录 + Monitor v2 负载", "新增：prepared 能力、指纹与预算约束", "输出：P/D 地址、rank、P bootstrap、身份"], "purple", "#control-plane")
    d.line([(282, 140), (340, 140)])
    d.line([(830, 115), (890, 115)], "purple", True)
    d.line([(890, 180), (830, 180)], "purple", True)
    d.box(32, 300, 570, 208, "③ 现有 SGLang HTTP 实例 · prepare", ["POST /internal/v1/chat/prepare + 可选 Bearer", "独立 CPU worker：模板渲染 → 完整输入分词一次", "归一化 sampling / reply → u32 IDs → HMAC", "返回 count、启动时计算的指纹、expires_at", "可复用现有 P/D 实例；未实现独立 Prompt Service"], "teal", "#contract-5")
    d.line([(470, 215), (470, 265), (315, 265), (315, 300)])
    d.note(480, 254, "最终 JSON 字节", "blue")
    d.box(700, 300, 708, 208, "④ AIgate 有界接收 → 选路 → 固定 attempt", ["保存不可变 artifact；验证 count / source hash / TTL", "EPP：READY + fresh，模型 / KV / 指纹兼容", "逐 P/D：count + max_new_tokens + reserved ≤ context", "生成 rid / room / pair_key，保存原 P/D 地址与身份", "⑤ 并发发送同一 artifact；执行字段放入独立 header"], "amber", "#identity-map")
    d.line([(602, 400), (700, 400)], "teal")
    d.note(650, 378, "artifact", "teal", "middle")
    d.line([(1135, 215), (1135, 300)], "purple", True)
    d.note(1148, 264, "可选路候选 / 新鲜负载", "purple")
    d.line([(1010, 508), (1010, 554), (336, 554), (336, 614)])
    d.line([(1170, 508), (1170, 554), (1100, 554), (1100, 614)])
    d.note(336, 590, "同一 Body + P 执行信封", "blue", "middle")
    d.note(1100, 590, "同一 Body + D 执行信封", "blue", "middle")
    d.box(32, 614, 610, 160, "⑥ P rank · Rust HTTP / prepared", ["可选 Bearer / ready / 可选目标实例头 → 取消 ticket", "有界上传 + worker 验签 / TTL / 预算 / rank / P 身份", "GenerateRequest：text=None，input_ids=Some(i64[])"], "blue", "#contract-6")
    d.box(798, 614, 610, 160, "⑥ D rank · Rust HTTP / prepared", ["相同校验和取消生命周期；routed_dp_rank 为 D", "保留 disagg_prefill_dp_rank / instance_id 指向 P", "sampling + reply + require_reasoning 从制品恢复"], "blue", "#contract-6")
    d.box(32, 824, 610, 130, "⑦ Core → Intake → Rust/Python IPC", ["复用同一 generation ticket；AlreadyTokenized", "请求携带 IDs、sampling、rid、bootstrap 与 P 身份"], "teal", "#runtime-flow")
    d.box(798, 824, 610, 130, "⑦ Core → Intake → Rust/Python IPC", ["AlreadyTokenized：消费端不再完整 prompt encode", "typed 请求进入 Python Scheduler / Req"], "teal", "#runtime-flow")
    d.line([(336, 774), (336, 824)], "teal")
    d.line([(1100, 774), (1100, 824)], "teal")
    d.box(32, 1006, 610, 144, "⑧ P Scheduler → GPU / HCU", ["排队与准入 → prefill 前向 → KV 数据", "由 room + pair_key 配对，并校验所选 P 身份", "P 响应必须读到终态；纳入双端错误 / 收尾"], "teal", "#request-sequence")
    d.box(798, 1006, 610, 144, "⑧ D Scheduler → GPU / HCU", ["向选中 P 的 bootstrap 地址建立配对 / 接收 KV", "KV 就绪 → decode 迭代采样 → 输出 token IDs", "KV 通过配置的传输后端在 P/D 间传送"], "teal", "#request-sequence")
    d.line([(336, 954), (336, 1006)], "teal")
    d.line([(1100, 954), (1100, 1006)], "teal")
    d.line([(798, 1035), (642, 1035)], "purple", True)
    d.note(720, 1015, "建联 / 配对", "purple", "middle", 17)
    d.line([(642, 1115), (798, 1115)], "teal")
    d.note(720, 1095, "KV 直传", "teal", "middle")
    d.box(32, 1204, 1376, 132, "⑨ D 输出回程：Python → Rust → AIgate → 客户端", ["from_scheduler → detokenizer shard → CoreEvent → ChatReply parser（reasoning / usage）→ JSON 或 SSE",
                                                                             "AIgate 解析 D 输出并转发，同时管理 P 终态。KV 不经过 AIgate；输出反分词仍然存在。"], "blue", "#runtime-flow")
    d.line([(1100, 1150), (1100, 1204)])
    return d.finish()


def sequence():
    """Return the request and P/D response sequence as inline SVG. No arguments."""
    d = Diagram("sequence", "请求分发、P/D 建联与后续推理时序", 1430)
    xs = [110, 350, 600, 840, 1080, 1320]
    for x, label, kind in zip(xs, ["业务客户端", "AIgate", "prepare 实例", "EPP 路由", "P rank", "D rank"], ["blue", "amber", "teal", "purple", "teal", "teal"]):
        d.box(x - 96, 24, 192, 58, label, color=kind)
        d.line([(x, 84), (x, 1400)], "gray", True, False)

    def msg(a, b, y, label, color="blue", reply=False, size=18):
        d.line([(xs[a], y), (xs[b], y)], color, reply)
        d.note((xs[a] + xs[b]) / 2, y - 13, label, color, "middle", size)

    msg(0, 1, 145, "① 最终 Chat 输入")
    d.box(236, 177, 410, 92, "② 冻结语义", ["messages / stream / kwargs / 正数预算"], "amber", "#contract-4", 18)
    msg(1, 2, 322, "③ prepare(JSON) 按需鉴权")
    d.box(486, 350, 500, 120, "④ 渲染 + encode → 签名 artifact", ["count / source_sha256 / profile / fingerprint", "sampling / reply / expires_at / token IDs"], "teal", "#contract-5", 18)
    msg(2, 1, 515, "二进制响应；限额读取 / 保存原字节", "teal", True)
    msg(1, 3, 580, "⑤ count + 预算 + profile / fingerprint", "purple")
    msg(3, 1, 645, "P/D 地址 + rank + P bootstrap / 实例身份", "purple", True)
    d.box(236, 675, 750, 92, "⑥ 固定本 attempt 的路由与标识", ["同 rid / room / pair_key / P rank / P ID；P/D 的目标 rank 各自填写"], "amber", "#identity-map", 18)
    msg(1, 4, 815, "⑦ 并发 POST prepared：artifact + P 执行 header")
    msg(1, 5, 880, "⑦ 并发 POST prepared：同一 artifact + D 执行 header")
    d.note(1000, 915, "两端：ticket → 验签 / 准入 → Core → IPC", "gray", "middle", 18)
    msg(5, 4, 970, "⑧ bootstrap 配对", "purple", False, 18)
    d.note(1200, 996, "room / pair_key / P 身份", "purple", "middle", 17)
    d.box(890, 1022, 490, 92, "⑨ 推理与传输可有重叠", ["P prefill → KV 传输；D 等待 / 接收就绪"], "teal", "#runtime-flow", 18)
    msg(4, 5, 1155, "KV 直传", "teal")
    d.note(1320, 1193, "D decode 循环", "teal", "middle")
    msg(5, 1, 1244, "⑩ token 输出 → Rust detokenize / ChatReply → JSON 或 SSE", "blue", True)
    msg(1, 0, 1306, "转发 D 回复", "blue", True)
    msg(4, 1, 1370, "持续读取 P 到终态；失败触发原双端收尾（时机可早于 D 结束）", "red", True, 18)
    return d.finish()


def protocol():
    """Return the signed body and per-target HTTP headers as inline SVG. No arguments."""
    d = Diagram("protocol", "不可变制品与每次执行身份的协议字段关系", 1080)
    d.note(32, 38, "同一 attempt 两个 POST：正文完全相同，执行 header 按目标区分；示例数值不是部署默认值。", size=20)
    d.box(32, 76, 1376, 138, "A · Body：application/vnd.sglang.prepared-chat.v1", ["[ SGLPP001: 8B ] [ metadata_length: u32LE ] [ token_count: u32LE ] [ Metadata JSON ] [ u32LE IDs ] [ HMAC: 32B ]",
                                                                              "长度 = 16 + metadata_length + 4 × token_count + 32；≤ 4,456,496 B；P/D 原样复用全部字节"], "teal", "#contract-5", 18)
    d.box(32, 246, 664, 210, "A1 · Metadata：签名覆盖", ["profile / fingerprint / source_sha256 / version", "issued_at / expires_at / count / stop_str_max_len", "sampling：max_new_tokens、stop、seed、采样参数…", "reply：stream、include_usage、model、reasoning…", "AIgate 验证有界元数据；SGLang 完整验签与校验"], "teal", "#contract-5")
    d.box(736, 246, 672, 210, "B · HTTP 头：与 artifact 分离", ["可选 Authorization: Bearer <内部凭据>", "x-sglang-execution: <JSON，≤4096 bytes>", "X-SGLang-Instance-ID: <当前目标实例，可选>", "网关清理用户同名头；HMAC key 只放服务端", "实例头发 P 填 P ID，发 D 填 D ID"], "blue", "#contract-6")
    d.box(32, 500, 1376, 182, "C · P/D 完全相同的 execution 字段（示例）", ["rid = req42-attempt1  |  bootstrap_room = 9007199254740993（int64）",
                                                                                     "bootstrap_host = 10.0.0.10  |  bootstrap_port = 30000（来自选中 P 的 bootstrap_address）",
                                                                                     "bootstrap_pair_key = fresh-random-pair-key  |  decode_tp_size = 8（若发送）",
                                                                                     "disagg_prefill_dp_rank = 0  |  disagg_prefill_instance_id = p-process-uuid（可选；建议保留）"], "amber", "#identity-map", 19)
    d.line([(470, 682), (470, 738)])
    d.line([(1090, 682), (1090, 738)])
    d.box(32, 738, 664, 136, "D1 · 发向 P HTTP listener", ["routed_dp_rank = 0（若发送，必须等于该 listener）", "可选 X-SGLang-Instance-ID = p-process-uuid", "P 检查 P rank / 显式 P instance_id 等于自身"], "blue", "#contract-6", 18)
    d.box(736, 738, 672, 136, "D2 · 发向 D HTTP listener", ["routed_dp_rank = 5（若发送，必须等于该 listener）", "可选 X-SGLang-Instance-ID = d-process-uuid", "disagg_prefill_* 仍指向 P；不能替换成 D 身份"], "blue", "#contract-6", 18)
    d.box(32, 916, 1376, 128, "E · 标识职责与生命周期", ["rid：业务请求 attempt 的关联 / 取消键；room + pair_key：P/D 配对；P rank / P ID：选择并约束 KV 来源。",
                                                               "选路完成后保存原始目标；一次 attempt 内固定。新 attempt 必须换 rid / room / pair_key；当前协议禁止透明执行重试。"], "purple", "#failure-flow", 19)
    return d.finish()


def control():
    """Return the capability discovery and routing flow as inline SVG. No arguments."""
    d = Diagram("control", "从发现、身份与负载到 prepared P/D 路由的控制面", 1180)
    d.box(32, 34, 650, 180, "① 每节点 base HTTP：GET /server_info", ["routing_mode=direct_rank_v2；目录版本=1；Monitor 含 v2", "dp_listeners[]：每个 rank 的 HTTP / gRPC / bootstrap", "identity：group_id / engine_id / engine_generation", "role / global_dp_rank / source_instance_id"], "purple", "#contract-7", 18)
    d.box(758, 34, 650, 180, "② GET /internal/v1/chat/capabilities", ["按需鉴权，profile / fingerprint / media_type / version", "context_length / num_reserved_tokens / ttl_seconds", "max_ids / max_artifact_bytes；n=1；特性开关", "缓存绑定实例，409 或重启后刷新能力"], "amber", "#contract-3", 18)
    d.line([(357, 214), (357, 264)], "purple", True)
    d.line([(1083, 214), (1083, 264)], "purple", True)
    d.box(32, 264, 1376, 180, "③ AIgate 为每个 rank 建立一条 gRPC LoadMonitor v2 流", ["Register：router_id + 完整 expected_identity + report_interval_ms + lease_ttl_ms + probe_id",
                                                                                           "registered：identity / sample_ttl_ms / server_tick_ms / renew_after_ms；校验身份后才接受该流",
                                                                                           "KeepAlive / Ack：probe_id 与 server_tick_ms → 续连接租约；不会生成新的 Scheduler 样本",
                                                                                           "StatusUpdate：state + state_seq；LoadReport：identity + sample_seq + sample_tick_ms + sample_ttl_ms + load"], "purple", "#load-fields", 19)
    d.line([(720, 444), (720, 490)], "purple", True)
    d.box(32, 490, 664, 235, "④ Load：队列 / KV / 请求容量", ["num_running_reqs / num_waiting_reqs", "num_waiting_uncached_tokens（待计算的输入量）", "num_used_tokens / num_total_tokens", "max_total_num_tokens / max_running_requests", "total_prefill_uncached_tokens / total_prefill_busy_us", "scheduler_load_json：可选诊断；非新鲜度替代品"], "purple", "#load-fields", 18)
    d.box(736, 490, 672, 235, "⑤ 先做有效性与兼容准入", ["流仍连接 + identity 匹配 + state=READY", "按原始 sample_seq / tick / TTL 判定 fresh", "同版本、同 profile、同指纹，artifact 未过期", "P 与 D 各自：count + 输出预算 + reserved ≤ context", "模型 / KV dtype / page / 传输兼容另行校验", "能力返回 200 或 KeepAlive 成功均不等于可选路"], "amber", "#contract-7", 18)
    d.line([(360, 725), (360, 760)], "purple", True)
    d.line([(1080, 725), (1080, 760)], "purple", True)
    d.box(32, 760, 1376, 154, "⑥ EPP 按已配置的负载策略选择兼容 P/D，并把一次路由结果交回 Frontend", ["路由结果至少绑定：P/D 原 HTTP 地址、各自 global rank / identity、选中 P 的 bootstrap_address、D TP 信息。",
                                                                                                        "新增 prepared 约束应携带 count / max_new_tokens / profile / fingerprint / 有效期；这是 AIgate 内部协议待扩展项。",
                                                                                                        "本文不指定新的评分公式；负载用于候选比较，容量值不能替代 context_length，也不保证实际 KV 命中。"], "amber", "#contract-9", 19)
    d.line([(720, 914), (720, 960)], "blue")
    d.box(32, 960, 1376, 174, "⑦ 分发前复查 → 固定 pair attempt → 并发 POST P/D", ["sample 过期 / 断流 / STALE / DRAINING：候选摘除；不凭心跳把旧负载刷新成可用。",
                                                                                   "已分发的 attempt 遇故障：对原 P/D 取消收尾；不能偷偷改地址、替换身份或用普通 Chat 重放。",
                                                                                   "监控旁路：/metrics 按节点一次；/metrics/rust 按 rank；/v1/loads 与 collector-v1 不是 v2 选路样本源。",
                                                                                   "P utilization=-1 仅表示不适用；P 与 D 属于独立 Engine，engine_generation 不要求相等。"], "blue", "#failure-flow", 19)
    return d.finish()


def cancellation():
    d = Diagram("cancellation", "请求所有权、取消与双端故障收尾", 900)
    d.box(32, 32, 1376, 130, "① 单端服务内：同一个 generation ticket 覆盖上传、验证、Core 与后续生成", ["登记 ticket → 上传 artifact → CPU worker 验证 → Core.generate_reserved → Intake / Scheduler → 终态",
                                                                                                                   "abort 发生在上传 / 准备阶段也能取消；提交时复用同一内部 Rid，不重新登记覆盖取消。"], "teal", "#contract-8", 19)
    d.box(32, 212, 410, 175, "② 任一失败触发 attempt 收尾", ["客户端断连 / 请求 deadline", "P 或 D HTTP / SSE 错误", "Core 拒绝、上传 / 提交超时", "保存 P/D 两端实际完成状态"], "red", "#contract-8", 18)
    d.box(514, 212, 894, 175, "③ AIgate pair attempt owner（需适配）", ["锁定已保存的原 P/D 地址、rank、实例身份、同一公共 rid 和两端 Body",
                                                                                      "停止转发并取消双方；重新发现不改变本次取消目标；不用 abort_all",
                                                                                      "可选目标实例头如已启用，应继续绑定原实例；记录取消错误 / 超时",
                                                                                      "双端错误处理不等于资源已释放证明，也不触发透明重放"], "amber", "#contract-9", 18)
    d.line([(442, 290), (514, 290)], "red")
    d.line([(760, 387), (760, 410), (344, 410), (344, 462)], "red")
    d.line([(1150, 387), (1150, 410), (1090, 410), (1090, 462)], "red")
    d.box(32, 462, 650, 162, "④ 原 P listener", ['POST /abort_request  {"rid":"req42-attempt1"}', "并关闭 P 生成 HTTP Body；登记取消结果", "Rust 取消生命周期 → Scheduler / KV 收尾路径", "读取到 P 响应头不代表 P 已完成"], "red", "#contract-8", 18)
    d.box(758, 462, 650, 162, "④ 原 D listener", ['POST /abort_request  {"rid":"req42-attempt1"}', "并关闭 D 生成 HTTP Body；登记取消结果", "Rust 取消生命周期 → Scheduler / KV 收尾路径", "HTTP 200 / 流建立不代表生成成功"], "red", "#contract-8", 18)
    d.line([(344, 624), (344, 680)], "red", True)
    d.line([(1090, 624), (1090, 680)], "red", True)
    d.box(32, 680, 1376, 174, "⑤ 对接边界：取消可请求，释放须另行观测 / 验收", ["abort 200 可以来自未知 rid：只表示取消请求已处理，不是 GPU / KV 释放回执。",
                                                                                       "没有取消先于请求到达的持久 fence；没有跨节点 exactly-once 或双端释放凭证。",
                                                                                       "artifact 的 HMAC / TTL 不防执行重放；transparent_retry=false。严禁自动换新 P/D 或改发普通 JSON。",
                                                                                       "仅 prepare 在任何执行开始前失败时，可用独立有界策略重试；它可能重复分词，不能延伸为执行重试。"], "gray", "#contract-8", 19)
    return d.finish()


SUPPLEMENT = r"""
## 请求处理步骤与数据交接 {#runtime-flow}

下表以 **direct-rank v2 + P/D 分离 + prepared 文本模式** 为主路径。框图表示合并后的 SGLang 能力与 AIgate 所需适配；不是已完成 AIgate 发布的声明。图中的 prefill、建联和 KV 传输允许重叠，具体 chunk/prefetch 调度由后端决定。

| 步骤 / 所有者 | 输入 → 处理 → 输出 | 关键约束 / 定位 |
|---|---|---|
| 1 · AIgate Frontend | 客户端 Chat → 选择模式 → 最终 JSON 字节 | 在 prepare 前锁定 messages、模板 kwargs、stream / usage、正数输出预算；清理用户执行字段 |
| 2 · prepare 实例 | JSON → render / encode → 签名 artifact | 使用已有启用 prepared 的 SGLang HTTP 实例；独立 Prompt Service 不在当前交付范围 |
| 3 · AIgate Session | 有界二进制 → 验证头部和元数据 → 保存不可变 bytes | count、source_sha256、profile、fingerprint、expires_at、max_new_tokens 随请求生命周期保存 |
| 4 · EPP | count + 输出预算 + 能力约束 + 新鲜负载 → P/D 配对结果 | 策略先排除身份 / 状态 / TTL / 预算 / KV 不兼容的候选；再按部署选路策略比较负载 |
| 5 · AIgate Dispatch | 固定原目标 → 生成 attempt 标识 → P/D 并发 HTTP POST | 同 Body / rid / room / pair_key / P 身份；两个独立 reader；不等待 P 完成才发 D |
| 6 · P/D Rust HTTP | 可选鉴权 / ready → ticket → 有界上传 / worker 验证 → GenerateRequest | HMAC、framing、词表、TTL、预算、rank、P 身份；`text=None`，`input_ids=Some(Vec<i64>)` |
| 7 · Rust Core / Intake | 同一 ticket + 结构化请求 → `AlreadyTokenized` → typed IPC | 消费端不重做完整 prompt encode；保留 sampling、stop 窗口、reasoning、rid 与 bootstrap 字段 |
| 8 · Python Scheduler / P | Req 排队与调度 → GPU/HCU prefill → KV / 传输状态 | P/D 通过选中 P 的 bootstrap 地址配对；实际 KV 走配置的传输后端，不经过网关 |
| 9 · Python Scheduler / D | 配对、等待 / 接收 KV → decode 迭代 → 输出 tokens | `disagg_prefill_*` 保持原 P 来源；KV 就绪后继续解码；不把同一 rid 当作跨端完成证明 |
| 10 · Rust 输出链路 | `from_scheduler` → detokenizer shard → CoreEvent → ChatReply | 恢复 reasoning parser / usage 等，返回 OpenAI JSON 或 SSE；输出反分词仍然必要 |
| 11 · AIgate 收尾 | 转发 D 回复，同时持续读取 P → 两端终态记录 | 任一端失败 / 客户端取消都进入原双端收尾；HTTP 200 和 `[DONE]` 等返回语义须结合实际流解析 |

源码导航：[prepared.rs](src/api_server/http/openai/prepared.rs)、[Core handle](src/api_server/core/handle.rs)、[Intake](src/tokenizer_manager/to_scheduler.rs)、[输出 Dispatcher](src/tokenizer_manager/from_scheduler.rs)、[P 调度](../../python/sglang/srt/disaggregation/prefill.py)、[D 调度](../../python/sglang/srt/disaggregation/decode.py)。本页正文和图可单文件离线使用；源码及其他 Markdown 链接需保留仓库目录结构。

## rid、配对、实例与负载的关联方式 {#identity-map}

**rid 不是 P/D 建联所需的全部信息。** 它负责请求 attempt 关联与精确取消；P/D 传输配对还依赖 bootstrap 地址、room、pair key 和 P rank / 身份。不要把 `disagg_prefill_instance_id` 与可选的目标实例 HTTP header 混用。

| 标识 / 数据 | 生成或读取来源 | 发给 P | 发给 D | 生命周期 / 用途 |
|---|---|---|---|---|
| `rid` | AIgate 每 attempt 生成 | 相同公共 rid | 相同公共 rid | 跟踪、输出关联、`/abort_request`；引擎内部 ticket / Rid 不由网关重新生成 |
| `bootstrap_room` | AIgate 选路后分配，非负 int64 | 相同 room | 相同 room | P/D 配对；显式 P rank 时无需满足 `room % P_DP = P_rank` |
| `bootstrap_pair_key` | AIgate 新随机 nonce | 相同 key | 相同 key | 隔离本 attempt 的配对；不同 attempt 不能复用 |
| `bootstrap_host / port` | 选中 P 的 `bootstrap_address` | P 的地址 | 同一 P 的地址 | v2 通常就是该 P rank 的 HTTP 地址；不能硬编码旧兼容端口 8998 |
| `decode_tp_size` | 选中 D 的 TP 配置 | 若提供，两端一致 | 若提供，两端一致 | 正整数；用于 P/D 传输拓扑 |
| `routed_dp_rank` | 各目标目录的 `global_dp_rank` | P rank | D rank | 建议显式发送；有值必须匹配当前 listener；协议仍允许省略 |
| `disagg_prefill_dp_rank` | 选中 P 的 global rank | P rank | 同一 P rank | direct-rank v2 两端必填；P 必须等于自身 |
| `disagg_prefill_instance_id` | 选中 P 的 `source_instance_id` | P ID | 同一 P ID | 协议可选；有目录时建议传递；P 校验自身，D 保留来源 |
| `X-SGLang-Instance-ID` | 各目标的 `source_instance_id` | P ID（若启用） | D ID（若启用） | 独立可选 HTTP header；错误目标实例返回 409 |
| `engine_generation` | 部署目录 / Monitor identity | P Engine 启动代次 | D Engine 启动代次 | 控制面订阅身份；不放进 execution JSON；P/D 值不要求相等 |
| `sample_seq / sample_tick_ms / sample_ttl_ms` | 该 rank Scheduler 的 LoadReport | P 样本 | D 样本 | 路由时各自验证新鲜度；不放进 artifact 或 execution JSON |
| `profile / fingerprint / expires_at` | prepare artifact + 能力接口 | 验签并检查 | 验签并检查 | 引擎启动时计算并复用指纹。按同版本、同指纹配对，另查时效与 KV 兼容性 |

### 一对实际 HTTP 请求应如何构造

以下 IP、端口、rank 和 ID 仅为示例。`bootstrap_port=30000` 必须替换为目录中的选中 P 端口。两份 Body 都直接使用 prepare 返回的原字节。以下示例使用默认的无凭据模式。仅在目标引擎配置了 `bearer_token` 时添加 `Authorization: Bearer <目标的内部凭据>`。

```http
POST http://10.0.0.10:30000/internal/v1/chat/completions/prepared
Content-Type: application/vnd.sglang.prepared-chat.v1
x-sglang-execution: {"rid":"req42-attempt1","bootstrap_host":"10.0.0.10","bootstrap_port":30000,"bootstrap_room":9007199254740993,"bootstrap_pair_key":"fresh-random-pair-key","decode_tp_size":8,"routed_dp_rank":0,"disagg_prefill_dp_rank":0,"disagg_prefill_instance_id":"p-process-uuid"}
X-SGLang-Instance-ID: p-process-uuid

<原始 artifact bytes；实例头是可选示例>
```

```http
POST http://10.0.0.20:30005/internal/v1/chat/completions/prepared
Content-Type: application/vnd.sglang.prepared-chat.v1
x-sglang-execution: {"rid":"req42-attempt1","bootstrap_host":"10.0.0.10","bootstrap_port":30000,"bootstrap_room":9007199254740993,"bootstrap_pair_key":"fresh-random-pair-key","decode_tp_size":8,"routed_dp_rank":5,"disagg_prefill_dp_rank":0,"disagg_prefill_instance_id":"p-process-uuid"}
X-SGLang-Instance-ID: d-process-uuid

<完全相同的 artifact bytes；实例头是可选示例>
```

`9007199254740993` 故意超过 JavaScript / float64 的精确整数范围：Go 采用明确 `int64` 或 `json.Number`，不要把 JSON 整数中转成 float64。上例 `X-SGLang-Instance-ID` 可以不发；这不改变 v2 的 P rank 必填规则。

## 负载协议字段与路由用途 {#load-fields}

字段名以下列实际 [Monitor v2 protobuf](../../proto/sglang/router/loadmonitor/v2/load_monitor.proto) 为准。本文说明数据如何接入，不规定新的 EPP 评分公式。AIgate 内部名称可能与 wire 字段不同，映射时必须显式核对。

| 所在消息 / 字段 | Wire 类型 | 处理方式 / 选路含义 |
|---|---|---|
| `MemberIdentity` | 5 个 string + `global_dp_rank:uint32` | 完整 `group_id / engine_id / engine_generation / role / global_dp_rank / source_instance_id`，不得把 base listener 身份复制给其他 rank |
| `RegisterRequest.expected_identity` | MemberIdentity | 一条流只绑定一个已发现的 rank；注册响应必须身份一致 |
| `report_interval_ms / lease_ttl_ms / renew_after_ms` | uint64，分布在注册请求 / 响应 | 采样推送约定、连接租约与续约时机；不是 artifact TTL |
| `KeepAlive.probe_id / KeepAliveAck.server_tick_ms` | uint64 | 续租和时钟关联；心跳不能刷新原始负载时间戳 / 样本序号 |
| `StatusUpdate.state / state_seq` | enum / uint64 | READY 才可能入选；WARMING、STALE、DRAINING 排除；仍须 fresh 样本 |
| `LoadReport.sample_seq / sample_tick_ms / sample_ttl_ms` | uint64 | 用发布者的单调时钟域及握手 / 心跳信息判断样本时效，不直接与 Unix 秒相减；不能因重连伪造新样本 |
| `load.num_running_reqs` | uint64 | 当前运行请求数，与 `max_running_requests` 一起反映并发压力 |
| `load.num_waiting_reqs` | uint64 | 排队请求数；不能单独反映长 prompt 的计算量 |
| `load.num_waiting_uncached_tokens` | uint64 | 排队输入中尚未缓存的 token 工作量，可供 P 排队成本估计 |
| `load.num_used_tokens / num_total_tokens` | uint64 | Scheduler 发布的 token 使用 / 总量快照；结合模型与后端语义解释 |
| `load.max_total_num_tokens` | uint64 | KV/token 容量边界；不是单请求模型上下文长度 |
| `load.max_running_requests` | uint64 | 运行并发上限；负载与上限都不能替代 Engine ready 状态 |
| `load.total_prefill_uncached_tokens` | optional uint64 | 累计 prefill 未缓存 token；缺失不得当作零 |
| `load.total_prefill_busy_us` | optional uint64 | 累计 prefill busy 时间；如用于速率估计应取同一实例单调差值，并处理重启 / 零时间差；这是策略建议 |
| `load.scheduler_load_json` | bytes | 完整已校验 Scheduler 快照，用于附加诊断；不替代结构化身份 / 序号 / TTL |

**三种时效不能混用：** artifact 的 `issued_at / expires_at` 是 Unix 秒；负载 tick / TTL 属于服务器单调时钟域；Monitor 连接 lease 只表示订阅仍有效。三者分别校验。每个目标还需检查 `count + max_new_tokens + num_reserved_tokens <= context_length`，且执行时由引擎再次准入。

## 按通道核对所有对接字段 {#channel-index}

| 通道 | 主要协议字段 | 责任边界 / 详细契约 |
|---|---|---|
| 客户端 → AIgate → prepare | model、messages、stream、stream_options、正数 max_completion_tokens / max_tokens、sampling 输入、模板 kwargs | 最终 JSON 冻结；完整白名单见 [第 4 节](#contract-4) |
| 能力查询 | version、profile、fingerprint、media_type、max_ids、max_artifact_bytes、context_length、num_reserved_tokens、ttl_seconds、功能布尔值 | 准备端 / P / D 匹配；见 [第 3 节](#contract-3) |
| prepare → AIgate → P/D Body | wire header、Metadata、sampling、reply、IDs、HMAC | 不可变签名语义；完整类型见 [第 5 节](#contract-5) |
| AIgate → P/D 执行 header | rid、bootstrap_host / port / room / pair_key、decode_tp_size、routed_dp_rank、disagg_prefill_dp_rank / instance_id | attempt 执行身份；见 [第 6 节](#contract-6) |
| 普通 HTTP 头 | 可选 Authorization、Content-Type、可选 X-SGLang-Instance-ID | 按配置校验凭据与目标实例，检查 MIME，独立于 execution JSON |
| SGLang → EPP 控制面 | /server_info 身份 / 地址、Monitor v2 注册 / 状态 / 负载字段 | 当前已存在的对接协议；见 [负载表](#load-fields) 与 [第 7 节](#contract-7) |
| AIgate 内部 EPP → Frontend | 现有 P/D 路由身份；新增 prepared profile / fingerprint / count / 预算 / 有效期约束 | 此处是待实施的语义清单，不是已存在的新 protobuf 字段号；见 [第 9 节](#contract-9) |
| P/D → AIgate → 客户端 | Chat JSON / SSE、usage、reasoning、终态 / 错误 | 复用 ChatReply；同时读取 P 终态；状态码及失败策略见 [第 8 节](#contract-8) |
| AIgate → 原 P/D 取消 | POST /abort_request，`{"rid":"原attempt-rid"}`，关闭两端 Body | abort 200 不证明 GPU/KV 已释放；不透明重试，不用 abort_all |

"""

CSS = r"""
:root{color-scheme:light;--ink:#1d2d43;--muted:#52647a;--line:#d9e2ed;--nav:#11243b;--blue:#2559a0;--teal:#167e71;--paper:#fff;--bg:#f3f6fa}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;font-size:16px;line-height:1.8}a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:3px}a:hover{color:#163b70}button{font:inherit;font-size:14px;cursor:pointer;border:1px solid #becddd;border-radius:7px;background:#fff;color:#24466e;padding:7px 13px}button:hover{background:#eaf1fa}button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #d59025;outline-offset:4px}.skip{position:fixed;top:-100px;left:20px;background:white;z-index:9;padding:8px}.skip:focus{top:10px}
aside{position:fixed;inset:0 auto 0 0;width:252px;background:var(--nav);color:#e8f0fb;padding:30px 20px;overflow:auto}.brand{font-size:21px;font-weight:750;letter-spacing:.2px;line-height:1.4}.brand small{display:block;font-size:14px;color:#b9cadf;margin-top:10px;font-weight:400}.nav-label{color:#9eb5d2;font-size:13px;letter-spacing:1px;margin:27px 10px 8px}nav a{display:block;color:#d8e6f6;text-decoration:none;font-size:14px;line-height:1.55;padding:8px 10px;border-left:2px solid transparent;border-radius:0 5px 5px 0}nav a:hover,nav a.active{color:white;background:#223c5c;border-left-color:#71c8b7}nav a.active{font-weight:650}.side-footer{font-size:13px;color:#a7bed8;margin:25px 10px}.side-footer a{color:#c7dcf5}.mobile-nav{display:none}
main{margin-left:252px;padding:44px clamp(22px,3.6vw,64px) 90px;max-width:1860px;min-width:0}.hero{background:var(--nav);border-radius:18px;padding:36px 42px;color:#fff;margin-bottom:36px;border-top:5px solid #59b9a7}.eyebrow{font-size:13px;letter-spacing:2px;color:#a8dcd1;font-weight:650}.hero h1{font-size:clamp(28px,3vw,44px);line-height:1.3;margin:13px 0 18px;font-weight:750}.hero p{max-width:870px;color:#d8e5f4;margin:12px 0}.meta{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}.meta span{font-size:13px;border:1px solid #496582;border-radius:5px;padding:3px 10px;color:#d9e9fa}.hero .actions{display:flex;gap:12px;margin-top:25px;flex-wrap:wrap}.hero .actions a{color:white;font-size:14px}.hero button{border:none}.lead-note{border-left:4px solid #b87916;background:#fff6e5;border-radius:0 8px 8px 0;padding:18px 22px;margin:20px 0 34px}.lead-note p{margin:4px 0}.map-index{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:26px 0}.map-index a{display:block;background:white;border:1px solid var(--line);border-radius:9px;padding:14px;font-size:14px;text-decoration:none;line-height:1.5}.map-index strong{display:block;color:var(--teal);font-size:20px;margin-bottom:5px}
section{min-width:0}h2{font-size:27px;line-height:1.45;margin:54px 0 18px;letter-spacing:-.4px}h3{font-size:21px;line-height:1.5;margin:32px 0 15px}p{margin:16px 0}ul,ol{padding-left:25px}li{margin:8px 0}code{font-family:Consolas,"Cascadia Code",monospace;background:#e8eef6;border-radius:4px;padding:2px 5px;font-size:.88em;overflow-wrap:anywhere}pre{position:relative;background:#14283f;color:#e0ebf7;padding:21px 23px;border-radius:10px;overflow:auto;line-height:1.65;font-size:14px}pre code{background:transparent;padding:0;color:inherit;overflow-wrap:normal;font-size:inherit}strong{font-weight:700}.prose{max-width:1220px}.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:9px;margin:20px 0;background:#fff;overscroll-behavior-x:contain}table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.7}th{background:#eaf0f7;color:#243f61;font-weight:650;text-align:left}th,td{padding:13px 16px;vertical-align:top;border-bottom:1px solid var(--line);min-width:105px}tr:last-child td{border-bottom:none}tbody tr:nth-child(even){background:#f8fafc}td code{font-size:.9em}.diagram-section{margin:45px 0 58px}.diagram-top{display:flex;justify-content:space-between;align-items:center;gap:20px;margin:0 0 12px}.diagram-top h2{margin:0;font-size:26px}.diagram-tools{display:flex;gap:8px;flex-shrink:0}.diagram-desc{color:var(--muted);margin:10px 0 18px}.diagram-shell{border:1px solid var(--line);background:#fff;border-radius:12px;overflow:auto;padding:8px}.diagram-shell svg{width:100%;min-width:840px;height:auto;display:block}.diagram-caption{font-size:14px;color:var(--muted);margin:10px 2px}.section-number{display:inline-block;font-size:14px;color:var(--teal);margin-right:10px;letter-spacing:1px}.contract-banner{margin-top:65px;border-top:3px solid var(--teal);padding-top:25px}.contract-banner h2{margin:0}.source-note{color:var(--muted);font-size:14px}.contract-body>h1{font-size:30px;margin-top:28px}.footer{border-top:1px solid var(--line);margin-top:50px;padding-top:20px;color:var(--muted);font-size:14px}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;color:var(--muted)}.legend span:before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;background:var(--c);margin-right:7px}dialog{border:1px solid var(--line);border-radius:12px;width:96vw;max-width:none;height:94vh;padding:0;color:var(--ink)}dialog::backdrop{background:#101e36ba}.dialog-bar{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:13px 20px;border-bottom:1px solid var(--line);background:#f3f6fa}.dialog-bar strong{font-size:16px}.dialog-buttons{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.zoom-level{min-width:46px;text-align:center;font-size:14px}.dialog-viewport{overflow:auto;height:calc(100% - 68px);background:#edf1f6;padding:22px}.dialog-viewport svg{display:block;height:auto;max-width:none;margin:auto;min-width:0}body.modal-open{overflow:hidden}.backtop{position:fixed;right:20px;bottom:18px;text-decoration:none;background:#fff;border:1px solid var(--line);border-radius:8px;padding:5px 12px;font-size:14px;box-shadow:0 2px 8px #11243b12}
@media(min-width:1600px){.diagram-shell svg{max-width:1440px;margin:auto}}
@media(max-width:1100px){aside{width:214px;padding:26px 14px}main{margin-left:214px;padding:26px}.hero{padding:28px}.map-index{grid-template-columns:repeat(3,minmax(0,1fr))}.diagram-top{align-items:flex-start;flex-direction:column;gap:10px}}
@media(max-width:760px){aside{display:none}.mobile-nav{display:block;background:var(--nav);color:white;padding:13px 20px}.mobile-nav summary{font-size:16px;cursor:pointer}.mobile-nav a{color:#dfebfb}main{margin:0;padding:18px 14px 60px}.hero{padding:24px 20px;border-radius:12px;margin-bottom:23px}.hero h1{font-size:25px}.meta{gap:7px}.meta span{font-size:12px}.map-index{grid-template-columns:repeat(2,minmax(0,1fr))}.map-index a:last-child{grid-column:1 / -1}.diagram-top h2,h2{font-size:24px}.diagram-shell{padding:4px}.diagram-caption{font-size:14px}.table-wrap{margin-left:0;margin-right:0}table{min-width:650px}.lead-note{padding:15px 17px}.dialog-bar{align-items:flex-start;flex-direction:column;padding:10px}.dialog-viewport{height:calc(100% - 105px);padding:8px}.dialog-buttons button{padding:6px 10px}pre{padding:16px;font-size:13px}.backtop{right:10px;bottom:10px}.diagram-section{margin:32px 0 44px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{@page{size:A4;margin:14mm}body{background:white;color:#000;font-size:10pt}aside,.mobile-nav,.actions,.diagram-tools,.backtop,.map-index,dialog{display:none!important}main{margin:0;padding:0;max-width:none}.hero{background:white;color:#17283f;padding:15px 0;border-radius:0}.hero p,.eyebrow,.meta span{color:#243d5c}.hero h1{font-size:27pt}.hero .meta span{border-color:#b7c5d7}.diagram-section{break-before:page;margin:20px 0}.diagram-shell{overflow:visible;border:0;padding:0}.diagram-shell svg{min-width:0;width:100%;max-height:235mm}.diagram-desc,.diagram-caption{font-size:9pt}.diagram-top h2{font-size:18pt}h2{font-size:18pt;margin-top:25px;break-after:avoid}h3{font-size:14pt;break-after:avoid}table{font-size:8.5pt;min-width:0}th,td{padding:6px;min-width:0}.table-wrap{overflow:visible;border:0}tr,pre{break-inside:avoid}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#12243a;background:#edf1f6;font-size:8pt}a{color:#1b3e65}.lead-note{background:#f3f4f5}.contract-banner{break-before:page}.prose{max-width:none}}
"""

JS = r"""
const dialog=document.querySelector('#diagram-dialog'), viewport=document.querySelector('#dialog-content');
let currentSvg=null,zoom=1,lastButton=null;
function setZoom(next){zoom=Math.max(.35,Math.min(3,next));currentSvg.style.width=(currentSvg.viewBox.baseVal.width*zoom)+'px';document.querySelector('#zoom-level').textContent=Math.round(zoom*100)+'%'}
document.querySelectorAll('[data-open-diagram]').forEach(button=>button.addEventListener('click',()=>{
  lastButton=button;const panel=document.getElementById(button.dataset.openDiagram);currentSvg=panel.querySelector('svg').cloneNode(true);
  currentSvg.querySelectorAll('[id]').forEach(el=>{const old=el.id;el.id='modal-'+old});
  currentSvg.querySelectorAll('[marker-end]').forEach(el=>el.setAttribute('marker-end',el.getAttribute('marker-end').replace('url(#','url(#modal-')));
  currentSvg.setAttribute('aria-labelledby','modal-'+currentSvg.getAttribute('aria-labelledby'));
  viewport.replaceChildren(currentSvg);document.querySelector('#dialog-title').textContent=panel.querySelector('h2').textContent;
  dialog.showModal();document.body.classList.add('modal-open');setZoom(Math.min(1,(viewport.clientWidth-44)/currentSvg.viewBox.baseVal.width));
}));
document.querySelector('#zoom-in').onclick=()=>setZoom(zoom+.15);document.querySelector('#zoom-out').onclick=()=>setZoom(zoom-.15);
document.querySelector('#zoom-fit').onclick=()=>setZoom(Math.min(1,(viewport.clientWidth-44)/currentSvg.viewBox.baseVal.width));
document.querySelector('#close-dialog').onclick=()=>dialog.close();
dialog.addEventListener('close',()=>{document.body.classList.remove('modal-open');viewport.replaceChildren();lastButton?.focus()});
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});
viewport.addEventListener('click',e=>{if(e.target.closest('a'))dialog.close()});
document.querySelectorAll('[data-save-diagram]').forEach(button=>button.addEventListener('click',()=>{
  const svg=document.getElementById(button.dataset.saveDiagram).querySelector('svg');
  const blob=new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml;charset=utf-8'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=button.dataset.saveDiagram+'.svg';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}));
document.querySelectorAll('[data-print]').forEach(b=>b.addEventListener('click',()=>window.print()));
const navLinks=[...document.querySelectorAll('aside nav a')];
if('IntersectionObserver' in window){const observer=new IntersectionObserver(entries=>{entries.forEach(entry=>{if(entry.isIntersecting){navLinks.forEach(a=>{const active=a.hash==='#'+entry.target.id;a.classList.toggle('active',active);if(active)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')})}})},{rootMargin:'-5% 0px -80% 0px',threshold:0});document.querySelectorAll('section[id],h2[id]').forEach(el=>observer.observe(el))}
"""


def render_markdown(text):
    result = markdown.markdown(text, extensions=["tables", "fenced_code", "attr_list"])
    return result.replace('<table>', '<div class="table-wrap"><table>').replace('</table>', '</table></div>')


def build():
    """Render the integration guide from SOURCE and write OUTPUT. No arguments or return value."""
    source = SOURCE.read_text(encoding="utf-8")
    chapters = re.findall(r"^## (\d+)\. (.+)$", source, re.M)
    source = re.sub(r"^## (\d+)\. (.+)$", lambda m: f'## {m[1]}. {m[2]} {{#contract-{m[1]}}}', source, flags=re.M)
    panels = [
        ("system-map", "01", "整体架构与推理通路", "从 AIgate 到 Rust HTTP，再进入 Python Scheduler 和 GPU/HCU。点击图中节点可跳转到对应协议；横向滚动或使用放大查看细节。", architecture()),
        ("request-sequence", "02", "请求分发、建联与推理时序", "按正常成功链路编号，标明 prepare、负载选路、并发 P/D 分发、bootstrap 配对、KV 传输和响应回程。时序图不是锁步调度约束。", sequence()),
        ("wire-map", "03", "制品、执行信封与身份字段", "将签名语义和每次执行身份拆开看。P/D 两份 Body 相同，目标 rank 与可选目标实例头分别填写。", protocol()),
        ("control-plane", "04", "发现、负载与路由决策", "引擎启动时计算指纹。AIgate 对比准备端和 P/D 的指纹，并按输入数量与固定输出预算选路。", control()),
        ("failure-flow", "05", "取消所有权与故障收尾", "从上传前的取消 ticket 到原双端 abort，明确哪些状态可以确认、哪些资源释放结论不能由 HTTP 200 推出。", cancellation()),
    ]
    nav_maps = ''.join(f'<a href="#{key}">{num} · {escape(title)}</a>' for key,num,title,_,_ in panels)
    nav_extra = ''.join(f'<a href="#{key}">{title}</a>' for key,title in [("runtime-flow","处理步骤与源码"),("identity-map","rid / 配对 / 实例"),("load-fields","负载字段表"),("channel-index","按通道核对字段")])
    nav_contract = ''.join(f'<a href="#contract-{n}">{n}. {escape(title)}</a>' for n,title in chapters)
    nav = f'<nav aria-label="文档目录"><div class="nav-label">架构图与数据流</div>{nav_maps}{nav_extra}<div class="nav-label">完整协议 · 10 章</div>{nav_contract}</nav>'
    figures = ''.join(f'<section class="diagram-section" id="{key}"><div class="diagram-top"><h2><span class="section-number">{num}</span>{escape(title)}</h2><div class="diagram-tools"><button data-open-diagram="{key}" aria-label="放大{escape(title)}">放大查看</button><button data-save-diagram="{key}" aria-label="导出{escape(title)}为 SVG">导出 SVG</button></div></div><p class="diagram-desc">{escape(desc)}</p><div class="diagram-shell">{svg}</div><p class="diagram-caption">图 {num} · 原生矢量图，可放大和单独保存；节点链接指向本页协议章节。</p></section>' for key,num,title,desc,svg in panels)
    quick = ''.join(f'<a href="#{key}"><strong>{num}</strong>{escape(title)}</a>' for key,num,title,_,_ in panels)
    page = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="AIgate 与 SGLang Rust 单次分词对接：P/D 请求分发、推理架构、负载、rid 与 bootstrap 配对、二进制制品和完整协议字段。"><title>AIgate × SGLang · 单次分词对接与推理架构</title><style>{CSS}</style></head>
<body><a href="#main" class="skip">跳到正文</a><aside><div class="brand">AIgate × SGLang<small>Rust 单次分词 · 对接手册<br>协议 / 数据流 / 推理架构</small></div>{nav}<div class="side-footer">Prepared Chat v1 · 本地离线文档<br><a href="AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md">Markdown 协议原文</a><br><a href="SINGLE_TOKENIZATION_MERGE_VALIDATION.md">历史合并与验证记录</a></div></aside>
<details class="mobile-nav"><summary>AIgate × SGLang · 展开目录</summary>{nav}</details>
<main id="main"><header class="hero" id="top"><div class="eyebrow">INTEGRATION GUIDE / PREPARED CHAT</div><h1>一次输入分词，<br>贯通 AIgate 与 P/D 推理</h1><p>从请求进入网关，到负载选路、P/D 配对、KV 传输和回复返回：沿数据流阅读架构，再逐字段核对协议。</p><div class="meta"><span>目标：codex/rust-aigate-single-tokenization</span><span>自动指纹 · wire v1</span><span>纯文本 · n=1</span><span>Bearer 可选</span></div><div class="actions"><button data-print>打印 / 保存 PDF</button><a href="#channel-index">跳到协议字段索引 →</a></div></header>
<div class="lead-note"><p><strong>引擎启动时自动计算预处理指纹。</strong> 部署无需填写摘要。AIgate 按能力接口与制品中的指纹选择同版本的 P/D 组合。<a href="#contract-3">查看配置与升级说明</a></p><p>最终 JSON 只 prepare 一次，同一份签名 artifact 并发发往 P/D。执行端保留反分词，禁止透明重试。AIgate 接入要求见第 9 章。</p></div>
<div class="legend"><span style="--c:#3b68b1">HTTP 请求与回复</span><span style="--c:#167e71">推理与 KV</span><span style="--c:#7662af">发现与负载</span><span style="--c:#b87916">AIgate 待适配职责</span></div><div class="map-index">{quick}</div>
{figures}<div class="prose">{render_markdown(SUPPLEMENT)}</div>
<section class="contract-banner" id="full-contract"><h2>完整对接协议</h2><p class="source-note">以下是 v1 的 10 章协议原文。部署 v2 请参阅 <a href="PREPARED_CHAT_V2.md">一次分词部署说明</a>。</p></section><article class="prose contract-body">{render_markdown(source)}</article>
<footer class="footer">单文件 HTML · CSS / JavaScript / SVG 全部内嵌，无 CDN 或外部字体依赖。<br>生成源：AIGATE_SINGLE_TOKENIZATION_INTEGRATION.md + scripts/render_aigate_integration.py。源码跳转需保留仓库目录。真实模型 / GPU / P/D KV 联调仍按第 10 章验收。</footer></main>
<a class="backtop" href="#top" aria-label="回到顶部">↑ 顶部</a><dialog id="diagram-dialog" aria-labelledby="dialog-title"><div class="dialog-bar"><strong id="dialog-title">架构图</strong><div class="dialog-buttons"><button id="zoom-out" aria-label="缩小">−</button><span class="zoom-level" id="zoom-level" aria-live="polite"></span><button id="zoom-in" aria-label="放大">＋</button><button id="zoom-fit">适合宽度</button><button id="close-dialog">关闭 Esc</button></div></div><div class="dialog-viewport" id="dialog-content"></div></dialog><script>{JS}</script></body></html>'''
    OUTPUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"Built {OUTPUT} ({OUTPUT.stat().st_size:,} bytes; 5 inline SVGs; {len(chapters)} contract chapters)")


if __name__ == "__main__":
    build()
