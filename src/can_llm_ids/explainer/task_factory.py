"""Bilingual curricula rendered exclusively from measured teacher facts.

Specialist task identities and augmentation metadata are never in the prompt:
T5/T6 share the same questions as general detection to avoid an answer prior.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

import numpy as np

from ..schema import CANWindow, DBCMessageSpec, SignalSpec
from ..features.calibrator import OnlineVehicleCalibrator
from ..data.augmentations import SyncedIDPermutation, ClockRateScaling
from .forensics import GroundTruthExplainer, WindowFactGraph


STAGE1_TASKS = ("S1_A", "S1_B", "S1_C")
TASK_PROBABILITIES = dict(zip((
    "T1_detect_localize_json", "T2_protocol_semantic_explain", "T3_dbc_grounded_explain",
    "T4_frame_pointer_forensics", "T5_hard_benign_transient", "T6_stealth_masquerade",
    "T7_unseen_vehicle_audit", "T8_fast_soc_alert"), (.30, .15, .10, .12, .10, .10, .08, .05)))
JSON_TASKS = tuple(k for k in TASK_PROBABILITIES if k[:2] in ("T1", "T5", "T6", "T7", "T8"))

_JSON = (
    "请审计此窗口，以完整告警 JSON 报告判断、帧级定位与取证摘要。",
    "网关检查：输出结构化告警，列出异常帧及目标仲裁 ID，并说明依据。",
    "作为安全分析员，核对通信与载荷证据，返回完整的告警 JSON。",
    "请依据多模态报文给出 JSON 安全结论；准确定位，证据不足时如实说明。",
    "复核总线窗口的安全性，用标准告警 JSON 保存分类和定位结果。",
    "完成窗口取证：在告警 JSON 中汇总时序、载荷线索及帧级判断。",
    "Audit this CAN window. Return complete alert JSON with exact localization and measured evidence.",
    "Review bus safety and emit a structured alert, including frame indices, CAN IDs and forensic findings.",
)
TEMPLATES = {
    "S1_A": (
        "读出窗口通信画像：帧率、活跃 ID 和主导 ID 的平均周期。",
        "请概括总线吞吐，并报告高频仲裁 ID 及其周期基线。",
        "网关速览：统计有效帧、持续时间、活跃节点与周期梯队。",
        "整理通信负载概况，按频次列出主导 ID 与实测周期。",
        "从多模态输入读取窗口节奏，核对帧率和主导报文周期。",
        "为这段总线流量生成通信统计摘要，标明缺失的周期证据。",
        "Read out the traffic profile: frame rate, active IDs and dominant ID periods.",
        "Summarize window throughput and compare measured versus calibrated periods.",
    ),
    "S1_B": (
        "分析最高频 ID 的有效载荷字节角色，区分常值、计数器、校验和信号。",
        "请解构主导报文的字节布局，说明角色推断及连续量趋势。",
        "网关读出：最高频报文有哪些字段，各自承担什么结构角色？",
        "识别最常出现 ID 的计数半字节、保留区与连续变化区。",
        "对主导载荷做结构审查，列出字节区间和可观测变化模式。",
        "请按字节解释高频报文，明确统计推断与已知协议事实的区别。",
        "Infer payload roles for the most frequent ID, including counters and signal trends.",
        "Inspect the dominant message layout; report byte ranges and evidence for each role.",
    ),
    "S1_C": (
        "点名读取 {frames}：分别报告十六进制 ID 及相对同 ID 前驱的周期状态。",
        "请将 {frames} 映射至仲裁 ID，并说明周期正常、缩短、延长或证据缺失。",
        "帧位置核对：{frames} 对应什么 ID？它们的同 ID 间隔状态如何？",
        "抽查 {frames} 的 ID 与周期，首次出现请明确标注。",
        "读出 {frames} 的位置锚点答案：十六进制 ID、前驱及周期依据。",
        "核对指定软帧 {frames}，输出对应 ID 和实测周期判断。",
        "For {frames}, report hexadecimal IDs and timing relative to the previous same-ID frame.",
        "Resolve frame pointers {frames} to CAN IDs and predecessor-period states.",
    ),
    "T2_protocol_semantic_explain": (
        "不依赖 DBC，解释窗口的周期梯队、载荷结构、诊断会话和异常证据。",
        "请提供协议语义报告，连接负载、计数器连续性与传感字段趋势。",
        "审阅总线通信，结构化说明周期、保留字节、连续量及可疑变化。",
        "为分析员解析通信模式：从高频报文到诊断问答，再到取证线索。",
        "请从多模态窗口推断协议角色，解释每条判断的实测依据。",
        "生成无 DBC 的总线解读报告，区分可观测事实与角色推断。",
        "Explain protocol structure without DBC: timing tiers, counters, trends and anomalies.",
        "Produce an evidence-based bus report covering load, payload roles and diagnostic exchanges.",
    ),
    "T3_dbc_grounded_explain": (
        "使用附带静态 DBC 表解释物理信号变化，核对单位、范围与篡改证据。",
        "请按给定信号定义解码窗口，报告起止值、极值及变化率。",
        "结合 DBC 名称与单位审阅报文，说明越界和异常定位。",
        "按照静态信号表生成语义报告，连接信号趋势与安全结论。",
        "核对 DBC 信号的实测轨迹，列出物理值、范围违例和证据限制。",
        "请解释定义表中的信号在窗口内如何变化，并复核潜在篡改。",
        "Decode the supplied static DBC definitions; report physical trends and bounds violations.",
        "Ground the audit in signal names and units, with endpoints, extrema and rates.",
    ),
    "T4_frame_pointer_forensics": (
        "对比 {frames} 的 ID、时序与载荷证据，逐帧给出取证判断。",
        "请点名核查 {frames}，说明同 ID 前后邻帧及字段连续性。",
        "帧级复核 {frames}：哪些现象支持安全判断，哪些证据缺失？",
        "围绕 {frames} 给出对照分析，结合双向周期和字节结构。",
        "检查指定帧 {frames}，准确报告仲裁 ID、异常与合法连续性。",
        "针对 {frames} 回答取证问题，逐项核实周期和载荷线索。",
        "Compare {frames}: resolve IDs and assess timing, payload continuity and forensic evidence.",
        "Audit frame pointers {frames} individually, checking neighboring phases and byte changes.",
    ),
}
for _task in JSON_TASKS:
    TEMPLATES[_task] = _JSON


@dataclass
class MultimodalTask:
    task_type: str
    language: str
    user_prompt: str
    assistant_target: str
    prompt_prefix: str
    critical_spans: list[tuple[int, int]]
    facts: WindowFactGraph
    window: CANWindow
    calibrator: OnlineVehicleCalibrator
    metadata: dict


def critical_target_spans(text, task_type):
    """Locate complete decision key/value pairs, respecting JSON string escapes."""
    spans = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r'"(?:alert|attack_type|anomalous_frame_indices|target_can_ids)"\s*:\s*', text):
        try:
            _, end = decoder.raw_decode(text, match.end())
        except ValueError:
            continue
        spans.append((match.start(), end))
    if task_type in ("S1_C", "T4_frame_pointer_forensics"):
        spans.extend(m.span() for m in re.finditer(r"#\d{2}\b|\b0x[0-9A-Fa-f]{1,8}\b", text))
    return sorted(spans)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _role_report(facts, language, variant, *, dominant_only=False):
    """Readable explanations retain explicit uncertainty for zero-DBC roles."""
    zh = language == "zh"
    lines = []
    keys = facts.dominant_can_ids[:1] if dominant_only else facts.dominant_can_ids[:4]
    for key in keys:
        stats = facts.id_statistics[key]
        measured, baseline = stats["measured_period_ms"], stats["calibrated_period_ms"]
        if zh:
            lead = (f"{key} 的实测平均周期为 {measured} ms，校准周期为 {baseline} ms。" if variant % 2 == 0 else
                    f"核查 {key}：平均周期 {measured} ms，对照基线 {baseline} ms。")
        else:
            lead = (f"{key}: measured mean period {measured} ms; baseline {baseline} ms." if variant % 2 == 0 else
                    f"For {key}, compare the observed {measured} ms period with the {baseline} ms baseline.")
        descriptions = []
        for role in stats["roles"][:4]:
            span = f"{role['byte_start']}:{role['byte_end']}"
            name = role["role"]
            detail = ""
            if name == "rolling_counter":
                detail = f"shift={role['shift']}, +1 mod {role['modulus']}"
            elif name == "continuous_sensor":
                detail = f"{role['trend']}, {role['start']} -> {role['end']}"
            elif name == "checksum_like":
                detail = f"{role.get('checksum_kind', 'unknown')}, {role['support']}/{role['observations']}"
            descriptions.append((f"字节 {span} 推断为 {name}（{detail}）" if zh else f"bytes {span}: inferred {name} ({detail})"))
        lines.append(lead + " ".join(descriptions))
    return "\n".join(lines)


class MultimodalTaskFactory:
    templates = TEMPLATES
    task_probabilities = TASK_PROBABILITIES

    def __init__(self, window_size=64, seed=0):
        if not 1 <= window_size <= 64:
            raise ValueError("window_size must be 1..64")
        self.window_size, self.rng = window_size, np.random.default_rng(seed)
        self.explainer = GroundTruthExplainer()

    def create(self, window, calibrator=None, *, task_type="T1_detect_localize_json", stage=2,
               language=None, template_index=None, sample_kind=None):
        if stage not in (1, 2, 3) or task_type not in (STAGE1_TASKS if stage == 1 else TASK_PROBABILITIES):
            raise ValueError("task does not belong to stage")
        if not 1 <= len(window) <= self.window_size:
            raise ValueError("tasks need a nonempty window within configured size")
        if language is None:
            language = "zh" if self.rng.random() < .8 else "en"
        if language not in ("zh", "en"):
            raise ValueError("language must be zh or en")
        choices = range(6) if language == "zh" else range(6, 8)
        variant = int(self.rng.choice(list(choices))) if template_index is None else template_index
        if variant not in choices:
            raise ValueError("template_index and language disagree")
        w, cal = window.copy(), (calibrator.copy() if calibrator is not None else OnlineVehicleCalibrator.uncalibrated())
        metadata = {}
        if task_type == "T5_hard_benign_transient" and (sample_kind != "hard_benign" or w.is_attack.any()):
            raise ValueError("T5 requires a verified HardBenignTransientTwin")
        if task_type == "T6_stealth_masquerade" and (sample_kind != "A5" or not w.is_attack.any() or np.any(w.attack_types[w.is_attack] != 5)):
            raise ValueError("T6 requires an A5 twin")
        if task_type == "T7_unseen_vehicle_audit":
            w, cal, mapping = SyncedIDPermutation(seed=int(self.rng.integers(2**32))).apply(w, cal, force=True)
            w, cal, factor = ClockRateScaling(seed=int(self.rng.integers(2**32))).apply(w, cal, force=True)
            cold = bool(self.rng.random() < .5)
            if cold:
                cal = OnlineVehicleCalibrator.uncalibrated()
                w.prev_ts_by_id, w.prev_payload_by_id = {}, {}
            metadata.update(id_mapping=mapping, clock_factor=factor, cold_start=cold)
        if task_type == "T3_dbc_grounded_explain" and not w.dbc_messages:
            # Safe fallback for unknown vehicles: bound to top-2 frequent IDs so
            # high-cardinality/fuzzy windows cannot explode prompt length.
            ids, counts = np.unique(w.arbitration_ids, return_counts=True)
            top_ids = sorted(int(k) for k in ids[np.argsort(-counts, kind="stable")[:2]])
            w.dbc_messages = {k: DBCMessageSpec(k, "VirtualRawBytes", 8,
                [SignalSpec(f"RawByte{b}", b * 8, 8, unit="raw_count") for b in range(8)],
                bool(w.is_extended_id[w.arbitration_ids == k][0])) for k in top_ids}
        facts = self.explainer(w, cal)
        pointers = []
        if task_type == "S1_C":
            pointers = self.rng.choice(len(w), min(len(w), int(self.rng.integers(1, 4))), replace=False).tolist()
        elif task_type == "T4_frame_pointer_forensics":
            # Pairing never conveys which of the shuffled pointers is malicious.
            candidates = [(a, b) for a in range(len(w)) for b in range(a + 1, len(w))
                          if w.arbitration_ids[a] == w.arbitration_ids[b] and w.is_attack[a] != w.is_attack[b]]
            if not candidates:
                candidates = [(a, b) for a in range(len(w)) for b in range(a + 1, len(w)) if w.arbitration_ids[a] == w.arbitration_ids[b]]
            pointers = list(candidates[int(self.rng.integers(len(candidates)))]) if candidates else [int(self.rng.integers(len(w)))]
            self.rng.shuffle(pointers)
        question = TEMPLATES[task_type][variant].format(frames=", ".join(f"#{i:02d}" for i in pointers))
        if task_type in JSON_TASKS:
            question += '\nSchema: alert, severity, attack_type, confidence, anomalous_frame_indices, target_can_ids, forensic_summary.'
        if task_type == "T8_fast_soc_alert":
            question += "\nCompact single-line JSON."
        if task_type == "T3_dbc_grounded_explain":
            definitions = [dict(id=f"0x{k:03X}", name=m.name, dlc=m.dlc,
                signals=[dict(name=s.name, start_bit=s.start_bit, bit_length=s.bit_length,
                    byte_order=s.byte_order, signed=s.is_signed, scale=s.scale, offset=s.offset,
                    unit=s.unit, minimum=s.minimum, maximum=s.maximum) for s in m.signals]) for k, m in sorted(w.dbc_messages.items())]
            question += "\nStatic DBC (VirtualRawBytes denotes raw units):\n" + _dump(definitions)
        placeholder = "<|can_start|><|can_cls|>" + "<|can_frame|>" * self.window_size + "<|can_end|>"
        prompt = question + "\n" + placeholder
        target = self._render(facts, task_type, pointers, language, variant)
        system = ("你是 CAN 总线取证助手。仅依据多模态数据与静态定义作答，区分测量、推断和未知。" if language == "zh" else
                  "You are a CAN forensic assistant. Ground answers in multimodal observations and static definitions; distinguish measurements, inference and unknowns.")
        prefix = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        metadata.update(pointer_indices=pointers, template_index=variant)
        return MultimodalTask(task_type, language, prompt, target, prefix,
            critical_target_spans(target, task_type), facts, w, cal, metadata)

    generate = create

    @staticmethod
    def _render(f, task, pointers, language, variant):
        zh = language == "zh"
        intro = (("实测复核如下。", "根据可观测证据，得到以下结果。", "逐项核查的结果如下。", "窗口取证记录如下。", "通信与载荷证据汇总如下。", "以下结论来自当前窗口测量。") if zh else
                 ("Measured findings follow.", "The observed evidence supports the following record."))[variant if zh else variant - 6]
        communication = dict(num_frames=f.num_frames, duration_ms=f.duration_ms, frame_rate_hz=f.frame_rate_hz,
            bus_load_pct=f.bus_load_pct, bus_load_model="500kbps; excludes bit stuffing; zero duration is unknown",
            active_can_id_count=len(f.active_can_ids), active_can_ids=f.active_can_ids[:8],
            dominant_can_ids=f.dominant_can_ids,
            periods={k: {a: v for a, v in f.id_statistics[k].items() if a != "roles"}
                     for k in f.dominant_can_ids[:4]})
        evidence = [x for x in f.frame_facts if x["is_attack"]]
        # Bound explanatory detail only; alert_output retains exact localization.
        evidence_view = [dict(index=x["index"], can_id=x["can_id"], period_state=x["period_state"],
            deviation_pct=x["deviation_pct"], phase_split=x["phase_split"], stealth_timing=x["stealth_timing"],
            counter_breaks=x["counter_breaks"][:2], signal_jumps=x["signal_jumps"][:2],
            constant_bit_flips=x["constant_bit_flips"], high_entropy_payload=x["high_entropy_payload"])
            for x in evidence[:3]]
        evidence_report = (dict(total_anomalous_frames=len(evidence), representative_frames=evidence_view)
                           if len(evidence) > 3 else evidence_view)
        stealth = any(x["stealth_timing"] for x in evidence)
        conclusion = ("同周期隐蔽篡改/伪装，周期未见异常。" if zh else "In-period tampering/masquerade: timing is normal.") if stealth else (
            "异常定位以教师真值为准；未观察到的异常机制不作推断。" if zh else "Localization uses teacher truth; unobserved attack mechanisms remain unknown.") if evidence else (
            "未标注攻击；以下连续性检查供复核，未知不等于合法。" if zh else "No labeled attack; continuity checks follow, and unknown does not imply valid.")
        if task in JSON_TASKS:
            summary = conclusion
            if task == "T8_fast_soc_alert":
                summary = "异常" if zh and evidence else "正常" if zh else "Attack" if evidence else "Normal"
            else:
                checks = dict(counter_break_frame_indices=[x["index"] for x in f.frame_facts if x["counter_breaks"]][:8],
                    checksum_invalid_frame_indices=[x["index"] for x in f.frame_facts if x["checksum_valid"] is False][:8],
                    checksum_verified_count=sum(x["checksum_valid"] is True for x in f.frame_facts),
                    normal_period_count=sum(x["period_state"] == "normal" for x in f.frame_facts),
                    uds_sessions=f.uds_sessions[:2],
                    signal_trends={k: [r for r in f.id_statistics[k]["roles"]
                                       if r["role"] == "continuous_sensor"][:2]
                                   for k in f.dominant_can_ids[:3]})
                if not evidence:
                    if not checks["counter_break_frame_indices"]:
                        conclusion += "已识别的存活计数器未发现断裂。" if zh else "No breaks were observed in identified alive counters."
                    if checks["checksum_verified_count"] and not checks["checksum_invalid_frame_indices"]:
                        conclusion += "可验证的校验字段均通过检查。" if zh else "All verifiable checksum fields passed."
                    if f.uds_sessions:
                        conclusion += "诊断请求与正响应服务及参数匹配，诊断出现本身不是攻击证据。" if zh else "Diagnostic services and selectors match positive responses; diagnostic traffic alone is not attack evidence."
                summary = intro + conclusion + _dump(evidence_report if evidence else checks)
            return f.alert_output(summary).model_dump_json()
        if task == "S1_A":
            return intro + "\n" + _dump(communication)
        if task == "S1_B":
            key = f.dominant_can_ids[0]
            return intro + "\n" + _role_report(f, language, variant, dominant_only=True) + "\n" + _dump(dict(can_id=key, inferred_roles=f.id_statistics[key]["roles"]))
        if task in ("S1_C", "T4_frame_pointer_forensics"):
            fields = ("can_id", "period_state", "interval_ms", "baseline_period_ms", "deviation_pct")
            rows = []
            for i in pointers:
                row = f.frame_facts[i]
                report = {k: row[k] for k in fields} if task == "S1_C" else row
                rows.append(f"#{i:02d} " + _dump(report))
            return intro + "\n" + "\n".join(rows)
        if task == "T3_dbc_grounded_explain":
            signals = [{k: (v[:8] if k in ("out_of_range_indices", "sample_indices") else v)
                        for k, v in s.items()} for s in f.dbc_signals[:8]]
            return intro + "\n" + _dump(signals) + "\n" + conclusion + "\n" + _dump(evidence_report)
        return (intro + "\n## " + ("通信画像" if zh else "Traffic") + "\n" + _dump(communication)
            + "\n## " + ("推断字段角色" if zh else "Inferred roles") + "\n" + _role_report(f, language, variant)
            + "\n## UDS\n" + _dump(f.uds_sessions[:2]) + "\n## " + ("取证" if zh else "Forensics") + "\n" + conclusion + "\n" + _dump(evidence_report))
