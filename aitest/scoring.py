"""信任度评分引擎：加权维度分 − 红旗扣分 = 最终信任度百分比。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .baseline import ModelInfo, clamp
from .probes import Finding, ProbeResult

GRADES = [
    (85.0, "可信", "green", "未发现掺水迹象，各项指纹自洽。"),
    (70.0, "基本可信", "cyan", "有轻微异常，但不足以判定掺水。"),
    (50.0, "可疑", "yellow", "存在明确的异常指纹，建议不要用于关键任务。"),
    (0.0, "高危", "red", "多项强证据表明模型与标称不符。"),
]

FAMILY_OF_SIG = {
    "openai": ("openai", "OpenAI 官方后端"),
    "anthropic": ("anthropic", "Anthropic 官方后端"),
    "gemini": ("google", "Google 后端"),
    "minimax": ("minimax", "MiniMax 后端"),
    "vllm": ("open-source", "自建开源推理后端（vLLM/SGLang 类）"),
}

FAMILY_OF_TOKENIZER = {
    "cl100k_base": "openai",
    "o200k_base": "openai",
    "p50k_base": "openai",
    "r50k_base": "openai",
    "gpt2": "openai",
}

STYLE_TO_FAMILY = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "cn_generic": "国产/中文模型",
    "grok": "xai",
    "llama": "meta",
    "mistral": "mistral",
    "cohere": "cohere",
}

# 掺水类型判定：按优先级匹配红旗代码
KIND_RULES = [
    ("自建开源权重冒充", {"SELF_HOSTED_PARAMS"}),
    ("跨厂替换", {"PARAM_SIG_MISMATCH", "ERROR_VENDOR_CONFLICT", "ERROR_SHAPE_CONFLICT", "TOKENIZER_IS_OPENAI", "SELF_REPORT_MISMATCH", "VENDOR_MISMATCH"}),
    ("自建后端或宽松网关", {"PERMISSIVE_WITH_OPENAI_CLAIM"}),
    ("分词特征不符（疑似换模型）", {"TOKENIZER_MISMATCH", "TOKENIZER_NO_MATCH"}),
    ("中途切换后端", {"BACKEND_SWITCH"}),
    ("缓存复用", {"CACHE_REUSE", "TEMPLATE_REUSE"}),
    ("上下文截断", {"CONTEXT_TRUNCATED", "CONTEXT_FAIL"}),
    ("推理降级", {"REASONING_MISSING"}),
    ("usage 计数造假", {"USAGE_FABRICATED", "USAGE_UNDERCOUNT", "SLOPE_MISMATCH"}),
    ("注入隐藏系统提示", {"HIDDEN_SYSTEM_PROMPT", "SYSTEM_PROMPT_LEAK"}),
    ("输出被截断", {"OUTPUT_CAPPED"}),
    ("同厂降级", {"CAPABILITY_FAR_BELOW", "CAPABILITY_BELOW", "TPS_TOO_FAST", "CALIB_CAPABILITY_DIFF", "CALIB_TPS_FASTER"}),
]


@dataclass
class TrustReport:
    trust: float = 0.0
    base_score: float = 0.0
    penalty_total: float = 0.0
    grade: str = ""
    grade_color: str = ""
    grade_desc: str = ""
    confidence: float = 0.0
    confidence_label: str = ""
    dims: List[Dict[str, Any]] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)
    guess: Dict[str, Any] = field(default_factory=dict)
    tamper_kind: str = ""
    summary: str = ""


def _dim_rows(results: List[ProbeResult]) -> List[Dict[str, Any]]:
    rows = []
    for r in results:
        if r.weight <= 0:
            continue
        rows.append(
            {
                "key": r.key,
                "维度": r.title,
                "得分": round(r.score, 1),
                "权重": r.weight,
                "置信度": round(r.confidence, 2),
                "状态": r.status,
                "扣分": round(r.penalty_total(), 1),
                "备注": r.note or "",
            }
        )
    return rows


def infer_actual(results: List[ProbeResult], model: ModelInfo, findings: List[Finding]) -> Dict[str, Any]:
    votes: Dict[str, float] = {}
    evidence: List[str] = []
    by_key = {r.key: r for r in results}

    tk = by_key.get("tokenizer")
    if tk:
        best = tk.metrics.get("best_exact")
        dev = tk.metrics.get("best_exact_dev")
        if best and dev is not None and dev <= 1.5:
            fam = FAMILY_OF_TOKENIZER.get(best)
            if fam:
                votes[fam] = votes.get(fam, 0) + 3.0
                evidence.append(f"分词器精确吻合 {best}（平均偏差 {dev}）→ {fam}")
        if tk.metrics.get("best_approx") and tk.metrics.get("claimed_tokenizer") not in ("cl100k_base", "o200k_base"):
            ba = str(tk.metrics.get("best_approx")).replace("_approx", "")
            votes[ba] = votes.get(ba, 0) + 1.0
            evidence.append(f"分词特征最接近 {ba} 家族（估算）")

    pm = by_key.get("params")
    if pm and pm.metrics.get("best_signature"):
        sig = pm.metrics["best_signature"]
        match = pm.metrics.get("best_match") or 0
        if match >= 55 and not pm.metrics.get("permissive_gateway"):
            fam, desc = FAMILY_OF_SIG.get(sig, (sig, sig))
            votes[fam] = votes.get(fam, 0) + 2.5
            evidence.append(f"参数边界最吻合 {desc}（{match:.0f}%）")
        for v, w in (pm.metrics.get("error_vendor_hits") or {}).items():
            if not v.startswith("relay") and w >= 3:
                fam = {"gemini": "google", "vllm": "open-source", "sglang": "open-source"}.get(v, v)
                votes[fam] = votes.get(fam, 0) + min(3.0, w / 3.0)
                evidence.append(f"错误文本命中 {v}（权重 {w}）")

    st = by_key.get("style")
    if st and st.metrics.get("top_style"):
        fam = STYLE_TO_FAMILY.get(st.metrics["top_style"], st.metrics["top_style"])
        votes[fam] = votes.get(fam, 0) + 1.0
        evidence.append(f"输出风格最像 {st.metrics['top_style']}")

    idr = by_key.get("identity")
    if idr and idr.metrics.get("self_reported_family"):
        fam = idr.metrics["self_reported_family"]
        votes[fam] = votes.get(fam, 0) + 0.5
        evidence.append(f"模型自报 {idr.metrics.get('self_reported_model') or fam}")

    cap = by_key.get("capability")
    closest = None
    if cap and cap.metrics.get("closest_models"):
        closest = cap.metrics["closest_models"][0]
        votes[closest["family"]] = votes.get(closest["family"], 0) + 1.5
        evidence.append(f"能力水平最接近 {closest['id']}（基线 {closest['capability']}）")

    ranked = sorted(votes.items(), key=lambda kv: -kv[1])
    top = ranked[0][0] if ranked else "unknown"

    # 掺水类型：以红旗代码为准，优先级从高到低
    codes = {f.code for f in findings if f.level in ("critical", "warn")}
    kind = "未见替换迹象"
    for name, rule in KIND_RULES:
        if codes & rule:
            kind = name
            break

    conflicts = []
    if len(ranked) >= 2 and ranked[0][1] - ranked[1][1] < 1.0 and ranked[0][0] != ranked[1][0]:
        conflicts.append(f"证据分歧：{ranked[0][0]}({ranked[0][1]}) vs {ranked[1][0]}({ranked[1][1]})")

    return {
        "votes": ranked,
        "top": top,
        "same_family": top == model.family,
        "kind": kind,
        "evidence": evidence,
        "conflicts": conflicts,
        "closest_model": closest,
    }


def score(results: List[ProbeResult], model: ModelInfo) -> TrustReport:
    rep = TrustReport()
    rep.dims = _dim_rows(results)

    num = 0.0
    den = 0.0
    conf_num = 0.0
    for r in results:
        if r.weight <= 0 or r.status == "skipped" or r.confidence <= 0:
            continue
        num += r.weight * r.score
        den += r.weight
        conf_num += r.weight * r.confidence
    rep.base_score = round(num / den, 1) if den else 0.0

    all_findings: List[Finding] = []
    for r in results:
        all_findings.extend(r.findings)
    order = {"critical": 0, "warn": 1, "info": 2, "ok": 3}
    all_findings.sort(key=lambda f: (order.get(f.level, 9), -f.penalty))
    rep.findings = all_findings
    rep.penalty_total = round(sum(f.penalty for f in all_findings), 1)

    rep.trust = round(clamp(rep.base_score - rep.penalty_total), 1)
    for lo, name, color, desc in GRADES:
        if rep.trust >= lo:
            rep.grade, rep.grade_color, rep.grade_desc = name, color, desc
            break

    rep.confidence = round(conf_num / den, 2) if den else 0.0
    rep.confidence_label = "高" if rep.confidence >= 0.65 else ("中" if rep.confidence >= 0.4 else "低")

    rep.guess = infer_actual(results, model, all_findings)
    rep.tamper_kind = rep.guess.get("kind", "")

    crit = [f for f in all_findings if f.level == "critical"]
    warn = [f for f in all_findings if f.level == "warn"]
    if crit:
        rep.summary = f"发现 {len(crit)} 项强证据、{len(warn)} 项异常。最可能的情况是：{rep.tamper_kind}。"
    elif warn:
        rep.summary = f"未发现强证据，但有 {len(warn)} 项异常需要留意（{rep.tamper_kind}）。"
    else:
        rep.summary = "所有指纹维度均未发现掺水迹象。"
    return rep


def rescore(rep: TrustReport, extra: List[Finding]) -> TrustReport:
    """加入额外发现（如官方基线对比）后重新计算信任度与评级。"""
    rep.findings = sorted(
        rep.findings + extra,
        key=lambda f: ({"critical": 0, "warn": 1, "info": 2, "ok": 3}.get(f.level, 9), -f.penalty),
    )
    rep.penalty_total = round(sum(f.penalty for f in rep.findings), 1)
    rep.trust = round(clamp(rep.base_score - rep.penalty_total), 1)
    for lo, name, color, desc in GRADES:
        if rep.trust >= lo:
            rep.grade, rep.grade_color, rep.grade_desc = name, color, desc
            break
    codes = {f.code for f in rep.findings if f.level in ("critical", "warn")}
    for name, rule in KIND_RULES:
        if codes & rule:
            rep.tamper_kind = name
            break
    crit = [f for f in rep.findings if f.level == "critical"]
    warn = [f for f in rep.findings if f.level == "warn"]
    if crit:
        rep.summary = f"发现 {len(crit)} 项强证据、{len(warn)} 项异常。最可能的情况是：{rep.tamper_kind}。"
    elif warn:
        rep.summary = f"未发现强证据，但有 {len(warn)} 项异常需要留意（{rep.tamper_kind}）。"
    return rep
