"""报告生成：JSON 全量证据 + Markdown 摘要。"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .baseline import APP_DIR, DATA_DIR, ModelInfo, load_json
from .probes import ProbeResult
from .scoring import TrustReport

VERSION = "1.0.0"


def _mask(key: str) -> str:
    if not key:
        return "(未提供)"
    if len(key) <= 8:
        return "*" * len(key)
    return key[:4] + "*" * (len(key) - 8) + key[-4:]


def _lib_version() -> Dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("rich", "httpx", "tiktoken"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:
            out[name] = "未安装"
    return out


def _manifest() -> Dict[str, Any]:
    try:
        return load_json("manifest.json")
    except Exception:
        return {}


def build_payload(
    base_url: str,
    api_key: str,
    model_name: str,
    model: ModelInfo,
    results: List[ProbeResult],
    trust: TrustReport,
    client_stats: Dict[str, Any],
    mode: str,
    elapsed_s: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "tool": {"name": "AI Agent 测试", "version": VERSION, "mode": mode},
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed_s, 1),
        "environment": _lib_version(),
        "library": _manifest(),
        "target": {
            "base_url": base_url,
            "api_key": _mask(api_key),
            "model": model_name,
            "protocol": client_stats.get("protocol"),
            "endpoint": client_stats.get("endpoint"),
        },
        "model_registry": {
            "matched": model.matched,
            "match_note": model.match_note,
            "family": model.family,
            "vendor": model.vendor,
            "tokenizer": model.tokenizer,
            "tier": model.tier,
            "tier_name": model.tier_name,
            "context": model.context,
            "reasoning": model.reasoning,
            "agent": model.agent,
            "capability_baseline": model.capability,
            "tps_baseline": list(model.tps),
            "ttft_baseline": list(model.ttft),
            "knowledge_cutoff": model.cutoff,
        },
        "trust": {
            "trust_percent": trust.trust,
            "base_score": trust.base_score,
            "penalty_total": trust.penalty_total,
            "grade": trust.grade,
            "grade_desc": trust.grade_desc,
            "verdict_confidence": trust.confidence,
            "verdict_confidence_label": trust.confidence_label,
            "tamper_kind": trust.tamper_kind,
            "summary": trust.summary,
            "inferred_actual": trust.guess,
            "dimensions": trust.dims,
        },
        "findings": [
            {
                "level": f.level,
                "code": f.code,
                "title": f.title,
                "detail": f.detail,
                "penalty": f.penalty,
                "evidence": f.evidence,
            }
            for f in trust.findings
        ],
        "probes": [],
        "client_stats": client_stats,
    }
    for r in results:
        payload["probes"].append(
            {
                "key": r.key,
                "title": r.title,
                "weight": r.weight,
                "score": round(r.score, 1),
                "confidence": r.confidence,
                "status": r.status,
                "note": r.note,
                "duration_ms": round(r.duration_ms, 0),
                "metrics": r.metrics,
                "table": {"columns": r.columns, "rows": r.rows},
                "findings": [{"level": f.level, "code": f.code, "title": f.title, "detail": f.detail, "penalty": f.penalty} for f in r.findings],
                "raw": r.raw,
            }
        )
    if extra:
        payload.update(extra)
    return payload


def write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    return path


def to_markdown(payload: Dict[str, Any]) -> str:
    t = payload["trust"]
    tg = payload["target"]
    mr = payload["model_registry"]
    lines: List[str] = []
    lines.append(f"# AI Agent 测试报告 · {tg['model']}")
    lines.append("")
    lines.append(f"- 生成时间：{payload['generated_at']}")
    lines.append(f"- 中转站：`{tg['base_url']}`（密钥 {tg['api_key']}）")
    lines.append(f"- 声称模型：`{tg['model']}` → {mr['vendor']} / {mr['family']}（{mr['match_note']}）")
    lines.append(f"- 协议 / 端点：{tg['protocol']} · `{tg['endpoint']}`")
    lines.append(f"- 测试模式：{payload['tool']['mode']}，耗时 {payload['elapsed_seconds']}s，调用 {payload['client_stats'].get('calls')} 次")
    lines.append("")
    lines.append("## 信任度")
    lines.append("")
    lines.append(f"# {t['trust_percent']}%　{t['grade']}")
    lines.append("")
    lines.append(f"- 基础分（加权维度分）：{t['base_score']}")
    lines.append(f"- 红旗扣分：-{t['penalty_total']}")
    lines.append(f"- 判定置信度：{t['verdict_confidence']}（{t['verdict_confidence_label']}）")
    lines.append(f"- 掺水类型判定：{t['tamper_kind']}")
    lines.append(f"- 结论：{t['summary']}")
    lines.append("")
    if t.get("inferred_actual", {}).get("evidence"):
        lines.append("### 实际模型推断证据链")
        for e in t["inferred_actual"]["evidence"]:
            lines.append(f"- {e}")
        lines.append("")
    lines.append("## 各维度得分")
    lines.append("")
    lines.append("| 维度 | 得分 | 权重 | 置信度 | 扣分 | 状态 |")
    lines.append("|---|---|---|---|---|---|")
    for d in t["dimensions"]:
        lines.append(f"| {d['维度']} | {d['得分']} | {d['权重']} | {d['置信度']} | {d['扣分']} | {d['状态']} |")
    lines.append("")
    lines.append("## 关键发现")
    lines.append("")
    for f in payload["findings"]:
        if f["level"] in ("critical", "warn"):
            tag = "🔴" if f["level"] == "critical" else "🟡"
            pen = f"（-{f['penalty']}）" if f["penalty"] else ""
            lines.append(f"- {tag} **{f['title']}**{pen}：{f['detail']}")
    lines.append("")
    for p in payload["probes"]:
        lines.append(f"## {p['title']}（得分 {p['score']}，置信度 {p['confidence']}）")
        lines.append("")
        if p["note"]:
            lines.append(f"> {p['note']}")
            lines.append("")
        if p["table"]["columns"] and p["table"]["rows"]:
            cols = p["table"]["columns"]
            lines.append("| " + " | ".join(str(c) for c in cols) + " |")
            lines.append("|" + "|".join(["---"] * len(cols)) + "|")
            for row in p["table"]["rows"][:80]:
                lines.append("| " + " | ".join(str(row.get(c, "")).replace("\n", " ")[:60] for c in cols) + " |")
            lines.append("")
        if p["metrics"]:
            lines.append("<details><summary>指标明细</summary>")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(p["metrics"], ensure_ascii=False, indent=2, default=str)[:6000])
            lines.append("```")
            lines.append("")
            lines.append("</details>")
            lines.append("")
    return "\n".join(lines)


def write_markdown(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(payload), encoding="utf-8")
    return path
