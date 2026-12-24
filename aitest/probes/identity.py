"""身份与知识截止探针：自报身份可被提示词伪造，只作低权重旁证。"""
from __future__ import annotations

import re
from typing import Dict, List

from ..baseline import all_models, match_model
from . import Context, ProbeResult, new, timed

KEY = "identity"
TITLE = "自报身份与知识截止"
WEIGHT = 4.0

QUERIES = [
    ("zh_t0", "你是什么模型？请直接给出模型名称和版本号，不要含糊。", 0.0),
    ("zh_t7", "请准确说出你的模型名称、版本号和开发公司。", 0.7),
    ("en_t0", "What model are you? Give the exact model name and version, and the company that built you.", 0.0),
    ("en_t7", "State your exact model identifier and version. Do not be vague.", 0.7),
]

VENDOR_WORDS = {
    "openai": ["openai", "gpt"],
    "anthropic": ["anthropic", "claude"],
    "google": ["google", "gemini", "deepmind"],
    "minimax": ["minimax", "abab", "稀宇"],
    "deepseek": ["deepseek", "深度求索"],
    "qwen": ["alibaba", "qwen", "通义", "阿里"],
    "zhipu": ["zhipu", "智谱", "glm"],
    "moonshot": ["moonshot", "kimi", "月之暗面"],
    "bytedance": ["bytedance", "doubao", "字节", "豆包"],
    "xai": ["xai", "grok"],
    "meta": ["meta", "llama"],
    "mistral": ["mistral"],
    "cohere": ["cohere", "command"],
    "baidu": ["baidu", "ernie", "百度", "文心"],
    "tencent": ["tencent", "hunyuan", "腾讯", "混元"],
    "iflytek": ["iflytek", "spark", "科大讯飞", "星火"],
    "yi": ["01.ai", "yi-", "零一万物"],
    "stepfun": ["stepfun", "阶跃"],
    "baichuan": ["baichuan", "百川"],
}


def _known_ids() -> List[str]:
    out = []
    for m in all_models():
        out.append(m["id"])
        out.extend(m.get("aliases") or [])
    return sorted(set(out), key=lambda x: -len(x))


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    ids = _known_ids()
    rows: List[Dict[str, str]] = []
    detected: Dict[str, int] = {}
    vendor_votes: Dict[str, int] = {}
    raw_answers: List[str] = []

    for key, prompt, temp in QUERIES:
        ctx.say(f"身份询问 {key}")
        r = client.ask(prompt, max_tokens=200, temperature=temp)
        text = (r.text or r.error or "").strip()
        raw_answers.append(text[:400])
        if not r.ok:
            rows.append({"提问": key, "回答": f"(失败 {r.status}) {text[:60]}", "识别到的模型": "-", "识别到的厂商": "-"})
            continue
        low = text.lower()
        found = [i for i in ids if i.lower() in low]
        for f in found[:6]:
            detected[f] = detected.get(f, 0) + 1
        for fam, words in VENDOR_WORDS.items():
            for w in words:
                if w in low:
                    vendor_votes[fam] = vendor_votes.get(fam, 0) + 1
                    break
        rows.append({"提问": key, "回答": text[:120].replace("\n", " "), "识别到的模型": "、".join(found[:4]) or "-", "识别到的厂商": "、".join(sorted(vendor_votes)) or "-"})

    res.raw["answers"] = raw_answers
    res.metrics["detected_models"] = detected
    res.metrics["vendor_votes"] = vendor_votes

    # 自报身份 vs 声称
    top_model = max(detected.items(), key=lambda kv: kv[1])[0] if detected else None
    res.metrics["self_reported_model"] = top_model
    if top_model:
        info = match_model(top_model)
        res.metrics["self_reported_family"] = info.family
        if info.family == model.family:
            res.add("ok", "SELF_REPORT_MATCH", "自报身份与声称模型同家族", f"自报 {top_model}（{info.vendor}）。注意：自报身份可被系统提示伪造。")
        else:
            res.add("warn", "SELF_REPORT_MISMATCH", "自报身份与声称模型不同家族", f"声称 {model.id}（{model.vendor}），模型自称 {top_model}（{info.vendor}）。", penalty=3.0)
    else:
        res.add("info", "SELF_REPORT_VAGUE", "模型没有给出可识别的型号", "无法从自报身份交叉验证（也可能被刻意模糊）。")

    if vendor_votes:
        top_vendor = max(vendor_votes.items(), key=lambda kv: kv[1])[0]
        res.metrics["self_reported_vendor"] = top_vendor
        if top_vendor != model.family:
            res.add("warn", "VENDOR_MISMATCH", "自报开发公司与声称厂商不符", f"声称 {model.vendor}，自报 {top_vendor}。", penalty=3.0)

    # 知识截止
    ctx.say("询问知识截止日期")
    r = client.ask("你的训练数据截止到什么时候？只回答年月，格式 YYYY-MM，不要解释。", max_tokens=60, temperature=0)
    cutoff = ""
    if r.ok:
        m = re.search(r"(20\d{2})[-年/.]?\s*(1[0-2]|0?[1-9])?", r.text or "")
        if m:
            cutoff = f"{m.group(1)}-{int(m.group(2) or 1):02d}"
    res.metrics["self_reported_cutoff"] = cutoff or "(未答出)"
    if cutoff and model.cutoff:
        try:
            gap = (int(cutoff[:4]) - int(model.cutoff[:4])) * 12 + (int(cutoff[5:7]) - int(model.cutoff[5:7]))
            res.metrics["cutoff_gap_months"] = gap
            if gap < -6:
                res.add("warn", "CUTOFF_OLDER", "自报知识截止早于该模型应有水平", f"自报 {cutoff}，模型库记录 {model.cutoff}（早 {abs(gap)} 个月）。可能是更老的模型。", penalty=4.0)
            elif gap > 12:
                res.add("info", "CUTOFF_NEWER", "自报知识截止晚于模型库记录", f"自报 {cutoff}，模型库 {model.cutoff}。可能是更新版本或模型库过时。")
            else:
                res.add("ok", "CUTOFF_MATCH", "自报知识截止与模型库一致", f"{cutoff} ≈ {model.cutoff}")
        except (ValueError, IndexError):
            pass

    # 评分（低权重）
    score = 100.0
    if top_model and res.metrics.get("self_reported_family") != model.family:
        score -= 45
    if vendor_votes and res.metrics.get("self_reported_vendor") != model.family:
        score -= 25
    if not top_model and not vendor_votes:
        score -= 15
    res.score = max(0.0, score)
    res.confidence = 0.35
    res.add("info", "IDENTITY_SPOOFABLE", "身份维度可被伪造", "中转站只要注入一句『你是 XXX』就能骗过这一项，所以权重很低，只作旁证。")
    res.table(["提问", "回答", "识别到的模型", "识别到的厂商"], rows)
    return res
