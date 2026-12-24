"""分词器指纹 + usage 计数审计：最便宜也最难伪造的判据。"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

from ..baseline import (
    TIKTOKEN_NAMES,
    approx_tokens,
    expected_prompt_tokens,
    load_json,
    tiktoken_available,
    tiktoken_count,
)
from . import Context, ProbeResult, new, timed

KEY = "tokenizer"
TITLE = "分词器指纹与 usage 审计"
WEIGHT = 18.0


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    tk = load_json("tokenizer.json")
    probes = tk.get("probes", [])

    if not tiktoken_available():
        res.add("warn", "NO_TIKTOKEN", "tiktoken 不可用", "无法精确计算 OpenAI 系分词期望，分词器维度降级为粗判。")

    observed: Dict[str, int] = {}
    texts: Dict[str, str] = {}
    rows: List[Dict[str, Any]] = []
    usage_missing = 0

    for p in probes:
        text = p["text"] if p["id"] != "empty" else " "
        texts[p["id"]] = text
        ctx.say(f"分词器探针 {p['id']}（{len(text)} 字符）")
        r = client.ask(text, max_tokens=1, temperature=0)
        if not r.ok:
            res.add("warn", "TOKEN_PROBE_FAIL", f"分词探针 {p['id']} 失败", f"状态 {r.status}：{r.error[:160]}")
            continue
        if not r.usage or not r.prompt_tokens:
            usage_missing += 1
            continue
        observed[p["id"]] = r.prompt_tokens

    res.metrics["probes_total"] = len(probes)
    res.metrics["probes_ok"] = len(observed)
    res.metrics["usage_missing"] = usage_missing

    if len(observed) < 4:
        res.status = "partial"
        res.score = 40.0
        res.confidence = 0.2
        res.add("warn", "USAGE_UNAVAILABLE", "拿不到可用的 usage 计数", f"{len(observed)}/{len(probes)} 个探针返回了 prompt_tokens。分词器指纹无法成立。", penalty=8.0)
        res.table(["探针", "说明", "字符数", "实测 prompt_tokens"], [{"探针": k, "说明": "", "字符数": len(texts.get(k, "")), "实测 prompt_tokens": v} for k, v in observed.items()])
        return res

    # 各分词器期望值
    exps: Dict[str, Dict[str, int]] = {}
    exact_flags: Dict[str, bool] = {}
    for name in TIKTOKEN_NAMES:
        d: Dict[str, int] = {}
        ok = True
        for pid in observed:
            val, exact = expected_prompt_tokens(name, [{"role": "user", "content": texts[pid]}])
            if val is None:
                ok = False
                break
            d[pid] = val
        if ok:
            exps[name] = d
            exact_flags[name] = True
    approx_keys = ["anthropic", "gemini", "minimax", "deepseek", "qwen", "glm", "kimi", "llama", "grok", "mistral"]
    for key in approx_keys:
        d = {}
        for pid in observed:
            val, _ = expected_prompt_tokens(key + "_approx", [{"role": "user", "content": texts[pid]}])
            d[pid] = val or 0
        exps[key + "_approx"] = d
        exact_flags[key + "_approx"] = False

    claimed_tk = model.tokenizer
    fit: Dict[str, Dict[str, float]] = {}
    for name, d in exps.items():
        diffs = [observed[pid] - d[pid] for pid in observed]
        med = statistics.median(diffs)
        mad = statistics.median([abs(x - med) for x in diffs])
        dev = sum(abs(x - med) for x in diffs) / max(1, len(diffs))
        fit[name] = {"median_offset": med, "mad": mad, "dev": dev, "exact": exact_flags[name]}

    exact_fits = {k: v for k, v in fit.items() if v["exact"]}
    best_exact = min(exact_fits.items(), key=lambda kv: kv[1]["dev"]) if exact_fits else (None, None)
    approx_fits = {k: v for k, v in fit.items() if not v["exact"]}
    best_approx = min(approx_fits.items(), key=lambda kv: kv[1]["dev"]) if approx_fits else (None, None)

    res.metrics["fit"] = {k: {"median_offset": round(v["median_offset"], 1), "dev": round(v["dev"], 2)} for k, v in fit.items()}
    res.metrics["best_exact"] = best_exact[0]
    res.metrics["best_exact_dev"] = round(best_exact[1]["dev"], 2) if best_exact[1] else None
    res.metrics["best_exact_mad"] = round(best_exact[1]["mad"], 2) if best_exact[1] else None
    res.metrics["best_exact_offset"] = round(best_exact[1]["median_offset"], 1) if best_exact[1] else None
    res.metrics["best_approx"] = best_approx[0]
    res.metrics["claimed_tokenizer"] = claimed_tk

    # 表格
    for pid in observed:
        row = {
            "探针": pid,
            "字符数": len(texts[pid]),
            "实测": observed[pid],
        }
        for name in ("cl100k_base", "o200k_base", "p50k_base"):
            if name in exps:
                row[name] = exps[name][pid]
        ck = claimed_tk if claimed_tk in exps else None
        row["声称期望"] = exps[ck][pid] if ck else "-"
        row["差值"] = (observed[pid] - exps[ck][pid]) if ck else "-"
        rows.append(row)
    res.table(["探针", "字符数", "实测", "cl100k_base", "o200k_base", "p50k_base", "声称期望", "差值"], rows)

    # 偏移量（隐藏系统提示 / 包装开销）
    ref_name = best_exact[0] if (best_exact[0] and best_exact[1] and best_exact[1]["dev"] <= 2.0) else (claimed_tk if claimed_tk in exps else None)
    offset = None
    if ref_name:
        offset = fit[ref_name]["median_offset"]
        res.metrics["reference_tokenizer"] = ref_name
        res.metrics["offset_tokens"] = round(offset, 1)
        res.metrics["offset_dev"] = round(fit[ref_name]["dev"], 2)
        if offset >= 8 and fit[ref_name]["dev"] <= 2.5:
            res.add(
                "warn",
                "HIDDEN_SYSTEM_PROMPT",
                "疑似被注入了隐藏系统提示",
                f"所有请求的 prompt_tokens 都比纯内容多出约 {offset:.0f} 个 token（平均波动 ±{fit[ref_name]['dev']:.1f}）。常见于中转站注入身份/语气提示词。",
                penalty=8.0,
                offset=offset,
            )
        elif offset >= 3:
            res.add("info", "WRAPPER_OVERHEAD", "存在固定包装开销", f"prompt_tokens 恒定多出约 {offset:.0f} 个 token，属于正常的网关开销。")
        elif offset <= -3:
            res.add("warn", "USAGE_UNDERCOUNT", "prompt_tokens 比实际内容还少", f"少 {abs(offset):.0f} 个 token，说明中转站没有把完整请求转发给上游，或 usage 是估算的。", penalty=10.0)

    # 斜率校验（usage 是否真按分词器算）
    if all(k in observed for k in ("scale1", "scale2", "scale4")) and ref_name:
        exp_d = exps[ref_name]["scale4"] - exps[ref_name]["scale1"]
        obs_d = observed["scale4"] - observed["scale1"]
        if exp_d > 0:
            ratio = obs_d / exp_d
            res.metrics["slope_ratio"] = round(ratio, 3)
            if abs(ratio - 1) > 0.15:
                res.add("warn", "SLOPE_MISMATCH", "token 增长斜率与分词器不符", f"内容长度 ×4 时，实测增长是期望的 {ratio:.2f} 倍。usage 可能是按字符估算的。", penalty=10.0, ratio=ratio)

    # 字符比例恒定 → 估算造假
    ratios = [observed[pid] / max(len(texts[pid]), 1) for pid in observed if len(texts[pid]) >= 40]
    if len(ratios) >= 4:
        mean = statistics.mean(ratios)
        cv = (statistics.pstdev(ratios) / mean) if mean else 0.0
        res.metrics["char_ratio_mean"] = round(mean, 4)
        res.metrics["char_ratio_cv"] = round(cv, 4)
        if cv < 0.03:
            res.add("critical", "USAGE_FABRICATED", "usage 高度疑似按字符数估算", f"不同类型文本的 tokens/字符 比值几乎恒定（变异系数 {cv:.3f}）。真实分词器对中英文、代码的比例差异很大。", penalty=14.0, cv=cv, mean=mean)

    # 严格线性拟合：obs ≈ slope*字符数 + 常数
    pts = [(len(texts[pid]), observed[pid]) for pid in observed if len(texts[pid]) >= 40]
    if len(pts) >= 5:
        n = len(pts)
        sx = sum(x for x, _ in pts)
        sy = sum(y for _, y in pts)
        sxx = sum(x * x for x, _ in pts)
        sxy = sum(x * y for x, y in pts)
        denom = n * sxx - sx * sx
        if denom:
            slope = (n * sxy - sx * sy) / denom
            intercept = (sy - slope * sx) / n
            resid = max(abs(y - (slope * x + intercept)) for x, y in pts)
            res.metrics["usage_linear_fit"] = {"slope": round(slope, 4), "intercept": round(intercept, 1), "max_residual": round(resid, 2)}
            if resid <= 2.0 and not any(f.code == "USAGE_FABRICATED" for f in res.findings):
                res.add(
                    "critical",
                    "USAGE_FABRICATED",
                    "usage 与字符数严格线性，疑似按字符估算",
                    f"拟合 prompt_tokens ≈ {slope:.3f}×字符数 + {intercept:.0f}，最大残差仅 {resid:.1f} token。真实分词器对中英文、代码、符号的切分效率差异很大，不可能这么整齐。",
                    penalty=14.0,
                    slope=round(slope, 4),
                    intercept=round(intercept, 1),
                    residual=round(resid, 2),
                )

    # 判定
    critical = False
    if claimed_tk in TIKTOKEN_NAMES:
        if best_exact[0] and best_exact[1]["dev"] <= 1.5:
            if best_exact[0] == claimed_tk:
                res.add("ok", "TOKENIZER_MATCH", "分词器与声称模型一致", f"与 {claimed_tk} 完全吻合（固定偏移 {best_exact[1]['median_offset']:.0f}，平均波动 {best_exact[1]['dev']:.2f}）。")
                res.score = 100.0 - min(20.0, abs(best_exact[1]["median_offset"]) * 0.5)
            else:
                critical = True
                res.add(
                    "critical",
                    "TOKENIZER_MISMATCH",
                    "分词器与声称模型不符",
                    f"声称 {claimed_tk}，但实测最吻合 {best_exact[0]}（平均波动 {best_exact[1]['dev']:.2f}）。分词器无法通过提示词伪造，这是换模型的强证据。",
                    penalty=22.0,
                    claimed=claimed_tk,
                    actual=best_exact[0],
                )
                res.score = 15.0
        else:
            critical = True
            worst = best_exact[1]["dev"] if best_exact[1] else float("nan")
            res.add(
                "critical",
                "TOKENIZER_NO_MATCH",
                "分词特征对不上任何 OpenAI 分词器",
                f"声称 {claimed_tk}，但与 cl100k/o200k/p50k 的吻合度都很差（最好的平均偏差 {worst:.1f} token）。说明后端不是 OpenAI 系模型。",
                penalty=20.0,
                claimed=claimed_tk,
            )
            res.score = 20.0
    else:
        # 声称非 OpenAI
        if best_exact[0] and best_exact[1]["dev"] <= 1.5 and abs(best_exact[1]["median_offset"]) <= 6:
            critical = True
            res.add(
                "critical",
                "TOKENIZER_IS_OPENAI",
                "声称非 OpenAI 模型，但分词器是 OpenAI 系",
                f"实测与 {best_exact[0]} 精确吻合（平均偏差 {best_exact[1]['dev']:.2f} token）。声称的是 {model.vendor} 模型。",
                penalty=20.0,
                actual=best_exact[0],
            )
            res.score = 20.0
        else:
            claimed_fit = fit.get(claimed_tk)
            if claimed_fit:
                rel = abs(claimed_fit["median_offset"]) / max(1.0, statistics.median(list(exps[claimed_tk].values())))
                res.metrics["claimed_rel_error"] = round(rel, 3)
                if rel <= 0.25:
                    res.add("ok", "TOKENIZER_PLAUSIBLE", "分词特征与声称家族大体相符", f"与 {claimed_tk} 估算值偏差 {rel * 100:.0f}%（估算本身有 ±25% 误差）。")
                    res.score = 82.0
                else:
                    res.add("warn", "TOKENIZER_ODD", "分词特征与声称家族偏差较大", f"与 {claimed_tk} 估算值偏差 {rel * 100:.0f}%。可能是别的家族，或中转站改写了 usage。", penalty=6.0)
                    res.score = 55.0
            else:
                res.score = 65.0
                res.add("info", "TOKENIZER_UNKNOWN", "模型库没有该模型的分词器信息", "只做观测。")

    # completion_tokens 审计
    ctx.say("审计 completion_tokens")
    r = client.ask("只回答两个字符：42", max_tokens=16, temperature=0)
    if r.ok and r.usage and r.completion_tokens:
        text = (r.text or "").strip()
        est = tiktoken_count("o200k_base", text) or tiktoken_count("cl100k_base", text) or max(1, len(text) // 3)
        reasoning_toks = 0
        det = r.usage.get("completion_tokens_details")
        if isinstance(det, dict):
            reasoning_toks = int(det.get("reasoning_tokens") or 0)
        eff = r.completion_tokens - reasoning_toks
        res.metrics["completion_audit"] = {"text": text[:40], "reported": r.completion_tokens, "reasoning": reasoning_toks, "estimated": est}
        if eff > 0 and est > 0:
            ratio = eff / est
            if not (0.5 <= ratio <= 2.0) and abs(eff - est) > 3:
                res.add("warn", "COMPLETION_MISMATCH", "completion_tokens 与实际输出长度不符", f"上报 {eff}（已扣推理 {reasoning_toks}），本地估算 {est}。usage 计数可疑。", penalty=6.0, ratio=round(ratio, 2))
    elif r.ok and not r.usage:
        res.add("info", "NO_COMPLETION_USAGE", "该次响应没有 usage", "无法审计输出 token 数。")

    res.confidence = 0.85 if (claimed_tk in TIKTOKEN_NAMES and not critical) else (0.75 if critical else 0.4)
    res.raw["observed_prompt_tokens"] = observed
    res.raw["expected"] = {k: v for k, v in exps.items()}
    return res
