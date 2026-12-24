"""性能指纹：TTFT / TPS / 流式形态。速度是判断『是否被换成更小模型』的间接但很难伪造的信号。"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List

from . import Context, ProbeResult, new, timed

KEY = "perf"
TITLE = "性能指纹（TTFT / TPS / 流式形态）"
WEIGHT = 8.0

GEN_PROMPT = "请写一段大约 200 字的说明文，介绍计算机是如何工作的。不要用列表，写成连贯的段落。"
SHORT_PROMPT = "用一句话说明什么是光合作用。"


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model

    runs: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    n = 2 if ctx.mode == "quick" else 3

    for i in range(n):
        ctx.say(f"性能采样 {i + 1}/{n}（流式）")
        r = client.ask(GEN_PROMPT, max_tokens=400, temperature=0.3, stream=True)
        if not r.ok:
            rows.append({"轮次": f"流式{i + 1}", "状态": r.status, "TTFT(ms)": "-", "TPS": "-", "总耗时(ms)": int(r.elapsed_ms), "块数": "-", "首块字符": "-", "格式": r.error[:40]})
            continue
        runs.append(
            {
                "ttft": r.ttft_ms,
                "tps": r.tps,
                "elapsed": r.elapsed_ms,
                "chunks": r.chunk_count,
                "first_chunk_chars": r.first_chunk_chars,
                "text_len": len(r.text or ""),
                "format": r.stream_format,
                "completion_tokens": r.completion_tokens,
            }
        )
        rows.append(
            {
                "轮次": f"流式{i + 1}",
                "状态": r.status,
                "TTFT(ms)": int(r.ttft_ms),
                "TPS": round(r.tps, 1),
                "总耗时(ms)": int(r.elapsed_ms),
                "块数": r.chunk_count,
                "首块字符": r.first_chunk_chars,
                "格式": r.stream_format,
            }
        )

    ctx.say("性能采样（非流式）")
    ns = client.ask(GEN_PROMPT, max_tokens=400, temperature=0.3)
    rows.append({"轮次": "非流式", "状态": ns.status, "TTFT(ms)": "-", "TPS": round(ns.tps, 1), "总耗时(ms)": int(ns.elapsed_ms), "块数": "-", "首块字符": "-", "格式": "json"})
    short_ttfts = []
    for i in range(2):
        r = client.ask(SHORT_PROMPT, max_tokens=80, temperature=0, stream=True)
        if r.ok:
            short_ttfts.append(r.ttft_ms)

    if not runs:
        res.status = "partial"
        res.score = 40.0
        res.confidence = 0.2
        res.add("warn", "PERF_NO_DATA", "拿不到流式性能数据", "可能不支持流式输出。", penalty=4.0)
        res.table(["轮次", "状态", "TTFT(ms)", "TPS", "总耗时(ms)", "块数", "首块字符", "格式"], rows)
        return res

    tps_list = [x["tps"] for x in runs if x["tps"] > 0]
    ttft_list = [x["ttft"] for x in runs if x["ttft"] > 0]
    tps_med = statistics.median(tps_list) if tps_list else 0.0
    ttft_med = statistics.median(ttft_list) if ttft_list else 0.0
    res.metrics["tps_median"] = round(tps_med, 1)
    res.metrics["ttft_median_ms"] = round(ttft_med, 0)
    res.metrics["tps_range_model"] = list(model.tps)
    res.metrics["ttft_range_model"] = list(model.ttft)
    res.metrics["short_ttft_ms"] = [int(x) for x in short_ttfts]
    res.metrics["non_stream_tps"] = round(ns.tps, 1) if ns.ok else None
    res.raw["runs"] = runs

    score = 100.0
    lo, hi = model.tps
    if tps_med > 0:
        if tps_med > hi * 1.5:
            res.add("warn", "TPS_TOO_FAST", "输出速度远超该模型应有水平", f"实测 {tps_med:.0f} tok/s，模型库区间 {lo:.0f}-{hi:.0f}。快得不正常，常见于被换成更小的模型。", penalty=8.0, tps=tps_med)
            score -= 25
        elif tps_med < lo * 0.4:
            res.add("warn", "TPS_TOO_SLOW", "输出速度远低于该模型应有水平", f"实测 {tps_med:.0f} tok/s，模型库区间 {lo:.0f}-{hi:.0f}。可能被限速、排队或跑在低配推理上。", penalty=4.0, tps=tps_med)
            score -= 12
        else:
            res.add("ok", "TPS_PLAUSIBLE", "输出速度在该模型合理区间", f"实测 {tps_med:.0f} tok/s，区间 {lo:.0f}-{hi:.0f}。")

    tlo, thi = model.ttft
    if ttft_med > 0:
        if ttft_med > thi * 2:
            res.add("warn", "TTFT_SLOW", "首字延迟异常高", f"实测 {ttft_med:.0f} ms，模型库区间 {tlo:.0f}-{thi:.0f} ms。可能是共享 key 排队。", penalty=3.0)
            score -= 10
        elif ttft_med < tlo * 0.3:
            res.add("info", "TTFT_FAST", "首字延迟异常低", f"实测 {ttft_med:.0f} ms，可能命中了缓存。")
        if len(ttft_list) >= 2:
            spread = max(ttft_list) / max(min(ttft_list), 1.0)
            res.metrics["ttft_spread"] = round(spread, 2)
            if spread > 5:
                res.add("info", "TTFT_UNSTABLE", "首字延迟波动大", f"最高/最低 = {spread:.1f} 倍，典型的多用户共享 key 排队特征。")

    # 假流式
    fake = [x for x in runs if x["text_len"] > 80 and x["first_chunk_chars"] >= 0.85 * x["text_len"] and x["chunks"] <= 3]
    if fake:
        res.add("warn", "FAKE_STREAM", "疑似假流式输出", f"{len(fake)}/{len(runs)} 次响应的首块就包含了 ≥85% 的内容（块数 ≤3）。上游很可能一次性返回，中转站再切块。", penalty=4.0)
        score -= 10
    formats = {x["format"] for x in runs}
    res.metrics["stream_formats"] = sorted(formats)
    if "anthropic-sse" in formats and client.protocol != "anthropic":
        res.add("warn", "STREAM_FORMAT_LEAK", "流式格式暴露了非 OpenAI 上游", "返回的是 Anthropic 风格事件流（content_block_delta 等），说明后端是 Claude。", penalty=8.0)
        score -= 15

    res.score = max(0.0, score)
    res.confidence = 0.6
    res.table(["轮次", "状态", "TTFT(ms)", "TPS", "总耗时(ms)", "块数", "首块字符", "格式"], rows)
    return res
