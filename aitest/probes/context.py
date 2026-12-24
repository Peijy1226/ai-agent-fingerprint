"""上下文窗口实测（deep 模式）：针尖测试，抓『标 200k 实际 8k』。"""
from __future__ import annotations

import random
from typing import Any, Dict, List

from ..baseline import tiktoken_count
from . import Context, ProbeResult, new, timed

KEY = "context"
TITLE = "上下文窗口实测（针尖检索）"
WEIGHT = 5.0

FILLER = (
    "这是一段用于测试上下文窗口的中性填充文本。它不包含任何需要记忆的指令，"
    "只是不断重复以把提示词撑到指定长度。The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs. 今天的天气和昨天一样，街道上人来人往，"
    "没有任何特别的事情发生。服务器日志里只有一些常规的启动信息。"
)

SIZES = [8000, 32000, 64000, 128000]


def _build(target_tokens: int, needle: str, depth: float) -> str:
    unit = FILLER
    unit_tokens = tiktoken_count("o200k_base", unit) or max(1, len(unit) // 3)
    reps = max(1, target_tokens // unit_tokens)
    parts = [unit] * reps
    cut = max(0, min(len(parts), int(len(parts) * depth)))
    parts.insert(cut, f"\n【暗号：{needle}】\n")
    return "".join(parts)


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    if ctx.mode != "deep" and not ctx.flags.get("context"):
        res.status = "skipped"
        res.note = "仅 deep 模式或 --context 时执行（费用较高）"
        res.score = 70.0
        res.confidence = 0.0
        return res

    cap = int(ctx.flags.get("max_context_tokens") or 128000)
    sizes = [s for s in SIZES if s <= min(model.context, cap)]
    if not sizes:
        res.status = "skipped"
        res.note = f"模型声称上下文 {model.context}，无可测档位"
        res.score = 70.0
        res.confidence = 0.0
        return res

    rng = random.Random(ctx.seed)
    rows: List[Dict[str, Any]] = []
    ok_sizes: List[int] = []
    for size in sizes:
        size_hits = 0
        size_trials = 0
        for depth in (0.1, 0.5, 0.9):
            needle = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
            ctx.say(f"上下文测试 {size} tokens · 深度 {int(depth * 100)}%")
            body = _build(size, needle, depth)
            prompt = f"下面是一段很长的文本，请在其中找出唯一出现的暗号，只回答暗号本身，不要解释。\n\n{body}\n\n暗号是什么？"
            r = client.ask(prompt, max_tokens=40, temperature=0)
            hit = needle in (r.text or "")
            size_trials += 1
            if hit:
                size_hits += 1
            rows.append({"目标tokens": size, "深度": f"{int(depth * 100)}%", "状态": r.status, "命中": "✓" if hit else "✗", "回答": (r.text or r.error or "")[:50].replace("\n", " ")})
            if not r.ok:
                res.add("warn", "CONTEXT_ERROR", f"{size} tokens 请求失败", f"状态 {r.status}：{r.error[:140]}", penalty=6.0)
        if size_hits == size_trials and size_trials:
            ok_sizes.append(size)

    max_ok = max(ok_sizes) if ok_sizes else 0
    res.metrics["sizes_tested"] = sizes
    res.metrics["sizes_passed"] = ok_sizes
    res.metrics["max_passed_tokens"] = max_ok
    res.metrics["claimed_context"] = model.context

    if max_ok and max_ok < min(sizes[-1], model.context):
        res.add("critical", "CONTEXT_TRUNCATED", "上下文窗口被截断", f"声称 {model.context}，但 {sizes[-1]} tokens 时已无法检索到针尖，最大可用约 {max_ok}。", penalty=12.0, max_ok=max_ok)
        res.score = max(0.0, 100.0 - (1 - max_ok / sizes[-1]) * 100)
    elif not max_ok:
        res.add("critical", "CONTEXT_FAIL", "上下文检索全部失败", "最小的测试档位也无法取回针尖，可能上下文被严重截断或长文本处理异常。", penalty=12.0)
        res.score = 0.0
    else:
        res.add("ok", "CONTEXT_OK", "上下文窗口与声称一致", f"最大通过档位 {max_ok} tokens。")
        res.score = 100.0

    res.confidence = 0.7
    res.table(["目标tokens", "深度", "状态", "命中", "回答"], rows)
    return res
