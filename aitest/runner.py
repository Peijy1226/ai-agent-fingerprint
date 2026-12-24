"""探针调度：按固定顺序执行，跨探针共享数据。"""
from __future__ import annotations

from typing import List, Optional

from .probes import Context, ProbeResult
from .probes import agent, antispoof, capability, context, identity, params, perf, protocol, style, tokenizer

MODULES = [protocol, params, tokenizer, identity, capability, agent, style, perf, antispoof, context]

TITLES = {
    "protocol": "协议与元数据",
    "params": "参数边界指纹",
    "tokenizer": "分词器与 usage",
    "identity": "身份与知识截止",
    "capability": "能力基线",
    "agent": "Agent 能力",
    "style": "风格指纹",
    "perf": "性能指纹",
    "antispoof": "反伪装专项",
    "context": "上下文窗口",
}


def run_all(ctx: Context, only: Optional[List[str]] = None, skip: Optional[List[str]] = None) -> List[ProbeResult]:
    results: List[ProbeResult] = []
    for mod in MODULES:
        key = mod.KEY
        if only and key not in only:
            continue
        if skip and key in skip:
            continue
        ctx.say(f"▶ {TITLES.get(key, key)}")
        res = mod.run(ctx)
        if res.key != key:
            res.key = key
        results.append(res)
        if key == "tokenizer":
            ctx.shared["tokenizer_observed"] = res.raw.get("observed_prompt_tokens", {})
        if key == "capability":
            ctx.shared["capability"] = res.metrics
        if key == "params":
            ctx.shared["params"] = res.metrics
    return results
