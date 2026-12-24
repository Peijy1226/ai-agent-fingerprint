"""参数边界指纹：同一批『非法/边角』参数在不同后端上的接受与报错行为不同，是最低成本的后端签名。"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from ..baseline import load_json
from . import Context, ProbeResult, new, timed

KEY = "params"
TITLE = "参数边界指纹（后端签名）"
WEIGHT = 20.0

OVERRIDES: Dict[str, Dict[str, Any]] = {
    "max_completion_tokens": {"_drop": ["max_tokens"]},
    "stream_options": {"_set": {"stream": True}},
}


def _classify(status: int) -> str:
    if status == 0:
        return "NET"
    if 200 <= status < 300:
        return "OK"
    return "ERR"


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    pm = load_json("param_matrix.json")
    probes = pm.get("probes", [])
    sigs = pm.get("signatures", {})
    err_fps = pm.get("error_fingerprints", [])

    if client.protocol == "gemini":
        res.status = "skipped"
        res.note = "Gemini 原生协议没有 OpenAI 参数面，此维度跳过"
        res.score = 70.0
        res.confidence = 0.0
        return res

    claimed_sig = model.param_sig if model.param_sig in sigs else None
    if client.protocol == "anthropic":
        claimed_sig = "anthropic"

    observed: Dict[str, str] = {}
    err_texts: List[str] = []
    rows: List[Dict[str, Any]] = []
    for p in probes:
        key = p["key"]
        body = client._build_body([{"role": "user", "content": "hi"}], None, {"max_tokens": 1}, False)
        ov = OVERRIDES.get(key, {})
        for k in ov.get("_drop", []):
            body.pop(k, None)
        body.update(ov.get("_set", {}))
        body.update(p["body"])
        r = client.raw_post(client._url(), body, retries=False)
        cls = _classify(r.status)
        observed[key] = cls
        err = ""
        if cls != "OK":
            err = _err_text(r.json) or (r.text or "")[:200]
            if err:
                err_texts.append(err)
        exp = (sigs.get(claimed_sig) or {}).get(key) if claimed_sig else None
        rows.append(
            {
                "参数": key,
                "说明": p["desc"],
                "状态": r.status,
                "判定": cls,
                "期望": exp or "-",
                "一致": "✓" if (exp and exp == cls) else ("✗" if exp else "-"),
                "错误摘要": err[:90],
            }
        )
        ctx.say(f"参数边界 {key} → {cls}({r.status})")

    res.raw["observed"] = observed
    res.raw["error_texts"] = err_texts[:40]

    # 与各家族签名比对
    scores: Dict[str, float] = {}
    comparable: Dict[str, int] = {}
    for name, sig in sigs.items():
        hit = 0
        total = 0
        for k, exp in sig.items():
            if exp is None or k not in observed or observed[k] == "NET":
                continue
            total += 1
            if observed[k] == exp:
                hit += 1
        if total:
            scores[name] = hit / total
            comparable[name] = total
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    res.metrics["signature_scores"] = {k: round(v * 100, 1) for k, v in ranked}
    res.metrics["signature_comparable"] = comparable
    best_sig, best_ratio = ranked[0] if ranked else ("unknown", 0.0)
    res.metrics["best_signature"] = best_sig
    res.metrics["best_match"] = round(best_ratio * 100, 1)
    res.metrics["claimed_signature"] = claimed_sig or "unknown"
    res.metrics["claimed_match"] = round(scores.get(claimed_sig, 0.0) * 100, 1) if claimed_sig else None

    n_ok = sum(1 for v in observed.values() if v == "OK")
    n_err = sum(1 for v in observed.values() if v == "ERR")
    permissive = n_err == 0 and n_ok >= len(probes) - 2
    res.metrics["ok_count"] = n_ok
    res.metrics["err_count"] = n_err
    res.metrics["permissive_gateway"] = permissive

    # 错误文本里的厂商/中转程序线索
    vendor_hits: Dict[str, int] = {}
    for txt in err_texts:
        for fp in err_fps:
            if re.search(fp["regex"], txt, re.I):
                vendor_hits[fp["vendor"]] = vendor_hits.get(fp["vendor"], 0) + fp.get("weight", 1)
    res.metrics["error_vendor_hits"] = vendor_hits
    relay_hits = {k: v for k, v in vendor_hits.items() if k.startswith("relay")}
    upstream_hits = {k: v for k, v in vendor_hits.items() if not k.startswith("relay")}

    if relay_hits:
        res.add("warn", "RELAY_ERROR_FINGERPRINT", "错误信息暴露了中转程序", f"命中 {', '.join(relay_hits)}（权重和 {sum(relay_hits.values())}）。", vendors=relay_hits)
    if upstream_hits:
        top = sorted(upstream_hits.items(), key=lambda x: -x[1])
        res.add("info", "UPSTREAM_ERROR_FINGERPRINT", "错误信息暴露了上游厂商线索", "命中：" + "、".join(f"{k}({v})" for k, v in top[:5]), vendors=upstream_hits)
        claimed_vendor_key = {"openai": "openai", "anthropic": "anthropic", "google": "gemini", "minimax": "minimax"}.get(model.family)
        conflicting = [k for k, v in top if v >= 3 and k != claimed_vendor_key and k in ("openai", "anthropic", "gemini", "minimax", "vllm", "sglang", "azure", "bedrock", "vertex")]
        if conflicting and claimed_vendor_key:
            res.add("critical", "ERROR_VENDOR_CONFLICT", "错误信息指向另一个上游", f"声称 {model.vendor}，但错误文本命中 {', '.join(conflicting)}。这是跨厂换模型的强证据。", penalty=14.0, vendors=conflicting)

    # 判定
    if permissive:
        res.add("info", "PERMISSIVE_GATEWAY", "网关吞掉了所有非法参数", "所有探测都被接受，说明中转站自己在做参数校验/剥离，无法用参数边界判断后端。此维度置信度下调。")
        if claimed_sig == "openai":
            res.add(
                "warn",
                "PERMISSIVE_WITH_OPENAI_CLAIM",
                "声称 OpenAI 官方模型，但非法参数全部被接受",
                "OpenAI 官方会对 temperature>2、top_k、min_p、未知参数等直接报错。全部被接受说明请求没有原样到达 OpenAI，常见于自建推理后端或做了参数改写的网关。",
                penalty=5.0,
            )
    if claimed_sig:
        m = scores.get(claimed_sig, 0.0)
        if not permissive and best_sig != claimed_sig and (best_ratio - m) >= 0.2:
            res.add(
                "critical",
                "PARAM_SIG_MISMATCH",
                "参数边界指纹与声称后端不符",
                f"与 {claimed_sig} 签名吻合 {m * 100:.0f}%，与 {best_sig} 吻合 {best_ratio * 100:.0f}%。",
                penalty=18.0,
                claimed=claimed_sig,
                best=best_sig,
            )
        self_hosted_markers = [k for k in ("top_k", "min_p", "rep_penalty") if observed.get(k) == "OK"]
        if best_sig == "anthropic":
            self_hosted_markers = [k for k in self_hosted_markers if k != "top_k"]
        if claimed_sig == "openai" and self_hosted_markers and not permissive:
            res.add(
                "critical",
                "SELF_HOSTED_PARAMS",
                "接受了自建推理框架的专属参数",
                f"{', '.join(self_hosted_markers)} 被接受。OpenAI 官方会拒绝这些参数，典型于 vLLM / SGLang 自建后端。",
                penalty=16.0,
                params=self_hosted_markers,
            )
        if observed.get("unknown_param") == "OK" and not permissive:
            res.add("warn", "UNKNOWN_PARAM_IGNORED", "未知参数被静默忽略", "官方后端会对未知参数报错；忽略未知参数是宽松网关或自建框架的典型行为。", penalty=5.0)
        if claimed_sig == "anthropic" and observed.get("temp_high") == "OK":
            res.add("warn", "TEMP_RANGE_WIDE", "temperature 允许超过 1", "Anthropic 原生上限是 1，说明请求没有原样到达 Claude。", penalty=6.0)
        res.score = round(m * 100, 1)
    else:
        res.score = 70.0
        res.add("info", "NO_CLAIMED_SIG", "模型库没有该模型的参数签名", "只做观测，不参与扣分。")

    res.confidence = 0.35 if permissive else (0.7 if claimed_sig else 0.3)
    if client.protocol == "anthropic":
        res.confidence = max(res.confidence, 0.75)
    res.table(["参数", "说明", "状态", "判定", "期望", "一致", "错误摘要"], rows)
    return res


def _err_text(data: Any) -> str:
    import json

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)[:300]
        if isinstance(err, str):
            return err[:300]
        for k in ("message", "detail", "msg"):
            if data.get(k):
                return str(data[k])[:300]
        base = data.get("base_resp")
        if isinstance(base, dict):
            return f"base_resp {base.get('status_code')}: {base.get('status_msg')}"[:300]
        return json.dumps(data, ensure_ascii=False)[:300]
    if isinstance(data, str):
        return data[:300]
    return ""
