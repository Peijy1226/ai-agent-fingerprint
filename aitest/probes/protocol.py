"""协议与元数据探针：端点、模型列表、响应 ID/回显/指纹字段、响应头、视觉支持。"""
from __future__ import annotations

import base64
import re
import struct
import zlib
from typing import Any, Dict, List

from ..baseline import load_json, match_model
from . import Context, ProbeResult, new, timed

KEY = "protocol"
TITLE = "协议与元数据指纹"
WEIGHT = 8.0

ID_PATTERNS = [
    ("openai", re.compile(r"^chatcmpl-[A-Za-z0-9]{20,}$")),
    ("openai-legacy", re.compile(r"^chatcmpl-")),
    ("anthropic", re.compile(r"^msg_[A-Za-z0-9]{16,}$")),
    ("anthropic-legacy", re.compile(r"^msg_")),
    ("gemini", re.compile(r"^(resp_|gemini-)")),
    ("azure", re.compile(r"^chatcmpl-[0-9a-f-]{36}$")),
    ("minimax", re.compile(r"^\d{6,}$")),
    ("generic-uuid", re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")),
]


def make_png(rgb=(220, 30, 30), size=8) -> str:
    """生成纯色小 PNG 的 data URL（不依赖 PIL）。"""
    raw = b""
    for _ in range(size):
        raw += b"\x00" + bytes(rgb) * size

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def classify_id(resp_id: str) -> str:
    if not resp_id:
        return "missing"
    for name, pat in ID_PATTERNS:
        if pat.match(resp_id):
            return name
    return "custom"


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    pm = load_json("param_matrix.json")

    # 1) 协议探测
    det = ctx.shared.get("protocol_detect")
    if not det:
        det = client.detect_protocol()
        ctx.shared["protocol_detect"] = det
    res.metrics["protocol"] = det.get("protocol")
    res.metrics["endpoint"] = det.get("endpoint")
    res.raw["protocol_detect"] = det
    if det.get("note"):
        res.note = det["note"]
    if det.get("protocol") != "openai":
        res.add("info", "PROTO_NATIVE", f"使用 {det.get('protocol')} 原生协议", "参数边界与分词器判据会按该协议调整。")

    # 2) 模型列表
    lm = client.list_models()
    listed: List[str] = []
    if lm.ok and isinstance(lm.json, dict):
        data = lm.json.get("data")
        if isinstance(data, list):
            listed = [str(m.get("id")) for m in data if isinstance(m, dict) and m.get("id")]
        elif isinstance(lm.json.get("models"), list):
            listed = [str(m.get("id") or m.get("name")) for m in lm.json["models"] if isinstance(m, dict)]
    res.metrics["models_listed"] = len(listed)
    res.metrics["models_endpoint_status"] = lm.status
    res.raw["models_list_sample"] = listed[:60]
    if listed:
        low = [x.lower() for x in listed]
        res.metrics["model_in_list"] = client.model.lower() in low
        if client.model.lower() not in low:
            res.add("warn", "MODEL_NOT_LISTED", "模型列表里没有你要测的模型", f"/models 返回 {len(listed)} 个模型，但不含 {client.model}。可能按模型名做了映射。", penalty=3.0, listed_sample=listed[:20])
    else:
        res.add("info", "NO_MODEL_LIST", "拿不到模型列表", f"/models 状态 {lm.status}，部分中转站不开放该端点。")

    # 3) 元数据采样
    r = client.ask("回答一个字：好", max_tokens=8, temperature=0)
    res.metrics["sample_status"] = r.status
    res.metrics["resp_id"] = r.resp_id
    res.metrics["id_kind"] = classify_id(r.resp_id)
    res.metrics["model_echo"] = r.model_echo
    res.metrics["system_fingerprint"] = r.system_fingerprint or "(无)"
    res.metrics["finish_reason"] = r.finish_reason
    res.metrics["usage_present"] = bool(r.usage)
    res.metrics["headers"] = {k: v for k, v in list(r.headers.items())[:40]}
    res.raw["sample_response"] = _trim(r.raw)
    res.raw["sample_headers"] = r.headers

    if not r.ok:
        res.status = "error"
        res.add("critical", "SAMPLE_FAIL", "基础对话请求失败", f"状态 {r.status}：{r.error[:300]}", penalty=30.0, error=r.error[:500])
        res.score = 0.0
        res.confidence = 0.9
        return res

    # model 回显
    if r.model_echo:
        echo_info = match_model(r.model_echo)
        res.metrics["echo_family"] = echo_info.family
        if echo_info.family != model.family and model.matched:
            res.add("warn", "MODEL_ECHO_MISMATCH", "响应里的 model 字段与声称家族不符", f"请求 {client.model}，回显 {r.model_echo}（推断家族 {echo_info.family}）。可能是中转站做了模型名映射。", penalty=6.0, echo=r.model_echo)
        elif r.model_echo.lower() != client.model.lower():
            res.add("info", "MODEL_ECHO_ALIAS", "model 字段回显为别名", f"请求 {client.model}，回显 {r.model_echo}。")
    else:
        res.add("info", "NO_MODEL_ECHO", "响应没有 model 字段", "无法从回显交叉验证。")

    # ID 形态
    expected_id = {"openai": "openai", "anthropic": "anthropic", "google": "gemini", "minimax": "minimax"}.get(model.family, "openai")
    id_kind = res.metrics["id_kind"]
    if id_kind in ("missing",):
        res.add("info", "NO_ID", "响应没有 id 字段", "自建网关常见。")
    elif id_kind == "custom":
        res.add("info", "CUSTOM_ID", "响应 id 为自定义格式", f"id={r.resp_id[:40]}，说明响应经过二次封装。")
    elif id_kind.split("-")[0] not in (expected_id, "openai" if det.get("protocol") == "openai" else expected_id):
        res.add("warn", "ID_KIND_MISMATCH", "响应 id 形态与声称厂商不一致", f"id 形态={id_kind}，声称家族={model.family}（期望 {expected_id}）。", penalty=4.0, id=r.resp_id[:60])

    # usage
    if not r.usage:
        res.add("warn", "NO_USAGE", "响应没有 usage 字段", "无法验证 token 计数，分词器指纹失效，且存在计费不透明风险。", penalty=6.0)
    else:
        det_keys = sorted(k for k in r.usage.keys() if k != "raw")
        res.metrics["usage_keys"] = det_keys
        cd = r.usage_detail
        res.metrics["cached_tokens"] = cd.get("cached_tokens")
        res.metrics["reasoning_tokens"] = (r.usage.get("completion_tokens_details") or {}).get("reasoning_tokens") if isinstance(r.usage.get("completion_tokens_details"), dict) else None
        if res.metrics["reasoning_tokens"]:
            res.add("info", "REASONING_TOKENS", "usage 含 reasoning_tokens", f"{res.metrics['reasoning_tokens']}，说明上游是推理模型且透传了思考计数。")

    # 响应头指纹
    hits = []
    for hf in pm.get("header_fingerprints", []):
        val = r.headers.get(hf["header"].lower())
        if val is not None and re.search(hf["regex"], str(val), re.I):
            hits.append({"vendor": hf["vendor"], "header": hf["header"], "value": str(val)[:80]})
    res.metrics["header_hits"] = hits
    if hits:
        vendors = sorted({h["vendor"] for h in hits})
        res.add("info", "HEADER_FINGERPRINT", "响应头暴露了链路信息", "命中：" + "、".join(f"{h['header']}={h['value']}" for h in hits[:6]), vendors=vendors)
        relay = [v for v in vendors if v.startswith("relay")]
        if relay:
            res.add("warn", "RELAY_SOFTWARE", "响应头暴露中转程序", f"识别到 {', '.join(relay)}。中转站自报家门，可作为背景信息。", penalty=0.0, vendors=relay)

    # 4) 视觉支持（可选）
    if ctx.mode in ("full", "deep") and det.get("protocol") == "openai":
        url = make_png()
        vr = client.chat(
            [{"role": "user", "content": [{"type": "text", "text": "这张图片是什么颜色？只回答颜色名。"}, {"type": "image_url", "image_url": {"url": url}}]}],
            max_tokens=20,
            temperature=0,
        )
        res.metrics["vision_status"] = vr.status
        res.metrics["vision_answer"] = (vr.text or vr.error)[:80]
        if vr.ok and re.search(r"红|red", vr.text or "", re.I):
            res.add("ok", "VISION_OK", "视觉输入可用", f"正确识别纯红测试图：{vr.text.strip()[:30]}")
        elif vr.ok:
            res.add("warn", "VISION_WRONG", "视觉输入被接受但答错", f"测试图是纯红色，回答为：{(vr.text or '').strip()[:40]}。可能图片被丢弃或模型不支持视觉。", penalty=4.0)
        else:
            res.add("warn", "VISION_UNSUPPORTED", "视觉输入不可用", f"状态 {vr.status}：{vr.error[:150]}", penalty=3.0)

    # 5) 评分
    score = 100.0
    if not r.usage:
        score -= 12
    if not listed:
        score -= 4
    if res.metrics["id_kind"] == "custom":
        score -= 3
    if res.metrics.get("model_in_list") is False:
        score -= 6
    res.score = max(0.0, score)
    res.confidence = 0.75 if ctx.mode != "quick" else 0.6

    res.table(
        ["项目", "实测值", "说明"],
        [
            {"项目": "协议 / 端点", "实测值": f"{det.get('protocol')} · {det.get('endpoint')}", "说明": det.get("note") or "探测成功"},
            {"项目": "模型列表", "实测值": f"{len(listed)} 个（状态 {lm.status}）", "说明": "包含目标模型" if res.metrics.get("model_in_list") else "不含目标模型"},
            {"项目": "响应 id", "实测值": f"{r.resp_id[:36] or '(无)'} · {id_kind}", "说明": f"期望形态 {expected_id}"},
            {"项目": "model 回显", "实测值": r.model_echo or "(无)", "说明": f"家族 {res.metrics.get('echo_family', '-')}"},
            {"项目": "system_fingerprint", "实测值": r.system_fingerprint or "(无)", "说明": "OpenAI 官方会返回；多数中转站不返回"},
            {"项目": "usage 字段", "实测值": "、".join(res.metrics.get("usage_keys", []) or ["(无)"]), "说明": f"prompt={r.prompt_tokens} completion={r.completion_tokens}"},
            {"项目": "响应头命中", "实测值": "、".join(sorted({h['vendor'] for h in hits})) or "(无)", "说明": "链路/中转程序线索"},
            {"项目": "视觉输入", "实测值": res.metrics.get("vision_answer", "(未测)"), "说明": f"状态 {res.metrics.get('vision_status', '-')}"},
        ],
    )
    return res


def _trim(obj: Any, limit: int = 1500) -> Any:
    try:
        import json

        s = json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)[:limit]
    return s[:limit]
