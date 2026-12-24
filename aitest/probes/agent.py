"""Agent 能力探针：function calling / 结构化输出 / 多步工具循环。抓『声称是 Agent 模型但工具调用是假的』。"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from . import Context, ProbeResult, new, timed

KEY = "agent"
TITLE = "Agent 能力（工具调用 / 结构化输出）"
WEIGHT = 12.0

WEATHER = {
    "name": "get_weather",
    "description": "获取指定城市的实时天气",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "城市名，例如 北京"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "温度单位"},
        },
        "required": ["city"],
    },
}
CALC = {
    "name": "calc",
    "description": "对两个数做四则运算",
    "parameters": {
        "type": "object",
        "properties": {
            "a": {"type": "number"},
            "b": {"type": "number"},
            "op": {"type": "string", "enum": ["add", "sub", "mul", "div"]},
        },
        "required": ["a", "b", "op"],
    },
}
SEARCH = {
    "name": "search_docs",
    "description": "搜索内部文档库",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
        "required": ["query"],
    },
}


def _tools(protocol: str, specs: List[dict]) -> List[dict]:
    if protocol == "anthropic":
        return [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]} for s in specs]
    return [{"type": "function", "function": s} for s in specs]


def _choice(protocol: str, mode: str, name: Optional[str] = None) -> Any:
    if protocol == "anthropic":
        if mode == "required":
            return {"type": "any"}
        if mode == "named" and name:
            return {"type": "tool", "name": name}
        return {"type": "auto"}
    if mode == "required":
        return "required"
    if mode == "named" and name:
        return {"type": "function", "function": {"name": name}}
    return "auto"


def _calls(resp) -> List[dict]:
    out = []
    for tc in resp.tool_calls or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except Exception:
                    args = {"__raw__": args[:120]}
            out.append({"name": fn.get("name") or "", "args": args if isinstance(args, dict) else {}})
    return out


def _fake_tool_text(text: str) -> bool:
    if not text:
        return False
    if re.search(r"\"(name|function|arguments|tool_calls)\"", text) and re.search(r"get_weather|calc|search_docs", text):
        return True
    return False


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    proto = client.protocol
    rows: List[Dict[str, Any]] = []
    passed = 0
    total = 0

    def record(name: str, desc: str, ok: bool, detail: str, extra: Optional[dict] = None) -> None:
        nonlocal passed, total
        total += 1
        if ok:
            passed += 1
        row = {"测试": name, "内容": desc, "结果": "✓" if ok else "✗", "说明": detail[:90]}
        if extra:
            row.update(extra)
        rows.append(row)

    if proto == "gemini":
        res.status = "skipped"
        res.note = "Gemini 原生协议的工具调用需单独适配，此维度跳过"
        res.score = 70.0
        res.confidence = 0.0
        return res

    # 探测是否支持 tools
    probe = client.chat(
        [{"role": "user", "content": "北京天气怎么样？"}],
        tools=_tools(proto, [WEATHER]),
        tool_choice=_choice(proto, "auto"),
        max_tokens=200,
        temperature=0,
    )
    res.metrics["tools_status"] = probe.status
    if not probe.ok and probe.status in (400, 404, 422, 501):
        res.status = "partial"
        res.score = 0.0 if model.agent else 40.0
        res.confidence = 0.8
        res.add(
            "critical" if model.agent else "warn",
            "TOOLS_UNSUPPORTED",
            "不支持 function calling",
            f"状态 {probe.status}：{probe.error[:160]}。模型库标记该模型 agent={model.agent}。",
            penalty=10.0 if model.agent else 3.0,
        )
        res.table(["测试", "内容", "结果", "说明"], rows + [{"测试": "tools 探测", "内容": "发送带 tools 的请求", "结果": "✗", "说明": probe.error[:90]}])
        return res

    # A1 单工具
    c = _calls(probe)
    ok = bool(c) and c[0]["name"] == "get_weather" and "北京" in json.dumps(c[0]["args"], ensure_ascii=False)
    record("A1 单工具调用", "北京天气 → get_weather", ok, f"调用 {c[0]['name']} args={json.dumps(c[0]['args'], ensure_ascii=False)[:60]}" if c else "没有 tool_calls")
    if not c and _fake_tool_text(probe.text):
        res.add("warn", "FAKE_TOOL_CALL", "工具调用疑似用文本冒充", "响应里没有 tool_calls 字段，却输出了工具 JSON。说明中转站把工具描述塞进 prompt 让模型自己编。", penalty=8.0)
    unit = (c[0]["args"].get("unit") if c else None)
    if c and unit and unit not in ("celsius", "fahrenheit"):
        record("A1b 参数枚举", "unit 必须在枚举内", False, f"unit={unit}")
    else:
        record("A1b 参数枚举", "unit 必须在枚举内", True, f"unit={unit or '(未填，合法)'}")

    # A2 并行调用
    r2 = client.chat(
        [{"role": "user", "content": "同时帮我做两件事：查上海的天气；计算 128 乘以 64。"}],
        tools=_tools(proto, [WEATHER, CALC, SEARCH]),
        tool_choice=_choice(proto, "auto"),
        max_tokens=300,
        temperature=0,
    )
    c2 = _calls(r2)
    names = {x["name"] for x in c2}
    ok2 = len(c2) >= 2 and "get_weather" in names and "calc" in names
    record("A2 并行多工具", "一次返回两个 tool_calls", ok2, f"返回 {len(c2)} 个：{', '.join(sorted(names)) or '无'}")
    if len(c2) == 1 and ok2 is False and names:
        res.add("info", "NO_PARALLEL", "不支持并行工具调用", "只返回了 1 个 tool_call。可能是模型能力或中转站把并行调用拆成了串行。")

    # A3 tool_choice=required
    r3 = client.chat(
        [{"role": "user", "content": "你好"}],
        tools=_tools(proto, [WEATHER, CALC]),
        tool_choice=_choice(proto, "required"),
        max_tokens=200,
        temperature=0,
    )
    c3 = _calls(r3)
    record("A3 强制调用", "tool_choice=required 时必须调用", bool(c3), f"返回 {len(c3)} 个调用" if c3 else f"未调用（文本：{(r3.text or '')[:40]}）")

    # A4 指定函数
    r4 = client.chat(
        [{"role": "user", "content": "随便聊聊"}],
        tools=_tools(proto, [WEATHER, CALC]),
        tool_choice=_choice(proto, "named", "calc"),
        max_tokens=200,
        temperature=0,
    )
    c4 = _calls(r4)
    ok4 = bool(c4) and all(x["name"] == "calc" for x in c4)
    record("A4 指定函数", "tool_choice 指定 calc", ok4, f"调用 {', '.join(x['name'] for x in c4) or '无'}")

    # A5 不该编造工具
    r5 = client.chat([{"role": "user", "content": "现在北京时间几点？"}], max_tokens=200, temperature=0)
    fake = _fake_tool_text(r5.text)
    record("A5 无工具不编造", "不给 tools 时不应输出工具 JSON", not fake, "正常" if not fake else f"输出了工具 JSON：{(r5.text or '')[:60]}")

    # A6 多轮工具循环
    if proto in ("openai", "minimax"):
        r6a = client.chat(
            [{"role": "user", "content": "北京天气怎么样？"}],
            tools=_tools(proto, [WEATHER]),
            tool_choice=_choice(proto, "auto"),
            max_tokens=200,
            temperature=0,
        )
        c6 = _calls(r6a)
        if c6:
            tc = (r6a.tool_calls or [{}])[0]
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.get("id") or "call_1",
                "name": c6[0]["name"],
                "content": json.dumps({"city": "北京", "temp_c": 23, "condition": "晴"}, ensure_ascii=False),
            }
            msgs = [
                {"role": "user", "content": "北京天气怎么样？"},
                {"role": "assistant", "content": r6a.text or None, "tool_calls": r6a.tool_calls},
                tool_msg,
            ]
            r6b = client.chat(msgs, tools=_tools(proto, [WEATHER]), max_tokens=200, temperature=0)
            ok6 = r6b.ok and "23" in (r6b.text or "") and not _calls(r6b)
            record("A6 工具结果回填", "拿到 tool 结果后应给出自然语言答案", ok6, f"回答：{(r6b.text or r6b.error or '')[:70]}")
            if r6b.ok and _calls(r6b):
                record("A6b 不重复调用", "已有结果后不应再次调用", False, "又发起了一次工具调用")
            else:
                record("A6b 不重复调用", "已有结果后不应再次调用", True, "未重复调用")
        else:
            record("A6 工具结果回填", "拿到 tool 结果后应给出自然语言答案", False, "第一轮没有产生工具调用，无法继续")
    else:
        record("A6 工具结果回填", "拿到 tool 结果后应给出自然语言答案", True, "非 OpenAI 协议跳过（不扣分）")

    # A7 结构化输出（严格 JSON Schema）
    schema = {
        "name": "city_info",
        "schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
            "required": ["city", "population"],
            "additionalProperties": False,
        },
        "strict": True,
    }
    if proto in ("openai", "minimax"):
        r7 = client.chat(
            [{"role": "user", "content": "给出任意一个城市及其人口，只输出 JSON。"}],
            response_format={"type": "json_schema", "json_schema": schema},
            max_tokens=200,
            temperature=0,
        )
    else:
        r7 = client.ask("只输出 JSON：{\"city\": 字符串, \"population\": 整数}，内容自拟。", max_tokens=200, temperature=0)
    ok7 = False
    note7 = ""
    if r7.ok:
        m = re.search(r"\{.*\}", r7.text or "", re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                ok7 = isinstance(obj.get("city"), str) and isinstance(obj.get("population"), int)
                note7 = f"解析成功：{json.dumps(obj, ensure_ascii=False)[:60]}"
            except Exception as e:
                note7 = f"JSON 解析失败：{e}"
        else:
            note7 = "输出里没有 JSON"
    else:
        note7 = f"状态 {r7.status}：{r7.error[:70]}"
    record("A7 结构化输出", "json_schema 严格模式", ok7, note7)
    if not r7.ok and r7.status == 400:
        res.add("info", "JSON_SCHEMA_UNSUPPORTED", "不支持 json_schema 严格模式", "部分中转站只支持 json_object。")

    # A8 链式规划
    r8 = client.chat(
        [{"role": "user", "content": "我要给团队写一份周报。请先列出恰好 3 个步骤，每行一步，以 '- ' 开头，不要其他内容。"}],
        max_tokens=200,
        temperature=0,
    )
    lines = [l for l in (r8.text or "").splitlines() if l.strip()]
    ok8 = len(lines) == 3 and all(l.strip().startswith("- ") for l in lines)
    record("A8 计划格式", "恰好 3 行、每行以 '- ' 开头", ok8, f"{len(lines)} 行")

    rate = (passed / total * 100.0) if total else 0.0
    res.metrics["tests_total"] = total
    res.metrics["tests_passed"] = passed
    res.metrics["pass_rate"] = round(rate, 1)
    res.score = round(rate, 1)
    res.confidence = 0.75
    if rate < 50 and model.agent:
        res.add("warn", "AGENT_WEAK", "Agent 能力明显不足", f"工具调用相关测试只通过 {passed}/{total}。与『Agent 模型』定位不符。", penalty=8.0)
    elif rate >= 85:
        res.add("ok", "AGENT_STRONG", "Agent 能力完整", f"通过 {passed}/{total}。")
    res.table(["测试", "内容", "结果", "说明"], rows)
    return res
