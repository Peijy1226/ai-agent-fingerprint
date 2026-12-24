"""统一中转站客户端：OpenAI 兼容 / Anthropic / Gemini / MiniMax 四种协议，带计时与原始证据保留。"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from .baseline import estimate_tokens


class RelayError(Exception):
    def __init__(self, message: str, status: int = 0, payload: Any = None, headers: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.payload = payload
        self.headers = headers or {}


@dataclass
class RawResponse:
    status: int
    headers: Dict[str, str]
    text: str
    json: Any
    elapsed_ms: float
    url: str
    request_body: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


@dataclass
class ChatResponse:
    ok: bool = False
    status: int = 0
    text: str = ""
    reasoning: str = ""
    tool_calls: List[dict] = field(default_factory=list)
    usage: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    ttft_ms: float = 0.0
    tps: float = 0.0
    finish_reason: str = ""
    model_echo: str = ""
    resp_id: str = ""
    system_fingerprint: str = ""
    chunk_count: int = 0
    first_chunk_chars: int = 0
    stream_format: str = "none"
    error: str = ""
    error_payload: Any = None
    request_body: Dict[str, Any] = field(default_factory=dict)
    choices: List[dict] = field(default_factory=list)

    @property
    def prompt_tokens(self) -> int:
        try:
            return int(self.usage.get("prompt_tokens") or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def completion_tokens(self) -> int:
        try:
            return int(self.usage.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def usage_detail(self) -> dict:
        d = self.usage.get("prompt_tokens_details") or {}
        return d if isinstance(d, dict) else {}


class RelayClient:
    """一个中转站端点 + 一个模型名。所有请求都记录原始响应，便于出证据表。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        protocol: str = "auto",
        timeout: float = 120.0,
        verify: bool = True,
        extra_headers: Optional[dict] = None,
        max_retries: int = 2,
        user_agent: str = "ai-agent-fingerprint/1.0",
    ):
        self.base = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.protocol = protocol if protocol != "auto" else "openai"
        self.protocol_detected = protocol != "auto"
        self.endpoint: Optional[str] = None
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_headers = dict(extra_headers or {})
        self.user_agent = user_agent
        self._http = httpx.Client(timeout=timeout, verify=verify, follow_redirects=True)
        self.call_count = 0
        self.fail_count = 0
        self.retry_count = 0
        self.usage_prompt = 0
        self.usage_completion = 0
        self.status_hist: Dict[int, int] = {}
        self.last_headers: Dict[str, str] = {}

    # ---------- 基础 ----------
    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass

    def _headers(self) -> Dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.protocol == "anthropic":
            h["x-api-key"] = self.api_key
            h["anthropic-version"] = "2023-06-01"
            if self.api_key:
                h["Authorization"] = f"Bearer {self.api_key}"
        elif self.protocol == "gemini":
            if self.api_key:
                h["x-goog-api-key"] = self.api_key
        else:
            if self.api_key:
                h["Authorization"] = f"Bearer {self.api_key}"
        h.update(self.extra_headers)
        return h

    def _record(self, status: int) -> None:
        self.call_count += 1
        self.status_hist[status] = self.status_hist.get(status, 0) + 1
        if status >= 400:
            self.fail_count += 1

    def raw_post(self, url: str, body: dict, headers: Optional[dict] = None, retries: bool = True) -> RawResponse:
        hdrs = self._headers()
        if headers:
            hdrs.update(headers)
        last: Optional[RawResponse] = None
        attempts = self.max_retries + 1 if retries else 1
        for i in range(attempts):
            t0 = time.perf_counter()
            try:
                r = self._http.post(url, json=body, headers=hdrs)
            except Exception as e:  # 网络层错误
                el = (time.perf_counter() - t0) * 1000
                last = RawResponse(0, {}, f"{type(e).__name__}: {e}", None, el, url, body)
                if i < attempts - 1:
                    self.retry_count += 1
                    time.sleep(1.2 * (i + 1))
                    continue
                self._record(0)
                return last
            el = (time.perf_counter() - t0) * 1000
            parsed = None
            try:
                parsed = r.json()
            except Exception:
                parsed = None
            last = RawResponse(r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.text, parsed, el, url, body)
            self.last_headers = last.headers
            if r.status_code in (429, 500, 502, 503, 504) and i < attempts - 1:
                self.retry_count += 1
                time.sleep(2.0 * (i + 1))
                continue
            break
        assert last is not None
        self._record(last.status)
        return last

    def raw_get(self, url: str) -> RawResponse:
        t0 = time.perf_counter()
        try:
            r = self._http.get(url, headers=self._headers())
        except Exception as e:
            el = (time.perf_counter() - t0) * 1000
            self._record(0)
            return RawResponse(0, {}, f"{type(e).__name__}: {e}", None, el, url)
        el = (time.perf_counter() - t0) * 1000
        parsed = None
        try:
            parsed = r.json()
        except Exception:
            parsed = None
        self._record(r.status_code)
        return RawResponse(r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.text, parsed, el, url)

    # ---------- 端点 ----------
    def _endpoint_candidates(self, protocol: Optional[str] = None) -> List[str]:
        p = protocol or self.protocol
        b = self.base
        out: List[str] = []

        def add(u: str) -> None:
            if u not in out:
                out.append(u)

        if p == "openai":
            if b.endswith("/v1") or b.endswith("/v1beta") or b.endswith("/openai"):
                add(b + "/chat/completions")
            add(b + "/v1/chat/completions")
            add(b + "/chat/completions")
            if b.endswith("/v1"):
                add(b[:-3] + "/chat/completions")
        elif p == "anthropic":
            if b.endswith("/v1"):
                add(b + "/messages")
            add(b + "/v1/messages")
            add(b + "/messages")
        elif p == "gemini":
            add(f"{b}/v1beta/models/{self.model}:generateContent")
            add(f"{b}/models/{self.model}:generateContent")
        elif p == "minimax":
            if b.endswith("/v1"):
                add(b + "/text/chatcompletion_v2")
            add(b + "/v1/text/chatcompletion_v2")
            add(b + "/text/chatcompletion_v2")
        return out

    def detect_protocol(self) -> dict:
        """探测可用协议与端点。返回 {protocol, endpoint, tried:[...]}"""
        tried = []
        order = ["openai", "anthropic", "minimax", "gemini"] if self.protocol == "auto" else [self.protocol]
        probe_body = {"model": self.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        for p in order:
            for url in self._endpoint_candidates(p):
                body = dict(probe_body)
                if p == "anthropic":
                    body = {"model": self.model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}
                elif p == "minimax":
                    body = {"model": self.model, "messages": [{"role": "user", "content": "hi"}], "stream": False}
                elif p == "gemini":
                    body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "generationConfig": {"maxOutputTokens": 1}}
                r = self.raw_post(url, body, retries=False)
                tried.append({"protocol": p, "url": url, "status": r.status, "snippet": (r.text or "")[:160]})
                if r.ok and (r.json is not None):
                    self.protocol = p
                    self.endpoint = url
                    self.protocol_detected = True
                    return {"protocol": p, "endpoint": url, "tried": tried}
                # 405/404 说明路径不对；400 多半是路径对但参数/模型有问题，也算可用端点
                if r.status in (400, 401, 403, 422) and r.json is not None:
                    self.protocol = p
                    self.endpoint = url
                    self.protocol_detected = True
                    return {"protocol": p, "endpoint": url, "tried": tried, "note": "端点存在但首包被拒（状态 %d）" % r.status}
        self.endpoint = self._endpoint_candidates(self.protocol)[0]
        return {"protocol": self.protocol, "endpoint": self.endpoint, "tried": tried, "note": "未找到可用端点"}

    def list_models(self) -> RawResponse:
        b = self.base
        cands = []
        if b.endswith("/v1"):
            cands.append(b + "/models")
        cands += [b + "/v1/models", b + "/models"]
        last = None
        for u in cands:
            last = self.raw_get(u)
            if last.ok:
                return last
        assert last is not None
        return last

    # ---------- 请求体构造 ----------
    def _build_body(self, messages: List[dict], system: Optional[str], params: Dict[str, Any], stream: bool) -> dict:
        p = self.protocol
        if p == "anthropic":
            msgs = [m for m in messages if m.get("role") != "system"]
            body: Dict[str, Any] = {"model": self.model, "messages": msgs, "max_tokens": params.pop("max_tokens", 1024)}
            if system:
                body["system"] = system
            for k in ("temperature", "top_p", "top_k", "stop_sequences", "stream", "tools", "tool_choice", "thinking"):
                if k in params and params[k] is not None:
                    body[k] = params.pop(k)
            if stream:
                body["stream"] = True
            body.update({k: v for k, v in params.items() if v is not None})
            return body
        if p == "gemini":
            contents = []
            for m in messages:
                role = "model" if m.get("role") == "assistant" else "user"
                content = m.get("content")
                if isinstance(content, list):
                    parts = [{"text": c.get("text", "")} for c in content if isinstance(c, dict)]
                else:
                    parts = [{"text": content or ""}]
                contents.append({"role": role, "parts": parts})
            gc: Dict[str, Any] = {}
            if params.get("temperature") is not None:
                gc["temperature"] = params["temperature"]
            if params.get("max_tokens") is not None:
                gc["maxOutputTokens"] = params["max_tokens"]
            body = {"contents": contents}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            if gc:
                body["generationConfig"] = gc
            return body
        # openai / minimax 兼容
        msgs = list(messages)
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        body = {"model": self.model, "messages": msgs}
        if stream:
            body["stream"] = True
        for k, v in params.items():
            if v is not None:
                body[k] = v
        if p == "minimax":
            body.setdefault("stream", False)
        return body

    def _url(self) -> str:
        if not self.endpoint:
            self.endpoint = self._endpoint_candidates()[0]
        return self.endpoint

    # ---------- 解析 ----------
    def _parse_openai(self, data: dict, resp: ChatResponse) -> None:
        resp.raw = data or {}
        resp.resp_id = str(data.get("id") or "")
        resp.model_echo = str(data.get("model") or "")
        resp.system_fingerprint = str(data.get("system_fingerprint") or "")
        resp.usage = data.get("usage") or {}
        choices = data.get("choices") or []
        resp.choices = choices if isinstance(choices, list) else []
        if not choices:
            # 有些中转站直接返回 {"content": "..."} 或 Anthropic 风格
            if isinstance(data.get("content"), list):
                self._parse_anthropic(data, resp)
            elif data.get("reply"):
                resp.text = str(data.get("reply"))
            return
        c0 = choices[0] if isinstance(choices[0], dict) else {}
        msg = c0.get("message") or c0.get("delta") or {}
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for blk in content:
                    if isinstance(blk, dict):
                        if blk.get("type") in (None, "text", "output_text"):
                            parts.append(blk.get("text") or "")
                        elif blk.get("type") == "thinking":
                            resp.reasoning += blk.get("thinking") or ""
                resp.text = "".join(parts)
            elif content is not None:
                resp.text = str(content)
            elif c0.get("text") is not None:
                resp.text = str(c0.get("text"))
            resp.reasoning = resp.reasoning or str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tc = msg.get("tool_calls")
            if isinstance(tc, list):
                resp.tool_calls = tc
            elif isinstance(msg.get("function_call"), dict):
                resp.tool_calls = [{"type": "function", "function": msg["function_call"]}]
        resp.finish_reason = str(c0.get("finish_reason") or "")

    def _parse_anthropic(self, data: dict, resp: ChatResponse) -> None:
        resp.raw = data or {}
        resp.resp_id = str(data.get("id") or "")
        resp.model_echo = str(data.get("model") or "")
        usage = data.get("usage") or {}
        resp.usage = {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "raw": usage,
        }
        parts = []
        for blk in data.get("content") or []:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text":
                parts.append(blk.get("text") or "")
            elif blk.get("type") == "thinking":
                resp.reasoning += blk.get("thinking") or ""
            elif blk.get("type") == "tool_use":
                resp.tool_calls.append({"type": "function", "function": {"name": blk.get("name"), "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False)}})
        resp.text = "".join(parts)
        resp.finish_reason = str(data.get("stop_reason") or "")

    def _parse_gemini(self, data: dict, resp: ChatResponse) -> None:
        resp.raw = data or {}
        resp.resp_id = str(data.get("responseId") or "")
        resp.model_echo = str(data.get("modelVersion") or "")
        usage = data.get("usageMetadata") or {}
        resp.usage = {
            "prompt_tokens": usage.get("promptTokenCount"),
            "completion_tokens": usage.get("candidatesTokenCount"),
            "raw": usage,
        }
        cands = data.get("candidates") or []
        if cands and isinstance(cands[0], dict):
            content = cands[0].get("content") or {}
            parts = content.get("parts") or []
            txt = []
            for p in parts:
                if isinstance(p, dict):
                    if p.get("text"):
                        txt.append(p["text"])
                    if p.get("thought"):
                        resp.reasoning += p.get("text") or ""
                    if p.get("functionCall"):
                        fc = p["functionCall"]
                        resp.tool_calls.append({"type": "function", "function": {"name": fc.get("name"), "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False)}})
            resp.text = "".join(txt)
            resp.finish_reason = str(cands[0].get("finishReason") or "")

    def _parse_minimax(self, data: dict, resp: ChatResponse) -> None:
        resp.raw = data or {}
        resp.resp_id = str(data.get("id") or "")
        resp.model_echo = str(data.get("model") or "")
        base_resp = data.get("base_resp") or {}
        if base_resp and base_resp.get("status_code") not in (0, None):
            resp.error = f"minimax base_resp {base_resp.get('status_code')}: {base_resp.get('status_msg')}"
        usage = data.get("usage") or {}
        resp.usage = {
            "prompt_tokens": usage.get("prompt_tokens") or usage.get("total_characters"),
            "completion_tokens": usage.get("completion_tokens"),
            "raw": usage,
        }
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            resp.text = str(msg.get("content") or "")
            tc = msg.get("tool_calls")
            if isinstance(tc, list):
                resp.tool_calls = tc
            resp.finish_reason = str(choices[0].get("finish_reason") or "")
        elif data.get("reply"):
            resp.text = str(data.get("reply"))

    def _parse(self, data: Any, resp: ChatResponse) -> None:
        if not isinstance(data, dict):
            return
        if self.protocol == "anthropic" or ("content" in data and "choices" not in data and "candidates" not in data):
            self._parse_anthropic(data, resp)
        elif self.protocol == "gemini" or "candidates" in data:
            self._parse_gemini(data, resp)
        elif self.protocol == "minimax" or "base_resp" in data:
            self._parse_minimax(data, resp)
        else:
            self._parse_openai(data, resp)

    # ---------- 对话 ----------
    def chat(
        self,
        messages: List[dict],
        system: Optional[str] = None,
        stream: bool = False,
        **params: Any,
    ) -> ChatResponse:
        body = self._build_body(messages, system, dict(params), stream)
        url = self._url()
        if not stream:
            r = self.raw_post(url, body)
            resp = ChatResponse(status=r.status, headers=r.headers, elapsed_ms=r.elapsed_ms, request_body=body)
            if r.json is None:
                resp.error = (r.text or "")[:400] or f"HTTP {r.status}"
                resp.error_payload = r.text
                return resp
            self._parse(r.json, resp)
            if not r.ok:
                resp.error = _err_text(r.json) or f"HTTP {r.status}"
                resp.error_payload = r.json
            else:
                resp.ok = True
                self._acc_usage(resp)
            if resp.text and resp.elapsed_ms > 0:
                toks = resp.completion_tokens or estimate_tokens(resp.text)
                resp.tps = toks / max(resp.elapsed_ms / 1000.0, 1e-6)
            return resp
        return self._stream(body, url)

    def _acc_usage(self, resp: ChatResponse) -> None:
        self.usage_prompt += resp.prompt_tokens
        self.usage_completion += resp.completion_tokens

    def _stream(self, body: dict, url: str) -> ChatResponse:
        resp = ChatResponse(request_body=body, stream_format="sse")
        t0 = time.perf_counter()
        hdrs = self._headers()
        try:
            with self._http.stream("POST", url, json=body, headers=hdrs) as r:
                resp.status = r.status_code
                resp.headers = {k.lower(): v for k, v in r.headers.items()}
                self.last_headers = resp.headers
                if r.status_code >= 400:
                    raw = r.read()
                    resp.elapsed_ms = (time.perf_counter() - t0) * 1000
                    try:
                        data = json.loads(raw)
                    except Exception:
                        data = None
                    resp.error = _err_text(data) or raw.decode("utf-8", "ignore")[:400]
                    resp.error_payload = data if data is not None else raw.decode("utf-8", "ignore")[:800]
                    self._record(r.status_code)
                    return resp
                text_parts: List[str] = []
                usage: Dict[str, Any] = {}
                tool_acc: Dict[int, dict] = {}
                event_names: List[str] = []
                for line in r.iter_lines():
                    if not line:
                        continue
                    if line.startswith("event:"):
                        event_names.append(line[6:].strip())
                        if event_names[0] in ("message_start", "content_block_delta"):
                            resp.stream_format = "anthropic-sse"
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    resp.chunk_count += 1
                    if isinstance(obj, dict) and obj.get("type") in ("message_start", "content_block_delta", "message_delta", "message_stop"):
                        resp.stream_format = "anthropic-sse"
                        self._stream_anthropic_chunk(obj, text_parts, usage, resp)
                        continue
                    if isinstance(obj, dict) and "usage" in obj and isinstance(obj["usage"], dict):
                        usage = obj["usage"]
                    choices = obj.get("choices") if isinstance(obj, dict) else None
                    if not choices:
                        if isinstance(obj, dict) and obj.get("id") and not resp.resp_id:
                            resp.resp_id = str(obj.get("id"))
                        continue
                    if not resp.resp_id:
                        resp.resp_id = str(obj.get("id") or "")
                    if not resp.model_echo:
                        resp.model_echo = str(obj.get("model") or "")
                    if not resp.system_fingerprint:
                        resp.system_fingerprint = str(obj.get("system_fingerprint") or "")
                    c0 = choices[0] if isinstance(choices[0], dict) else {}
                    delta = c0.get("delta") or c0.get("message") or {}
                    if isinstance(delta, dict):
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            if not text_parts:
                                resp.ttft_ms = (time.perf_counter() - t0) * 1000
                                resp.first_chunk_chars = len(piece)
                            text_parts.append(piece)
                        elif isinstance(piece, list):
                            for blk in piece:
                                if isinstance(blk, dict) and blk.get("text"):
                                    if not text_parts:
                                        resp.ttft_ms = (time.perf_counter() - t0) * 1000
                                        resp.first_chunk_chars = len(blk.get("text") or "")
                                    text_parts.append(blk.get("text") or "")
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if isinstance(rc, str):
                            resp.reasoning += rc
                        for tc in delta.get("tool_calls") or []:
                            if not isinstance(tc, dict):
                                continue
                            idx = tc.get("index", 0)
                            slot = tool_acc.setdefault(idx, {"type": "function", "function": {"name": "", "arguments": ""}})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"] if not slot["function"]["name"] else ""
                                slot["function"]["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
                    if c0.get("finish_reason"):
                        resp.finish_reason = str(c0.get("finish_reason"))
                resp.text = "".join(text_parts)
                resp.tool_calls = [tool_acc[k] for k in sorted(tool_acc)]
                resp.usage = usage
        except Exception as e:
            resp.elapsed_ms = (time.perf_counter() - t0) * 1000
            resp.error = f"{type(e).__name__}: {e}"
            self._record(0)
            return resp
        resp.elapsed_ms = (time.perf_counter() - t0) * 1000
        resp.ok = True
        self._record(resp.status)
        self._acc_usage(resp)
        toks = resp.completion_tokens or estimate_tokens(resp.text)
        gen_ms = max(resp.elapsed_ms - resp.ttft_ms, 1.0)
        resp.tps = toks / (gen_ms / 1000.0)
        return resp

    def _stream_anthropic_chunk(self, obj: dict, text_parts: List[str], usage: dict, resp: ChatResponse) -> None:
        t = obj.get("type")
        if t == "message_start":
            msg = obj.get("message") or {}
            resp.resp_id = resp.resp_id or str(msg.get("id") or "")
            resp.model_echo = resp.model_echo or str(msg.get("model") or "")
            u = msg.get("usage") or {}
            usage.update({"prompt_tokens": u.get("input_tokens")})
        elif t == "content_block_delta":
            d = obj.get("delta") or {}
            if d.get("type") == "text_delta":
                piece = d.get("text") or ""
                if piece:
                    if not text_parts:
                        resp.ttft_ms = resp.ttft_ms or 0.0
                    text_parts.append(piece)
            elif d.get("type") == "thinking_delta":
                resp.reasoning += d.get("thinking") or ""
        elif t == "message_delta":
            d = obj.get("delta") or {}
            if d.get("stop_reason"):
                resp.finish_reason = str(d["stop_reason"])
            u = obj.get("usage") or {}
            if u.get("output_tokens") is not None:
                usage["completion_tokens"] = u.get("output_tokens")

    # ---------- 便捷 ----------
    def ask(self, prompt: str, system: Optional[str] = None, **params: Any) -> ChatResponse:
        return self.chat([{"role": "user", "content": prompt}], system=system, **params)

    def probe(self, extra_body: dict, prompt: str = "hi", max_tokens: int = 1) -> RawResponse:
        """参数边界探测：极小请求，只关心状态码与错误文本。"""
        body = self._build_body([{"role": "user", "content": prompt}], None, {"max_tokens": max_tokens}, False)
        body.update(extra_body)
        return self.raw_post(self._url(), body, retries=False)

    def stats(self) -> dict:
        return {
            "calls": self.call_count,
            "fails": self.fail_count,
            "retries": self.retry_count,
            "status_hist": self.status_hist,
            "usage_prompt_tokens": self.usage_prompt,
            "usage_completion_tokens": self.usage_completion,
            "protocol": self.protocol,
            "endpoint": self.endpoint,
        }


def _err_text(data: Any) -> str:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)[:600]
        if isinstance(err, str):
            return err[:600]
        if data.get("message"):
            return str(data["message"])[:600]
        if data.get("detail"):
            return str(data["detail"])[:600]
        base = data.get("base_resp")
        if isinstance(base, dict):
            return f"base_resp {base.get('status_code')}: {base.get('status_msg')}"[:600]
        return json.dumps(data, ensure_ascii=False)[:600]
    if isinstance(data, str):
        return data[:600]
    return ""
