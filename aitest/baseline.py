"""数据加载、模型库匹配、分词器期望值、启发式基线与本地校准库。"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = Path(os.environ.get("AITEST_DATA_DIR") or (ROOT / "data"))
USER_DIR = Path(os.environ.get("AITEST_HOME") or (ROOT / ".aitest"))
CALIB_FILE = USER_DIR / "calibration.json"

_CACHE: Dict[str, Any] = {}
_ENC: Dict[str, Any] = {}


def load_json(name: str) -> Any:
    if name in _CACHE:
        return _CACHE[name]
    path = DATA_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    _CACHE[name] = data
    return data


def reload_data() -> None:
    _CACHE.clear()


# ---------------- 模型库 ----------------
@dataclass
class ModelInfo:
    id: str
    family: str = "other"
    vendor: str = "Unknown"
    tokenizer: str = "unknown"
    tier: int = 2
    context: int = 128000
    capability: int = 70
    tps: Tuple[float, float] = (30.0, 120.0)
    ttft: Tuple[float, float] = (300.0, 2500.0)
    agent: bool = True
    reasoning: bool = False
    cutoff: str = ""
    style: str = "cn_generic"
    refusal: str = "cn_generic"
    param_sig: str = "unknown"
    native_protocol: str = "openai"
    matched: bool = False
    match_note: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def tier_name(self) -> str:
        return {0: "超小", 1: "小/快", 2: "中坚", 3: "旗舰"}.get(self.tier, "未知")


def _norm(name: str) -> str:
    n = (name or "").strip().lower()
    n = n.split("/")[-1] if "/" in n and not n.startswith("http") else n
    n = re.sub(r"[-_@:]?\d{6,8}$", "", n)
    n = re.sub(r"[-_](latest|preview|turbo)$", "", n)
    return n


def match_model(name: str) -> ModelInfo:
    data = load_json("models.json")
    fams = data.get("families", {})
    models = data.get("models", [])
    target = (name or "").strip()
    low = target.lower()
    norm = _norm(target)

    best: Optional[dict] = None
    note = ""
    for m in models:
        ids = [m["id"]] + list(m.get("aliases") or [])
        for cand in ids:
            c = cand.lower()
            if c == low:
                best, note = m, "精确匹配"
                break
        if best:
            break
    if not best:
        for m in models:
            ids = [m["id"]] + list(m.get("aliases") or [])
            for cand in ids:
                if _norm(cand) == norm and norm:
                    best, note = m, "归一化匹配（忽略日期/后缀）"
                    break
            if best:
                break
    if not best:
        cands = []
        for m in models:
            ids = [m["id"]] + list(m.get("aliases") or [])
            for cand in ids:
                cn = _norm(cand)
                if cn and (cn in norm or norm in cn):
                    cands.append((len(cn), m, cand))
        if cands:
            cands.sort(key=lambda x: -x[0])
            best, note = cands[0][1], f"模糊匹配（命中 {cands[0][2]}）"

    if not best:
        fam = "other"
        for key in fams:
            if key in low:
                fam = key
                break
        info = ModelInfo(id=target, family=fam, matched=False, match_note="模型库无此模型，按家族关键词推断" if fam != "other" else "模型库无此模型")
        f = fams.get(fam, fams.get("other", {}))
        info.vendor = f.get("vendor", "Unknown")
        info.tokenizer = f.get("tokenizer", "unknown")
        info.style = f.get("style", "cn_generic")
        info.refusal = f.get("refusal", "cn_generic")
        info.param_sig = f.get("param_sig", "unknown")
        info.native_protocol = f.get("native_protocol", "openai")
        info.raw = {}
        return info

    f = fams.get(best.get("family", "other"), fams.get("other", {}))
    info = ModelInfo(
        id=target,
        family=best.get("family", "other"),
        vendor=f.get("vendor", "Unknown"),
        tokenizer=best.get("tokenizer") or f.get("tokenizer", "unknown"),
        tier=best.get("tier", 2),
        context=best.get("context", 128000),
        capability=best.get("capability", 70),
        tps=tuple(best.get("tps") or (30.0, 120.0)),
        ttft=tuple(best.get("ttft") or (300.0, 2500.0)),
        agent=bool(best.get("agent", True)),
        reasoning=bool(best.get("reasoning", False)),
        cutoff=best.get("cutoff", ""),
        style=f.get("style", "cn_generic"),
        refusal=f.get("refusal", "cn_generic"),
        param_sig=f.get("param_sig", "unknown"),
        native_protocol=f.get("native_protocol", "openai"),
        matched=True,
        match_note=note,
        raw=best,
    )
    return info


def all_models() -> List[dict]:
    return load_json("models.json").get("models", [])


def families() -> Dict[str, dict]:
    return load_json("models.json").get("families", {})


# ---------------- 分词器 ----------------
TIKTOKEN_NAMES = ["cl100k_base", "o200k_base", "p50k_base", "r50k_base", "gpt2"]


def _enc(name: str):
    if name in _ENC:
        return _ENC[name]
    try:
        import tiktoken

        enc = tiktoken.get_encoding(name)
    except Exception:
        enc = None
    _ENC[name] = enc
    return enc


def tiktoken_count(name: str, text: str) -> Optional[int]:
    enc = _enc(name)
    if enc is None:
        return None
    try:
        return len(enc.encode(text or "", disallowed_special=()))
    except Exception:
        return None


def tiktoken_available() -> bool:
    return _enc("o200k_base") is not None


_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_WORD = re.compile(r"[A-Za-z]+")
_DIGIT = re.compile(r"\d+")


def approx_tokens(family_key: str, text: str) -> int:
    """非 OpenAI 家族的无分词器估算（字符类别系数）。"""
    data = load_json("tokenizer.json")
    ap = data.get("approx", {})
    key = family_key.replace("_approx", "")
    co = ap.get(key) or ap.get("unknown") or {"cjk": 0.9, "word": 1.25, "digit": 1.1, "punct": 0.55, "emoji": 1.8, "newline": 0.4, "space": 0.05}
    total = 0.0
    for ch in text or "":
        o = ord(ch)
        if o >= 0x1F300:
            total += co["emoji"]
        elif ch == "\n":
            total += co["newline"]
        elif ch in " \t":
            total += co["space"]
        elif _CJK.match(ch):
            total += co["cjk"]
        elif ch.isdigit():
            total += co["digit"] / 3.0
        elif ch.isalpha():
            total += co["word"] / 4.5
        else:
            total += co["punct"]
    # 词内合并补偿：英文按词算更准
    words = len(_WORD.findall(text or ""))
    digits = len(_DIGIT.findall(text or ""))
    total = total + words * (co["word"] - co["word"] / 4.5) + digits * (co["digit"] - co["digit"] / 3.0)
    return max(1, int(round(total)))


def openai_overhead() -> dict:
    return load_json("tokenizer.json").get("openai_overhead", {"per_message": 4, "priming": 3})


def expected_prompt_tokens(tokenizer: str, messages: List[dict]) -> Tuple[Optional[int], bool]:
    """返回 (期望 prompt_tokens, 是否精确)。"""
    ov = openai_overhead()
    per_msg = ov.get("per_message", 4)
    priming = ov.get("priming", 3)
    if tokenizer in TIKTOKEN_NAMES:
        enc = _enc(tokenizer)
        if enc is None:
            return None, False
        total = priming
        for m in messages:
            total += per_msg
            role = m.get("role") or "user"
            rt = ov.get("role_tokens", {}).get(role, 1)
            total += rt
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            total += len(enc.encode(content or "", disallowed_special=()))
            name = m.get("name")
            if name:
                total += len(enc.encode(str(name), disallowed_special=())) + 1
        return total, True
    if tokenizer == "unknown":
        return None, False
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        total += approx_tokens(tokenizer, content or "") + 4
    return total + 3, False


def estimate_tokens(text: str) -> int:
    n = tiktoken_count("o200k_base", text or "")
    if n:
        return n
    return max(1, len(text or "") // 3)


# ---------------- 校准库 ----------------
def load_calibration() -> dict:
    try:
        with open(CALIB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"version": 1, "entries": {}}


def save_calibration(data: dict) -> Path:
    USER_DIR.mkdir(parents=True, exist_ok=True)
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return CALIB_FILE


def calib_key(base_url: str, model: str) -> str:
    host = re.sub(r"^https?://", "", (base_url or "")).split("/")[0]
    return f"{host}::{model}"


def get_calib(base_url: str, model: str) -> Optional[dict]:
    return load_calibration().get("entries", {}).get(calib_key(base_url, model))


def calib_model_key(model: str) -> str:
    return _norm(model or "")


def get_calib_model(model: str) -> Optional[dict]:
    """按模型名取官方校准基线（跨中转站可用）。"""
    return load_calibration().get("by_model", {}).get(calib_model_key(model))


def save_calib_model(model: str, data: dict) -> Path:
    cal = load_calibration()
    cal.setdefault("by_model", {})[calib_model_key(model)] = data
    return save_calibration(cal)


# ---------------- 工具 ----------------
def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except (TypeError, ValueError):
        return default
