"""探针模块基类与结果结构。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..baseline import ModelInfo


@dataclass
class Finding:
    level: str  # ok / info / warn / critical
    code: str
    title: str
    detail: str = ""
    penalty: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeResult:
    key: str
    title: str
    weight: float
    score: float = 0.0
    confidence: float = 0.0
    status: str = "ok"  # ok / partial / skipped / error
    metrics: Dict[str, Any] = field(default_factory=dict)
    columns: List[str] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    note: str = ""

    def add(self, level: str, code: str, title: str, detail: str = "", penalty: float = 0.0, **evidence: Any) -> Finding:
        f = Finding(level=level, code=code, title=title, detail=detail, penalty=penalty, evidence=evidence)
        self.findings.append(f)
        return f

    def penalty_total(self) -> float:
        return sum(f.penalty for f in self.findings)

    def table(self, columns: List[str], rows: List[Dict[str, Any]]) -> None:
        self.columns = columns
        self.rows = rows


@dataclass
class Context:
    client: Any
    model: ModelInfo
    mode: str = "full"  # quick / full / deep
    progress: Optional[Callable[[str], None]] = None
    log: Optional[Callable[[str], None]] = None
    calib: Optional[dict] = None
    budget_calls: int = 400
    seed: int = 20261225
    flags: Dict[str, Any] = field(default_factory=dict)
    shared: Dict[str, Any] = field(default_factory=dict)  # 跨探针共享数据

    def say(self, text: str) -> None:
        if self.progress:
            try:
                self.progress(text)
            except Exception:
                pass

    def note(self, text: str) -> None:
        if self.log:
            try:
                self.log(text)
            except Exception:
                pass

    def budget_left(self) -> int:
        return self.budget_calls - getattr(self.client, "call_count", 0)


def timed(fn: Callable[[Context], ProbeResult]) -> Callable[[Context], ProbeResult]:
    def wrapper(ctx: Context) -> ProbeResult:
        t0 = time.perf_counter()
        try:
            res = fn(ctx)
        except Exception as e:  # 单个探针崩了不影响整体
            res = ProbeResult(key=getattr(fn, "__module__", "probe").split(".")[-1], title=getattr(fn, "name", "probe"), weight=0.0, status="error", note=f"探针异常：{type(e).__name__}: {e}")
            res.add("warn", "PROBE_CRASH", "探针执行异常", f"{type(e).__name__}: {e}")
            return res
        res.duration_ms = (time.perf_counter() - t0) * 1000
        return res

    wrapper.__name__ = fn.__name__
    wrapper.__module__ = fn.__module__
    return wrapper


def new(key: str, title: str, weight: float) -> ProbeResult:
    return ProbeResult(key=key, title=title, weight=weight)
