"""终端界面：顶部动态图标（Live 刷新）+ 进度 + 全量证据表格 + 信任度仪表。"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .probes import ProbeResult
from .scoring import TrustReport

TITLE = "AI Agent 测试"

GLYPHS = [
    ("▛▀▜", "▌░▐", "▙▄▟"),
    ("▛▀▜", "▌▒▐", "▙▄▟"),
    ("▛▀▜", "▌▓▐", "▙▄▟"),
    ("▛▀▜", "▌█▐", "▙▄▟"),
    ("▛▀▜", "▌▓▐", "▙▄▟"),
    ("▛▀▜", "▌▒▐", "▙▄▟"),
]
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
PALETTE = ["bright_cyan", "cyan", "bright_blue", "blue", "bright_magenta", "magenta"]
LEVEL_STYLE = {"critical": "bold red", "warn": "yellow", "info": "cyan", "ok": "green"}
LEVEL_ICON = {"critical": "✖", "warn": "!", "info": "i", "ok": "✓"}


class Banner:
    """顶部动态图标：扫描方块 + 渐变标题 + 旋转指示 + 扫描条。"""

    def __init__(self, title: str = TITLE, subtitle: str = "模型真伪指纹鉴定"):
        self.title = title
        self.subtitle = subtitle
        self.status = "待命"
        self.frame = 0
        self.state = "idle"

    def tick(self) -> None:
        self.frame += 1

    def _bar(self, width: int = 26) -> Text:
        pos = self.frame % (width * 2)
        if pos >= width:
            pos = width * 2 - pos - 1
        t = Text()
        for i in range(width):
            if i == pos:
                t.append("█", style="bold bright_white")
            elif abs(i - pos) == 1:
                t.append("▓", style=PALETTE[(self.frame + i) % len(PALETTE)])
            elif abs(i - pos) == 2:
                t.append("▒", style=PALETTE[(self.frame + i) % len(PALETTE)])
            else:
                t.append("░", style="grey37")
        return t

    def render(self) -> Panel:
        g = GLYPHS[self.frame % len(GLYPHS)]
        glyph = Text("\n".join(g), style="bold bright_cyan")
        title = Text()
        for i, ch in enumerate(self.title):
            title.append(ch, style=f"bold {PALETTE[(i + self.frame) % len(PALETTE)]}")
        sub = Text(self.subtitle, style="grey70")
        spin = SPIN[self.frame % len(SPIN)] if self.state == "running" else ("✓" if self.state == "done" else "•")
        status = Text(f"{spin} {self.status}", style="white")
        right = Text()
        right.append(title)
        right.append("\n")
        right.append(sub)
        right.append("\n")
        right.append(status)
        right.append("\n")
        right.append(self._bar())
        grid = Table.grid(padding=(0, 2))
        grid.add_column(justify="center", width=5)
        grid.add_column()
        grid.add_row(glyph, right)
        return Panel(grid, border_style=PALETTE[self.frame % len(PALETTE)], box=box.ROUNDED, padding=(0, 1), title="[grey70]动态指纹扫描[/grey70]", title_align="right")


class Dashboard:
    """Live 仪表：顶部图标常驻并持续动画，下方显示进度与最近日志。"""

    def __init__(self, console: Console, subtitle: str = "模型真伪指纹鉴定"):
        self.console = console
        self.banner = Banner(subtitle=subtitle)
        self.lines: List[str] = []
        self.progress_label = ""
        self.progress_done = 0
        self.progress_total = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.live: Optional[Live] = None
        self.enabled = console.is_terminal

    def _render(self):
        with self._lock:
            parts: List[Any] = [self.banner.render()]
            if self.progress_total:
                w = 40
                done = int(w * self.progress_done / max(1, self.progress_total))
                bar = Text()
                bar.append("█" * done, style="bright_cyan")
                bar.append("░" * (w - done), style="grey37")
                bar.append(f"  {self.progress_done}/{self.progress_total}  {self.progress_label}", style="white")
                parts.append(bar)
            if self.lines:
                parts.append(Text("\n".join(self.lines[-8:]), style="grey70"))
            return Group(*parts)

    def _tick_loop(self) -> None:
        while not self._stop.wait(0.1):
            with self._lock:
                self.banner.tick()

    def __enter__(self) -> "Dashboard":
        if self.enabled:
            self.live = Live(get_renderable=self._render, console=self.console, refresh_per_second=10, transient=False)
            self.live.start()
            self._thread = threading.Thread(target=self._tick_loop, daemon=True)
            self._thread.start()
        else:
            self.console.print(self.banner.render())
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.live:
            self.live.stop()

    def status(self, text: str) -> None:
        with self._lock:
            self.banner.status = text
            self.banner.state = "running"

    def progress(self, done: int, total: int, label: str = "") -> None:
        with self._lock:
            self.progress_done = done
            self.progress_total = total
            self.progress_label = label

    def log(self, text: str) -> None:
        with self._lock:
            self.lines.append(text[:200])
            if len(self.lines) > 40:
                self.lines = self.lines[-40:]

    def finish(self, text: str = "完成") -> None:
        with self._lock:
            self.banner.status = text
            self.banner.state = "done"


# ---------------- 报告渲染 ----------------
def kv_table(title: str, data: Dict[str, Any], max_val: int = 160) -> Table:
    t = Table(title=title, box=box.SIMPLE_HEAD, show_lines=False, header_style="bold cyan", expand=False)
    t.add_column("指标", style="cyan", no_wrap=True)
    t.add_column("值", style="white", overflow="fold")
    for k, v in data.items():
        if isinstance(v, (dict, list)):
            s = json.dumps(v, ensure_ascii=False, default=str)
            if len(s) > max_val:
                s = s[:max_val] + "…"
        else:
            s = str(v)
        t.add_row(str(k), s)
    return t


def rows_table(columns: List[str], rows: List[Dict[str, Any]], title: str = "", max_rows: int = 200) -> Table:
    t = Table(title=title or None, box=box.SIMPLE_HEAD, header_style="bold cyan", show_lines=False, expand=False)
    for c in columns:
        t.add_column(str(c), overflow="fold")
    for r in rows[:max_rows]:
        cells = []
        for c in columns:
            v = r.get(c, "")
            s = str(v)
            if len(s) > 120:
                s = s[:120] + "…"
            cells.append(s)
        t.add_row(*cells)
    if len(rows) > max_rows:
        t.caption = f"仅显示前 {max_rows} 行，共 {len(rows)} 行（完整数据见 JSON 报告）"
    return t


def dims_table(trust: TrustReport) -> Table:
    t = Table(title="各维度得分", box=box.ROUNDED, header_style="bold cyan")
    for c in ("维度", "得分", "权重", "置信度", "扣分", "状态"):
        t.add_column(c, justify="right" if c in ("得分", "权重", "置信度", "扣分") else "left")
    for d in trust.dims:
        sc = d["得分"]
        style = "green" if sc >= 80 else ("yellow" if sc >= 60 else "red")
        t.add_row(
            d["维度"],
            Text(f"{sc}", style=style),
            str(d["权重"]),
            str(d["置信度"]),
            Text(f"-{d['扣分']}" if d["扣分"] else "-", style="red" if d["扣分"] else "grey70"),
            d["状态"],
        )
    return t


def findings_table(trust: TrustReport) -> Table:
    t = Table(title="关键发现（按严重度排序）", box=box.ROUNDED, header_style="bold cyan", show_lines=False)
    t.add_column("", width=2)
    t.add_column("级别", width=8)
    t.add_column("发现", style="bold", overflow="fold")
    t.add_column("说明", overflow="fold")
    t.add_column("扣分", justify="right", width=6)
    for f in trust.findings:
        t.add_row(
            Text(LEVEL_ICON.get(f.level, "?"), style=LEVEL_STYLE.get(f.level, "white")),
            Text(f.level, style=LEVEL_STYLE.get(f.level, "white")),
            f.title,
            f.detail,
            Text(f"-{f.penalty}" if f.penalty else "", style="red" if f.penalty else "grey70"),
        )
    return t


def trust_panel(trust: TrustReport) -> Panel:
    color = {"green": "green", "cyan": "cyan", "yellow": "yellow", "red": "red"}.get(trust.grade_color, "white")
    w = 48
    filled = int(w * trust.trust / 100.0)
    bar = Text()
    bar.append("█" * filled, style=f"bold {color}")
    bar.append("░" * (w - filled), style="grey37")
    body = Group(
        Text(f"信任度  {trust.trust}%", style=f"bold {color}"),
        bar,
        Text(f"评级：{trust.grade}　·　{trust.grade_desc}", style=color),
        Text(f"基础分 {trust.base_score}　−　红旗扣分 {trust.penalty_total}　=　{trust.trust}", style="white"),
        Text(f"判定置信度：{trust.confidence}（{trust.confidence_label}）　·　掺水类型：{trust.tamper_kind}", style="white"),
        Text(trust.summary, style="bold"),
    )
    return Panel(body, title="最终结论", border_style=color, box=box.DOUBLE)


def guess_panel(trust: TrustReport) -> Optional[Panel]:
    g = trust.guess or {}
    if not g.get("evidence"):
        return None
    lines = [Text("实际模型推断（证据链）", style="bold cyan")]
    for e in g["evidence"]:
        lines.append(Text(f"· {e}", style="white"))
    if g.get("votes"):
        lines.append(Text("投票：" + "、".join(f"{k}({v})" for k, v in g["votes"]), style="grey70"))
    for c in g.get("conflicts") or []:
        lines.append(Text("⚠ " + c, style="yellow"))
    return Panel(Group(*lines), title="推断", border_style="cyan", box=box.ROUNDED)


def target_panel(payload: Dict[str, Any]) -> Panel:
    tg = payload["target"]
    mr = payload["model_registry"]
    env = payload["environment"]
    lines = [
        Text(f"中转站：{tg['base_url']}", style="white"),
        Text(f"密钥：{tg['api_key']}　模型：{tg['model']}", style="white"),
        Text(f"协议/端点：{tg['protocol']} · {tg['endpoint']}", style="grey70"),
        Text(
            f"模型库：{mr['vendor']} / {mr['family']} / {mr['tokenizer']} / {mr['tier_name']} / 上下文 {mr['context']} / 推理={mr['reasoning']} / Agent={mr['agent']}（{mr['match_note']}）",
            style="grey70",
        ),
        Text(
            f"工具 v{payload['tool']['version']}　模式 {payload['tool']['mode']}　Python {env['python']}　rich {env['rich']}　httpx {env['httpx']}　tiktoken {env['tiktoken']}",
            style="grey50",
        ),
    ]
    return Panel(Group(*lines), title="测试目标", border_style="bright_cyan", box=box.ROUNDED)


def print_probe(console: Console, r: ProbeResult, show_metrics: bool = True) -> None:
    head = Text()
    head.append(f"{r.title}", style="bold cyan")
    head.append(f"　得分 {r.score:.1f}　权重 {r.weight}　置信度 {r.confidence}　{r.duration_ms / 1000:.1f}s", style="grey70")
    console.print(head)
    if r.note:
        console.print(Text(f"  备注：{r.note}", style="yellow"))
    if r.columns and r.rows:
        console.print(rows_table(r.columns, r.rows))
    if show_metrics and r.metrics:
        console.print(kv_table(f"{r.key} 指标明细", r.metrics))


def print_report(console: Console, payload: Dict[str, Any], results: List[ProbeResult], trust: TrustReport, show_metrics: bool = True) -> None:
    console.print()
    console.print(target_panel(payload))
    console.print()
    console.print(trust_panel(trust))
    gp = guess_panel(trust)
    if gp:
        console.print(gp)
    console.print()
    console.print(dims_table(trust))
    console.print()
    console.print(findings_table(trust))
    console.print()
    console.rule("[bold cyan]全量证据明细[/bold cyan]")
    for r in results:
        console.print()
        print_probe(console, r, show_metrics=show_metrics)
    console.print()
    stats = payload.get("client_stats", {})
    console.print(kv_table("调用统计", stats))
