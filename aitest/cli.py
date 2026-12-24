"""命令行入口。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

from . import report as report_mod
from . import ui, updater
from .baseline import DATA_DIR, ROOT, USER_DIR, all_models, families, get_calib_model, match_model, save_calib_model
from .client import RelayClient
from .probes import Context, Finding
from .runner import MODULES, TITLES, run_all
from .scoring import GRADES, rescore, score

VERSION = report_mod.VERSION


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aitest",
        description="AI Agent 测试 · 中转站模型真伪指纹鉴定（检测掺水 / 换模型 / 降级）",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("-u", "--base-url", default=os.environ.get("AITEST_BASE_URL", ""), help="中转站地址，如 https://xxx.com/v1")
    p.add_argument("-k", "--api-key", default=os.environ.get("AITEST_API_KEY", ""), help="API Key")
    p.add_argument("-m", "--model", default=os.environ.get("AITEST_MODEL", ""), help="要测的模型名，如 gpt-4o / claude-sonnet-4-5")
    p.add_argument("--protocol", default="auto", choices=["auto", "openai", "anthropic", "gemini", "minimax"], help="协议，默认自动探测")
    p.add_argument("--mode", default="full", choices=["quick", "full", "deep"], help="quick≈40 次调用 / full≈110 次 / deep 额外测长上下文")
    p.add_argument("--only", default="", help="只跑指定探针，逗号分隔：" + ",".join(TITLES.keys()))
    p.add_argument("--skip", default="", help="跳过指定探针，逗号分隔")
    p.add_argument("--context", action="store_true", help="强制执行上下文窗口实测（费用较高）")
    p.add_argument("--max-context-tokens", type=int, default=128000, help="上下文实测上限")
    p.add_argument("--timeout", type=float, default=120.0, help="单次请求超时秒数")
    p.add_argument("--no-verify", action="store_true", help="关闭 TLS 校验（自签证书中转站用）")
    p.add_argument("--header", action="append", default=[], help="附加请求头，格式 'K: V'，可重复")
    p.add_argument("--report-dir", default=str(ROOT / "reports"), help="报告输出目录")
    p.add_argument("--json", default="", help="JSON 报告路径（默认自动生成）")
    p.add_argument("--md", default="", help="Markdown 报告路径（默认自动生成）")
    p.add_argument("--no-metrics", action="store_true", help="不打印各探针指标明细表")
    p.add_argument("--fail-under", type=float, default=0.0, help="信任度低于该值时退出码为 1（可用于 CI）")
    p.add_argument("--watch", type=float, default=0.0, help="每隔 N 分钟复测一次（抓『检测期白名单路由』）")
    p.add_argument("--watch-rounds", type=int, default=6, help="watch 模式总轮数")

    p.add_argument("--update", action="store_true", help="立即更新测试库")
    p.add_argument("--update-check", action="store_true", help="只检查是否有更新")
    p.add_argument("--update-url", default=os.environ.get("AITEST_UPDATE_URL", updater.DEFAULT_UPDATE_URL), help="测试库更新源")
    p.add_argument("--no-update-check", action="store_true", help="启动时不检查更新")
    p.add_argument("--import", dest="import_path", default="", help="从本地文件/目录导入测试库")
    p.add_argument("--rollback", action="store_true", help="回滚到上一次更新前的测试库")
    p.add_argument("--manifest", action="store_true", help="打印当前测试库清单")
    p.add_argument("--list-models", action="store_true", help="列出内置模型库")
    p.add_argument("--list-spoof", action="store_true", help="列出已知伪装手法与覆盖情况")
    p.add_argument("--calibrate", action="store_true", help="把本次结果存为该模型的官方基线（请用官方 key 跑）")
    p.add_argument("--mock", default="", help="用内置模拟中转站自测：honest/downgrade/crossvendor/selfhosted/cached/truncated")
    p.add_argument("--version", action="store_true", help="显示版本")
    return p


def _print_models(console: Console) -> None:
    from rich.table import Table

    fams = families()
    t = Table(title="内置模型库", box=None, header_style="bold cyan")
    for c in ("模型", "厂商", "家族", "分词器", "档位", "上下文", "推理", "Agent", "能力基线", "TPS 区间"):
        t.add_column(c)
    for m in all_models():
        fam = m.get("family", "other")
        t.add_row(
            m["id"],
            fams.get(fam, {}).get("vendor", fam),
            fam,
            m.get("tokenizer") or fams.get(fam, {}).get("tokenizer", ""),
            str(m.get("tier", "")),
            str(m.get("context", "")),
            "是" if m.get("reasoning") else "",
            "是" if m.get("agent") else "",
            str(m.get("capability", "")),
            "-".join(str(x) for x in (m.get("tps") or [])),
        )
    console.print(t)
    console.print(f"[grey70]共 {len(all_models())} 个模型；未收录的模型会按家族关键词推断并降低置信度。[/grey70]")


def _print_spoof(console: Console) -> None:
    from rich.table import Table

    cov = updater.spoof_coverage()
    t = Table(title=f"已知伪装手法库（{cov['total']} 条）", box=None, header_style="bold cyan")
    for c in ("编号", "手法", "严重度", "检测模块", "覆盖", "说明"):
        t.add_column(c, overflow="fold")
    style = {"covered": "green", "partial": "yellow", "uncovered": "red"}
    for x in cov["techniques"]:
        t.add_row(x["id"], x["name"], x.get("severity", ""), x.get("module", ""), Text_styled(x.get("status", ""), style.get(x.get("status", ""), "white")), x.get("desc", ""))
    console.print(t)
    c = cov["coverage"]
    console.print(f"[grey70]已覆盖 {c.get('covered', 0)} / 部分覆盖 {c.get('partial', 0)} / 未覆盖 {c.get('uncovered', 0)}[/grey70]")


def Text_styled(text: str, style: str):
    from rich.text import Text

    return Text(text, style=style)


def _parse_headers(items: List[str]) -> Dict[str, str]:
    out = {}
    for it in items:
        if ":" in it:
            k, v = it.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _do_update(console: Console, args) -> None:
    if args.manifest:
        console.print_json(data=updater.local_manifest())
        return
    if args.rollback:
        r = updater.rollback()
        console.print_json(data=r)
        return
    if args.import_path:
        r = updater.import_pack(args.import_path)
        console.print_json(data=r)
        return
    if args.update_check:
        r = updater.check_update(args.update_url)
        console.print_json(data=r)
        return
    if args.update:
        r = updater.apply_update(args.update_url, force=True)
        console.print_json(data={k: v for k, v in r.items() if k != "check"})
        return


def _compare_calibration(model_name: str, results, trust) -> List[Finding]:
    """与官方校准基线对比，生成额外发现。"""
    base = get_calib_model(model_name)
    out: List[Finding] = []
    if not base:
        return out
    by_key = {r.key: r for r in results}
    tk = by_key.get("tokenizer")
    ref = (base.get("tokenizer") or {}).get("observed") or {}
    if tk and ref:
        cur = tk.raw.get("observed_prompt_tokens") or {}
        common = [k for k in cur if k in ref]
        if common:
            diffs = [cur[k] - ref[k] for k in common]
            bad = [k for k in common if abs(cur[k] - ref[k]) >= 3]
            if bad:
                out.append(Finding("critical", "CALIB_TOKENIZER_DIFF", "与官方基线的分词计数不一致", f"{len(bad)}/{len(common)} 个探针偏差 ≥3 token（例：{bad[0]} 官方 {ref[bad[0]]} / 实测 {cur[bad[0]]}）。", penalty=18.0, detail=bad[:6]))
            else:
                out.append(Finding("ok", "CALIB_TOKENIZER_SAME", "与官方基线的分词计数一致", f"{len(common)} 个探针全部吻合。"))
    cap = by_key.get("capability")
    if cap and base.get("capability") is not None:
        d = cap.metrics.get("observed_capability", 0) - base["capability"]
        if d <= -12:
            out.append(Finding("critical", "CALIB_CAPABILITY_DIFF", "能力显著低于官方基线", f"实测 {cap.metrics.get('observed_capability')}，官方基线 {base['capability']}（低 {abs(d):.1f}）。", penalty=14.0))
        elif d >= 12:
            out.append(Finding("info", "CALIB_CAPABILITY_HIGHER", "能力高于官方基线", f"实测 {cap.metrics.get('observed_capability')}，官方基线 {base['capability']}。"))
        else:
            out.append(Finding("ok", "CALIB_CAPABILITY_SAME", "能力与官方基线一致", f"实测 {cap.metrics.get('observed_capability')}，官方 {base['capability']}。"))
    pf = by_key.get("perf")
    if pf and base.get("tps"):
        cur = pf.metrics.get("tps_median") or 0
        ref_tps = base["tps"]
        if ref_tps and cur:
            ratio = cur / ref_tps
            if ratio >= 1.8:
                out.append(Finding("warn", "CALIB_TPS_FASTER", "速度明显快于官方基线", f"实测 {cur:.0f} tok/s，官方 {ref_tps:.0f} tok/s（{ratio:.1f} 倍）。常见于被换成更小模型。", penalty=8.0))
            elif ratio <= 0.45:
                out.append(Finding("warn", "CALIB_TPS_SLOWER", "速度明显慢于官方基线", f"实测 {cur:.0f} tok/s，官方 {ref_tps:.0f} tok/s（{ratio:.2f} 倍）。", penalty=4.0))
            else:
                out.append(Finding("ok", "CALIB_TPS_SAME", "速度与官方基线相符", f"实测 {cur:.0f} tok/s，官方 {ref_tps:.0f} tok/s。"))
    return out


def _save_calibration(model_name: str, base_url: str, results) -> None:
    by_key = {r.key: r for r in results}
    data = {
        "source": base_url,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tokenizer": {"observed": (by_key.get("tokenizer").raw.get("observed_prompt_tokens") if by_key.get("tokenizer") else {})},
        "capability": (by_key.get("capability").metrics.get("observed_capability") if by_key.get("capability") else None),
        "tps": (by_key.get("perf").metrics.get("tps_median") if by_key.get("perf") else None),
        "style": (by_key.get("style").metrics.get("avg_features") if by_key.get("style") else None),
        "params": (by_key.get("params").metrics.get("observed") if by_key.get("params") else None),
    }
    path = save_calib_model(model_name, data)
    return path


def run_once(args, console: Console, base_url: str, api_key: str, model_name: str, quiet: bool = False):
    model = match_model(model_name)
    client = RelayClient(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        protocol=args.protocol,
        timeout=args.timeout,
        verify=not args.no_verify,
        extra_headers=_parse_headers(args.header),
    )
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    skip = [x.strip() for x in args.skip.split(",") if x.strip()]
    total_modules = len([m for m in MODULES if (not only or m.KEY in only) and (not skip or m.KEY not in skip)])

    t0 = time.perf_counter()
    results = []
    with ui.Dashboard(console, subtitle=f"{model_name} @ {base_url}") as dash:
        def progress(text: str) -> None:
            dash.status(text)

        def log(text: str) -> None:
            dash.log(text)

        ctx = Context(
            client=client,
            model=model,
            mode=args.mode,
            progress=progress,
            log=log,
            calib=get_calib_model(model_name),
            budget_calls=100000,
            flags={"context": args.context, "max_context_tokens": args.max_context_tokens},
        )
        dash.status("协议探测中…")
        dash.progress(0, total_modules, "探针")
        done = 0
        for mod in MODULES:
            key = mod.KEY
            if only and key not in only:
                continue
            if skip and key in skip:
                continue
            dash.progress(done, total_modules, TITLES.get(key, key))
            dash.status(f"{TITLES.get(key, key)}")
            res = mod.run(ctx)
            res.key = key
            results.append(res)
            if key == "tokenizer":
                ctx.shared["tokenizer_observed"] = res.raw.get("observed_prompt_tokens", {})
            crit = sum(1 for f in res.findings if f.level == "critical")
            warn = sum(1 for f in res.findings if f.level == "warn")
            dash.log(f"{'✖' if crit else ('!' if warn else '✓')} {TITLES.get(key, key)}：得分 {res.score:.0f}　强证据 {crit}　异常 {warn}")
            done += 1
        dash.progress(total_modules, total_modules, "评分中")
        dash.status("汇总评分…")
        trust = score(results, model)
        extra_findings = _compare_calibration(model_name, results, trust)
        if extra_findings:
            trust = rescore(trust, extra_findings)
        dash.finish(f"完成 · 信任度 {trust.trust}%（{trust.grade}）")

    elapsed = time.perf_counter() - t0
    payload = report_mod.build_payload(
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
        model=model,
        results=results,
        trust=trust,
        client_stats=client.stats(),
        mode=args.mode,
        elapsed_s=elapsed,
    )
    client.close()

    rdir = Path(args.report_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe_model = _safe_name(model_name)
    jpath = Path(args.json) if args.json else rdir / f"{safe_model}-{stamp}.json"
    mpath = Path(args.md) if args.md else rdir / f"{safe_model}-{stamp}.md"
    report_mod.write_json(jpath, payload)
    report_mod.write_markdown(mpath, payload)

    if not quiet:
        ui.print_report(console, payload, results, trust, show_metrics=not args.no_metrics)
        console.print()
        console.print(f"[bold green]JSON 报告：[/bold green]{jpath}")
        console.print(f"[bold green]Markdown：[/bold green]{mpath}")

    if args.calibrate:
        path = _save_calibration(model_name, base_url, results)
        console.print(f"[bold cyan]已保存为该模型的官方基线：[/bold cyan]{path}")

    return trust, payload, jpath, mpath


def _safe_name(name: str) -> str:
    import re as _re

    return _re.sub(r"[^A-Za-z0-9._-]+", "_", name or "model")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()

    if args.version:
        console.print(f"AI Agent 测试 v{VERSION}")
        return 0
    if args.list_models:
        _print_models(console)
        return 0
    if args.list_spoof:
        _print_spoof(console)
        return 0
    if args.update or args.update_check or args.manifest or args.rollback or args.import_path:
        _do_update(console, args)
        return 0

    # 测试库清单自检
    try:
        updater.write_manifest()
    except Exception:
        pass

    base_url, api_key, model_name = args.base_url, args.api_key, args.model
    mock_srv = None
    if args.mock:
        from . import mockrelay

        mock_srv, base_url, _ = mockrelay.start(args.mock)
        api_key = api_key or "sk-mock-key"
        model_name = model_name or mockrelay.PERSONAS[args.mock].model
        console.print(f"[bold yellow]已启动内置模拟中转站：[/bold yellow]人格 {args.mock} · {base_url}")

    if not base_url or not model_name:
        console.print("[bold red]缺少参数：[/bold red]需要 --base-url 与 --model（或设置环境变量 AITEST_BASE_URL / AITEST_MODEL）")
        console.print("用 --help 查看全部参数；用 --mock honest 可以在没有 key 的情况下自测。")
        return 2

    # 启动时检查测试库更新
    if not args.no_update_check and not args.mock:
        chk = updater.check_update(args.update_url)
        if chk.get("ok") and chk.get("changed"):
            console.print(f"[yellow]测试库有更新（{chk.get('local_version')} → {chk.get('remote_version')}），正在拉取…[/yellow]")
            updater.apply_update(args.update_url)
        elif chk.get("ok"):
            console.print(f"[grey70]测试库 v{chk.get('local_version')} 已是最新（{chk.get('local_updated_at')}）[/grey70]")
        else:
            console.print(f"[grey70]测试库更新检查跳过：{chk.get('error')}[/grey70]")

    if args.watch and args.watch > 0:
        history = []
        for i in range(max(1, args.watch_rounds)):
            if i > 0 and not args.no_update_check:
                chk = updater.check_update(args.update_url)
                if chk.get("ok") and chk.get("changed"):
                    updater.apply_update(args.update_url)
                    console.print("[yellow]测试库已更新[/yellow]")
            trust, payload, jp, mp = run_once(args, console, base_url, api_key, model_name, quiet=True)
            history.append((time.strftime("%H:%M:%S"), trust.trust, trust.grade, trust.tamper_kind))
            console.print(f"[bold]第 {i + 1}/{args.watch_rounds} 轮[/bold]　信任度 {trust.trust}%　{trust.grade}　{trust.tamper_kind}　→ {jp.name}")
            if i < args.watch_rounds - 1:
                time.sleep(args.watch * 60)
        from rich.table import Table

        t = Table(title="watch 复测历史（抓『检测期白名单路由』）", box=None, header_style="bold cyan")
        for c in ("时间", "信任度", "评级", "掺水类型"):
            t.add_column(c)
        for h in history:
            t.add_row(*[str(x) for x in h])
        console.print(t)
        trusts = [h[1] for h in history]
        if max(trusts) - min(trusts) >= 15:
            console.print("[bold red]不同轮次信任度差异 ≥15%，说明中转站会根据时间/流量切换后端。[/bold red]")
        return 0

    trust, payload, jp, mp = run_once(args, console, base_url, api_key, model_name)
    if mock_srv:
        mock_srv.shutdown()
    if args.fail_under and trust.trust < args.fail_under:
        console.print(f"[bold red]信任度 {trust.trust}% 低于阈值 {args.fail_under}%[/bold red]")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
