"""能力基线探针：自动判分题库 + 代码执行沙箱，用来抓『降级换模型』与『量化降智』。"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..baseline import USER_DIR, all_models, load_json
from . import Context, ProbeResult, new, timed

KEY = "capability"
TITLE = "能力基线（降智检测）"
WEIGHT = 18.0

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
DANGEROUS = re.compile(
    r"\b(os|subprocess|shutil|socket|requests|urllib|httpx|pathlib|ctypes|multiprocessing|threading|pickle|importlib)\b"
    r"|__import__|\beval\(|\bexec\(|open\(|\bsys\.exit\b|input\(",
    re.I,
)


def _clean(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\n", "", t)
    t = re.sub(r"\n```$", "", t)
    return t.strip()


def _numbers(text: str) -> List[float]:
    out = []
    for m in NUM_RE.findall(text or ""):
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


def _extract_code(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, re.S)
    if m:
        return m.group(1)
    idx = t.find("def ")
    if idx >= 0:
        return t[idx:]
    return t


def _run_code(code: str, func: str, cases: List[dict], timeout: float = 20.0) -> Tuple[bool, str]:
    if DANGEROUS.search(code):
        return False, "代码含危险调用（os/subprocess/open/eval 等），拒绝执行"
    if f"def {func}" not in code:
        return False, f"代码里没有 def {func}"
    harness = code + "\n\nimport json as _json\n\n_CASES = " + json.dumps(cases, ensure_ascii=False) + f"\n\ndef _main():\n    _out = []\n    for _c in _CASES:\n        try:\n            _v = {func}(*_c['args'])\n            _out.append({{'ok': True, 'match': bool(_v == _c['expect']), 'value': repr(_v)[:80]}})\n        except Exception as _e:\n            _out.append({{'ok': False, 'match': False, 'value': f'{{type(_e).__name__}}: {{_e}}'}})\n    print('__RESULT__' + _json.dumps(_out, ensure_ascii=False))\n\n_main()\n"
    tmpdir = USER_DIR / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=str(tmpdir))) / "case.py"
    path.write_text(harness, encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=timeout, cwd=str(tmpdir))
    except subprocess.TimeoutExpired:
        return False, f"执行超时（>{timeout:.0f}s）"
    except Exception as e:
        return False, f"执行失败：{type(e).__name__}: {e}"
    out = (p.stdout or "") + (p.stderr or "")
    marker = out.find("__RESULT__")
    try:
        path.unlink()
        path.parent.rmdir()
    except Exception:
        pass
    if marker < 0:
        return False, ("无结果输出：" + out.strip().replace("\n", " ")[:120]) or "无输出"
    try:
        results = json.loads(out[marker + 10 :].splitlines()[0])
    except Exception as e:
        return False, f"结果解析失败：{e}"
    bad = [r for r in results if not r.get("match")]
    if not bad:
        return True, f"{len(results)}/{len(results)} 用例通过"
    return False, "未通过用例：" + "；".join(f"得到 {b.get('value')}" for b in bad[:2])


def grade(item: dict, text: str) -> Tuple[bool, str]:
    chk = item["check"]
    t = _clean(text)
    typ = chk["type"]
    if typ in ("number", "number_last"):
        nums = _numbers(t)
        if not nums:
            return False, "没有数字"
        val = nums[0] if typ == "number" else nums[-1]
        exp = float(chk["value"])
        ok = abs(val - exp) < 1e-6
        return ok, f"答 {val:g}，期望 {exp:g}"
    if typ == "regex":
        ok = bool(re.search(chk["pattern"], t, re.S | re.I))
        return ok, "正则命中" if ok else f"未命中 /{chk['pattern'][:40]}/"
    if typ == "contains_any":
        vals = chk["values"]
        hit = any(v.lower() in t.lower() for v in vals)
        rest = t
        for v in vals:
            rest = rest.replace(v, "").replace(v.lower(), "").replace(v.upper(), "")
        rej = [r for r in chk.get("reject") or [] if r.lower() in rest.lower()]
        ok = hit and not rej
        return ok, ("命中 " + vals[0]) if ok else ("含否定词 " + ",".join(rej) if rej else "未命中")
    if typ == "words":
        words = [w for w in re.split(r"\s+", t) if w]
        ok = len(words) == chk["count"]
        note = f"{len(words)} 个词，期望 {chk['count']}"
        if ok and chk.get("no_punct") and re.search(r"[.,!?;:，。！？；：、\"'“”]", t):
            ok = False
            note += "；含标点"
        return ok, note
    if typ == "lines":
        lines = [l for l in t.splitlines() if l.strip()]
        ok = len(lines) == chk["count"] and all(re.match(chk["pattern"], l) for l in lines)
        return ok, f"{len(lines)} 行，期望 {chk['count']} 行且格式匹配"
    if typ == "json_keys":
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return False, "没有 JSON 对象"
        try:
            obj = json.loads(m.group(0))
        except Exception as e:
            return False, f"JSON 解析失败：{e}"
        for k, typ_name in chk["keys"].items():
            if k not in obj:
                return False, f"缺键 {k}"
            v = obj[k]
            if typ_name == "str" and not isinstance(v, str):
                return False, f"{k} 不是字符串"
            if typ_name == "int" and not isinstance(v, int):
                return False, f"{k} 不是整数"
        return True, "JSON 结构正确"
    if typ == "no_char":
        if len(t) < chk.get("min_len", 1):
            return False, "回答太短"
        bad = [c for c in chk["chars"] if c in t]
        return (not bad), ("不含禁用字符" if not bad else f"含禁用字符 {bad}")
    if typ == "code_exec":
        code = _extract_code(text or "")
        return _run_code(code, chk["func"], chk["cases"])
    return False, f"未知判分类型 {typ}"


@timed
def run(ctx: Context) -> ProbeResult:
    res = new(KEY, TITLE, WEIGHT)
    client = ctx.client
    model = ctx.model
    bank = load_json("capability_bank.json").get("items", [])

    if ctx.mode == "quick":
        # quick 档：基础题 + 一批高区分度题，否则测不出降级
        discriminators = {
            "cap_sum35", "cap_prime20", "cap_boxes", "cap_coin", "cap_fib100",
            "cap_exec_two_sum", "cap_words7", "cap_exec_pal", "cap_py_closure", "cap_no_e",
        }
        items = [i for i in bank if i.get("difficulty", 2) <= 1 or i["id"] in discriminators]
    else:
        items = list(bank)
    if ctx.flags.get("only_categories"):
        cats = set(ctx.flags["only_categories"])
        items = [i for i in items if i["cat"] in cats]

    rows: List[Dict[str, Any]] = []
    passed = 0.0
    total = 0.0
    cat_stat: Dict[str, List[int]] = {}
    failures: List[str] = []

    for idx, item in enumerate(items, 1):
        ctx.say(f"能力题 {idx}/{len(items)} · {item['id']}")
        max_tokens = 700 if item["check"]["type"] == "code_exec" else 260
        r = client.ask(item["prompt"], max_tokens=max_tokens, temperature=0)
        text = r.text or ""
        if not r.ok:
            ok, note = False, f"请求失败 {r.status}：{r.error[:80]}"
        else:
            ok, note = grade(item, text)
        w = float(item.get("weight", 1.0))
        total += w
        if ok:
            passed += w
        else:
            failures.append(item["id"])
        cs = cat_stat.setdefault(item["cat"], [0, 0])
        cs[0] += 1
        cs[1] += 1 if ok else 0
        rows.append(
            {
                "题号": item["id"],
                "类别": item["cat"],
                "难度": item.get("difficulty", 2),
                "结果": "✓" if ok else "✗",
                "判分说明": note[:70],
                "回答摘要": _clean(text)[:70].replace("\n", " "),
                "耗时ms": int(r.elapsed_ms),
            }
        )

    obs = (passed / total * 100.0) if total else 0.0
    res.metrics["items_total"] = len(items)
    res.metrics["items_passed"] = sum(1 for r in rows if r["结果"] == "✓")
    res.metrics["observed_capability"] = round(obs, 1)
    res.metrics["expected_capability"] = model.capability
    res.metrics["category_stats"] = {k: f"{v[1]}/{v[0]}" for k, v in cat_stat.items()}
    res.raw["failures"] = failures

    # 与模型库比对，推断最像哪个模型
    cands = []
    for m in all_models():
        cap = m.get("capability", 70)
        dist = abs(cap - obs)
        fam_bonus = 0 if m.get("family") == model.family else 6
        cands.append((dist + fam_bonus, m["id"], m.get("family"), cap))
    cands.sort()
    res.metrics["closest_models"] = [{"id": c[1], "family": c[2], "capability": c[3], "distance": round(c[0], 1)} for c in cands[:5]]

    delta = obs - model.capability
    res.metrics["capability_delta"] = round(delta, 1)
    if delta <= -15:
        res.add("critical", "CAPABILITY_FAR_BELOW", "能力显著低于该模型应有水平", f"实测 {obs:.0f} 分，模型库基线 {model.capability} 分（低 {abs(delta):.0f}）。最像：{cands[0][1]}（基线 {cands[0][3]}）。", penalty=16.0, closest=cands[0][1])
    elif delta <= -8:
        res.add("warn", "CAPABILITY_BELOW", "能力低于该模型应有水平", f"实测 {obs:.0f} 分，基线 {model.capability} 分（低 {abs(delta):.0f}）。可能是降级或量化版。", penalty=8.0, closest=cands[0][1])
    elif delta >= 14:
        res.add("info", "CAPABILITY_ABOVE", "能力高于模型库基线", f"实测 {obs:.0f} 分，基线 {model.capability} 分。可能是更新版本，或模型库数据过时。")
    else:
        res.add("ok", "CAPABILITY_MATCH", "能力与该模型应有水平相符", f"实测 {obs:.0f} 分，基线 {model.capability} 分。")

    classic = [i for i in ("cap_911", "cap_strawberry", "cap_parallel") if i in failures]
    if classic:
        res.add("info", "CLASSIC_FAIL", "经典降智题答错", f"答错：{', '.join(classic)}。这些题在旗舰模型上通常稳定通过。")

    res.score = round(obs, 1)
    res.confidence = 0.8 if len(items) >= 25 else (0.6 if len(items) >= 12 else 0.4)
    res.table(["题号", "类别", "难度", "结果", "判分说明", "回答摘要", "耗时ms"], rows)
    return res
