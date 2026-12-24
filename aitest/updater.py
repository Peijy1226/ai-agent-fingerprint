"""测试库热更新：远程清单比对 → 差异下载 → sha256 校验 → 备份 → 生效 → 可回滚。"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .baseline import DATA_DIR, USER_DIR, reload_data

DEFAULT_UPDATE_URLS = [
    "https://cdn.jsdelivr.net/gh/Peijy1226/ai-agent-fingerprint@main/data/manifest.json",
    "https://raw.githubusercontent.com/Peijy1226/ai-agent-fingerprint/main/data/manifest.json",
    "https://ghproxy.net/https://raw.githubusercontent.com/Peijy1226/ai-agent-fingerprint/main/data/manifest.json",
]
DEFAULT_UPDATE_URL = DEFAULT_UPDATE_URLS[0]
LOG_FILE = USER_DIR / "update_log.json"
BACKUP_DIR = USER_DIR / "backup"


def _sources(url: str = "") -> List[str]:
    out: List[str] = []
    if url:
        out.append(url)
    for u in DEFAULT_UPDATE_URLS:
        if u not in out:
            out.append(u)
    return out

REQUIRED_KEYS = {
    "models.json": ["models", "families"],
    "param_matrix.json": ["probes", "signatures"],
    "tokenizer.json": ["probes"],
    "capability_bank.json": ["items"],
    "style.json": ["prompts", "profiles"],
    "spoof_kb.json": ["techniques"],
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def data_files() -> List[str]:
    return sorted(p.name for p in DATA_DIR.glob("*.json") if p.name != "manifest.json")


def compute_manifest() -> Dict[str, Any]:
    files = {}
    for name in data_files():
        p = DATA_DIR / name
        files[name] = {"sha256": _sha256(p), "bytes": p.stat().st_size}
    ver = "0.0.0"
    try:
        ver = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8")).get("version", "0.0.0")
    except Exception:
        pass
    spoof_ver = "0"
    try:
        spoof_ver = str(len(json.loads((DATA_DIR / "spoof_kb.json").read_text(encoding="utf-8")).get("techniques", [])))
    except Exception:
        pass
    return {
        "schema": 1,
        "version": ver,
        "spoof_techniques": int(spoof_ver) if spoof_ver.isdigit() else 0,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "files": files,
    }


def write_manifest() -> Path:
    m = compute_manifest()
    p = DATA_DIR / "manifest.json"
    try:
        old = json.loads(p.read_text(encoding="utf-8"))
        if old.get("files") == m["files"] and old.get("version") == m["version"]:
            return p  # 内容没变就不改时间戳，避免无意义的仓库改动
    except Exception:
        pass
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def local_manifest() -> Dict[str, Any]:
    try:
        return json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return compute_manifest()


def _log(entry: Dict[str, Any]) -> None:
    USER_DIR.mkdir(parents=True, exist_ok=True)
    hist: List[Dict[str, Any]] = []
    try:
        hist = json.loads(LOG_FILE.read_text(encoding="utf-8"))
    except Exception:
        hist = []
    hist.append({"at": datetime.now().astimezone().isoformat(timespec="seconds"), **entry})
    LOG_FILE.write_text(json.dumps(hist[-50:], ensure_ascii=False, indent=2), encoding="utf-8")


def history() -> List[Dict[str, Any]]:
    try:
        return json.loads(LOG_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _fetch(url: str, timeout: float = 8.0) -> Optional[bytes]:
    try:
        r = httpx.get(url, timeout=timeout, follow_redirects=True, headers={"User-Agent": "ai-agent-fingerprint-updater"})
        if r.status_code == 200:
            return r.content
        return None
    except Exception:
        return None


def check_update(url: str = "") -> Dict[str, Any]:
    local = local_manifest()
    out = {
        "url": "",
        "tried": [],
        "local_version": local.get("version"),
        "local_updated_at": local.get("updated_at"),
        "remote_version": None,
        "changed": [],
        "ok": False,
        "error": "",
    }
    remote = None
    for src in _sources(url):
        raw = _fetch(src)
        out["tried"].append({"url": src, "ok": raw is not None})
        if raw is None:
            continue
        try:
            remote = json.loads(raw.decode("utf-8"))
            out["url"] = src
            break
        except Exception as e:
            out["error"] = f"清单解析失败（{src}）：{e}"
    if remote is None:
        out["error"] = out["error"] or "无法访问任何更新源（离线或地址无效）"
        _log({"action": "check", "ok": False, "tried": out["tried"]})
        return out
    out["remote_version"] = remote.get("version")
    out["remote_updated_at"] = remote.get("updated_at")
    out["remote_spoof_techniques"] = remote.get("spoof_techniques")
    lf = local.get("files", {})
    rf = remote.get("files", {})
    changed = [name for name, meta in rf.items() if lf.get(name, {}).get("sha256") != meta.get("sha256")]
    out["changed"] = changed
    out["ok"] = True
    out["has_update"] = bool(changed) or (remote.get("version") != local.get("version"))
    _log({"action": "check", "ok": True, "source": out["url"], "remote_version": out["remote_version"], "changed": changed})
    return out


def apply_update(url: str = "", force: bool = False) -> Dict[str, Any]:
    chk = check_update(url)
    if not chk["ok"]:
        return {"ok": False, "error": chk["error"], "check": chk}
    if not chk["changed"] and not force:
        return {"ok": True, "updated": [], "message": "已是最新", "check": chk}

    src = chk["url"]
    base = src.rsplit("/", 1)[0] + "/"
    raw = _fetch(src)
    remote = json.loads(raw.decode("utf-8")) if raw else {}
    names = chk["changed"] or list(remote.get("files", {}).keys())

    ts = time.strftime("%Y%m%d-%H%M%S")
    bdir = BACKUP_DIR / ts
    bdir.mkdir(parents=True, exist_ok=True)
    updated: List[str] = []
    failed: List[Dict[str, str]] = []
    for name in names:
        if "/" in name or "\\" in name or not name.endswith(".json"):
            failed.append({"name": name, "error": "非法文件名"})
            continue
        content = _fetch(base + name, timeout=20.0)
        if content is None:
            failed.append({"name": name, "error": "下载失败"})
            continue
        try:
            obj = json.loads(content.decode("utf-8"))
        except Exception as e:
            failed.append({"name": name, "error": f"JSON 非法：{e}"})
            continue
        need = REQUIRED_KEYS.get(name)
        if need and not all(k in obj for k in need):
            failed.append({"name": name, "error": f"缺少必需字段 {need}"})
            continue
        want = remote.get("files", {}).get(name, {}).get("sha256")
        got = hashlib.sha256(content).hexdigest()
        if want and want != got:
            failed.append({"name": name, "error": "sha256 校验失败"})
            continue
        target = DATA_DIR / name
        if target.exists():
            shutil.copy2(target, bdir / name)
        target.write_bytes(content)
        updated.append(name)

    if updated:
        write_manifest()
        reload_data()
    _log({"action": "update", "updated": updated, "failed": failed, "backup": str(bdir)})
    return {"ok": True, "updated": updated, "failed": failed, "backup": str(bdir), "check": chk}


def import_pack(path: str) -> Dict[str, Any]:
    """从本地文件或目录导入测试库（覆盖同名文件，先备份）。"""
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": f"路径不存在：{path}"}
    files = [src] if src.is_file() else sorted(src.glob("*.json"))
    ts = time.strftime("%Y%m%d-%H%M%S")
    bdir = BACKUP_DIR / ts
    bdir.mkdir(parents=True, exist_ok=True)
    imported, failed = [], []
    for f in files:
        if f.name == "manifest.json" or not f.name.endswith(".json"):
            continue
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            failed.append({"name": f.name, "error": f"JSON 非法：{e}"})
            continue
        need = REQUIRED_KEYS.get(f.name)
        if need and not all(k in obj for k in need):
            failed.append({"name": f.name, "error": f"缺少必需字段 {need}"})
            continue
        target = DATA_DIR / f.name
        if target.exists():
            shutil.copy2(target, bdir / f.name)
        shutil.copy2(f, target)
        imported.append(f.name)
    if imported:
        write_manifest()
        reload_data()
    _log({"action": "import", "imported": imported, "failed": failed, "backup": str(bdir)})
    return {"ok": True, "imported": imported, "failed": failed, "backup": str(bdir)}


def rollback() -> Dict[str, Any]:
    if not BACKUP_DIR.exists():
        return {"ok": False, "error": "没有可用的备份"}
    dirs = sorted([d for d in BACKUP_DIR.iterdir() if d.is_dir()])
    if not dirs:
        return {"ok": False, "error": "没有可用的备份"}
    latest = dirs[-1]
    restored = []
    for f in latest.glob("*.json"):
        shutil.copy2(f, DATA_DIR / f.name)
        restored.append(f.name)
    write_manifest()
    reload_data()
    _log({"action": "rollback", "from": str(latest), "restored": restored})
    return {"ok": True, "from": str(latest), "restored": restored}


def spoof_coverage() -> Dict[str, Any]:
    kb = json.loads((DATA_DIR / "spoof_kb.json").read_text(encoding="utf-8"))
    techs = kb.get("techniques", [])
    cov = {"covered": 0, "partial": 0, "uncovered": 0}
    for t in techs:
        cov[t.get("status", "uncovered")] = cov.get(t.get("status", "uncovered"), 0) + 1
    return {"total": len(techs), "coverage": cov, "techniques": techs}
