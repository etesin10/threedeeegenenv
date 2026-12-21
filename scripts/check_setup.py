"""Checks whether this PC has what Escenas3D needs and says how to fix what is missing. It changes nothing.

    Check.cmd

Exit 0 if a scene can be generated without LLM; 1 if something essential is missing.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_models as dm  # noqa: E402
from common import ROOT, load_config  # noqa: E402

BLENDER_MIN, COMFY_TESTED = (5, 2), "0.43.2"


def required_nodes() -> set[str]:
    """ComfyUI nodes used by the workflows, read from the code itself."""
    return {n for f in ("workflows.py", "vision.py") for n in re.findall(r'\.add\("(\w+)"', (ROOT / "scripts" / f).read_text(encoding="utf-8"))}


def blender_version(exe: str) -> tuple[int, ...] | None:
    """(major, minor) of a blender.exe, or None if it does not start."""
    try:
        s = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60).stdout
        m = re.search(r"Blender (\d+)\.(\d+)", s)
        return (int(m[1]), int(m[2])) if m else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def review(cfg: dict) -> list[tuple[str, str, str]]:
    """List of (level, what, detail), with level 'ok', 'warning' (optional) or 'missing' (essential)."""
    r = []

    def add(ok_, what, detail="", optional=False):
        r.append(("ok" if ok_ else "warning" if optional else "missing", what, detail))
    add(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "" if sys.version_info >= (3, 11) else "install Python 3.12")
    v = blender_version(cfg["blender"]["exe"]) if cfg["blender"]["exe"] else None
    add(v and v >= BLENDER_MIN, "Blender " + (".".join(map(str, v)) if v else "not found"),
       cfg["blender"]["exe"] if v and v >= BLENDER_MIN else "install Blender 5.2 or later, or put blender.exe in config.local.yaml")
    free = shutil.disk_usage(ROOT).free / 1e9
    add(free > 5, f"Disco: {free:.0f} GB free", "" if free > 5 else "leave at least 5 GB for the scenes")

    url = cfg["comfyui"]["url"].rstrip("/")
    try:
        s = requests.get(url + "/system_stats", timeout=5).json()
    except (requests.RequestException, ValueError):
        s = None
    if s:
        g = (s.get("devices") or [{}])[0]
        add(True, f"ComfyUI {s['system'].get('comfyui_version', '?')} at {url}", f"{g.get('name', '?')}, {g.get('vram_total', 0) / 2 ** 30:.0f} GB for the GPU")
        try:
            missing_ = required_nodes() - set(requests.get(url + "/object_info", timeout=60).json())
            add(not missing_, "ComfyUI nodes", f"missing {', '.join(sorted(missing_))}: update ComfyUI (tested with {COMFY_TESTED})" if missing_ else "all present")
        except (requests.RequestException, ValueError):
            add(False, "ComfyUI nodes", "could not read the list; try again")
    else:
        order = cfg["comfyui"].get("start_command")
        add(bool(order), "ComfyUI closed", "the pipeline will open it with comfyui.start_command" if order else f"open it (expected at {url}) and run the check again", optional=bool(order))
    d = dm.targets(cfg)
    if d:
        missing_ = [m for m in dm.MODELS if not dm.installed(m, d[m])]
        add(not missing_, f"Models: {len(dm.MODELS) - len(missing_)} of {len(dm.MODELS)}", "missing " + ", ".join(missing_) + ". Use Download-Models.cmd" if missing_ else "")
    else:
        add(False, "Models not checked", "open ComfyUI, or put comfyui.models_folder in config.local.yaml", optional=True)

    prov = cfg["llm"]["provider"]
    if prov == "none":
        add(True, "LLM: none", "rules and the catalog are used")
    else:
        p = cfg["llm"]["providers"].get(prov)
        wants = sorted(set((p or {}).get("models", {}).values()))
        if not p:
            add(False, f"LLM: '{prov}' is not in config.yaml", "fix llm.provider", optional=True)
        elif p.get("key_env"):
            add(bool(os.environ.get(p["key_env"])), f"LLM: {prov} (paid)", f"variable {p['key_env']}" + ("" if os.environ.get(p["key_env"]) else " not defined"), optional=True)
        else:
            try:
                hay = {m["id"] for m in requests.get(p["base_url"].rstrip("/") + "/models", timeout=5).json()["data"]}
                missing_ = [m for m in wants if m not in hay]
                add(not missing_, f"LLM: {prov}", "missing models " + ", ".join(missing_) if missing_ else ", ".join(wants), optional=True)
            except (requests.RequestException, ValueError, KeyError, TypeError):
                add(False, f"LLM: {prov} does not answer at {p['base_url']}", "open it, or use --llm none", optional=True)
    return r


def main() -> int:
    """Prints the check and sums up whether the PC is ready."""
    r = review(load_config())
    for level, what, detail in r:
        print(f"[{ {'ok': ' ok  ', 'warning': 'warning', 'missing': 'MISSING'}[level] }] {what}" + (f": {detail}" if detail else ""))
    mal = sum(n == "missing" for n, _, _ in r)
    print("\n" + ("Ready to generate scenes." if not mal else f"Missing{'n' if mal > 1 else ''} {mal} cosa{'s' if mal > 1 else ''} essential{'s' if mal > 1 else ''}."))
    return 1 if mal else 0


if __name__ == "__main__":
    sys.exit(main())
