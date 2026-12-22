"""Shared utilities: paths, configuration, logging, Blender and the run lock that prevents two scenes at once."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import yaml

import legacy_names

ROOT = Path(__file__).resolve().parent.parent
CABINETS = ("tall_cabinet", "base_cabinet")      # one kitchen set: they share a color (the differences in the photo are light)
D_IN, D_OUT, D_LIB, D_LOG = (ROOT / d for d in ("01_input", "output", "library", "logs"))
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def merge(base: dict, on_top: dict) -> dict:
    """Copy of `base` with the values of `over`, going into the nested sections."""
    r = dict(base)
    for k, v in (on_top or {}).items():
        r[k] = merge(r[k], v) if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    return r


def find_blender() -> str:
    """Blender installed on this PC: the newest one in the usual folders, or the one on the PATH."""
    def version(p: Path) -> list[int]:
        return [int(x) for x in re.findall(r"\d+", p.parent.name)]
    c = [p for b in ("ProgramFiles", "ProgramW6432") if os.environ.get(b)
         for p in Path(os.environ[b]).glob("Blender Foundation/Blender */blender.exe")]
    return str(max(c, key=version)) if c else shutil.which("blender") or ""


def find_lms() -> str:
    """LM Studio's `lms` program; empty string if it is not installed."""
    p = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
    return str(p) if p.exists() else shutil.which("lms") or ""


def load_config(route: Path | None = None) -> dict:
    """config.yaml + config.local.yaml (this PC's settings, which are not pushed to git). Fills in the paths set to 'auto'."""
    cfg = yaml.safe_load((route or ROOT / "config.yaml").read_text(encoding="utf-8"))
    if route is None and (ROOT / "config.local.yaml").exists():
        try:
            local = yaml.safe_load((ROOT / "config.local.yaml").read_text(encoding="utf-8")) or {}
        except (yaml.YAMLError, AttributeError) as e:
            raise SystemExit(f"config.local.yaml is not valid: {e}") from e
        old: list[str] = []
        local = legacy_names.upgrade_config(local, old)
        if old:
            print("warning: config.local.yaml uses names from the Spanish version; they still work, but please rename them "
                  "(docs/migration.md): " + ", ".join(old), file=sys.stderr)
        cfg = merge(cfg, local)
    if cfg["blender"].get("exe") in (None, "", "auto"):
        cfg["blender"]["exe"] = find_blender()
    if cfg["llm"].get("lms_exe") in (None, "", "auto"):
        cfg["llm"]["lms_exe"] = find_lms()
    return cfg


def slug(t: str, n: int = 40) -> str:
    """Name fit for files: lowercase, no accents, with underscores and at most `n` characters."""
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:n].strip("_") or "object"


def read_json(p: Path, default=None):
    """Content of the file, or `default` if it does not exist or is not valid JSON."""
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(p: Path, data) -> Path:
    """Writes the JSON at once (temporary file + rename): nobody reads it half-written."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_np), encoding="utf-8")
    tmp.replace(p)
    return p


def _np(o):
    """Converts numpy types and paths to JSON."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class Logger:
    """Writes each message, with its time, to the screen and to logs/scene_<name>_<date>.log."""

    def __init__(self, name: str):
        """One file per scene and day."""
        D_LOG.mkdir(exist_ok=True)
        self.file = D_LOG / f"scene_{name}_{dt.datetime.now():%Y%m%d}.log"

    def __call__(self, msg: str) -> None:
        """Writes a line. If the console does not accept some character, it is replaced with '?'."""
        line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode(), flush=True)
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class BlenderError(RuntimeError):
    """Blender is missing, takes too long or its script failed."""
    pass


class SelectorBlender:
    """Decides at each step whether Blender runs in the open window (MCP addon) or headless, and records it for the report."""

    def __init__(self, cfg: dict, log=print):
        """Reads from the configuration the mode (auto, mcp or headless) and the addon address."""
        b = cfg["blender"]
        self.mode = b.get("mode", "auto")
        if self.mode not in ("auto", "mcp", "headless"):
            raise SystemExit(f"blender.mode '{self.mode}' does not exist: use auto, mcp or headless")
        from mcp_bridge import MCPBridge
        self.bridge = MCPBridge(D_OUT, b.get("mcp_host", "127.0.0.1"), b.get("mcp_port", 9876))
        self.log, self.broken = log, False
        self.summary = {"mode": self.mode, "mcp_steps": 0, "headless_steps": 0, "warnings": []}

    def _warning(self, t: str):
        """Records for the report why the open window is not used, without repeating itself."""
        if t not in self.summary["warnings"]:
            self.summary["warnings"].append(t)
            self.log(f"  Blender: {t}; going on headless")

    def run(self, cfg: dict, script: Path, args, log_name: str, timeout: int) -> str:
        """Runs the script where it belongs. If the open window fails, it repeats it headless and does not insist any more."""
        from mcp_bridge import Unavailable
        if self.mode != "headless" and not self.broken:
            try:
                v = self.bridge.check()
                if not self.summary["mcp_steps"]:
                    self.log(f"  Blender: using the open window (Blender {v}, addon MCP)")
                r = self.bridge.run(script, args, timeout)
                (D_LOG / f"{log_name}.log").write_text(r, encoding="utf-8")
                self.summary["mcp_steps"] += 1
                return r
            except Unavailable as e:
                self._warning(str(e))
            except (OSError, RuntimeError, ValueError) as e:
                self.broken = True                       # failed halfway: not insisting in this run
                self._warning(f"MCP failure in {Path(script).name}: {str(e).strip()[-200:]}")
        self.summary["headless_steps"] += 1
        return _blender_headless(cfg, script, args, log_name, timeout)


SELECTOR: SelectorBlender | None = None                # set by each run; without it, always headless


def blender(cfg: dict, script: Path, *args, log_name: str = "blender", timeout: int | None = None, isolated: bool = False) -> str:
    """Runs a script in Blender, in the open window or headless (always if isolated). Raises BlenderError if it fails."""
    t = timeout or cfg["blender"]["timeout_s"]
    if SELECTOR and not isolated:
        return SELECTOR.run(cfg, script, args, log_name, t)
    return _blender_headless(cfg, script, args, log_name, t)


def _blender_headless(cfg: dict, script: Path, args, log_name: str, timeout: int) -> str:
    """Runs the script in a new Blender without a window, with factory settings."""
    b = cfg["blender"]
    if not b["exe"] or not Path(b["exe"]).exists():
        raise BlenderError(f"cannot find Blender ({b['exe'] or 'not installed'}); put blender.exe in config.local.yaml")
    cmd = [b["exe"], "-b", "--factory-startup", "--python-exit-code", "3", "-P", str(script), "--", *map(str, args)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise BlenderError(f"Blender took more than {e.timeout}s on {Path(script).name}") from e
    output = (r.stdout or "") + "\n" + (r.stderr or "")
    (D_LOG / f"{log_name}.log").write_text(output, encoding="utf-8")
    if r.returncode != 0:
        err = [l for l in output.splitlines() if l.strip()][-12:]
        raise BlenderError(f"{Path(script).name} failed (code {r.returncode}): " + " | ".join(err)[-1200:])
    return output


class RunLock:
    """Only one run at a time: two would steal each other's memory and LM Studio model. The lock dies with the process."""

    def __init__(self, route: Path | None = None):
        """`route` is the lock file; by default, logs/running.lock."""
        self.route, self.fh = route or D_LOG / "running.lock", None

    def take(self) -> bool:
        """True if the run lock is ours; False if another process holds it."""
        self.route.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.route, "a+")
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            self.fh.close()
            self.fh = None
            return False

    def release(self):
        """Releases the run lock. Nothing happens if it was not held."""
        if self.fh:
            self.fh.close()
            self.fh = None
