"""Utilidades compartidas: rutas, configuracion, registro y acceso a los modulos de Pipeline3D."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
D_IN, D_OUT, D_LIB, D_LOG = (ROOT / d for d in ("01_entrada", "salida", "library", "logs"))
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def cargar_config(ruta: Path | None = None) -> dict:
    return yaml.safe_load((ruta or ROOT / "config.yaml").read_text(encoding="utf-8"))


def modulos_p3d(cfg: dict) -> Path:
    """Anade Pipeline3D/scripts al path de importacion (solo lectura)."""
    p = Path(cfg["pipeline3d"]) / "scripts"
    if not (p / "comfy_client.py").exists():
        raise SystemExit(f"No encuentro Pipeline3D en {p.parent}; corrige 'pipeline3d' en config.yaml")
    sys.dont_write_bytecode = True      # no dejar .pyc en Pipeline3D
    if str(p) not in sys.path:
        sys.path.append(str(p))         # al final: los modulos de Escenas3D tienen prioridad
    return p


def config_p3d(cfg: dict) -> dict:
    return yaml.safe_load((Path(cfg["pipeline3d"]) / "config.yaml").read_text(encoding="utf-8"))


def slug(t: str, n: int = 40) -> str:
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:n].strip("_") or "objeto"


def leer_json(p: Path, defecto=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defecto


def guardar_json(p: Path, datos) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=_np), encoding="utf-8")
    tmp.replace(p)
    return p


def _np(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class Registro:
    def __init__(self, nombre: str):
        D_LOG.mkdir(exist_ok=True)
        self.archivo = D_LOG / f"escena_{nombre}_{dt.datetime.now():%Y%m%d}.log"

    def __call__(self, msg: str) -> None:
        linea = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
        try:
            print(linea, flush=True)
        except UnicodeEncodeError:
            print(linea.encode("ascii", "replace").decode(), flush=True)
        with open(self.archivo, "a", encoding="utf-8") as f:
            f.write(linea + "\n")


class BlenderError(RuntimeError):
    pass


def blender(cfg: dict, script: Path, *args, log_nombre: str = "blender", timeout: int | None = None) -> str:
    """Ejecuta un script en Blender sin interfaz. Lanza BlenderError si falla."""
    b = cfg["blender"]
    cmd = [b["exe"], "-b", "--factory-startup", "--python-exit-code", "3", "-P", str(script), "--", *map(str, args)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout or b["timeout_s"])
    except subprocess.TimeoutExpired as e:
        raise BlenderError(f"Blender tardo mas de {e.timeout}s en {Path(script).name}") from e
    salida = (r.stdout or "") + "\n" + (r.stderr or "")
    (D_LOG / f"{log_nombre}.log").write_text(salida, encoding="utf-8")
    if r.returncode != 0:
        err = [l for l in salida.splitlines() if l.strip()][-12:]
        raise BlenderError(f"{Path(script).name} fallo (codigo {r.returncode}): " + " | ".join(err)[-1200:])
    return salida


class Turno:
    """Una sola corrida a la vez: dos se quitarian la memoria y el modelo de LM Studio. El cerrojo muere con el proceso."""

    def __init__(self, ruta: Path | None = None):
        self.ruta, self.fh = ruta or D_LOG / "en_marcha.lock", None

    def tomar(self) -> bool:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.ruta, "a+")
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

    def soltar(self):
        if self.fh:
            self.fh.close()
            self.fh = None
