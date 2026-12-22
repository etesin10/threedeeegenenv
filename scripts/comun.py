"""Utilidades compartidas: rutas, configuracion, registro, Blender y el turno que impide dos escenas a la vez."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
D_IN, D_OUT, D_LIB, D_LOG = (ROOT / d for d in ("01_entrada", "salida", "library", "logs"))
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}

ARMARIOS = ("armario_alto", "armario_bajo")      # un mismo juego de cocina: comparten color (las diferencias de la foto son luz)


def fundir(base: dict, encima: dict) -> dict:
    """Copia de `base` con los valores de `encima`, entrando en los apartados anidados."""
    r = dict(base)
    for k, v in (encima or {}).items():
        r[k] = fundir(r[k], v) if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    return r


def buscar_blender() -> str:
    """Blender instalado en este equipo: el mas nuevo de las carpetas habituales, o el que haya en el PATH."""
    def version(p: Path) -> list[int]:
        return [int(x) for x in re.findall(r"\d+", p.parent.name)]
    c = [p for b in ("ProgramFiles", "ProgramW6432") if os.environ.get(b)
         for p in Path(os.environ[b]).glob("Blender Foundation/Blender */blender.exe")]
    return str(max(c, key=version)) if c else shutil.which("blender") or ""


def buscar_lms() -> str:
    """Programa `lms` de LM Studio; cadena vacia si no esta instalado."""
    p = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
    return str(p) if p.exists() else shutil.which("lms") or ""


def cargar_config(ruta: Path | None = None) -> dict:
    """config.yaml + config.local.yaml (los ajustes de este equipo, que no se suben a git). Completa las rutas que esten en 'auto'."""
    cfg = yaml.safe_load((ruta or ROOT / "config.yaml").read_text(encoding="utf-8"))
    if ruta is None and (ROOT / "config.local.yaml").exists():
        try:
            cfg = fundir(cfg, yaml.safe_load((ROOT / "config.local.yaml").read_text(encoding="utf-8")) or {})
        except (yaml.YAMLError, AttributeError) as e:
            raise SystemExit(f"config.local.yaml no es valido: {e}") from e
    if cfg["blender"].get("exe") in (None, "", "auto"):
        cfg["blender"]["exe"] = buscar_blender()
    if cfg["llm"].get("lms_exe") in (None, "", "auto"):
        cfg["llm"]["lms_exe"] = buscar_lms()
    return cfg


def slug(t: str, n: int = 40) -> str:
    """Nombre apto para archivos: minusculas, sin acentos, con guiones bajos y `n` caracteres como mucho."""
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:n].strip("_") or "objeto"


def leer_json(p: Path, defecto=None):
    """Contenido del archivo, o `defecto` si no existe o no es JSON valido."""
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defecto


def guardar_json(p: Path, datos) -> Path:
    """Escribe el JSON de una vez (archivo temporal + cambio de nombre): nadie lo lee a medias."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=_np), encoding="utf-8")
    tmp.replace(p)
    return p


def _np(o):
    """Convierte a JSON los tipos de numpy y las rutas."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class Registro:
    """Escribe cada mensaje, con su hora, en la pantalla y en logs/escena_<nombre>_<fecha>.log."""

    def __init__(self, nombre: str):
        """Un archivo por escena y dia."""
        D_LOG.mkdir(exist_ok=True)
        self.archivo = D_LOG / f"escena_{nombre}_{dt.datetime.now():%Y%m%d}.log"

    def __call__(self, msg: str) -> None:
        """Anota una linea. Si la consola no admite algun caracter, lo cambia por '?'."""
        linea = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
        try:
            print(linea, flush=True)
        except UnicodeEncodeError:
            print(linea.encode("ascii", "replace").decode(), flush=True)
        with open(self.archivo, "a", encoding="utf-8") as f:
            f.write(linea + "\n")


class BlenderError(RuntimeError):
    """Blender no esta, tarda demasiado o su script ha fallado."""
    pass


class SelectorBlender:
    """Decide en cada paso si Blender corre en la ventana abierta (addon MCP) o sin interfaz, y lo apunta para el informe."""

    def __init__(self, cfg: dict, log=print):
        """Lee de la configuracion el modo (auto, mcp o headless) y la direccion del addon."""
        b = cfg["blender"]
        self.modo = b.get("modo", "auto")
        if self.modo not in ("auto", "mcp", "headless"):
            raise SystemExit(f"blender.modo '{self.modo}' no existe: usa auto, mcp o headless")
        from puente_mcp import PuenteMCP
        self.puente = PuenteMCP(D_OUT, b.get("mcp_host", "127.0.0.1"), b.get("mcp_puerto", 9876))
        self.log, self.roto = log, False
        self.resumen = {"modo": self.modo, "pasos_mcp": 0, "pasos_headless": 0, "avisos": []}

    def _aviso(self, t: str):
        """Apunta para el informe por que no se usa la ventana abierta, sin repetirse."""
        if t not in self.resumen["avisos"]:
            self.resumen["avisos"].append(t)
            self.log(f"  Blender: {t}; sigo sin interfaz")

    def ejecutar(self, cfg: dict, script: Path, args, log_nombre: str, timeout: int) -> str:
        """Ejecuta el script donde toque. Si la ventana abierta falla, lo repite sin interfaz y no insiste mas."""
        from puente_mcp import NoDisponible
        if self.modo != "headless" and not self.roto:
            try:
                v = self.puente.comprobar()
                if not self.resumen["pasos_mcp"]:
                    self.log(f"  Blender: uso la ventana abierta (Blender {v}, addon MCP)")
                r = self.puente.ejecutar(script, args, timeout)
                (D_LOG / f"{log_nombre}.log").write_text(r, encoding="utf-8")
                self.resumen["pasos_mcp"] += 1
                return r
            except NoDisponible as e:
                self._aviso(str(e))
            except (OSError, RuntimeError, ValueError) as e:
                self.roto = True                       # fallo a medias: no se insiste en esta corrida
                self._aviso(f"fallo por MCP en {Path(script).name}: {str(e).strip()[-200:]}")
        self.resumen["pasos_headless"] += 1
        return _blender_headless(cfg, script, args, log_nombre, timeout)


SELECTOR: SelectorBlender | None = None                # lo pone cada corrida; sin el, siempre sin interfaz


def blender(cfg: dict, script: Path, *args, log_nombre: str = "blender", timeout: int | None = None, aislado: bool = False) -> str:
    """Ejecuta un script en Blender, en la ventana abierta o sin interfaz (siempre si aislado). Lanza BlenderError si falla."""
    t = timeout or cfg["blender"]["timeout_s"]
    if SELECTOR and not aislado:
        return SELECTOR.ejecutar(cfg, script, args, log_nombre, t)
    return _blender_headless(cfg, script, args, log_nombre, t)


def _blender_headless(cfg: dict, script: Path, args, log_nombre: str, timeout: int) -> str:
    """Ejecuta el script en un Blender nuevo sin ventana, con los ajustes de fabrica."""
    b = cfg["blender"]
    if not b["exe"] or not Path(b["exe"]).exists():
        raise BlenderError(f"no encuentro Blender ({b['exe'] or 'sin instalar'}); pon blender.exe en config.local.yaml")
    cmd = [b["exe"], "-b", "--factory-startup", "--python-exit-code", "3", "-P", str(script), "--", *map(str, args)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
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
        """`ruta` es el archivo que hace de cerrojo; por defecto, logs/en_marcha.lock."""
        self.ruta, self.fh = ruta or D_LOG / "en_marcha.lock", None

    def tomar(self) -> bool:
        """True si el turno es nuestro; False si lo tiene otro proceso."""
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
        """Deja libre el turno. No pasa nada si no se tenia."""
        if self.fh:
            self.fh.close()
            self.fh = None
