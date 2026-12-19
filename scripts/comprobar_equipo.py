"""Revisa si este equipo tiene lo necesario para Escenas3D y dice como arreglar lo que falte. No cambia nada.

    Comprobar.cmd

Salida 0 si se puede generar una escena sin LLM; 1 si falta algo imprescindible.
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
import descargar_modelos as dm  # noqa: E402
from comun import ROOT, cargar_config  # noqa: E402

BLENDER_MIN, COMFY_PROBADO = (5, 2), "0.43.2"


def nodos_necesarios() -> set[str]:
    """Nodos de ComfyUI que usan los workflows, leidos del propio codigo."""
    return {n for f in ("workflows.py", "vision.py") for n in re.findall(r'\.add\("(\w+)"', (ROOT / "scripts" / f).read_text(encoding="utf-8"))}


def version_blender(exe: str) -> tuple[int, ...] | None:
    """(mayor, menor) de un blender.exe, o None si no arranca."""
    try:
        s = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60).stdout
        m = re.search(r"Blender (\d+)\.(\d+)", s)
        return (int(m[1]), int(m[2])) if m else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def revisar(cfg: dict) -> list[tuple[str, str, str]]:
    """Lista de (nivel, que, detalle), con nivel 'ok', 'aviso' (opcional) o 'falta' (imprescindible)."""
    r = []

    def di(bien, que, detalle="", opcional=False):
        r.append(("ok" if bien else "aviso" if opcional else "falta", que, detalle))
    di(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "" if sys.version_info >= (3, 11) else "instala Python 3.12")
    v = version_blender(cfg["blender"]["exe"]) if cfg["blender"]["exe"] else None
    di(v and v >= BLENDER_MIN, "Blender " + (".".join(map(str, v)) if v else "no encontrado"),
       cfg["blender"]["exe"] if v and v >= BLENDER_MIN else "instala Blender 5.2 o posterior, o pon blender.exe en config.local.yaml")
    libre = shutil.disk_usage(ROOT).free / 1e9
    di(libre > 5, f"Disco: {libre:.0f} GB libres", "" if libre > 5 else "deja al menos 5 GB para las escenas")

    url = cfg["comfyui"]["url"].rstrip("/")
    try:
        s = requests.get(url + "/system_stats", timeout=5).json()
    except (requests.RequestException, ValueError):
        s = None
    if s:
        g = (s.get("devices") or [{}])[0]
        di(True, f"ComfyUI {s['system'].get('comfyui_version', '?')} en {url}", f"{g.get('name', '?')}, {g.get('vram_total', 0) / 2 ** 30:.0f} GB para la GPU")
        try:
            faltan = nodos_necesarios() - set(requests.get(url + "/object_info", timeout=60).json())
            di(not faltan, "Nodos de ComfyUI", f"faltan {', '.join(sorted(faltan))}: actualiza ComfyUI (probado con {COMFY_PROBADO})" if faltan else "estan todos")
        except (requests.RequestException, ValueError):
            di(False, "Nodos de ComfyUI", "no pude leer la lista; prueba otra vez")
    else:
        orden = cfg["comfyui"].get("comando_arranque")
        di(bool(orden), "ComfyUI cerrado", "el pipeline lo abrira con comfyui.comando_arranque" if orden else f"abrelo (se espera en {url}) y repite la prueba", opcional=bool(orden))
    d = dm.destinos(cfg)
    if d:
        faltan = [m for m in dm.MODELOS if not dm.instalado(m, d[m])]
        di(not faltan, f"Modelos: {len(dm.MODELOS) - len(faltan)} de {len(dm.MODELOS)}", "faltan " + ", ".join(faltan) + ". Usa Descargar-Modelos.cmd" if faltan else "")
    else:
        di(False, "Modelos sin comprobar", "abre ComfyUI, o pon comfyui.carpeta_modelos en config.local.yaml", opcional=True)

    prov = cfg["llm"]["proveedor"]
    if prov == "ninguno":
        di(True, "LLM: ninguno", "se usan las reglas y el catalogo")
    else:
        p = cfg["llm"]["proveedores"].get(prov)
        quiere = sorted(set((p or {}).get("modelos", {}).values()))
        if not p:
            di(False, f"LLM: '{prov}' no esta en config.yaml", "corrige llm.proveedor", opcional=True)
        elif p.get("clave_env"):
            di(bool(os.environ.get(p["clave_env"])), f"LLM: {prov} (de pago)", f"variable {p['clave_env']}" + ("" if os.environ.get(p["clave_env"]) else " sin definir"), opcional=True)
        else:
            try:
                hay = {m["id"] for m in requests.get(p["base_url"].rstrip("/") + "/models", timeout=5).json()["data"]}
                faltan = [m for m in quiere if m not in hay]
                di(not faltan, f"LLM: {prov}", "faltan los modelos " + ", ".join(faltan) if faltan else ", ".join(quiere), opcional=True)
            except (requests.RequestException, ValueError, KeyError, TypeError):
                di(False, f"LLM: {prov} no responde en {p['base_url']}", "abrelo, o usa --llm ninguno", opcional=True)
    return r


def main() -> int:
    """Imprime la revision y resume si el equipo esta listo."""
    r = revisar(cargar_config())
    for nivel, que, detalle in r:
        print(f"[{ {'ok': ' ok  ', 'aviso': 'aviso', 'falta': 'FALTA'}[nivel] }] {que}" + (f": {detalle}" if detalle else ""))
    mal = sum(n == "falta" for n, _, _ in r)
    print("\n" + ("Listo para generar escenas." if not mal else f"Falta{'n' if mal > 1 else ''} {mal} cosa{'s' if mal > 1 else ''} imprescindible{'s' if mal > 1 else ''}."))
    return 1 if mal else 0


if __name__ == "__main__":
    sys.exit(main())
