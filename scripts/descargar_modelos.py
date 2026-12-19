"""Descarga o comprueba los modelos de ComfyUI que necesita Escenas3D (unos 24 GB, sin cuenta ni clave).

    Descargar-Modelos.cmd                         descarga lo que falte (si se corta, sigue donde iba)
    Descargar-Modelos.cmd --comprobar             solo dice que hay y que falta
    Descargar-Modelos.cmd --carpeta D:/modelos    donde guardarlos, si ComfyUI esta cerrado

La carpeta sale, por este orden, de --carpeta, la variable COMFY_MODELS, comfyui.carpeta_modelos o el propio ComfyUI si esta abierto.
Origen y licencia de cada modelo: docs/modelos.md
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import os
import shutil
import sys
import threading
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, guardar_json, leer_json  # noqa: E402

HF = "https://huggingface.co/{}/resolve/main/{}"
OTROS_TAMANOS = {"vae/flux2-vae.safetensors": {336213556}}   # el mismo VAE publicado con otros nombres de capa: tambien vale
TROZO = 64 * 2 ** 20
# archivo en la carpeta de modelos -> (repositorio de Hugging Face, ruta dentro, bytes)
MODELOS = {
    "checkpoints/sam3.1_multiplex_fp16.safetensors": ("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", 1745546848),
    "geometry_estimation/moge_2_vitl_normal_fp16.safetensors": ("Comfy-Org/MoGe", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors", 661859924),
    "diffusion_models/flux-2-klein-4b-fp8.safetensors": ("black-forest-labs/FLUX.2-klein-4b-fp8", "flux-2-klein-4b-fp8.safetensors", 4070624520),
    "text_encoders/qwen_3_4b.safetensors": ("Comfy-Org/Flux-2-Klein-4B", "split_files/text_encoders/qwen_3_4b.safetensors", 8044982048),
    "vae/flux2-vae.safetensors": ("Comfy-Org/Flux-2-Klein-4B", "split_files/vae/flux2-vae.safetensors", 336211292),
    "background_removal/birefnet.safetensors": ("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", 444473596),
    "diffusion_models/trellis_2_int8_convrot.safetensors": ("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors", 5253048192),
    "clip_vision/dino_v3_L_naf_fp32.safetensors": ("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", 1215214176),
    "vae/trellis_2_shape_vae_bf16.safetensors": ("Comfy-Org/TRELLIS.2", "vae/trellis_2_shape_vae_bf16.safetensors", 1095844024),
    "vae/trellis_2_texture_vae_bf16.safetensors": ("Comfy-Org/TRELLIS.2", "vae/trellis_2_texture_vae_bf16.safetensors", 948461364),
}


def carpetas_comfy(url: str) -> dict[str, list[Path]]:
    """Carpetas donde el ComfyUI abierto busca cada tipo de modelo; vacio si no responde."""
    try:
        r = requests.get(url.rstrip("/") + "/experiment/models", timeout=5)
        r.raise_for_status()
        return {x["name"]: [Path(p) for p in x["folders"]] for x in r.json()}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return {}


def destinos(cfg: dict, carpeta: str | None = None) -> dict[str, list[Path]]:
    """Sitios posibles de cada modelo; el primero es donde se descargaria. Vacio si no se sabe la carpeta."""
    raiz = carpeta or os.environ.get("COMFY_MODELS") or cfg["comfyui"].get("carpeta_modelos")
    if raiz:
        return {m: [Path(raiz) / m] for m in MODELOS}
    c = carpetas_comfy(cfg["comfyui"]["url"])
    if not c:
        return {}
    r = {}
    for m in MODELOS:
        tipo, archivo = m.split("/")
        r[m] = [d / archivo for d in c.get(tipo, [])]
    return r


def instalado(modelo: str, sitios: list[Path]) -> Path | None:
    """Ruta del modelo si esta completo (mismo tamano que el original)."""
    vale = {MODELOS[modelo][2]} | OTROS_TAMANOS.get(modelo, set())
    return next((p for p in sitios if p.exists() and p.stat().st_size in vale), None)


def _rango(url: str, parte: Path, ini: int, fin: int) -> None:
    """Baja los bytes ini..fin a su sitio dentro del archivo a medias, con 5 intentos."""
    error = None
    for _ in range(5):
        try:
            with requests.get(url, headers={"Range": f"bytes={ini}-{fin}"}, stream=True, timeout=60) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    raise RuntimeError("el servidor no admite descargas por partes")
                with open(parte, "r+b") as f:
                    f.seek(ini)
                    for b in r.iter_content(2 ** 20):
                        f.write(b)
                    if f.tell() == fin + 1:
                        return
        except requests.RequestException as e:
            error = e
    raise RuntimeError(f"fallo la descarga de {parte.name} ({error or 'incompleta'})")


def descargar(modelo: str, destino: Path, conexiones: int = 8) -> None:
    """Baja un modelo por trozos en paralelo, apunta los acabados para poder seguir otro dia y comprueba su SHA-256."""
    repo, ruta, tam = MODELOS[modelo]
    url = HF.format(repo, ruta)
    cab = requests.head(url, allow_redirects=False, timeout=60)
    cab.raise_for_status()
    if int(cab.headers.get("x-linked-size") or tam) != tam:
        raise RuntimeError(f"{destino.name} ya no es el mismo archivo en {repo}; mira docs/modelos.md")
    sha = (cab.headers.get("x-linked-etag") or "").strip('"')
    destino.parent.mkdir(parents=True, exist_ok=True)
    parte, notas = destino.with_name(destino.name + ".part"), destino.with_name(destino.name + ".part.json")
    hechos = set(leer_json(notas, []) or []) if parte.exists() and parte.stat().st_size == tam else set()
    falta = tam - len(hechos) * TROZO
    if shutil.disk_usage(destino.parent).free < (tam if not parte.exists() else 0) + 2 ** 30:
        raise RuntimeError(f"no hay sitio en {destino.parent} para {tam / 1e9:.1f} GB")
    if not hechos:
        with open(parte, "wb") as f:
            f.truncate(tam)
    print(f"  bajando {destino.name}: {max(falta, 0) / 1e9:.2f} GB", flush=True)
    cerrojo = threading.Lock()

    def uno(i: int) -> None:
        _rango(url, parte, i, min(i + TROZO, tam) - 1)
        with cerrojo:
            hechos.add(i)
            guardar_json(notas, sorted(hechos))
    with cf.ThreadPoolExecutor(conexiones) as ex:
        list(ex.map(uno, [i for i in range(0, tam, TROZO) if i not in hechos]))
    if len(sha) == 64:
        with open(parte, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                notas.unlink(missing_ok=True)
                raise RuntimeError(f"{destino.name} llego danado; vuelve a ejecutar la descarga")
    parte.replace(destino)
    notas.unlink(missing_ok=True)


def main() -> int:
    """Linea de comandos. Devuelve 0 si estan todos los modelos, 1 si falta alguno y 2 si no se sabe donde van."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comprobar", action="store_true", help="no descarga nada")
    ap.add_argument("--carpeta", help="carpeta 'models' de ComfyUI")
    ap.add_argument("--conexiones", type=int, default=8)
    a = ap.parse_args()
    d = destinos(cargar_config(), a.carpeta)
    if not d:
        print("No se donde esta la carpeta de modelos. Abre ComfyUI, o indica la carpeta con --carpeta.")
        return 2
    faltan = 0
    for m, (_, _, tam) in MODELOS.items():
        p = instalado(m, d[m])
        if not p and not a.comprobar:
            if not d[m]:
                print(f"FALTA  {m}: tu ComfyUI no conoce la carpeta '{m.split('/')[0]}'; actualizalo")
                faltan += 1
                continue
            try:
                descargar(m, d[m][0], a.conexiones)
                p = d[m][0]
            except (requests.RequestException, RuntimeError, OSError) as e:
                print(f"  {e}")
        print(f"{'OK   ' if p else 'FALTA'}  {m}  ({tam / 1e9:.2f} GB)", flush=True)
        faltan += not p
    print("Estan todos." if not faltan else f"Faltan {faltan} de {len(MODELOS)}.")
    return 1 if faltan else 0


if __name__ == "__main__":
    sys.exit(main())
