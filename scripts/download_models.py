"""Downloads or checks the ComfyUI models Escenas3D needs (about 24 GB, no account or key).

    Download-Models.cmd                         downloads what is missing (if cut, it resumes where it was)
    Download-Models.cmd --check                 only says what is there and what is missing
    Download-Models.cmd --folder D:/models      where to save them, if ComfyUI is closed

The folder comes, in this order, from --folder, the COMFY_MODELS variable, comfyui.models_folder or ComfyUI itself if it is open.
Origin and licence of each model: docs/models.md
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
from common import load_config, save_json, read_json  # noqa: E402
import legacy_names  # noqa: E402

HF = "https://huggingface.co/{}/resolve/main/{}"
OTHER_SIZES = {"vae/flux2-vae.safetensors": {336213556}}   # the same VAE published with other layer names: also valid
CHUNK = 64 * 2 ** 20
# file in the models folder -> (Hugging Face repository, path inside, bytes)
MODELS = {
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


def comfy_folders(url: str) -> dict[str, list[Path]]:
    """Folders where the open ComfyUI looks for each model kind; empty if it does not answer."""
    try:
        r = requests.get(url.rstrip("/") + "/experiment/models", timeout=5)
        r.raise_for_status()
        return {x["name"]: [Path(p) for p in x["folders"]] for x in r.json()}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return {}


def targets(cfg: dict, folder: str | None = None) -> dict[str, list[Path]]:
    """Possible places of each model; the first is where it would be downloaded. Empty if the folder is unknown."""
    root = folder or os.environ.get("COMFY_MODELS") or cfg["comfyui"].get("models_folder")
    if root:
        return {m: [Path(root) / m] for m in MODELS}
    c = comfy_folders(cfg["comfyui"]["url"])
    if not c:
        return {}
    r = {}
    for m in MODELS:
        kind, file = m.split("/")
        r[m] = [d / file for d in c.get(kind, [])]
    return r


def installed(model: str, spots: list[Path]) -> Path | None:
    """Path of the model if it is complete (same size as the original)."""
    ok_ = {MODELS[model][2]} | OTHER_SIZES.get(model, set())
    return next((p for p in spots if p.exists() and p.stat().st_size in ok_), None)


def _range(url: str, part: Path, ini: int, end: int) -> None:
    """Downloads bytes start..end to their place inside the half-done file, with 5 attempts."""
    error = None
    for _ in range(5):
        try:
            with requests.get(url, headers={"Range": f"bytes={ini}-{end}"}, stream=True, timeout=60) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    raise RuntimeError("the server does not allow ranged downloads")
                with open(part, "r+b") as f:
                    f.seek(ini)
                    for b in r.iter_content(2 ** 20):
                        f.write(b)
                    if f.tell() == end + 1:
                        return
        except requests.RequestException as e:
            error = e
    raise RuntimeError(f"download failed for {part.name} ({error or 'incomplete'})")


def download(model: str, target: Path, connections: int = 8) -> None:
    """Downloads a model in parallel chunks, records the finished ones so it can resume another day and checks its SHA-256."""
    repo, route, nbytes = MODELS[model]
    url = HF.format(repo, route)
    head = requests.head(url, allow_redirects=False, timeout=60)
    head.raise_for_status()
    if int(head.headers.get("x-linked-size") or nbytes) != nbytes:
        raise RuntimeError(f"{target.name} is no longer the same file at {repo}; see docs/models.md")
    sha = (head.headers.get("x-linked-etag") or "").strip('"')
    target.parent.mkdir(parents=True, exist_ok=True)
    part, notes = target.with_name(target.name + ".part"), target.with_name(target.name + ".part.json")
    done_items = set(read_json(notes, []) or []) if part.exists() and part.stat().st_size == nbytes else set()
    missing = nbytes - len(done_items) * CHUNK
    if shutil.disk_usage(target.parent).free < (nbytes if not part.exists() else 0) + 2 ** 30:
        raise RuntimeError(f"there is no room in {target.parent} for {nbytes / 1e9:.1f} GB")
    if not done_items:
        with open(part, "wb") as f:
            f.truncate(nbytes)
    print(f"  downloading {target.name}: {max(missing, 0) / 1e9:.2f} GB", flush=True)
    lock = threading.Lock()

    def one(i: int) -> None:
        _range(url, part, i, min(i + CHUNK, nbytes) - 1)
        with lock:
            done_items.add(i)
            save_json(notes, sorted(done_items))
    with cf.ThreadPoolExecutor(connections) as ex:
        list(ex.map(one, [i for i in range(0, nbytes, CHUNK) if i not in done_items]))
    if len(sha) == 64:
        with open(part, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                notes.unlink(missing_ok=True)
                raise RuntimeError(f"{target.name} arrived damaged; run the download again")
    part.replace(target)
    notes.unlink(missing_ok=True)


def main() -> int:
    """Command line. Returns 0 if all models are there, 1 if any is missing and 2 if it is unknown where they go."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="downloads nothing")
    ap.add_argument("--folder", help="ComfyUI 'models' folder")
    ap.add_argument("--connections", type=int, default=8)
    argv, old = legacy_names.upgrade_argv(sys.argv[1:])
    if old:
        print("warning: options from the Spanish version still work, but please use the new ones: " + ", ".join(old), file=sys.stderr)
    a = ap.parse_args(argv)
    d = targets(load_config(), a.folder)
    if not d:
        print("I do not know where the models folder is. Open ComfyUI, or give the folder with --folder.")
        return 2
    missing_ = 0
    for m, (_, _, nbytes) in MODELS.items():
        p = installed(m, d[m])
        if not p and not a.check:
            if not d[m]:
                print(f"MISSING  {m}: your ComfyUI does not know the folder '{m.split('/')[0]}'; update it")
                missing_ += 1
                continue
            try:
                download(m, d[m][0], a.connections)
                p = d[m][0]
            except (requests.RequestException, RuntimeError, OSError) as e:
                print(f"  {e}")
        print(f"{'OK   ' if p else 'MISSING'}  {m}  ({nbytes / 1e9:.2f} GB)", flush=True)
        missing_ += not p
    print("All present." if not missing_ else f"Missing {missing_} of {len(MODELS)}.")
    return 1 if missing_ else 0


if __name__ == "__main__":
    sys.exit(main())
