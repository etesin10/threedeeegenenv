"""Copies what the Spanish version left on disk into the English layout. It never moves or deletes anything.

    .venv\\Scripts\\python.exe scripts\\migrate_legacy.py            # shows what it would copy
    .venv\\Scripts\\python.exe scripts\\migrate_legacy.py --apply    # copies it

  01_entrada/<scene>      -> 01_input/<scene>       referencia.* -> reference.*, notas.txt -> notes.txt...
  salida/<scene>          -> output/<scene>         informe.json -> report.json, escena.* -> scene.*, objetos/ -> objects/...
  library/objetos/<model> -> library/objects/<model with its new key, so new scenes reuse it>
  library/materiales      -> library/materials

JSON files get their keys in English (and the values that are names of the pipeline: kinds, routes, stages, statuses).
Names of objects inside old scenes (armario_alto_1...) stay as they were: they are data, not code.
What already exists in the target is left alone. Guide: docs/migration.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_json, slug  # noqa: E402
from legacy_names import MAP, VALUES  # noqa: E402

# Whole file or folder names of the Spanish version -> English ones (the extension is kept).
FILES = {"informe": "report", "escena": "scene", "referencia": "reference", "notas": "notes", "descripcion": "description",
         "objetos": "objects", "trabajo": "work", "texturas": "textures", "referencias": "references", "mascaras": "masks",
         "importar_en_unreal": "import_into_unreal", "render_vs_referencia": "render_vs_reference", "render_vista2": "render_view2",
         "maqueta_vs_referencia": "blockout_vs_reference", "control_vs_referencia": "control_vs_reference", "maqueta": "blockout",
         "analisis": "analysis", "entrada": "input", "progreso": "progress", "lote": "batch", "luces": "lights", "puntos": "points",
         "pulir": "polish", "tinte": "tint", "pintura": "paint", "madera_foto": "wood_photo", "madera_parche": "wood_patch",
         "suelo_parche": "floor_patch", "arquitectura": "architecture", "SM_arquitectura": "SM_architecture", "indice": "index",
         "referencia_generada": "generated_reference", "hoja_referencias": "references_sheet", "cielo": "sky"}
PREFIXES = {"vista": "view", "sup_": "surface_", "luz_": "light_", "pared_": "wall_", "T_suelo": "T_floor"}
# JSON fields whose value is a pipeline name (kind, route...), not free text or an object name.
VALUE_FIELDS = {"kind", "route", "template", "support", "faces_toward", "category", "stage", "paused", "from_stage", "source",
                "provider", "review_mode", "mode", "wall", "place", "face"}
STATUS = {"en_curso": "in_progress", "con_avisos": "with_warnings", "interrumpido": "interrupted"}
# Same length, so the byte offsets inside an FBX stay valid.
FBX_PATHS = [(b"objetos", b"objects"), (b"texturas", b"textures")]


def new_name(name: str) -> str:
    """English name of a file or folder of the Spanish version (unknown names are kept)."""
    stem, dot, ext = name.partition(".")
    if stem in FILES:
        return FILES[stem] + dot + ext
    for a, b in PREFIXES.items():
        if stem.startswith(a):
            return b + stem[len(a):] + dot + ext
    return name


def convert(d, key: str = ""):
    """JSON of the Spanish version -> English keys, and English values where the value is a pipeline name."""
    if isinstance(d, dict):
        return {MAP.get(k, k) if isinstance(k, str) else k: convert(v, MAP.get(k, k)) for k, v in d.items()}
    if isinstance(d, list):
        return [convert(x, key) for x in d]
    if isinstance(d, str):
        if key == "status":
            if d.startswith("pausa_"):
                return "paused_" + MAP.get(d[6:], d[6:])
            return STATUS.get(d, d)
        if key in VALUE_FIELDS:
            return VALUES.get(d) or MAP.get(d, d)
        if d.startswith(("salida", "01_entrada")) or "\\salida\\" in d or "/salida/" in d:   # paths saved in the state
            return d.replace("salida", "output").replace("01_entrada", "01_input")
    return d


def copy_tree(src: Path, dst: Path, apply: bool, log: list) -> None:
    """Copies `src` into `dst` translating names, converting JSON and fixing paths inside FBX files."""
    for f in sorted(src.rglob("*")):
        if not f.is_file() or f.suffix in (".blend1", ".tmp"):
            continue
        rel = Path(*[new_name(p) for p in f.relative_to(src).parts])
        t = dst / rel
        if t.exists():
            continue
        log.append(f"{f.relative_to(ROOT)} -> {t.relative_to(ROOT)}")
        if not apply:
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".json":
            data = read_json(f)
            if data is not None:
                t.write_text(json.dumps(convert(data), indent=2, ensure_ascii=False), encoding="utf-8")
                continue
        if f.suffix == ".fbx":
            b = f.read_bytes()
            for x, y in FBX_PATHS:
                b = b.replace(x, y)
            t.write_bytes(b)
            shutil.copystat(f, t)
            continue
        shutil.copy2(f, t)


def footprint(version: int, *parts) -> str:
    """Same as objects.footprint, with an explicit version (to recompute old library keys)."""
    h = hashlib.sha1(str(version).encode())
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:10]


def library_key(folder: Path, cfg: dict) -> str | None:
    """New library key of an old model: finds the settings that produced its old key and recomputes it in English."""
    import objects
    old_kind, _, old_hash = folder.name.rpartition("_")
    ref = next((folder / n for n in ("referencia.png", "reference.png") if (folder / n).exists()), None)
    if not ref:
        return None
    b = ref.read_bytes()
    for tri, tex, remesh in ((8000, 1024, 512), (16000, 2048, 1024), (25000, 2048, 1024)):
        for shape in (1024, 1536):
            if footprint(objects.VERSION, b, tri, {"resolucion_forma": shape}, {"resolucion": tex}, remesh) == old_hash:
                kind = MAP.get(old_kind, old_kind)
                return f"{slug(kind)}_{footprint(objects.VERSION, b, tri, {'shape_resolution': shape}, {'resolution': tex}, remesh)}"
    return None


def main() -> int:
    """Command line. Without --apply it only lists what it would copy."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="copy (without it, only list)")
    a = ap.parse_args()
    log: list[str] = []
    for old, new in (("01_entrada", "01_input"), ("salida", "output")):
        for d in sorted(p for p in (ROOT / old).glob("*") if p.is_dir() and not p.name.startswith("_")):   # _archives stay
            copy_tree(d, ROOT / new / d.name, a.apply, log)
    copy_tree(ROOT / "library" / "materiales", ROOT / "library" / "materials", a.apply, log)
    from common import load_config
    cfg, skipped = load_config(), []
    for d in sorted(p for p in (ROOT / "library" / "objetos").glob("*") if p.is_dir()):
        k = library_key(d, cfg)
        if k:
            copy_tree(d, ROOT / "library" / "objects" / k, a.apply, log)
        else:
            skipped.append(d.name)
    print("\n".join(log) or "Nothing to copy.")
    if skipped:
        print(f"\nLibrary models whose settings I could not recognise (left only in library/objetos): {', '.join(skipped)}")
    print(f"\n{len(log)} file(s) " + ("copied." if a.apply else "would be copied. Run again with --apply to copy them."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
