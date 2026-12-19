"""Corrige el color base de assets ya exportados:  blender -b -P tenir.py -- lote.json   [{glb, fbx, nombre, factor:[r,g,b]}]

El factor (lineal) multiplica el color base (imagen o constante). Los metales y los negros no se tocan.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import util  # noqa: E402

INTOCABLES = ("metal", "negro", "patas", "canto", "goma", "bajo", "tirador", "panel", "esfera", "zocalo", "encimera", "barra", "flor", "jarron", "tallos", "interior", "corteza", *(f"libro{i}" for i in range(6)))


def lin(c):
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.vaciar()
    bpy.ops.import_scene.gltf(filepath=t["glb"])
    f, hechas = np.array(t["factor"]), set()
    for m in bpy.data.materials:
        if not m.node_tree or m.name.split(".")[0].rsplit("_", 1)[-1] in INTOCABLES:
            continue
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not b:
            continue
        s = b.inputs["Base Color"]
        n = s.links[0].from_node if s.links else None
        while n is not None and n.type != "TEX_IMAGE":     # saltar mezclas intermedias
            e = next((i for i in n.inputs if i.links), None)
            n = e.links[0].from_node if e else None
        if n is None:
            s.default_value = (*np.clip(np.array(s.default_value[:3]) * f, 0, 1), 1)
        elif n.image and n.image.name not in hechas:
            im = n.image
            hechas.add(im.name)
            px = np.empty(len(im.pixels), np.float32)
            im.pixels.foreach_get(px)
            px = px.reshape(-1, 4)
            mx = px[:, :3].max(1)                          # cromados, blancos y grises conservan su neutralidad
            w = np.clip(((mx - px[:, :3].min(1)) / np.maximum(mx, .02) - .10) / .20, 0, 1)[:, None]
            lum = float(np.exp(np.log(f).mean()))
            if not t.get("neutros"):                       # en madera o tela el claro de la veta tambien se tine
                w = np.ones_like(w)
            px[:, :3] = srgb(lin(px[:, :3]) * (lum + w * (f - lum)))   # los pixeles de un PNG/JPG sRGB llegan codificados
            im.pixels.foreach_set(px.ravel())
            im.update()
            im.pack()
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    d = Path(t["glb"]).parent
    (d / "texturas").mkdir(exist_ok=True)
    util.exportar(ms, t["glb"])
    for im in bpy.data.images:                             # texturas sueltas para el FBX
        if im.size[0]:
            im.filepath_raw = str(d / "texturas" / f"T_{t['nombre']}_{''.join(ch if ch.isalnum() else '_' for ch in im.name)}.png")
            im.file_format = "PNG"
            im.save()
    util.exportar(ms, None, t["fbx"])
    bpy.ops.wm.save_as_mainfile(filepath=str(d / f"{t['nombre']}.blend"), copy=True)
print("TENIDO")
