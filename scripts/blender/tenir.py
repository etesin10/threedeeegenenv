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


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.vaciar()
    bpy.ops.import_scene.gltf(filepath=t["glb"])
    f, hechas = np.array(t["factor"]), set()
    for m in bpy.data.materials:
        if not m.node_tree or m.name.split(".")[0].rsplit("_", 1)[-1] in INTOCABLES:
            continue
        b = util.bsdf(m)
        if not b:
            continue
        s = b.inputs["Base Color"]
        im = util.imagen_de(s)
        if im is None:
            s.default_value = (*np.clip(np.array(s.default_value[:3]) * f, 0, 1), 1)
        elif im.name not in hechas:
            hechas.add(im.name)
            px = util.leer_pixeles(im).reshape(-1, 4)
            mx = px[:, :3].max(1)                          # cromados, blancos y grises conservan su neutralidad
            w = np.clip(((mx - px[:, :3].min(1)) / np.maximum(mx, .02) - .10) / .20, 0, 1)[:, None]
            lum = float(np.exp(np.log(f).mean()))
            if not t.get("neutros"):                       # en madera o tela el claro de la veta tambien se tine
                w = np.ones_like(w)
            px[:, :3] = util.srgb(util.lin(px[:, :3]) * (lum + w * (f - lum)))   # los pixeles de un PNG/JPG sRGB llegan codificados
            util.guardar_pixeles(im, px)
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    d = Path(t["glb"]).parent
    util.exportar(ms, t["glb"])
    util.guardar_texturas(d / "texturas", t["nombre"])     # texturas sueltas para el FBX
    util.exportar(ms, None, t["fbx"])
    bpy.ops.wm.save_as_mainfile(filepath=str(d / f"{t['nombre']}.blend"), copy=True)
print("TENIDO")
