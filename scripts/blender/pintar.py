"""Cambia el color de la carroceria de un coche hecho en plata:  blender -b -P pintar.py -- lote.json
[{glb, nombre, salida, color:[r,g,b] sRGB}]. Cristales, ruedas, faros y lo que tiene color propio no se tocan."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import util  # noqa: E402


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.vaciar()
    bpy.ops.import_scene.gltf(filepath=t["glb"])
    for im in {i for i in (util.imagen_de(b.inputs["Base Color"]) for b in map(util.bsdf, bpy.data.materials) if b) if i}:
        px = util.leer_pixeles(im).reshape(-1, 4)
        l = util.lin(px[:, :3])
        Y = l @ np.array([.2126, .7152, .0722])
        mx = px[:, :3].max(1)
        sat = (mx - px[:, :3].min(1)) / np.maximum(mx, .02)
        w = np.clip((Y - .13) / .14, 0, 1) * np.clip((.26 - sat) / .10, 0, 1)
        claro = float(np.median(Y[w > .8])) if (w > .8).any() else .5
        nuevo = util.lin(np.array(t["color"])) * np.clip(Y / claro, .25, 1.5)[:, None]
        vidrio = (px[:, 0] < .86 * px[:, 2]) & (sat > .22) & (mx > .15)   # lunas celestes: cristal tintado
        l = np.where(vidrio[:, None], np.array([.012, .014, .017]), l)
        px[:, :3] = util.srgb(l + (w * ~vidrio)[:, None] * (nuevo - l))
        util.guardar_pixeles(im, px)
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    d = Path(t["salida"])
    d.mkdir(parents=True, exist_ok=True)
    if len(ms) == 1:
        ms[0].name = f"SM_{t['nombre']}"
    util.exportar(ms, d / f"SM_{t['nombre']}.glb")
    util.guardar_texturas(d / "texturas", t["nombre"])
    util.exportar(ms, None, d / f"SM_{t['nombre']}.fbx")
print("PINTADO")
