"""Cambia el color de la carroceria de un coche hecho en plata:  blender -b -P pintar.py -- lote.json
[{glb, nombre, salida, color:[r,g,b] sRGB}]. Cristales, ruedas, faros y lo que tiene color propio no se tocan."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import util  # noqa: E402


def lin(c):
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def imagen_base(m):
    b = m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    s = b and b.inputs["Base Color"]
    n = s.links[0].from_node if s and s.links else None
    while n is not None and n.type != "TEX_IMAGE":
        e = next((i for i in n.inputs if i.links), None)
        n = e.links[0].from_node if e else None
    return n.image if n else None


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.vaciar()
    bpy.ops.import_scene.gltf(filepath=t["glb"])
    for im in {i for i in (imagen_base(m) for m in bpy.data.materials) if i}:
        px = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        l = lin(px[:, :3])
        Y = l @ np.array([.2126, .7152, .0722])
        mx = px[:, :3].max(1)
        sat = (mx - px[:, :3].min(1)) / np.maximum(mx, .02)
        w = np.clip((Y - .13) / .14, 0, 1) * np.clip((.26 - sat) / .10, 0, 1)
        claro = float(np.median(Y[w > .8])) if (w > .8).any() else .5
        nuevo = lin(np.array(t["color"])) * np.clip(Y / claro, .25, 1.5)[:, None]
        vidrio = (px[:, 0] < .86 * px[:, 2]) & (sat > .22) & (mx > .15)   # lunas celestes: cristal tintado
        l = np.where(vidrio[:, None], np.array([.012, .014, .017]), l)
        px[:, :3] = srgb(l + (w * ~vidrio)[:, None] * (nuevo - l))
        im.pixels.foreach_set(px.ravel())
        im.update()
        im.pack()
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    d = Path(t["salida"])
    (d / "texturas").mkdir(parents=True, exist_ok=True)
    if len(ms) == 1:
        ms[0].name = f"SM_{t['nombre']}"
    util.exportar(ms, d / f"SM_{t['nombre']}.glb")
    for im in bpy.data.images:
        if im.size[0]:
            im.filepath_raw = str(d / "texturas" / f"T_{t['nombre']}_{''.join(ch if ch.isalnum() else '_' for ch in im.name)}.png")
            im.file_format = "PNG"
            im.save()
    util.exportar(ms, None, d / f"SM_{t['nombre']}.fbx")
print("PINTADO")
