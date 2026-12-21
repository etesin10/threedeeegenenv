"""Changes the body color of a car made in silver:  blender -b -P paint.py -- batch.json
[{glb, name, output, color:[r,g,b] sRGB}]. Glass, wheels, headlights and whatever has its own color are not touched."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import util  # noqa: E402


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.clear_scene()
    bpy.ops.import_scene.gltf(filepath=t["glb"])
    for im in {i for i in (util.image_of(b.inputs["Base Color"]) for b in map(util.bsdf, bpy.data.materials) if b) if i}:
        px = util.read_pixels(im).reshape(-1, 4)
        l = util.lin(px[:, :3])
        Y = l @ np.array([.2126, .7152, .0722])
        mx = px[:, :3].max(1)
        sat = (mx - px[:, :3].min(1)) / np.maximum(mx, .02)
        w = np.clip((Y - .13) / .14, 0, 1) * np.clip((.26 - sat) / .10, 0, 1)
        clear = float(np.median(Y[w > .8])) if (w > .8).any() else .5
        new_ = util.lin(np.array(t["color"])) * np.clip(Y / clear, .25, 1.5)[:, None]
        glass = (px[:, 0] < .86 * px[:, 2]) & (sat > .22) & (mx > .15)   # light blue windows: tinted glass
        l = np.where(glass[:, None], np.array([.012, .014, .017]), l)
        px[:, :3] = util.srgb(l + (w * ~glass)[:, None] * (new_ - l))
        util.save_pixels(im, px)
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    d = Path(t["output"])
    d.mkdir(parents=True, exist_ok=True)
    if len(ms) == 1:
        ms[0].name = f"SM_{t['name']}"
    util.export(ms, d / f"SM_{t['name']}.glb")
    util.save_textures(d / "textures", t["name"])
    util.export(ms, None, d / f"SM_{t['name']}.fbx")
print("PAINTED")
