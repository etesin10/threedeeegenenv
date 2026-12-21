"""Fixes the base color of already exported assets:  blender -b -P tint.py -- batch.json   [{glb, fbx, name, factor:[r,g,b]}]

The (linear) factor multiplies the base color (image or constant). Metals and blacks are not touched.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import util  # noqa: E402

UNTOUCHABLE = ("metal", "black", "legs", "edge_band", "rubber", "low", "handle", "panel", "sphere", "baseboard", "counter", "bar", "flower", "vase_", "stems", "interior", "bark", *(f"book{i}" for i in range(6)))


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.clear_scene()
    bpy.ops.import_scene.gltf(filepath=t["glb"])
    f, done_ = np.array(t["factor"]), set()
    for m in bpy.data.materials:
        if not m.node_tree or m.name.split(".")[0].rsplit("_", 1)[-1] in UNTOUCHABLE:
            continue
        b = util.bsdf(m)
        if not b:
            continue
        s = b.inputs["Base Color"]
        im = util.image_of(s)
        if im is None:
            s.default_value = (*np.clip(np.array(s.default_value[:3]) * f, 0, 1), 1)
        elif im.name not in done_:
            done_.add(im.name)
            px = util.read_pixels(im).reshape(-1, 4)
            mx = px[:, :3].max(1)                          # chrome, whites and greys keep their neutrality
            w = np.clip(((mx - px[:, :3].min(1)) / np.maximum(mx, .02) - .10) / .20, 0, 1)[:, None]
            lum = float(np.exp(np.log(f).mean()))
            if not t.get("neutrals"):                       # on wood or fabric the light part of the grain is tinted too
                w = np.ones_like(w)
            px[:, :3] = util.srgb(util.lin(px[:, :3]) * (lum + w * (f - lum)))   # the pixels of an sRGB PNG/JPG arrive encoded
            util.save_pixels(im, px)
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    d = Path(t["glb"]).parent
    util.export(ms, t["glb"])
    util.save_textures(d / "textures", t["name"])     # loose textures for the FBX
    util.export(ms, None, t["fbx"])
    bpy.ops.wm.save_as_mainfile(filepath=str(d / f"{t['name']}.blend"), copy=True)
print("TINTED")
