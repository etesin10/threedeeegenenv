"""Builds an object and exports it:  blender -b -P build_object.py -- spec.json

spec: {name, output, size:[w,d,h], template|code, params, materials:{slot: spec}, render: bool}
code: path to a .py (already validated by objects.validate_code) with the function build(w, d, h) -> list of objects.
Several specs at once: {"batch": [spec, ...]} (a single Blender start).
"""
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).parent))
import templates  # noqa: E402
import util  # noqa: E402

DEFAULT = {"color": [.6, .6, .6], "rough": .5}


def build(e):
    """Builds an object from its spec `e`, gives it UVs and materials, and exports it with its stats.json and its image."""
    s = util.clear_scene()
    name, dst = e["name"], Path(e["output"])
    dst.mkdir(parents=True, exist_ok=True)
    w, d, h = e["size"]
    if e.get("code"):
        ns = {"__name__": "llm_model"}
        exec(compile(Path(e["code"]).read_text(encoding="utf-8"), e["code"], "exec"), ns)
        r = ns["build"](w, d, h)
        objs = [o for o in (r or []) if getattr(o, "type", "") == "MESH"] or [o for o in s.objects if o.type == "MESH"]
        for o in objs:
            if o.name not in s.collection.objects:
                s.collection.objects.link(o)
            for m in o.modifiers[:]:
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.modifier_apply(modifier=m.name)
            if not o.data.materials:
                o.data.materials.append(templates._mat("body"))
    else:
        objs = templates.TEMPLATES[e["template"]](w, d, h, e.get("params") or {})
    if not objs:
        raise RuntimeError("the build returned no meshes")
    bpy.context.view_layer.update()
    mats = e.get("materials") or {}
    for o in objs:
        opening = o.data.materials[0].name.split(".")[0]
        spec = mats.get(opening) or mats.get("body") or DEFAULT
        if not o.get("uv_list"):
            util.uv_cubic(o, spec.get("scale_m", 1.0), spec.get("rotate", False))
    for m in list(bpy.data.materials):
        opening = m.name.split(".")[0]
        util.material(m.name, mats.get(opening) or mats.get("body") or DEFAULT)
        m.name = f"M_{name}_{opening}"
    for o in objs:
        o.select_set(False)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    o = util.join(objs, f"SM_{name}")
    if e.get("code"):                              # fit to the requested box, base centered
        c = [v.co.copy() for v in o.data.vertices]
        lo, hi = [min(v[i] for v in c) for i in range(3)], [max(v[i] for v in c) for i in range(3)]
        k = [m / max(b - a, 1e-4) for m, a, b in zip((w, d, h), lo, hi)]
        if max(k) / min(k) < 1.25:                   # reasonable proportions: uniform scale
            k = [sum(k) / 3] * 3
        for v in o.data.vertices:
            v.co = ((v.co.x - (lo[0] + hi[0]) / 2) * k[0], (v.co.y - (lo[1] + hi[1]) / 2) * k[1], (v.co.z - lo[2]) * k[2])
    if not any(x.get("foliage") for x in [o]):               # loose leaves do not get weighted normals
        util.smooth(o)
    glb, fbx = dst / f"SM_{name}.glb", dst / f"SM_{name}.fbx"
    util.export([o], glb, fbx)
    o.data.calc_loop_triangles()
    info = {"triangles": len(o.data.loop_triangles), "dimensions_cm": [round(x * 100, 1) for x in o.dimensions],
            "materials": [m.name for m in o.data.materials], "uv": bool(o.data.uv_layers)}
    if e.get("render", True):
        util.studio_camera(s, o)
        util.engine(s, "CYCLES", 24, (512, 512))
        s.render.filepath = str(dst / f"preview_{name}.png")
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(dst / f"{name}.blend"), copy=True)
    (dst / "stats.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    failures = 0
    for e in data.get("batch", [data]):
        try:
            build(e)
            print("OK", e["name"])
        except Exception as ex:
            import traceback
            traceback.print_exc()
            failures += 1
            p = Path(e["output"])
            p.mkdir(parents=True, exist_ok=True)
            (p / "error.txt").write_text(f"{type(ex).__name__}: {ex}", encoding="utf-8")
    if failures and failures == len(data.get("batch", [data])):
        raise SystemExit(3)
