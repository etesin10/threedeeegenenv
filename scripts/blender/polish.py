"""Touch-ups TRELLIS does not give:  blender -b -P polish.py -- batch.json   [{glb, fbx, name, ops:[...]}]

metal     chromed legs: neutral grey metal; colored upholstery: no metal at all
vase      the lower part is rebuilt turned in clear glass, with stems inside; the flowers are kept
shade     the lamp fabric glows with its own color
Each GLB keeps its original in `original/`, so repeating the step does not pile up changes.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import util  # noqa: E402


def metal(o):
    """Fixes the TRELLIS maps: chrome becomes neutral grey metal, and what has color stops being metal."""
    for m in o.data.materials:
        b = util.bsdf(m)
        ib, im = b and util.image_of(b.inputs["Base Color"]), b and util.image_of(b.inputs["Metallic"])
        if not ib or not im or tuple(ib.size) != tuple(im.size):
            continue
        C, M = util.read_pixels(ib), util.read_pixels(im)
        mx = C[..., :3].max(-1)
        sat = (mx - C[..., :3].min(-1)) / np.maximum(mx, .02)
        met = M[..., 2]
        chrome = np.clip((met - .55) / .25, 0, 1) * np.clip((.36 - sat) / .08, 0, 1)
        if chrome.mean() < .01:
            continue
        gray = np.repeat(np.clip(mx, 0, .82)[..., None], 3, -1) * np.array([.985, .995, 1.0])
        C[..., :3] += chrome[..., None] * (gray - C[..., :3])
        M[..., 2] = np.where(sat > .36, 0, met * (1 - chrome) + chrome)
        M[..., 1] = np.where(chrome > .5, np.minimum(M[..., 1], .28), M[..., 1])
        util.save_pixels(ib, C)
        util.save_pixels(im, M)
        print(f"  neutral metal on {chrome.mean():.0%} of the texture")


def _profile(V, n=48):
    """Radius by heights and how round each slice is."""
    h = V[:, 2].max()
    cuts_ = np.linspace(0, h, n + 1)
    c = np.median(V[V[:, 2] < .3 * h][:, :2], 0)
    r, red = np.zeros(n), np.zeros(n)
    d = V[:, :2] - c
    R, A = np.hypot(*d.T), ((np.arctan2(d[:, 1], d[:, 0]) + math.pi) / (2 * math.pi) * 10).astype(int) % 10
    for i in range(n):
        s = (V[:, 2] >= cuts_[i] - h / n * .5) & (V[:, 2] <= cuts_[i + 1] + h / n * .5)
        q = [np.percentile(R[s & (A == k)], 90) for k in range(10) if (s & (A == k)).any()]
        r[i] = np.median(q) if q else 0
        red[i] = np.std(q) / max(np.mean(q), 1e-4) if len(q) >= 8 else 9
    return cuts_, c, r, red


def vase_(o):
    """Replaces the lower part with a turned glass vase with stems. Returns the pieces, or None if it cannot tell the rim."""
    V = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    base = V[:, 2].min()
    V[:, 2] -= base
    cuts_, c, r, red = _profile(V)
    n = len(r)
    k = int(n * .12)
    while k < n * .75 and (red[k] < .2 or red[k + 1] < .2) and r[k] < 1.6 * np.median(r[:k + 1]):
        k += 1
    z = float(cuts_[k])
    if not .18 < z / V[:, 2].max() < .72:
        print(f"  vase: cannot tell the rim ({z / V[:, 2].max():.2f}); left as is")
        return None
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z - base < z - .004], context="VERTS")
    bm.to_mesh(o.data)
    bm.free()
    cen = (cuts_[:k] + cuts_[1:k + 1]) / 2
    rad = np.convolve(np.pad(r[:k], 2, mode="edge"), [.1, .2, .4, .2, .1], "valid")
    zs = np.linspace(.002, z, 28)
    rs = np.interp(zs, cen, rad)
    g = max(.0018, .05 * rs.mean())
    outside = [(0, 0), (rs[0] * .92, 0), *zip(rs, zs)]
    inside = [(max(a - g, .002), b) for a, b in zip(rs[::-1], zs[::-1]) if b > 3 * g] + [(0, 3 * g)]
    profile, sides = outside + inside, 40
    vs, fs = [], []
    for a, b in profile:
        for j in range(sides):
            t = 2 * math.pi * j / sides
            vs.append((c[0] + a * math.cos(t), c[1] + a * math.sin(t), base + b))
    for i in range(len(profile) - 1):
        for j in range(sides):
            q = (j + 1) % sides
            fs.append((i * sides + j, i * sides + q, (i + 1) * sides + q, (i + 1) * sides + j))
    pieces = [_new("vase_glass", vs, fs, {"color": [.93, .97, .96], "rough": .02, "transmission": 1.0})]
    vs, fs, rng = [], [], np.random.default_rng(3)         # stems: they cross at the neck and spread at the bottom
    neck = float(np.interp(z, zs, rs)) - 2 * g
    for _ in range(6):
        a0, a1 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        p0 = np.array([c[0] + .6 * neck * math.cos(a0), c[1] + .6 * neck * math.sin(a0), base + z + .01])
        rb = max(.55 * rs[2], .004)
        p1 = np.array([c[0] + rb * math.cos(a1), c[1] + rb * math.sin(a1), base + 3 * g + rng.uniform(.004, .03)])
        gr, m0 = rng.uniform(.0014, .0024), len(vs)
        for p in (p0, (p0 + p1) / 2 * np.array([1, 1, 1]), p1):
            lim = float(np.interp(p[2] - base, zs, rs)) - 2 * g - gr
            d = p[:2] - c
            p = np.array([*(c + d * min(1, lim / max(np.hypot(*d), 1e-5))), p[2]])
            vs += [(p[0] + gr * math.cos(t), p[1] + gr * math.sin(t), p[2]) for t in np.arange(6) * math.pi / 3]
        fs += [(m0 + i * 6 + j, m0 + i * 6 + (j + 1) % 6, m0 + (i + 1) * 6 + (j + 1) % 6, m0 + (i + 1) * 6 + j) for i in range(2) for j in range(6)]
    pieces.append(_new("stems", vs, fs, {"color": [.42, .55, .26], "rough": .6}))
    print(f"  glass vase up to {z * 100:.0f} cm")
    return pieces


def _new(name, vs, fs, mat):
    """New object with its material, without repeated vertices and with faces outward."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.uv_layers.new(name="UVMap")
    me.materials.append(util.material(name, mat))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return o


def shade(o):
    """The high, wide half of the lamp goes to an emitting material."""
    co = np.array([v.co for v in o.data.vertices])
    h, c = co[:, 2].max(), np.median(co[:, :2], 0)
    R = np.hypot(*(co[:, :2] - c).T)
    width = np.percentile(R, 97)
    tall = co[:, 2][R > .6 * width]
    z0 = float(np.percentile(tall[tall > .35 * h], 2)) if (tall > .35 * h).any() else .55 * h
    b = o.data.materials[0].copy()
    b.name = o.data.materials[0].name + "_shade"
    n = util.bsdf(b)
    L = b.node_tree.links
    if n.inputs["Base Color"].links:
        L.new(n.inputs["Base Color"].links[0].from_socket, n.inputs["Emission Color"])
    else:
        n.inputs["Emission Color"].default_value = n.inputs["Base Color"].default_value
    n.inputs["Emission Strength"].default_value = 1.6
    o.data.materials.append(b)
    for p in o.data.polygons:
        if p.center.z > z0 and math.hypot(p.center.x - c[0], p.center.y - c[1]) > .3 * width:
            p.material_index = len(o.data.materials) - 1


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.clear_scene()
    glb = Path(t["glb"])
    orig = glb.parent / "original" / glb.name
    if not orig.exists():
        orig.parent.mkdir(exist_ok=True)
        shutil.copy2(glb, orig)
    bpy.ops.import_scene.gltf(filepath=str(orig))
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in ms:                                            # real coordinates in the mesh
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world.identity()
    for o in [o for o in bpy.context.scene.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(o)
    o = util.join(ms, f"SM_{t['name']}")
    print(t["name"], t["ops"])
    for op in t["ops"]:
        r = {"metal": metal, "vase_": vase_, "shade": shade}[op](o)
        if r:
            o = util.join([o, *r], f"SM_{t['name']}")
    util.export([o], glb)
    util.save_textures(glb.parent / "textures", t["name"])
    util.export([o], None, t["fbx"])
print("POLISHED")
