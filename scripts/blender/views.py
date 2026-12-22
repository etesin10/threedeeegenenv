"""Renders a finished scene from new angles, to judge it as a 3D place and not only from the photo's camera.

blender -b output/<scene>/scene.blend -P scripts/blender/views.py -- <output folder> [samples]
Writes views/aerial.png, views/ground_near.png, views/far_side.png, views/on_deck.png (on_deck only if there is a bridge),
views/valley.png and views/valley_back.png (only with real terrain)
and views/contact_sheet.png with all of them.
"""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
DST = Path(argv[0]).resolve() / "views"
SAMPLES = int(argv[1]) if len(argv) > 1 else 48
DST.mkdir(parents=True, exist_ok=True)
S = bpy.context.scene
util.engine(S, "CYCLES", SAMPLES, (1280, 720))
meshes = [o for o in S.objects if o.type == "MESH" and not o.hide_render]


def box(objs):
    """World bounding box (min, max) of some objects."""
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


bridge = [o for o in meshes if "bridge" in o.name and ("_deck" in o.name or "_girder" in o.name)]
focus = bridge or [o for o in meshes if not any(k in o.name for k in ("floor", "terrain", "far", "exterior_far"))] or meshes
lo, hi = box(focus)
c = (lo + hi) / 2
size = max((hi - lo).x, (hi - lo).y, 8.0)
photo_cam = S.camera
f = photo_cam.matrix_world.translation if photo_cam else Vector((0, -size, 2))
side = (c - f)
side.z = 0
side = side.normalized() if side.length > 1e-3 else Vector((0, 1, 0))
across = Vector((-side.y, side.x, 0))

views = {
    "aerial": (c - side * size * .55 + across * size * .35 + Vector((0, 0, size * .45)), c, 24),
    "ground_near": (c - side * size * .35 - across * size * .45 + Vector((0, 0, 1.7)), c + Vector((0, 0, 1.5)), 22),
    "far_side": (c + side * size * .6 + across * size * .2 + Vector((0, 0, 3.0)), c, 24),
}
if bridge:
    deck = [o for o in bridge if "_deck" in o.name][0]
    dlo, dhi = box([deck])
    vs = [deck.matrix_world @ v.co for v in deck.data.vertices]
    a = min(vs, key=lambda p: (p - f).length)          # the deck end nearest the photo's camera
    b = max(vs, key=lambda p: (p - a).length)
    d = (b - a)
    d.z = 0
    d.normalize()
    eye = a + d * 3 + Vector((0, 0, 1.7))
    views["on_deck"] = (eye, eye + d * 20 + Vector((0, 0, -.5)), 20)

if any("terrain_" in o.name for o in meshes):        # real ground for kilometres: the whole valley from high up
    views["valley"] = (c - side * 900 + across * 300 + Vector((0, 0, 650)), c + side * 500, 28)
    views["valley_back"] = (c + side * 1100 - across * 200 + Vector((0, 0, 500)), c, 30)
cam = bpy.data.objects.new("cam_views", bpy.data.cameras.new("cam_views"))
S.collection.objects.link(cam)
cam.data.clip_end = 20000
S.camera = cam
done = []
for name, (p, t, lens) in views.items():
    cam.location, cam.data.lens = p, lens
    cam.rotation_euler = (t - p).to_track_quat("-Z", "Y").to_euler()
    S.render.filepath = str(DST / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    done.append(name)

# contact sheet: 2 columns (3 with more than four views), with Blender's own image API (no PIL inside Blender)
W, H = 1280, 720
cols = 3 if len(done) > 4 else 2
rws = (len(done) + cols - 1) // cols
sheet = bpy.data.images.new("sheet", cols * W, rws * H)
px = [0.0] * (4 * W * H * cols * rws)
for k, name in enumerate(done):
    im = bpy.data.images.load(str(DST / f"{name}.png"))
    src = list(im.pixels)
    ox, oy = (k % cols) * W, (rws - 1 - k // cols) * H
    for row in range(H):
        s0 = row * W * 4
        t0 = ((oy + row) * cols * W + ox) * 4
        px[t0:t0 + W * 4] = src[s0:s0 + W * 4]
sheet.pixels = px
sheet.filepath_raw = str(DST / "contact_sheet.png")
sheet.file_format = "PNG"
sheet.save()
print("VIEWS", ", ".join(done))
