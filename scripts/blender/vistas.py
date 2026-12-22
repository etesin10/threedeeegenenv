"""Renderiza una escena terminada desde angulos nuevos, para juzgarla como lugar 3D y no solo desde la camara de la foto.

blender -b salida/<escena>/escena.blend -P scripts/blender/vistas.py -- <carpeta de salida> [muestras]
Escribe vistas/aerea.png, vistas/suelo_cerca.png, vistas/otra_orilla.png, vistas/en_tablero.png (en_tablero solo si hay puente),
vistas/valle.png y vistas/valle_atras.png (solo con terreno real)
y vistas/hoja_contactos.png con todas.
"""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import util  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
DST = Path(argv[0]).resolve() / "vistas"
MUESTRAS = int(argv[1]) if len(argv) > 1 else 48
DST.mkdir(parents=True, exist_ok=True)
S = bpy.context.scene
util.motor(S, "CYCLES", MUESTRAS, (1280, 720))
meshes = [o for o in S.objects if o.type == "MESH" and not o.hide_render]


def box(objs):
    """Caja envolvente en el mundo (min, max) de unos objetos."""
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


bridge = [o for o in meshes if "puente" in o.name and ("_tablero" in o.name or "_viga" in o.name)]
focus = bridge or [o for o in meshes if not any(k in o.name for k in ("suelo", "terreno", "lejos", "exterior_lejos"))] or meshes
lo, hi = box(focus)
c = (lo + hi) / 2
size = max((hi - lo).x, (hi - lo).y, 8.0)
photo_cam = S.camera
f = photo_cam.matrix_world.translation if photo_cam else Vector((0, -size, 2))
side = (c - f)
side.z = 0
side = side.normalized() if side.length > 1e-3 else Vector((0, 1, 0))
across = Vector((-side.y, side.x, 0))

vistas = {
    "aerea": (c - side * size * .55 + across * size * .35 + Vector((0, 0, size * .45)), c, 24),
    "suelo_cerca": (c - side * size * .35 - across * size * .45 + Vector((0, 0, 1.7)), c + Vector((0, 0, 1.5)), 22),
    "otra_orilla": (c + side * size * .6 + across * size * .2 + Vector((0, 0, 3.0)), c, 24),
}
if bridge:
    tablero = [o for o in bridge if "_tablero" in o.name][0]
    dlo, dhi = box([tablero])
    vs = [tablero.matrix_world @ v.co for v in tablero.data.vertices]
    a = min(vs, key=lambda p: (p - f).length)          # el extremo del tablero mas cercano a la camara de la foto
    b = max(vs, key=lambda p: (p - a).length)
    d = (b - a)
    d.z = 0
    d.normalize()
    eye = a + d * 3 + Vector((0, 0, 1.7))
    vistas["en_tablero"] = (eye, eye + d * 20 + Vector((0, 0, -.5)), 20)

if any("terreno_" in o.name for o in meshes):        # suelo real de kilometros: todo el valle desde arriba
    vistas["valle"] = (c - side * 900 + across * 300 + Vector((0, 0, 650)), c + side * 500, 28)
    vistas["valle_atras"] = (c + side * 1100 - across * 200 + Vector((0, 0, 500)), c, 30)
cam = bpy.data.objects.new("vistas_cam", bpy.data.cameras.new("vistas_cam"))
S.collection.objects.link(cam)
cam.data.clip_end = 20000
S.camera = cam
done = []
for name, (p, t, lens) in vistas.items():
    cam.location, cam.data.lens = p, lens
    cam.rotation_euler = (t - p).to_track_quat("-Z", "Y").to_euler()
    S.render.filepath = str(DST / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    done.append(name)

# hoja de contactos: 2 columnas (3 con mas de cuatro vistas), con la API de imagenes de Blender (sin PIL dentro de Blender)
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
sheet.filepath_raw = str(DST / "hoja_contactos.png")
sheet.file_format = "PNG"
sheet.save()
print("VISTAS", ", ".join(done))
