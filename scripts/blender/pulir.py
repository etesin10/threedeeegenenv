"""Retoques que TRELLIS no da:  blender -b -P pulir.py -- lote.json   [{glb, fbx, nombre, ops:[...]}]

metal     patas cromadas: metal gris neutro; tapizados de color: nada de metal
jarron    la parte de abajo se rehace torneada en vidrio transparente, con tallos dentro; las flores se conservan
pantalla  la tela de la lampara brilla con su propio color
Cada GLB guarda su original en `original/`, asi que repetir el paso no acumula cambios.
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


def _bsdf(m):
    return m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def _imagen(s):
    """Imagen que alimenta una entrada (saltando separadores y mezclas)."""
    n = s.links[0].from_node if s and s.links else None
    while n is not None and n.type != "TEX_IMAGE":
        e = next((i for i in n.inputs if i.links), None)
        n = e.links[0].from_node if e else None
    return n.image if n else None


def _leer(im):
    px = np.empty(len(im.pixels), np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(im.size[1], im.size[0], 4)


def _guardar(im, px):
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()


def metal(o):
    for m in o.data.materials:
        b = _bsdf(m)
        ib, im = b and _imagen(b.inputs["Base Color"]), b and _imagen(b.inputs["Metallic"])
        if not ib or not im or tuple(ib.size) != tuple(im.size):
            continue
        C, M = _leer(ib), _leer(im)
        mx = C[..., :3].max(-1)
        sat = (mx - C[..., :3].min(-1)) / np.maximum(mx, .02)
        met = M[..., 2]
        cromo = np.clip((met - .55) / .25, 0, 1) * np.clip((.36 - sat) / .08, 0, 1)
        if cromo.mean() < .01:
            continue
        gris = np.repeat(np.clip(mx, 0, .82)[..., None], 3, -1) * np.array([.985, .995, 1.0])
        C[..., :3] += cromo[..., None] * (gris - C[..., :3])
        M[..., 2] = np.where(sat > .36, 0, met * (1 - cromo) + cromo)
        M[..., 1] = np.where(cromo > .5, np.minimum(M[..., 1], .28), M[..., 1])
        _guardar(ib, C)
        _guardar(im, M)
        print(f"  metal neutro en el {cromo.mean():.0%} de la textura")


def _perfil(V, n=48):
    """Radio por alturas y lo redonda que es cada rodaja."""
    h, c = V[:, 2].max(), None
    cortes = np.linspace(0, h, n + 1)
    c = np.median(V[V[:, 2] < .3 * h][:, :2], 0)
    r, red = np.zeros(n), np.zeros(n)
    d = V[:, :2] - c
    R, A = np.hypot(*d.T), ((np.arctan2(d[:, 1], d[:, 0]) + math.pi) / (2 * math.pi) * 10).astype(int) % 10
    for i in range(n):
        s = (V[:, 2] >= cortes[i] - h / n * .5) & (V[:, 2] <= cortes[i + 1] + h / n * .5)
        q = [np.percentile(R[s & (A == k)], 90) for k in range(10) if (s & (A == k)).any()]
        r[i] = np.median(q) if q else 0
        red[i] = np.std(q) / max(np.mean(q), 1e-4) if len(q) >= 8 else 9
    return cortes, c, r, red


def jarron(o):
    V = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    base = V[:, 2].min()
    V[:, 2] -= base
    cortes, c, r, red = _perfil(V)
    n = len(r)
    k = int(n * .12)
    while k < n * .75 and (red[k] < .2 or red[k + 1] < .2) and r[k] < 1.6 * np.median(r[:k + 1]):
        k += 1
    z = float(cortes[k])
    if not .18 < z / V[:, 2].max() < .72:
        print(f"  jarron: no distingo el borde ({z / V[:, 2].max():.2f}); se queda como esta")
        return None
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z - base < z - .004], context="VERTS")
    bm.to_mesh(o.data)
    bm.free()
    cen = (cortes[:k] + cortes[1:k + 1]) / 2
    rad = np.convolve(np.pad(r[:k], 2, mode="edge"), [.1, .2, .4, .2, .1], "valid")
    zs = np.linspace(.002, z, 28)
    rs = np.interp(zs, cen, rad)
    g = max(.0018, .05 * rs.mean())
    fuera = [(0, 0), (rs[0] * .92, 0), *zip(rs, zs)]
    dentro = [(max(a - g, .002), b) for a, b in zip(rs[::-1], zs[::-1]) if b > 3 * g] + [(0, 3 * g)]
    perfil, lados = fuera + dentro, 40
    vs, fs = [], []
    for a, b in perfil:
        for j in range(lados):
            t = 2 * math.pi * j / lados
            vs.append((c[0] + a * math.cos(t), c[1] + a * math.sin(t), base + b))
    for i in range(len(perfil) - 1):
        for j in range(lados):
            q = (j + 1) % lados
            fs.append((i * lados + j, i * lados + q, (i + 1) * lados + q, (i + 1) * lados + j))
    piezas = [_nueva("vidrio_jarron", vs, fs, {"color": [.93, .97, .96], "rug": .02, "transmision": 1.0})]
    vs, fs, rng = [], [], np.random.default_rng(3)         # tallos: se cruzan en el cuello y se abren abajo
    cuello = float(np.interp(z, zs, rs)) - 2 * g
    for s in range(6):
        a0, a1 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        p0 = np.array([c[0] + .6 * cuello * math.cos(a0), c[1] + .6 * cuello * math.sin(a0), base + z + .01])
        rb = max(.55 * rs[2], .004)
        p1 = np.array([c[0] + rb * math.cos(a1), c[1] + rb * math.sin(a1), base + 3 * g + rng.uniform(.004, .03)])
        gr, m0 = rng.uniform(.0014, .0024), len(vs)
        for p in (p0, (p0 + p1) / 2 * np.array([1, 1, 1]), p1):
            lim = float(np.interp(p[2] - base, zs, rs)) - 2 * g - gr
            d = p[:2] - c
            p = np.array([*(c + d * min(1, lim / max(np.hypot(*d), 1e-5))), p[2]])
            vs += [(p[0] + gr * math.cos(t), p[1] + gr * math.sin(t), p[2]) for t in np.arange(6) * math.pi / 3]
        fs += [(m0 + i * 6 + j, m0 + i * 6 + (j + 1) % 6, m0 + (i + 1) * 6 + (j + 1) % 6, m0 + (i + 1) * 6 + j) for i in range(2) for j in range(6)]
    piezas.append(_nueva("tallos", vs, fs, {"color": [.42, .55, .26], "rug": .6}))
    print(f"  jarron de vidrio hasta {z * 100:.0f} cm")
    return piezas


def _nueva(nombre, vs, fs, mat):
    me = bpy.data.meshes.new(nombre)
    me.from_pydata(vs, [], fs)
    me.uv_layers.new(name="UVMap")
    me.materials.append(util.material(nombre, mat))
    o = bpy.data.objects.new(nombre, me)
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


def pantalla(o):
    """La mitad alta y ancha de la lampara pasa a un material que emite."""
    co = np.array([v.co for v in o.data.vertices])
    h, c = co[:, 2].max(), np.median(co[:, :2], 0)
    R = np.hypot(*(co[:, :2] - c).T)
    ancho = np.percentile(R, 97)
    altas = co[:, 2][R > .6 * ancho]
    z0 = float(np.percentile(altas[altas > .35 * h], 2)) if (altas > .35 * h).any() else .55 * h
    b = o.data.materials[0].copy()
    b.name = o.data.materials[0].name + "_pantalla"
    n = _bsdf(b)
    L = b.node_tree.links
    if n.inputs["Base Color"].links:
        L.new(n.inputs["Base Color"].links[0].from_socket, n.inputs["Emission Color"])
    else:
        n.inputs["Emission Color"].default_value = n.inputs["Base Color"].default_value
    n.inputs["Emission Strength"].default_value = 1.6
    o.data.materials.append(b)
    for p in o.data.polygons:
        if p.center.z > z0 and math.hypot(p.center.x - c[0], p.center.y - c[1]) > .3 * ancho:
            p.material_index = len(o.data.materials) - 1


for t in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")):
    util.vaciar()
    glb = Path(t["glb"])
    orig = glb.parent / "original" / glb.name
    if not orig.exists():
        orig.parent.mkdir(exist_ok=True)
        shutil.copy2(glb, orig)
    bpy.ops.import_scene.gltf(filepath=str(orig))
    ms = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in ms:                                            # coordenadas reales en la malla
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world.identity()
    for o in [o for o in bpy.context.scene.objects if o.type == "EMPTY"]:
        bpy.data.objects.remove(o)
    o = util.unir(ms, f"SM_{t['nombre']}")
    print(t["nombre"], t["ops"])
    for op in t["ops"]:
        r = {"metal": metal, "jarron": jarron, "pantalla": pantalla}[op](o)
        if r:
            o = util.unir([o, *r], f"SM_{t['nombre']}")
    util.exportar([o], glb)
    d = glb.parent / "texturas"
    d.mkdir(exist_ok=True)
    for im in bpy.data.images:
        if im.size[0]:
            im.filepath_raw = str(d / f"T_{t['nombre']}_{''.join(ch if ch.isalnum() else '_' for ch in im.name)}.png")
            im.file_format = "PNG"
            im.save()
    util.exportar([o], None, t["fbx"])
print("PULIDO")
