"""Parametric templates for Blender (hard surface). Imported from build_object.py.

Each template receives (w, d, h, p) in meters and returns a list of mesh objects.
Convention: base centered at the origin, width along X, front toward -Y, Z up.
Each mesh carries a material whose name is the "slot" (body, front, handle...), resolved later.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector


# ---------------------------------------------------------------- primitives
def _mat(name):
    """Material with that name; created if it does not exist. Only the name matters here: the look is decided later."""
    return bpy.data.materials.get(name) or bpy.data.materials.new(name)


def _obj(bm, opening, soft=True):
    """Turns a bmesh into a scene object, with the material of its slot."""
    me = bpy.data.meshes.new(opening)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.materials.append(_mat(opening))
    o = bpy.data.objects.new(opening, me)
    bpy.context.scene.collection.objects.link(o)
    if soft:
        for f in me.polygons:
            f.use_smooth = True
    return o


def box(x0, x1, y0, y1, z0, z1, opening, bevel=0.003, seg=2):
    """Box between two corners, with rounded edges (`bevel` in meters; 0 = sharp edges)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    s = (x1 - x0, y1 - y0, z1 - z0)
    for v in bm.verts:
        v.co = Vector(((v.co.x + .5) * s[0] + x0, (v.co.y + .5) * s[1] + y0, (v.co.z + .5) * s[2] + z0))
    b = min(bevel, min(abs(x) for x in s) * 0.45)
    if b > 1e-5:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=b, segments=seg, profile=0.5, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, opening)


def cylinder(x, y, z0, z1, r, opening, axis="Z", seg=32, r2=None, bevel=0.0015):
    """Cylinder along `axis`; (x, y) are the other two coordinates in order."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=abs(z1 - z0))
    if bevel:
        edges = [e for e in bm.edges if len(e.link_faces) == 2 and any(len(f.verts) > 4 for f in e.link_faces)]
        bmesh.ops.bevel(bm, geom=edges, offset=min(bevel, r * .3, abs(z1 - z0) * .3), segments=2, profile=.5, affect="EDGES")
    c = (z0 + z1) / 2
    for v in bm.verts:
        a, b, k = v.co
        v.co = {"Z": Vector((a + x, b + y, k + c)), "X": Vector((k + c, a + x, b + y)), "Y": Vector((a + x, k + c, b + y))}[axis]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, opening)


def tube(points, r, opening, seg=12, sub=8, closed=False):
    """Tube that follows a smooth curve through the given points."""
    P = [Vector(p) for p in points]
    path_ = []
    n = len(P)
    for i in range(n if closed else n - 1):
        p0, p1, p2, p3 = (P[(i + k) % n] if closed else P[min(max(i + k, 0), n - 1)] for k in (-1, 0, 1, 2))
        for j in range(sub):
            t = j / sub
            path_.append(0.5 * ((2 * p1) + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    if not closed:
        path_.append(P[-1])
    bm = bmesh.new()
    rings, nrm = [], None
    m = len(path_)
    for i, c in enumerate(path_):
        a = path_[(i - 1) % m] if closed or i else c
        b = path_[(i + 1) % m] if closed or i < m - 1 else c
        t = (b - a).normalized()
        if nrm is None:
            nrm = t.orthogonal().normalized()
        nrm = (nrm - t * nrm.dot(t)).normalized()
        bi = t.cross(nrm)
        rings.append([bm.verts.new(c + (nrm * math.cos(q) + bi * math.sin(q)) * r)
                        for q in (2 * math.pi * k / seg for k in range(seg))])
    for i in range(m if closed else m - 1):
        A, B = rings[i], rings[(i + 1) % m]
        for k in range(seg):
            bm.faces.new((A[k], A[(k + 1) % seg], B[(k + 1) % seg], B[k]))
    if not closed:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, opening)


def ring(x, y, z, R, r, opening, seg=40):
    """Horizontal ring of radius `R` and thickness `r`."""
    return tube([(x + R * math.cos(a), y + R * math.sin(a), z) for a in (2 * math.pi * i / 10 for i in range(10))],
                r, opening, seg=8, sub=4, closed=True)


def prism(profile, x0, x1, opening, bevel=0.002):
    """Extrudes a closed profile [(y, z)...] along X."""
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for y, z in profile]
    b = [bm.verts.new((x1, y, z)) for y, z in profile]
    n = len(profile)
    bm.faces.new(a)
    bm.faces.new(list(reversed(b)))
    for i in range(n):
        bm.faces.new((a[i], b[i], b[(i + 1) % n], a[(i + 1) % n]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, profile=.5, affect="EDGES", clamp_overlap=True)
    return _obj(bm, opening)


def round_outline(w, d, r, n=10):
    """Rectangle with rounded corners, centered."""
    r = min(r, w / 2 - 1e-4, d / 2 - 1e-4)
    pts = []
    for cx, cy, a0 in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180), (w / 2 - r, -d / 2 + r, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def slab(outline, z0, z1, opening, bevel=0.003):
    """Flat piece from a closed outline [(x, y)...], between heights z0 and z1."""
    bm = bmesh.new()
    face = bm.faces.new([bm.verts.new((x, y, z0)) for x, y in outline])
    r = bmesh.ops.extrude_face_region(bm, geom=[face])
    bmesh.ops.translate(bm, verts=[v for v in r["geom"] if isinstance(v, bmesh.types.BMVert)], vec=(0, 0, z1 - z0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if bevel:
        edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6]
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, profile=.5, affect="EDGES", clamp_overlap=True)
    return _obj(bm, opening)


def band(w, d, r, profile, opening):
    """Sweeps a profile [(out, z)...] along the edge of a rounded rectangle (chrome table edge)."""
    bm = bmesh.new()
    rows = []
    for s, z in profile:
        rows.append([bm.verts.new((x, y, z)) for x, y in round_outline(w + 2 * s, d + 2 * s, r + s)])
    m = len(rows[0])
    for A, B in zip(rows, rows[1:]):
        for i in range(m):
            bm.faces.new((A[i], A[(i + 1) % m], B[(i + 1) % m], B[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, opening)


# ---------------------------------------------------------------- templates
def _handle(x, y, z, length, vertical=True, opening="handle"):
    """Arched handle with two plates."""
    h = length / 2
    e = (lambda a, sal: (x, y - sal, z + a)) if vertical else (lambda a, sal: (x + a, y - sal, z))
    o = [tube([e(-h, 0), e(-h * .85, .016), e(0, .026), e(h * .85, .016), e(h, 0)], .0045, opening, seg=8, sub=5)]
    for s in (-1, 1):
        px, _, pz = e(s * h, 0)
        o.append(cylinder(px, pz, y - .004, y + .001, .010, opening, axis="Y", seg=16, bevel=.001))
    return o


def cabinet(w, d, h, p):
    """Tall/low cabinet, dresser: doors, drawers, plinth and optional countertop."""
    o = []
    low, gr = p.get("counter", False), 0.018
    n, nc = max(1, int(p.get("doors", 1))), int(p.get("drawers", 0))
    z0 = 0.10 if p.get("baseboard", low) else 0.0
    ztop = h - 0.038 if low else h
    yf = -d / 2 + 0.02                                  # body face; doors stick out 2 cm
    if z0:
        o.append(box(-w / 2, w / 2, yf + .06, d / 2, 0, z0, "baseboard", .001))
    o.append(box(-w / 2, w / 2, yf, d / 2, z0, ztop, "body", .002))
    frame = 0.016
    zc1 = ztop - frame
    if nc and low:                                     # row of drawers at the top
        height_c = min(0.15, (ztop - z0) * .25)
        for i in range(n):
            a = -w / 2 + frame + i * (w - frame) / n
            b = a + (w - frame) / n - frame
            o.append(box(a, b, yf - gr, yf, zc1 - height_c, zc1, "front", .004, 3))
            o += _handle((a + b) / 2, yf - gr, zc1 - height_c / 2, .10, False)
        zc1 -= height_c + frame
    elif nc:                                            # dresser: all drawers
        height_c = (zc1 - z0 - frame) / nc
        for k in range(nc):
            za = z0 + frame + k * height_c
            o.append(box(-w / 2 + frame, w / 2 - frame, yf - gr, yf, za, za + height_c - frame, "front", .004, 3))
            for s in ((-1, 1) if w > .6 else (0,)):
                o += _handle(s * w / 4, yf - gr, za + height_c / 2, .10, False)
        n = 0
    for i in range(n):
        a = -w / 2 + frame + i * (w - frame) / n
        b = a + (w - frame) / n - frame
        o.append(box(a, b, yf - gr, yf, z0 + frame, zc1, "front", .004, 3))
        left_ = (i % 2 == 1) if n > 1 else p.get("handle_left", False)
        hx = a + .035 if left_ else b - .035
        hz = zc1 - .13 if low else z0 + frame + .13
        o += _handle(hx, yf - gr, hz, min(.11, (zc1 - z0) * .4))
        bis = b - .002 if left_ else a + .002             # visible hinges
        for bz in (z0 + frame + .07, zc1 - .07):
            if zc1 - z0 > .3:
                o.append(cylinder(bis, yf - gr - .001, bz - .022, bz + .022, .004, "handle", seg=10, bevel=.001))
    if low:
        o.append(box(-w / 2, w / 2, -d / 2 - .02, d / 2, h - .038, h, "counter", .006, 3))
        o.append(box(-w / 2, w / 2, d / 2 - .02, d / 2, h, h + .10, "counter", .004))
        for side in (("left", -w / 2, -w / 2 + .02), ("right", w / 2 - .02, w / 2)):
            if p.get("backsplash_" + side[0]):
                o.append(box(side[1], side[2], -d / 2 + .02, d / 2, h, h + .10, "counter", .004))
    return o


def bookshelf(w, d, h, p):
    """Open bookshelf with a back panel. p: shelves (number), books (bool)."""
    n, g = max(2, int(p.get("shelves", round(h / .34)))), .022
    rand = random.Random(7)
    o = [box(-w / 2, -w / 2 + g, -d / 2, d / 2, 0, h, "body"), box(w / 2 - g, w / 2, -d / 2, d / 2, 0, h, "body"),
         box(-w / 2 + g, w / 2 - g, d / 2 - .008, d / 2, 0, h, "body", .001)]
    for i in range(n + 1):
        z = .04 + i * (h - .04 - g) / n
        o.append(box(-w / 2 + g, w / 2 - g, -d / 2, d / 2 - .008, z, z + g, "body", .002))
        if p.get("books") and i < n:                   # spines of varied width, height and depth; the row does not always reach the end
            opening, x, end = (h - .04 - g) / n - g, -w / 2 + g + .006, (w / 2 - g) * rand.uniform(.35, .97)
            while x < end:
                a, height, f = rand.uniform(.016, .042), min(opening - .02, opening * rand.uniform(.62, .92)), d * rand.uniform(.5, .7)
                o.append(box(x, x + a - .0015, d / 2 - .01 - f, d / 2 - .01, z + g, z + g + height, f"book{rand.randrange(6)}", .0015, 1))
                x += a
    return o


def table(w, d, h, p):
    """Table. style: 'dinette' (chrome edge and legs) | 'wood'. round_: bool"""
    o = []
    dinette = p.get("style", "wood") == "dinette"
    r = min(w, d) / 2 if p.get("round") else p.get("radius", .13 if dinette else .02)
    if dinette:
        s = .010                                        # the edge sticks out
        o.append(slab(round_outline(w - 2 * s, d - 2 * s, r), h - .028, h, "top", .003))
        zb, n = h - .078, 4
        profile = [(-.012, h - .0015), (-.002, h - .0005)]
        for i in range(n):                              # horizontal ribs
            za = h - .002 - i * (.076 / n)
            zc = za - .076 / n
            profile += [(.0, za), (.0032, za - .004), (.0032, zc + .004), (.0, zc)]
        profile += [(-.004, zb), (-.02, zb)]
        o.append(band(w - 2 * s, d - 2 * s, r, [(a + s - .002, z) for a, z in profile], "edge_band"))
        o.append(slab(round_outline(w - .05, d - .05, r - .02), h - .05, h - .028, "low", 0))
        # pair of tubes per corner that meet and go down to the floor
        q = .0135
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = sx * (w / 2 - .13), sy * (d / 2 - .13)
                for ax, ay in ((.17, 0), (0, .17)):
                    top = (px - sx * ax + sx * .03, py - sy * ay + sy * .03, h - .05)
                    sep = (sx * -.014 if ax else 0, sy * -.014 if ay else 0)
                    o.append(tube([top, (top[0], top[1], h - .09), (px + sep[0] * 2.2, py + sep[1] * 2.2, h - .20),
                                   (px + sep[0], py + sep[1], h - .32), (px + sep[0], py + sep[1], h * .3),
                                   (px + sep[0] + sx * .01, py + sep[1] + sy * .01, .012)], q, "legs", seg=14, sub=7))
                    o.append(cylinder(px + sep[0] + sx * .01, py + sep[1] + sy * .01, 0, .02, .016, "rubber", seg=18))
    else:
        o.append(slab(round_outline(w, d, r, 24 if p.get("round") else 8), h - .03, h, "top", .005))
        k = .72 if p.get("round") else 1
        a, b, g = w / 2 * k - .05, d / 2 * k - .05, .055
        if not p.get("round"):
            for s in (-1, 1):
                o.append(box(-a, a, s * b - .011, s * b + .011, h - .12, h - .03, "legs", .002))
                o.append(box(s * a - .011, s * a + .011, -b, b, h - .12, h - .03, "legs", .002))
        for sx in (-1, 1):
            for sy in (-1, 1):
                o.append(box(sx * a - g / 2, sx * a + g / 2, sy * b - g / 2, sy * b + g / 2, 0, h - .03, "legs", .006, 3))
    return o


def stove(w, d, h, p):
    """Electric coil stove with a back panel. h includes the panel (if > 1.0)."""
    o = []
    zt = p.get("counter_height", .905 if h > 1.0 else h)
    f = -d / 2
    o.append(box(-w / 2, w / 2, f + .045, d / 2, .07, zt - .02, "body", .003))
    o.append(box(-w / 2 + .02, w / 2 - .02, f + .09, d / 2, 0, .07, "black", .001))
    o.append(box(-w / 2 - .004, w / 2 + .004, f + .005, d / 2, zt - .035, zt, "body", .009, 4))
    # bottom drawer and oven door
    o.append(box(-w / 2 + .006, w / 2 - .006, f + .018, f + .045, .085, .27, "body", .006, 3))
    zd0, zd1 = .28, zt - .055
    o.append(box(-w / 2 + .006, w / 2 - .006, f + .012, f + .045, zd0, zd1, "body", .008, 3))
    zm = zd0 + (zd1 - zd0) * .42
    o.append(box(-w * .30, w * .30, f + .0085, f + .02, zm - .09, zm + .12, "black", .012, 3))
    o.append(box(-w * .30 - .008, w * .30 + .008, f + .0105, f + .02, zm - .098, zm + .128, "metal", .014, 3))
    zh = zd1 - .045
    o.append(tube([(-w * .44, f - .028, zh), (0, f - .028, zh), (w * .44, f - .028, zh)], .0105, "metal", seg=12))
    for s in (-1, 1):
        o.append(box(s * w * .41 - .012, s * w * .41 + .012, f - .030, f + .014, zh - .010, zh + .010, "metal", .003))
    # four spiral burners
    for cx, cy, R in ((-w * .25, f + d * .30, .095), (w * .25, f + d * .30, .075), (-w * .25, f + d * .66, .075), (w * .25, f + d * .66, .095)):
        o.append(cylinder(cx, cy, zt - .001, zt + .004, R + .018, "metal", seg=40))
        o.append(cylinder(cx, cy, zt + .003, zt + .0055, R + .006, "black", seg=40, bevel=0))
        spiral = [(cx + (.018 + (R - .018) * t) * math.cos(t * 8 * math.pi), cy + (.018 + (R - .018) * t) * math.sin(t * 8 * math.pi), zt + .012)
               for t in (i / 64 for i in range(65))]
        o.append(tube(spiral, .0055, "black", seg=7, sub=2))
    if h > zt + .08:                                    # sloped control panel
        y1 = d / 2
        o.append(prism([(y1 - .075, zt), (y1, zt), (y1, h), (y1 - .045, h), (y1 - .062, h - .008)], -w / 2, w / 2, "body", .003))
        hp = h - zt
        ya, yb = y1 - .0755 + .013 * .35, y1 - .0635
        za, zb = zt + hp * .30, h - .022
        o.append(prism([(ya - .005, za), (ya + .01, za), (yb + .01, zb), (yb - .005, zb)], -w / 2 + .015, w / 2 - .015, "panel", .001))
        zc, yc = (za + zb) / 2, (ya + yb) / 2 - .005
        for x in (-.42, -.32, -.22, .22, .32, .42):
            o.append(cylinder(x * w, zc, yc - .022, yc + .002, .0165, "black", axis="Y", seg=24, bevel=.003))
            o.append(cylinder(x * w, zc, yc - .003, yc + .003, .0225, "metal", axis="Y", seg=28, bevel=.001))
            o.append(box(x * w - .0025, x * w + .0025, yc - .027, yc - .018, zc - .014, zc + .014, "metal", .001))
        o.append(box(-.085, .085, yc - .004, yc + .006, zc - .030, zc + .030, "sphere", .003))
        o.append(prism([(ya - .007, zb + .001), (yb + .01, zb + .001), (yb + .01, zb + .008), (ya + .006, zb + .008)], -w / 2 + .012, w / 2 - .012, "metal", .001))
    return o


def fridge(w, d, h, p):
    """Two-door fridge with the freezer on top."""
    o, f = [], -d / 2
    gp = .06
    cut = p.get("cut", .70) * h
    o.append(box(-w / 2, w / 2, f + gp, d / 2, .07, h, "body", .008, 3))
    o.append(box(-w / 2 + .015, w / 2 - .015, f + gp - .02, d / 2, .012, .085, "black", .002))
    for i in range(6):
        z = .024 + i * .0095
        o.append(box(-w / 2 + .03, w / 2 - .03, f + gp - .027, f + gp - .018, z, z + .004, "black", .001, 1))
    s = -1 if p.get("handle_left", True) else 1
    for za, zb in ((.095, cut - .004), (cut + .004, h)):
        o.append(box(-w / 2, w / 2, f, f + gp - .006, za, zb, "body", .014, 4))
        o.append(box(-w / 2 + .012, w / 2 - .012, f + gp - .008, f + gp + .004, za + .01, zb - .01, "black", .001, 1))
    x = s * (w / 2 - .028)
    length = (cut - .095) * .42
    for za, zb in ((cut - .02 - length, cut - .02), (cut + .02, h - .03)):
        o.append(box(x - .011, x + .011, f - .040, f - .026, za, zb, "handle", .005, 3))
        for z in (za + .02, zb - .02):
            o.append(box(x - .009, x + .009, f - .030, f + .006, z - .016, z + .016, "handle", .003))
        o.append(box(x - .004, x + .004, f - .0425, f - .038, za + .01, zb - .01, "metal", .001))
    o.append(box(-.035, .035, f - .003, f + .004, h - .09, h - .072, "metal", .002))
    return o


def hood(w, d, h, p):
    """Range hood with a sloped front, with grille and buttons."""
    f, b = -d / 2, d / 2
    lab = min(.05, h * .4)
    o = [prism([(b, 0.012), (f + .02, .012), (f, .02), (f, lab), (f + d * .20, h), (b, h)], -w / 2, w / 2, "body", .003),
         box(-w / 2 + .03, w / 2 - .03, f + .04, b - .03, 0, .014, "black", .001)]
    # grille and panel on the sloped front
    dy, dz = d * .20, h - lab
    n = Vector((0, -dz, dy)).normalized()

    def en(t):
        return f + dy * t, lab + dz * t
    for i in range(5):
        y, z = en(.40 + .10 * i)
        o.append(box(-w * .12, w * .10, y + n.y * .003, y + .004, z - .0022, z + .0022, "black", .0005, 1))
    y, z = en(.62)
    o.append(box(w * .18, w * .34, y - .004, y + .01, z - .010, z + .010, "black", .001))
    for x in (.22, .30):
        o.append(box(w * x - .010, w * x + .010, y - .007, y, z - .005, z + .005, "metal", .001))
    return o


def door(w, d, h, p):
    """Interior door with frame, two panels and knob."""
    o = [box(-w / 2 - .07, -w / 2, -d / 2, d / 2, 0, h + .07, "frame"), box(w / 2, w / 2 + .07, -d / 2, d / 2, 0, h + .07, "frame"),
         box(-w / 2, w / 2, -d / 2, d / 2, h, h + .07, "frame"), box(-w / 2 + .003, w / 2 - .003, -.015, .025, .005, h - .003, "body")]
    for za, zb in ((.12, h * .42), (h * .48, h - .12)):
        o.append(box(-w / 2 + .12, w / 2 - .12, -.022, -.010, za, zb, "body", .006, 3))
    o.append(cylinder(w / 2 - .06, h * .46, -.065, -.015, .024, "handle", axis="Y", r2=.018, bevel=.006))
    return o


def outlet(w, d, h, p):
    """Double outlet plate for the wall."""
    w, h, g = max(w, .07), max(h, .115), .006
    o = [box(-w / 2, w / 2, -g, 0, 0, h, "body", .0025, 3)]
    for z in (h * .30, h * .70):
        o.append(box(-.016, .016, -g - .0015, -g + .002, z - .017, z + .017, "body", .0012))
        for s in (-1, 1):
            o.append(box(s * .0065 - .0012, s * .0065 + .0012, -g - .0018, -g, z - .002, z + .009, "black", 0))
        o.append(cylinder(0, z - .009, -g - .0018, -g, .0026, "black", axis="Y", seg=12, bevel=0))
    o.append(cylinder(0, h / 2, -g - .001, -g + .001, .003, "metal", axis="Y", seg=12, bevel=0))
    return o


def flat(w, d, h, p):
    """Flat piece (placemat, rug, picture). The texture goes in the 'photo' slot with UV 0..1."""
    g = max(.003, p.get("thickness", .004))
    bm = bmesh.new()
    n, m = max(2, int(w / .03)), max(2, int(d / .03))
    V = [[bm.verts.new((-w / 2 + w * i / n, -d / 2 + d * j / m, g)) for i in range(n + 1)] for j in range(m + 1)]
    uv = bm.loops.layers.uv.new("UVMap")
    for j in range(m):
        for i in range(n):
            f = bm.faces.new((V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]))
            for l, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                l[uv].uv = (a / n, b / m)
    o = _obj(bm, "photo")
    o["uv_list"] = 1
    res = [o]
    if not p.get("alpha"):
        res.append(box(-w / 2, w / 2, -d / 2, d / 2, 0, g - .0005, "edge_band", .001))
    return res


def fabric(w, d, h, p):
    """Hanging curtain with folds; the rectified photo goes as texture (UV 0..1)."""
    bm = bmesh.new()
    pl = max(3, round(w / .062))
    n, m = pl * 10, 24
    amp = min(.018, d * .35)
    V = []
    for j in range(m + 1):
        v = j / m                                        # 0 bottom, 1 top
        k = amp * (1.0 - .45 * v)
        row = []
        for i in range(n + 1):
            u = i / n
            fa = u * pl * 2 * math.pi
            y = k * math.sin(fa + .5 * math.sin(v * 2.1 + u * 5)) + .35 * k * math.sin(2.3 * fa + 1.1)
            row.append(bm.verts.new((-w / 2 + w * u, y, h * v)))
        V.append(row)
    uv = bm.loops.layers.uv.new("UVMap")
    for j in range(m):
        for i in range(n):
            f = bm.faces.new((V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]))
            for l, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                l[uv].uv = (a / n, b / m)
    o = _obj(bm, "photo")
    o["uv_list"] = 1
    yb = amp * .9 + .007                                 # behind the folds, without going through them
    bar = tube([(-w / 2 - .01, yb, h - .03), (0, yb, h - .03), (w / 2 + .01, yb, h - .03)], .006, "bar", seg=10, sub=2)
    return [o, bar]


def generic(w, d, h, p):
    """Rounded box: last resort for what could not be generated."""
    return [box(-w / 2, w / 2, -d / 2, d / 2, 0, h, "body", min(w, d, h) * .04, 3)]


import nature  # noqa: E402

TEMPLATES = {f.__name__: f for f in (cabinet, bookshelf, table, stove, fridge, hood, door, outlet, flat, fabric, generic)} | nature.TEMPLATES
