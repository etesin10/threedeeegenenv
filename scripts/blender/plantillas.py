"""Plantillas parametricas para Blender (superficie dura). Se importan desde construir_objeto.py.

Cada plantilla recibe (w, d, h, p) en metros y devuelve una lista de objetos de malla.
Convencion: base centrada en el origen, ancho en X, frente hacia -Y, Z arriba.
Cada malla lleva un material cuyo nombre es el "hueco" (cuerpo, frente, tirador...), que luego se resuelve.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector


# ---------------------------------------------------------------- primitivas
def _mat(nombre):
    """Material con ese nombre; lo crea si no existe. Aqui solo importa el nombre: el aspecto se decide despues."""
    return bpy.data.materials.get(nombre) or bpy.data.materials.new(nombre)


def _obj(bm, hueco, suave=True):
    """Convierte un bmesh en objeto de la escena, con el material de su hueco."""
    me = bpy.data.meshes.new(hueco)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.materials.append(_mat(hueco))
    o = bpy.data.objects.new(hueco, me)
    bpy.context.scene.collection.objects.link(o)
    if suave:
        for f in me.polygons:
            f.use_smooth = True
    return o


def caja(x0, x1, y0, y1, z0, z1, hueco, bisel=0.003, seg=2):
    """Caja entre dos esquinas, con los cantos redondeados (`bisel` en metros; 0 = cantos vivos)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    s = (x1 - x0, y1 - y0, z1 - z0)
    for v in bm.verts:
        v.co = Vector(((v.co.x + .5) * s[0] + x0, (v.co.y + .5) * s[1] + y0, (v.co.z + .5) * s[2] + z0))
    b = min(bisel, min(abs(x) for x in s) * 0.45)
    if b > 1e-5:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=b, segments=seg, profile=0.5, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, hueco)


def cilindro(x, y, z0, z1, r, hueco, eje="Z", seg=32, r2=None, bisel=0.0015):
    """Cilindro a lo largo de `eje`; (x, y) son las otras dos coordenadas en orden."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=abs(z1 - z0))
    if bisel:
        bordes = [e for e in bm.edges if len(e.link_faces) == 2 and any(len(f.verts) > 4 for f in e.link_faces)]
        bmesh.ops.bevel(bm, geom=bordes, offset=min(bisel, r * .3, abs(z1 - z0) * .3), segments=2, profile=.5, affect="EDGES")
    c = (z0 + z1) / 2
    for v in bm.verts:
        a, b, k = v.co
        v.co = {"Z": Vector((a + x, b + y, k + c)), "X": Vector((k + c, a + x, b + y)), "Y": Vector((a + x, k + c, b + y))}[eje]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, hueco)


def tubo(puntos, r, hueco, seg=12, sub=8, cerrado=False):
    """Tubo que sigue una curva suave por los puntos dados."""
    P = [Vector(p) for p in puntos]
    camino = []
    n = len(P)
    for i in range(n if cerrado else n - 1):
        p0, p1, p2, p3 = (P[(i + k) % n] if cerrado else P[min(max(i + k, 0), n - 1)] for k in (-1, 0, 1, 2))
        for j in range(sub):
            t = j / sub
            camino.append(0.5 * ((2 * p1) + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    if not cerrado:
        camino.append(P[-1])
    bm = bmesh.new()
    anillos, nrm = [], None
    m = len(camino)
    for i, c in enumerate(camino):
        a = camino[(i - 1) % m] if cerrado or i else c
        b = camino[(i + 1) % m] if cerrado or i < m - 1 else c
        t = (b - a).normalized()
        if nrm is None:
            nrm = t.orthogonal().normalized()
        nrm = (nrm - t * nrm.dot(t)).normalized()
        bi = t.cross(nrm)
        anillos.append([bm.verts.new(c + (nrm * math.cos(q) + bi * math.sin(q)) * r)
                        for q in (2 * math.pi * k / seg for k in range(seg))])
    for i in range(m if cerrado else m - 1):
        A, B = anillos[i], anillos[(i + 1) % m]
        for k in range(seg):
            bm.faces.new((A[k], A[(k + 1) % seg], B[(k + 1) % seg], B[k]))
    if not cerrado:
        bm.faces.new(list(reversed(anillos[0])))
        bm.faces.new(anillos[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, hueco)


def anillo(x, y, z, R, r, hueco, seg=40):
    """Aro horizontal de radio `R` y grosor `r`."""
    return tubo([(x + R * math.cos(a), y + R * math.sin(a), z) for a in (2 * math.pi * i / 10 for i in range(10))],
                r, hueco, seg=8, sub=4, cerrado=True)


def prisma(perfil, x0, x1, hueco, bisel=0.002):
    """Extruye un perfil cerrado [(y, z)...] a lo largo de X."""
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for y, z in perfil]
    b = [bm.verts.new((x1, y, z)) for y, z in perfil]
    n = len(perfil)
    bm.faces.new(a)
    bm.faces.new(list(reversed(b)))
    for i in range(n):
        bm.faces.new((a[i], b[i], b[(i + 1) % n], a[(i + 1) % n]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if bisel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bisel, segments=2, profile=.5, affect="EDGES", clamp_overlap=True)
    return _obj(bm, hueco)


def contorno_redondo(w, d, r, n=10):
    """Rectangulo con esquinas redondeadas, centrado."""
    r = min(r, w / 2 - 1e-4, d / 2 - 1e-4)
    pts = []
    for cx, cy, a0 in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180), (w / 2 - r, -d / 2 + r, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def losa(contorno, z0, z1, hueco, bisel=0.003):
    """Pieza plana a partir de un contorno cerrado [(x, y)...], entre las alturas z0 y z1."""
    bm = bmesh.new()
    cara = bm.faces.new([bm.verts.new((x, y, z0)) for x, y in contorno])
    r = bmesh.ops.extrude_face_region(bm, geom=[cara])
    bmesh.ops.translate(bm, verts=[v for v in r["geom"] if isinstance(v, bmesh.types.BMVert)], vec=(0, 0, z1 - z0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if bisel:
        bordes = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6]
        bmesh.ops.bevel(bm, geom=bordes, offset=bisel, segments=2, profile=.5, affect="EDGES", clamp_overlap=True)
    return _obj(bm, hueco)


def banda(w, d, r, perfil, hueco):
    """Barre un perfil [(salida, z)...] por el borde de un rectangulo redondeado (canto cromado de mesa)."""
    bm = bmesh.new()
    filas = []
    for s, z in perfil:
        filas.append([bm.verts.new((x, y, z)) for x, y in contorno_redondo(w + 2 * s, d + 2 * s, r + s)])
    m = len(filas[0])
    for A, B in zip(filas, filas[1:]):
        for i in range(m):
            bm.faces.new((A[i], A[(i + 1) % m], B[(i + 1) % m], B[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj(bm, hueco)


# ---------------------------------------------------------------- plantillas
def _tirador(x, y, z, largo, vertical=True, hueco="tirador"):
    """Asa de arco con dos placas."""
    h = largo / 2
    e = (lambda a, sal: (x, y - sal, z + a)) if vertical else (lambda a, sal: (x + a, y - sal, z))
    o = [tubo([e(-h, 0), e(-h * .85, .016), e(0, .026), e(h * .85, .016), e(h, 0)], .0045, hueco, seg=8, sub=5)]
    for s in (-1, 1):
        px, _, pz = e(s * h, 0)
        o.append(cilindro(px, pz, y - .004, y + .001, .010, hueco, eje="Y", seg=16, bisel=.001))
    return o


def armario(w, d, h, p):
    """Armario alto/bajo, comoda: puertas, cajones, zocalo y encimera opcionales."""
    o = []
    bajo, gr = p.get("encimera", False), 0.018
    n, nc = max(1, int(p.get("puertas", 1))), int(p.get("cajones", 0))
    z0 = 0.10 if p.get("zocalo", bajo) else 0.0
    ztop = h - 0.038 if bajo else h
    yf = -d / 2 + 0.02                                  # cara del cuerpo; las puertas sobresalen 2 cm
    if z0:
        o.append(caja(-w / 2, w / 2, yf + .06, d / 2, 0, z0, "zocalo", .001))
    o.append(caja(-w / 2, w / 2, yf, d / 2, z0, ztop, "cuerpo", .002))
    marco = 0.016
    zc1 = ztop - marco
    if nc and bajo:                                     # fila de cajones arriba
        alto_c = min(0.15, (ztop - z0) * .25)
        for i in range(n):
            a = -w / 2 + marco + i * (w - marco) / n
            b = a + (w - marco) / n - marco
            o.append(caja(a, b, yf - gr, yf, zc1 - alto_c, zc1, "frente", .004, 3))
            o += _tirador((a + b) / 2, yf - gr, zc1 - alto_c / 2, .10, False)
        zc1 -= alto_c + marco
    elif nc:                                            # comoda: todo cajones
        alto_c = (zc1 - z0 - marco) / nc
        for k in range(nc):
            za = z0 + marco + k * alto_c
            o.append(caja(-w / 2 + marco, w / 2 - marco, yf - gr, yf, za, za + alto_c - marco, "frente", .004, 3))
            for s in ((-1, 1) if w > .6 else (0,)):
                o += _tirador(s * w / 4, yf - gr, za + alto_c / 2, .10, False)
        n = 0
    for i in range(n):
        a = -w / 2 + marco + i * (w - marco) / n
        b = a + (w - marco) / n - marco
        o.append(caja(a, b, yf - gr, yf, z0 + marco, zc1, "frente", .004, 3))
        izq = (i % 2 == 1) if n > 1 else p.get("tirador_izq", False)
        hx = a + .035 if izq else b - .035
        hz = zc1 - .13 if bajo else z0 + marco + .13
        o += _tirador(hx, yf - gr, hz, min(.11, (zc1 - z0) * .4))
        bis = b - .002 if izq else a + .002             # bisagras vistas
        for bz in (z0 + marco + .07, zc1 - .07):
            if zc1 - z0 > .3:
                o.append(cilindro(bis, yf - gr - .001, bz - .022, bz + .022, .004, "tirador", seg=10, bisel=.001))
    if bajo:
        o.append(caja(-w / 2, w / 2, -d / 2 - .02, d / 2, h - .038, h, "encimera", .006, 3))
        o.append(caja(-w / 2, w / 2, d / 2 - .02, d / 2, h, h + .10, "encimera", .004))
        for lado in (("izq", -w / 2, -w / 2 + .02), ("der", w / 2 - .02, w / 2)):
            if p.get("copete_" + lado[0]):
                o.append(caja(lado[1], lado[2], -d / 2 + .02, d / 2, h, h + .10, "encimera", .004))
    return o


def estanteria(w, d, h, p):
    """Estanteria abierta con trasera. p: baldas (numero), libros (bool)."""
    n, g = max(2, int(p.get("baldas", round(h / .34)))), .022
    azar = random.Random(7)
    o = [caja(-w / 2, -w / 2 + g, -d / 2, d / 2, 0, h, "cuerpo"), caja(w / 2 - g, w / 2, -d / 2, d / 2, 0, h, "cuerpo"),
         caja(-w / 2 + g, w / 2 - g, d / 2 - .008, d / 2, 0, h, "cuerpo", .001)]
    for i in range(n + 1):
        z = .04 + i * (h - .04 - g) / n
        o.append(caja(-w / 2 + g, w / 2 - g, -d / 2, d / 2 - .008, z, z + g, "cuerpo", .002))
        if p.get("libros") and i < n:                   # lomos de ancho, alto y fondo variados; la fila no llega siempre al final
            hueco, x, fin = (h - .04 - g) / n - g, -w / 2 + g + .006, (w / 2 - g) * azar.uniform(.35, .97)
            while x < fin:
                a, alto, f = azar.uniform(.016, .042), min(hueco - .02, hueco * azar.uniform(.62, .92)), d * azar.uniform(.5, .7)
                o.append(caja(x, x + a - .0015, d / 2 - .01 - f, d / 2 - .01, z + g, z + g + alto, f"libro{azar.randrange(6)}", .0015, 1))
                x += a
    return o


def mesa(w, d, h, p):
    """Mesa. estilo: 'dinette' (canto y patas cromadas) | 'madera'. redonda: bool"""
    o = []
    dinette = p.get("estilo", "madera") == "dinette"
    r = min(w, d) / 2 if p.get("redonda") else p.get("radio", .13 if dinette else .02)
    if dinette:
        s = .010                                        # el canto sobresale
        o.append(losa(contorno_redondo(w - 2 * s, d - 2 * s, r), h - .028, h, "tablero", .003))
        zb, n = h - .078, 4
        perfil = [(-.012, h - .0015), (-.002, h - .0005)]
        for i in range(n):                              # nervios horizontales
            za = h - .002 - i * (.076 / n)
            zc = za - .076 / n
            perfil += [(.0, za), (.0032, za - .004), (.0032, zc + .004), (.0, zc)]
        perfil += [(-.004, zb), (-.02, zb)]
        o.append(banda(w - 2 * s, d - 2 * s, r, [(a + s - .002, z) for a, z in perfil], "canto"))
        o.append(losa(contorno_redondo(w - .05, d - .05, r - .02), h - .05, h - .028, "bajo", 0))
        # par de tubos por esquina que se juntan y bajan al suelo
        q = .0135
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = sx * (w / 2 - .13), sy * (d / 2 - .13)
                for ax, ay in ((.17, 0), (0, .17)):
                    top = (px - sx * ax + sx * .03, py - sy * ay + sy * .03, h - .05)
                    sep = (sx * -.014 if ax else 0, sy * -.014 if ay else 0)
                    o.append(tubo([top, (top[0], top[1], h - .09), (px + sep[0] * 2.2, py + sep[1] * 2.2, h - .20),
                                   (px + sep[0], py + sep[1], h - .32), (px + sep[0], py + sep[1], h * .3),
                                   (px + sep[0] + sx * .01, py + sep[1] + sy * .01, .012)], q, "patas", seg=14, sub=7))
                    o.append(cilindro(px + sep[0] + sx * .01, py + sep[1] + sy * .01, 0, .02, .016, "goma", seg=18))
    else:
        o.append(losa(contorno_redondo(w, d, r, 24 if p.get("redonda") else 8), h - .03, h, "tablero", .005))
        k = .72 if p.get("redonda") else 1
        a, b, g = w / 2 * k - .05, d / 2 * k - .05, .055
        if not p.get("redonda"):
            for s in (-1, 1):
                o.append(caja(-a, a, s * b - .011, s * b + .011, h - .12, h - .03, "patas", .002))
                o.append(caja(s * a - .011, s * a + .011, -b, b, h - .12, h - .03, "patas", .002))
        for sx in (-1, 1):
            for sy in (-1, 1):
                o.append(caja(sx * a - g / 2, sx * a + g / 2, sy * b - g / 2, sy * b + g / 2, 0, h - .03, "patas", .006, 3))
    return o


def cocina(w, d, h, p):
    """Cocina electrica de hornillas con panel trasero. h incluye el panel (si > 1.0)."""
    o = []
    zt = p.get("alto_encimera", .905 if h > 1.0 else h)
    f = -d / 2
    o.append(caja(-w / 2, w / 2, f + .045, d / 2, .07, zt - .02, "cuerpo", .003))
    o.append(caja(-w / 2 + .02, w / 2 - .02, f + .09, d / 2, 0, .07, "negro", .001))
    o.append(caja(-w / 2 - .004, w / 2 + .004, f + .005, d / 2, zt - .035, zt, "cuerpo", .009, 4))
    # cajon inferior y puerta del horno
    o.append(caja(-w / 2 + .006, w / 2 - .006, f + .018, f + .045, .085, .27, "cuerpo", .006, 3))
    zd0, zd1 = .28, zt - .055
    o.append(caja(-w / 2 + .006, w / 2 - .006, f + .012, f + .045, zd0, zd1, "cuerpo", .008, 3))
    zm = zd0 + (zd1 - zd0) * .42
    o.append(caja(-w * .30, w * .30, f + .0085, f + .02, zm - .09, zm + .12, "negro", .012, 3))
    o.append(caja(-w * .30 - .008, w * .30 + .008, f + .0105, f + .02, zm - .098, zm + .128, "metal", .014, 3))
    zh = zd1 - .045
    o.append(tubo([(-w * .44, f - .028, zh), (0, f - .028, zh), (w * .44, f - .028, zh)], .0105, "metal", seg=12))
    for s in (-1, 1):
        o.append(caja(s * w * .41 - .012, s * w * .41 + .012, f - .030, f + .014, zh - .010, zh + .010, "metal", .003))
    # cuatro hornillas en espiral
    for cx, cy, R in ((-w * .25, f + d * .30, .095), (w * .25, f + d * .30, .075), (-w * .25, f + d * .66, .075), (w * .25, f + d * .66, .095)):
        o.append(cilindro(cx, cy, zt - .001, zt + .004, R + .018, "metal", seg=40))
        o.append(cilindro(cx, cy, zt + .003, zt + .0055, R + .006, "negro", seg=40, bisel=0))
        esp = [(cx + (.018 + (R - .018) * t) * math.cos(t * 8 * math.pi), cy + (.018 + (R - .018) * t) * math.sin(t * 8 * math.pi), zt + .012)
               for t in (i / 64 for i in range(65))]
        o.append(tubo(esp, .0055, "negro", seg=7, sub=2))
    if h > zt + .08:                                    # panel de mandos inclinado
        y1 = d / 2
        o.append(prisma([(y1 - .075, zt), (y1, zt), (y1, h), (y1 - .045, h), (y1 - .062, h - .008)], -w / 2, w / 2, "cuerpo", .003))
        hp = h - zt
        ya, yb = y1 - .0755 + .013 * .35, y1 - .0635
        za, zb = zt + hp * .30, h - .022
        o.append(prisma([(ya - .005, za), (ya + .01, za), (yb + .01, zb), (yb - .005, zb)], -w / 2 + .015, w / 2 - .015, "panel", .001))
        zc, yc = (za + zb) / 2, (ya + yb) / 2 - .005
        for x in (-.42, -.32, -.22, .22, .32, .42):
            o.append(cilindro(x * w, zc, yc - .022, yc + .002, .0165, "negro", eje="Y", seg=24, bisel=.003))
            o.append(cilindro(x * w, zc, yc - .003, yc + .003, .0225, "metal", eje="Y", seg=28, bisel=.001))
            o.append(caja(x * w - .0025, x * w + .0025, yc - .027, yc - .018, zc - .014, zc + .014, "metal", .001))
        o.append(caja(-.085, .085, yc - .004, yc + .006, zc - .030, zc + .030, "esfera", .003))
        o.append(prisma([(ya - .007, zb + .001), (yb + .01, zb + .001), (yb + .01, zb + .008), (ya + .006, zb + .008)], -w / 2 + .012, w / 2 - .012, "metal", .001))
    return o


def nevera(w, d, h, p):
    """Nevera de dos puertas con congelador arriba."""
    o, f = [], -d / 2
    gp = .06
    corte = p.get("corte", .70) * h
    o.append(caja(-w / 2, w / 2, f + gp, d / 2, .07, h, "cuerpo", .008, 3))
    o.append(caja(-w / 2 + .015, w / 2 - .015, f + gp - .02, d / 2, .012, .085, "negro", .002))
    for i in range(6):
        z = .024 + i * .0095
        o.append(caja(-w / 2 + .03, w / 2 - .03, f + gp - .027, f + gp - .018, z, z + .004, "negro", .001, 1))
    s = -1 if p.get("tirador_izq", True) else 1
    for za, zb in ((.095, corte - .004), (corte + .004, h)):
        o.append(caja(-w / 2, w / 2, f, f + gp - .006, za, zb, "cuerpo", .014, 4))
        o.append(caja(-w / 2 + .012, w / 2 - .012, f + gp - .008, f + gp + .004, za + .01, zb - .01, "negro", .001, 1))
    x = s * (w / 2 - .028)
    largo = (corte - .095) * .42
    for za, zb in ((corte - .02 - largo, corte - .02), (corte + .02, h - .03)):
        o.append(caja(x - .011, x + .011, f - .040, f - .026, za, zb, "tirador", .005, 3))
        for z in (za + .02, zb - .02):
            o.append(caja(x - .009, x + .009, f - .030, f + .006, z - .016, z + .016, "tirador", .003))
        o.append(caja(x - .004, x + .004, f - .0425, f - .038, za + .01, zb - .01, "metal", .001))
    o.append(caja(-.035, .035, f - .003, f + .004, h - .09, h - .072, "metal", .002))
    return o


def campana(w, d, h, p):
    """Campana extractora de frente inclinado, con rejilla y botones."""
    f, b = -d / 2, d / 2
    lab = min(.05, h * .4)
    o = [prisma([(b, 0.012), (f + .02, .012), (f, .02), (f, lab), (f + d * .20, h), (b, h)], -w / 2, w / 2, "cuerpo", .003),
         caja(-w / 2 + .03, w / 2 - .03, f + .04, b - .03, 0, .014, "negro", .001)]
    # rejilla y panel sobre el frente inclinado
    dy, dz = d * .20, h - lab
    n = Vector((0, -dz, dy)).normalized()

    def en(t):
        return f + dy * t, lab + dz * t
    for i in range(5):
        y, z = en(.40 + .10 * i)
        o.append(caja(-w * .12, w * .10, y + n.y * .003, y + .004, z - .0022, z + .0022, "negro", .0005, 1))
    y, z = en(.62)
    o.append(caja(w * .18, w * .34, y - .004, y + .01, z - .010, z + .010, "negro", .001))
    for x in (.22, .30):
        o.append(caja(w * x - .010, w * x + .010, y - .007, y, z - .005, z + .005, "metal", .001))
    return o


def puerta(w, d, h, p):
    """Puerta de paso con marco, dos cuarterones y pomo."""
    o = [caja(-w / 2 - .07, -w / 2, -d / 2, d / 2, 0, h + .07, "marco"), caja(w / 2, w / 2 + .07, -d / 2, d / 2, 0, h + .07, "marco"),
         caja(-w / 2, w / 2, -d / 2, d / 2, h, h + .07, "marco"), caja(-w / 2 + .003, w / 2 - .003, -.015, .025, .005, h - .003, "cuerpo")]
    for za, zb in ((.12, h * .42), (h * .48, h - .12)):
        o.append(caja(-w / 2 + .12, w / 2 - .12, -.022, -.010, za, zb, "cuerpo", .006, 3))
    o.append(cilindro(w / 2 - .06, h * .46, -.065, -.015, .024, "tirador", eje="Y", r2=.018, bisel=.006))
    return o


def enchufe(w, d, h, p):
    """Placa de enchufe doble para la pared."""
    w, h, g = max(w, .07), max(h, .115), .006
    o = [caja(-w / 2, w / 2, -g, 0, 0, h, "cuerpo", .0025, 3)]
    for z in (h * .30, h * .70):
        o.append(caja(-.016, .016, -g - .0015, -g + .002, z - .017, z + .017, "cuerpo", .0012))
        for s in (-1, 1):
            o.append(caja(s * .0065 - .0012, s * .0065 + .0012, -g - .0018, -g, z - .002, z + .009, "negro", 0))
        o.append(cilindro(0, z - .009, -g - .0018, -g, .0026, "negro", eje="Y", seg=12, bisel=0))
    o.append(cilindro(0, h / 2, -g - .001, -g + .001, .003, "metal", eje="Y", seg=12, bisel=0))
    return o


def plano(w, d, h, p):
    """Pieza plana (mantel, alfombra, cuadro). La textura va en el hueco 'foto' con UV 0..1."""
    g = max(.003, p.get("grosor", .004))
    bm = bmesh.new()
    n, m = max(2, int(w / .03)), max(2, int(d / .03))
    V = [[bm.verts.new((-w / 2 + w * i / n, -d / 2 + d * j / m, g)) for i in range(n + 1)] for j in range(m + 1)]
    uv = bm.loops.layers.uv.new("UVMap")
    for j in range(m):
        for i in range(n):
            f = bm.faces.new((V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]))
            for l, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                l[uv].uv = (a / n, b / m)
    o = _obj(bm, "foto")
    o["uv_lista"] = 1
    res = [o]
    if not p.get("alfa"):
        res.append(caja(-w / 2, w / 2, -d / 2, d / 2, 0, g - .0005, "canto", .001))
    return res


def tela(w, d, h, p):
    """Cortina colgante con pliegues; la foto rectificada va como textura (UV 0..1)."""
    bm = bmesh.new()
    pl = max(3, round(w / .062))
    n, m = pl * 10, 24
    amp = min(.018, d * .35)
    V = []
    for j in range(m + 1):
        v = j / m                                        # 0 abajo, 1 arriba
        k = amp * (1.0 - .45 * v)
        fila = []
        for i in range(n + 1):
            u = i / n
            fa = u * pl * 2 * math.pi
            y = k * math.sin(fa + .5 * math.sin(v * 2.1 + u * 5)) + .35 * k * math.sin(2.3 * fa + 1.1)
            fila.append(bm.verts.new((-w / 2 + w * u, y, h * v)))
        V.append(fila)
    uv = bm.loops.layers.uv.new("UVMap")
    for j in range(m):
        for i in range(n):
            f = bm.faces.new((V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]))
            for l, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                l[uv].uv = (a / n, b / m)
    o = _obj(bm, "foto")
    o["uv_lista"] = 1
    yb = amp * .9 + .007                                 # detras de los pliegues, sin atravesarlos
    barra = tubo([(-w / 2 - .01, yb, h - .03), (0, yb, h - .03), (w / 2 + .01, yb, h - .03)], .006, "barra", seg=10, sub=2)
    return [o, barra]


def generica(w, d, h, p):
    """Caja redondeada: ultimo recurso para lo que no se ha podido generar."""
    return [caja(-w / 2, w / 2, -d / 2, d / 2, 0, h, "cuerpo", min(w, d, h) * .04, 3)]


import naturaleza  # noqa: E402

PLANTILLAS = {f.__name__: f for f in (armario, estanteria, mesa, cocina, nevera, campana, puerta, enchufe, plano, tela, generica)} | naturaleza.PLANTILLAS
