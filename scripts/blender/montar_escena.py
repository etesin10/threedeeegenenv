"""Monta la escena en Blender:  blender -b -P montar_escena.py -- escena.json modo salida_dir

modo: cajas    maqueta gris (habitacion + una caja por objeto) y render de control
      render   escena completa, render rapido + mascara por objeto (ids.png) para comparar con la foto
      final    escena completa, render final, .blend, .glb y .fbx
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import plantillas as pl  # noqa: E402
import util  # noqa: E402

arg = sys.argv[sys.argv.index("--") + 1:]
E = json.loads(Path(arg[0]).read_text(encoding="utf-8"))
MODO, DST = arg[1], Path(arg[2])
DST.mkdir(parents=True, exist_ok=True)
S = util.vaciar()
GRIS = {"color": [.62, .62, .62], "rug": .8}
MATS = E.get("materiales_arq") or {}
CAJAS = MODO == "cajas"


def coleccion(n):
    """Coleccion nueva dentro de la escena."""
    c = bpy.data.collections.new(n)
    S.collection.children.link(c)
    return c


def mover(o, col):
    """Deja el objeto solo en esa coleccion."""
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)
    return o


C_ARQ, C_OBJ, C_LUZ = coleccion("Arquitectura"), coleccion("Objetos"), coleccion("Luces")


def arq(o, nombre, hueco):
    """Da por acabada una pieza de arquitectura: UV a escala real, material del hueco indicado, nombre y coleccion."""
    esp = GRIS if CAJAS else (MATS.get(hueco) or GRIS)
    if not o.get("uv_lista"):
        util.uv_cubico(o, esp.get("escala_m", 1.0), esp.get("girar", False))
    o.data.materials.clear()
    nuevo = f"M_arq_{hueco}" not in bpy.data.materials
    m = pl._mat(f"M_arq_{hueco}")
    if nuevo:
        util.material(m.name, esp)
    o.data.materials.append(m)
    o.name = o.data.name = f"SM_arq_{nombre}"
    return mover(o, C_ARQ)


# ------------------------------------------------------------------ habitacion
L, TECHO, G = E["limites"], E["techo"], .12
x0, x1, y0, y1 = L["x0"], L["x1"], L["y0"], L["y1"]
EXT = E.get("exterior")


def local_pared(k):
    """Matriz: local (x a lo largo, y hacia la habitacion = -Y, z) -> mundo, con origen en la cara de la pared."""
    if k == "fondo":
        return Matrix.Translation((0, y1, 0))
    if k == "izquierda":                                # local x -> +y mundo; local -y -> +x mundo
        return Matrix.Translation((x0, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z")
    return Matrix.Translation((x1, 0, 0)) @ Matrix.Rotation(-math.pi / 2, 4, "Z") @ Matrix.Diagonal((-1, 1, 1, 1))


def poner(o, M):
    """Aplica la matriz a los vertices y endereza las caras si la matriz refleja."""
    o.data.transform(M)
    if M.determinant() < 0:
        o.data.flip_normals()
    return o


def habitacion():
    """Suelo, techo, paredes con sus huecos, ventanas con su vista, zocalos y falso techo sobre los armarios."""
    arq(pl.caja(x0 - G, x1 + G, y0 - G, y1 + G, -.1, 0, "a", 0), "suelo", "suelo")
    arq(pl.caja(x0 - G, x1 + G, y0 - G, y1 + G, TECHO, TECHO + .1, "a", 0), "techo", "techo")

    def pared(nombre, k):
        """Pared en coordenadas (a lo largo, z), partida alrededor de sus ventanas."""
        largo = (x0, x1) if k in ("fondo", "frente") else (y0 - G, y1 + G)

        def tramo(a, b, z0, z1, i):
            if b - a < .002 or z1 - z0 < .002:
                return
            c = {"fondo": (a, b, y1, y1 + G), "frente": (a, b, y0 - G, y0), "izquierda": (x0 - G, x0, a, b), "derecha": (x1, x1 + G, a, b)}[k]
            arq(pl.caja(*c, z0, z1, "a", 0), f"pared_{nombre}_{i}", "pared")
        a, n = largo[0], 0
        for v in sorted((v for v in E["ventanas"] if v["pared"] == k), key=lambda v: v["a"]):
            tramo(a, v["a"], 0, TECHO, n)
            tramo(v["a"], v["b"], 0, v["z0"], n + 1)
            tramo(v["a"], v["b"], v["z1"], TECHO, n + 2)
            a, n = v["b"], n + 3
        tramo(a, largo[1], 0, TECHO, n)

    for k in ("fondo", "frente", "izquierda", "derecha"):
        pared(k, k)

    for i, v in enumerate(E["ventanas"]):
        M, a, b, z0, z1 = local_pared(v["pared"]), v["a"], v["b"], v["z0"], v["z1"]
        f, e = .055, .02                                    # marco
        piezas = [pl.caja(a - f, a + .015, -e, G, z0 - .02, z1 + f, "a"), pl.caja(b - .015, b + f, -e, G, z0 - .02, z1 + f, "a"),
                  pl.caja(a, b, -e, G, z1 - .015, z1 + f, "a"), pl.caja(a, b, 0, G, z0 - .01, z0 + .02, "a"),
                  pl.caja(a - f - .03, b + f + .03, -.045, .02, z0 - .025, z0, "a"), pl.caja(a - f, b + f, -e * .8, .0, z0 - .09, z0 - .025, "a")]
        for j, o in enumerate(piezas):
            arq(poner(o, M), f"ventana{i}_marco{j}", "marco_ventana")
        zm, h = (z0 + z1) / 2, .04
        for j, (za, zb, y) in enumerate(((z0 + .02, zm + h / 2, .035), (zm - h / 2, z1 - .015, .065))):
            A, B = a + .015, b - .015
            for q, c in enumerate(((A, A + h, za, zb), (B - h, B, za, zb), (A, B, za, za + h), (A, B, zb - h, zb))):
                arq(poner(pl.caja(c[0], c[1], y, y + .025, c[2], c[3], "a"), M), f"ventana{i}_hoja{j}{q}", "hoja_ventana")
            if not CAJAS:
                o = arq(poner(pl.caja(A + h, B - h, y + .010, y + .014, za + h, zb - h, "a", 0), M), f"ventana{i}_vidrio{j}", "vidrio")
                o.visible_shadow = False
        if not CAJAS and MATS.get(f"exterior{i}"):          # fondo exterior: plano emisor con lo que se ve por la ventana
            ma, mz = (b - a) * .9, (z1 - z0) * .6
            o = pl.caja(a - ma, b + ma, G + .55, G + .56, z0 - mz, z1 + mz, "a", 0)
            uv = (o.data.uv_layers.get("UVMap") or o.data.uv_layers.new(name="UVMap")).data
            for p in o.data.polygons:
                for li in p.loop_indices:
                    co = o.data.vertices[o.data.loops[li].vertex_index].co
                    uv[li].uv = ((co.x - a + ma) / (b - a + 2 * ma), (co.z - z0 + mz) / (z1 - z0 + 2 * mz))
            o["uv_lista"] = 1
            o = arq(poner(o, M), f"exterior{i}", f"exterior{i}")
            o.visible_shadow = False

    # zocalo donde no hay muebles
    for k in ("fondo", "izquierda", "derecha", "frente"):
        j = 0 if k in ("fondo", "frente") else 1
        if k == "frente":
            continue
        ini, fin = (x0, x1) if j == 0 else (y0, y1)
        ocup = sorted((o["pos"][j] - o["medidas"][0] / 2, o["pos"][j] + o["medidas"][0] / 2) for o in E["objetos"]
                      if o.get("pared") == k and o["apoyo"] == "suelo")
        if k == "izquierda":                                # fondo de los muebles de la pared del fondo
            prof = max([o["medidas"][1] for o in E["objetos"] if o.get("pared") == "fondo" and o["apoyo"] == "suelo"
                        and o["pos"][0] - o["medidas"][0] / 2 < x0 + .15] + [0])
            fin -= prof
        a = ini
        for n, (p, q) in enumerate(ocup + [(fin, fin)]):
            if p - a > .02:
                arq(poner(pl.caja(a, min(p, fin), -.014, 0, 0, .085, "a", .003), local_pared(k)), f"zocalo_{k}_{n}", "zocalo")
            a = max(a, q)

    # falso techo sobre los armarios altos
    for n, o in enumerate(o for o in E["objetos"] if o["tipo"] == "armario_alto"):
        zt = o["pos"][2] + o["medidas"][2]
        if .03 < TECHO - zt < .7:
            c = pl.caja(-o["medidas"][0] / 2, o["medidas"][0] / 2, -o["medidas"][1] / 2 + .02, o["medidas"][1] / 2, zt, TECHO, "a", 0)
            arq(poner(c, Matrix.Translation((o["pos"][0], o["pos"][1], 0)) @ Matrix.Rotation(o["giro"], 4, "Z")), f"falso_techo_{n}", "pared")


if EXT:
    import exterior_bl
    if not E["exterior"].get("juego"):                 # en un nivel de juego el suelo real sustituye al de la foto
        exterior_bl.terreno(E, arq, MATS, CAJAS)
    exterior_bl.edificios(E, arq, poner, MATS, CAJAS)
    exterior_bl.terreno_dem(E, arq, MATS, CAJAS)
    if not CAJAS:
        exterior_bl.bosque(E, MATS, coleccion("Bosque"))
    exterior_bl.puentes(E, arq)
    exterior_bl.fondos(E, arq, CAJAS)
else:
    habitacion()

# ------------------------------------------------------------------ objetos
fuentes = {}


def fuente(asset, ruta):
    """Importa el GLB una vez; las instancias comparten malla."""
    if asset not in fuentes:
        antes = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=ruta)
        nuevos = [o for o in bpy.data.objects if o not in antes]
        mallas = [o for o in nuevos if o.type == "MESH"]
        for o in mallas:
            o.matrix_world = o.matrix_world.copy()
            o.data.transform(o.matrix_world)
            o.parent = None
            o.matrix_world = Matrix()
        m = util.unir(mallas, f"SM_{asset}") if len(mallas) > 1 else mallas[0]
        me = m.data
        me.name = f"SM_{asset}"
        for o in nuevos:
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError:
                pass
        me.use_fake_user = True
        zs = [v.co for v in me.vertices]
        dims = [max(c[i] for c in zs) - min(c[i] for c in zs) for i in range(3)]
        fuentes[asset] = (me, dims)
    return fuentes[asset]


for o in E["objetos"]:
    w, d, h = o["medidas"]
    if CAJAS or not o.get("glb"):
        if not CAJAS and o.get("omitir"):
            continue
        ob = pl.caja(-w / 2, w / 2, -d / 2, d / 2, 0, max(h, .004), "caja", .002)
        ob.data.materials.clear()
        m = pl._mat("M_caja")
        util.material("M_caja", {"color": [.78, .78, .78], "rug": .8})
        ob.data.materials.append(m)
        esc = (1, 1, 1)
    else:
        me, dims = fuente(o["asset"], o["glb"])
        ob = bpy.data.objects.new(o["instancia"], me)
        S.collection.objects.link(ob)
        esc = [o.get("escala", 1.0)] * 3
    ob.name = o["instancia"]
    ob.location, ob.rotation_euler, ob.scale = o["pos"], (0, 0, o["giro"]), o.get("escala3") or esc
    ob["tipo"], ob["asset"] = o["tipo"], o["asset"]
    mover(ob, C_OBJ)

# ------------------------------------------------------------------ camara igualada a la foto
cam = bpy.data.objects.new("cam_referencia", bpy.data.cameras.new("cam_referencia"))
S.collection.objects.link(cam)
cam.matrix_world = Matrix(E["camara"])
W, H = E["W"], E["H"]
cam.data.sensor_fit = "HORIZONTAL" if W >= H else "VERTICAL"
cam.data.sensor_width = cam.data.sensor_height = 36.0
cam.data.lens = E["f"] / max(W, H) * 36.0
cam.data.clip_start, cam.data.clip_end = .02, (20000 if (E.get("exterior") or {}).get("dem") else 2000) if EXT else 100
S.camera = cam

# ------------------------------------------------------------------ luces
luz = E.get("luz") or {}
col = luz.get("color_interior", [1, .93, .82])


def area(nombre, pos, rot, tam, vatios, color):
    """Luz rectangular que ilumina sin verse en la camara, en los reflejos ni a traves del cristal."""
    l = bpy.data.lights.new(nombre, "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", tam[0], tam[1], vatios, color
    o = bpy.data.objects.new(nombre, l)
    o.location, o.rotation_euler = pos, rot
    C_LUZ.objects.link(o)
    o.visible_camera = False
    o.visible_glossy = False
    o.visible_transmission = False                      # si no, se ve como un panel blanco a traves del cristal
    return o


if EXT:
    FUERZA_MUNDO = exterior_bl.cielo(S, EXT, luz, C_LUZ)
else:
    w = bpy.data.worlds.new("mundo")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.75, .85, 1, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .4 * luz.get("interior", 1.0)
    S.world = w
    k = luz.get("interior", 1.0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    area("relleno_techo", (cx, cy, TECHO - .03), (0, 0, 0), ((x1 - x0) * .6, (y1 - y0) * .6), 38 * k * max(1, (x1 - x0) * (y1 - y0) / 16), col)
    t = Vector(E["camara"][i][3] for i in range(3))
    fw = -Vector(E["camara"][i][2] for i in range(3))
    r = area("relleno_camara", t - fw * .15 + Vector((0, 0, .55)), fw.to_track_quat("-Z", "Y").to_euler(), (1.2, .8), 9 * luz.get("camara", 1.0), col)
    lado = E["ventanas"][0]["pared"] if E["ventanas"] else "izquierda"   # rebote suave desde el lado contrario a la ventana
    px_, hx = (x0 + .1, 1) if lado == "derecha" else (x1 - .1, -1)
    area("relleno_lateral", (px_, cy, 1.5), Vector((hx, .25, -.05)).to_track_quat("-Z", "Z").to_euler(), ((y1 - y0) * .5, 1.6), 14 * luz.get("lateral", 1.0), col)
    for i, v in enumerate(E["ventanas"]):
        M = local_pared(v["pared"])
        c = M @ Vector(((v["a"] + v["b"]) / 2, G + .30, (v["z0"] + v["z1"]) / 2))
        hacia = (M.to_3x3() @ Vector((0, -1, 0))).normalized()
        area(f"ventana{i}", c, hacia.to_track_quat("-Z", "Z").to_euler(), (v["b"] - v["a"], v["z1"] - v["z0"]), 75 * luz.get("ventana", 1.0),
             luz.get("color_ventana", [1, .90, .74]))
        if i == 0:
            sol = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
            lado = M.to_3x3() @ Vector((.35, 0, 0))
            sol.rotation_euler = (hacia + lado + Vector((0, 0, -.55))).to_track_quat("-Z", "Y").to_euler()
            sol.data.energy, sol.data.angle, sol.data.color = 3.2 * luz.get("sol", 1.0), .03, luz.get("color_ventana", [1, .86, .66])
            C_LUZ.objects.link(sol)
    FUERZA_MUNDO = w.node_tree.nodes["Background"].inputs[1]
for o in E["objetos"]:                                  # lamparas encendidas: punto de luz a la altura de la pantalla
    if o.get("luz") and not CAJAS:
        l = bpy.data.lights.new(f"lampara_{o['instancia']}", "POINT")
        l.energy, l.color, l.shadow_soft_size = o["luz"]["vatios"] * luz.get("lampara", 1.0), o["luz"]["color"], .06
        ob = bpy.data.objects.new(l.name, l)
        ob.location = Vector(o["pos"]) + Vector((0, 0, o["medidas"][2] * o["luz"]["z"]))
        C_LUZ.objects.link(ob)
        S.objects[o["instancia"]].visible_shadow = False    # la luz atraviesa la pantalla
S.view_settings.view_transform = "AgX"
S.view_settings.look = "AgX - High Contrast" if EXT else "AgX - Medium High Contrast"
S.view_settings.exposure = luz.get("exposicion", 0.0)

# ------------------------------------------------------------------ salida
R = E["render"]
esc = R["resolucion"] / max(W, H)
res = (round(W * esc), round(H * esc))
if CAJAS:
    util.motor(S, "CYCLES", R["muestras_control"], res)
    S.render.filepath = str(DST / "maqueta.png")
    bpy.ops.render.render(write_still=True)
    util.ver_por_camara()
elif MODO == "luces":
    # una imagen lineal por grupo de luz, para resolver cuanto aporta cada uno
    import numpy as np
    util.motor(S, R["motor"], R["muestras_control"], (round(res[0] * .3), round(res[1] * .3)))
    S.render.image_settings.file_format = "OPEN_EXR"
    S.view_settings.exposure = 0
    for m in bpy.data.materials:                        # el exterior emite: no es ninguno de los grupos
        b = m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b:
            b.inputs["Emission Strength"].default_value = 0
    mundo = FUERZA_MUNDO
    fuerza, capas = mundo.default_value, {}
    grupos = [("cielo", ("-",)), ("sol", ("sol",))] if EXT else \
        [("interior", ("relleno_techo",)), ("camara", ("relleno_camara",)), ("lateral", ("relleno_lateral",)), ("ventana", ("ventana",)), ("sol", ("sol",))]
    if any(o.name.startswith("lampara") for o in C_LUZ.objects):
        grupos.append(("lampara", ("lampara",)))
    for g, prefijos in grupos:
        for o in C_LUZ.objects:
            o.hide_render = not o.name.startswith(prefijos)
        mundo.default_value = fuerza if g in ("interior", "cielo") else 0
        S.render.filepath = str(DST / f"luz_{g}.exr")
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(S.render.filepath)
        px = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(px)
        capas[g] = px.reshape(im.size[1], im.size[0], -1)[::-1, :, :3]
    np.savez_compressed(DST / "luces.npz", **capas)
elif MODO == "render":
    r2 = (round(res[0] * .6), round(res[1] * .6))
    util.motor(S, R["motor"], R["muestras_control"], r2)
    S.render.filepath = str(DST / "control.png")
    bpy.ops.render.render(write_still=True)
    # mapa de identidades: color plano por objeto
    ids, anteriores = {}, {}
    for o in S.objects:                                 # el bosque instanciado queda fuera del mapa de identidades
        if o.name.startswith(("bosque", "conifera")):
            o.hide_render = True
    objs = [o for o in S.objects if o.type == "MESH" and not o.name.startswith(("bosque", "conifera"))]
    for i, o in enumerate(objs):
        o.pass_index = i + 1
        grupo = o.name if o.name in C_OBJ.objects else o.data.materials[0].name
        ids[str(i + 1)] = grupo
    for ob in objs:                                     # copia de malla por objeto: las instancias comparten datos
        ob.data = ob.data.copy()
        m = bpy.data.materials.new("id")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        em, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        i = ob.pass_index
        em.inputs[0].default_value = ((i % 16) / 15, (i // 16 % 16) / 15, (i // 256) / 15, 1)
        nt.links.new(em.outputs[0], out.inputs[0])
        ob.data.materials.clear()
        ob.data.materials.append(m)
        for p in ob.data.polygons:
            p.material_index = 0
        if "vidrio" in ob.name:
            ob.hide_render = True
    for o in C_LUZ.objects:
        o.hide_render = True
    S.cycles.samples, S.cycles.use_denoising, S.cycles.pixel_filter_type, S.cycles.filter_width = 1, False, "BOX", .01
    S.render.engine = "CYCLES"
    S.view_settings.view_transform, S.view_settings.look, S.view_settings.exposure = "Raw", "None", 0
    S.render.filepath = str(DST / "ids.png")
    bpy.ops.render.render(write_still=True)
    (DST / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
else:
    util.motor(S, R["motor"], R["muestras"], tuple(round(x * 1.8) // 2 * 2 for x in res) if EXT else res)   # muchas cosas pequenas a lo lejos
    S.render.filepath = str(DST / "render_final.png")
    nombre = E["nombre"]
    bpy.ops.wm.save_as_mainfile(filepath=str(DST / "escena.blend"), compress=True)
    bpy.ops.render.render(write_still=True)
    # segunda vista, desde un angulo que la foto no ensena
    c2 = bpy.data.objects.new("cam_vista2", cam.data.copy())
    S.collection.objects.link(c2)
    centro = Vector((E.get("centro") or [cx, cy, .9]))
    p = Vector((x1 - .35, y0 + .9, 1.75))
    c2.location, c2.data.lens = p, 22
    if EXT:                                             # a vuelo de pajaro, desde un lado
        p = Vector((centro.x + 16, E["camara"][1][3] - 5, E["camara"][2][3] + 11))
        c2.location, c2.data.lens, centro = p, 24, centro + Vector((-2, 6, 0))
    c2.rotation_euler = (centro - p).to_track_quat("-Z", "Y").to_euler()
    S.camera = c2
    S.cycles.samples = R["muestras_control"] * 2
    S.render.filepath = str(DST / "render_vista2.png")
    bpy.ops.render.render(write_still=True)
    S.camera = cam
    util.exportar([o for o in S.objects if o.type == "MESH" and not o.name.startswith(("bosque", "conifera"))], DST / "escena.glb", DST / "escena.fbx")
    if "variantes_conifera" in bpy.data.collections:   # los arboles del follaje, un asset por especie, para Unreal
        bpy.data.collections["variantes_conifera"].hide_viewport = False
        for o in bpy.data.collections["variantes_conifera"].objects:
            o.hide_viewport = False
            (DST / "objetos" / o.name).mkdir(parents=True, exist_ok=True)
            util.exportar([o], DST / f"objetos/{o.name}/SM_{o.name}.glb", DST / f"objetos/{o.name}/SM_{o.name}.fbx")
    # la habitacion como un solo asset con origen en (0,0,0), para colocarla en Unreal junto a los objetos
    copias = []
    wat = [o for o in C_ARQ.objects if o.name.startswith("SM_arq_superficie_agua")]
    if wat:                                          # el agua se queda aunque un Landscape sustituya al suelo
        (DST / "objetos" / "agua").mkdir(parents=True, exist_ok=True)
        k = wat[0].copy()
        k.data = wat[0].data.copy()
        S.collection.objects.link(k)
        k.name = k.data.name = "SM_agua"
        util.exportar([k], DST / "objetos/agua/SM_agua.glb", DST / "objetos/agua/SM_agua.fbx")
        bpy.data.meshes.remove(k.data)
    ter = [o for o in C_ARQ.objects if o.name.startswith("SM_arq_terreno_")]
    if ter:                                         # kilometros de suelo: un asset propio (en Unreal, o un Landscape en su lugar)
        copias = []
        for o in ter:
            k = o.copy()
            k.data = o.data.copy()
            S.collection.objects.link(k)
            copias.append(k)
        t = util.unir(copias, "SM_terreno")
        (DST / "objetos" / "terreno").mkdir(parents=True, exist_ok=True)
        util.exportar([t], DST / "objetos/terreno/SM_terreno.glb", DST / "objetos/terreno/SM_terreno.fbx")
        bpy.data.meshes.remove(t.data)
    copias = []
    for o in list(C_ARQ.objects):
        if o.name.startswith(("SM_arq_terreno_", "SM_arq_superficie_agua")):
            continue
        k = o.copy()
        k.data = o.data.copy()
        S.collection.objects.link(k)
        copias.append(k)
    hab = util.unir(copias, "SM_arquitectura")
    (DST / "objetos" / "arquitectura").mkdir(parents=True, exist_ok=True)
    util.exportar([hab], DST / "objetos/arquitectura/SM_arquitectura.glb", DST / "objetos/arquitectura/SM_arquitectura.fbx")
    bpy.data.meshes.remove(hab.data)                    # la escena guardada conserva las piezas sueltas
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(DST / "escena.blend"), compress=True)
    util.ver_por_camara()
print("MONTADO", MODO)
