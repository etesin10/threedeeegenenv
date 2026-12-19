"""Utilidades comunes de los scripts que corren dentro de Blender."""
import math
import os

import bpy
import numpy as np
from mathutils import Vector


def vaciar():
    """Escena nueva y vacia. En el Blender abierto del usuario no se reinicia nada: se estrena escena y se borra la anterior."""
    token = os.environ.get("ESCENAS3D_MCP")
    if token:
        s = bpy.data.scenes.new("Escena3D")
        s["escenas3d"] = token
        for w in bpy.context.window_manager.windows:
            w.scene = s
        for otra in [x for x in bpy.data.scenes if x != s]:
            bpy.data.scenes.remove(otra)
        for grupo in ("objects", "collections", "meshes", "curves", "materials", "images", "lights", "cameras", "worlds", "node_groups"):
            bpy.data.batch_remove([x for x in getattr(bpy.data, grupo) if not x.library and x.name != "Render Result"])
        s.name = "Escena"
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    s.unit_settings.scale_length = 1.0
    return s


def lineal(c):
    """sRGB -> lineal para un color suelto [r, g, b]."""
    return [(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4) for x in c]


def material(nombre, s):
    """Principled exportable (solo imagenes y constantes). s: color sRGB 0..1, metal, rug, tex{base,rough,normal}, alfa, emision"""
    m = bpy.data.materials.get(nombre) or bpy.data.materials.new(nombre)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs[0], out.inputs[0])
    b.inputs["Base Color"].default_value = (*lineal(s.get("color", [.6, .6, .6])[:3]), 1)
    b.inputs["Metallic"].default_value = s.get("metal", 0.0)
    b.inputs["Roughness"].default_value = s.get("rug", .5)
    if s.get("transmision"):
        b.inputs["Transmission Weight"].default_value = s["transmision"]
        b.inputs["IOR"].default_value = s.get("ior", 1.1)
    if s.get("emision"):
        b.inputs["Emission Strength"].default_value = s["emision"]
    tex = s.get("tex") or {}

    def img(ruta, datos):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(ruta, check_existing=True)
        if datos:
            n.image.colorspace_settings.name = "Non-Color"
        return n
    if tex.get("base"):
        n = img(tex["base"], False)
        nt.links.new(n.outputs[0], b.inputs["Base Color"])
        if s.get("emision"):
            nt.links.new(n.outputs[0], b.inputs["Emission Color"])
        if s.get("alfa"):
            nt.links.new(n.outputs[1], b.inputs["Alpha"])
    elif s.get("emision"):
        b.inputs["Emission Color"].default_value = (*lineal(s["color"][:3]), 1)
    if tex.get("rough"):
        nt.links.new(img(tex["rough"], True).outputs[0], b.inputs["Roughness"])
    if tex.get("normal"):
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = s.get("relieve", .6)
        nt.links.new(img(tex["normal"], True).outputs[0], nm.inputs["Color"])
        nt.links.new(nm.outputs[0], b.inputs["Normal"])
    return m


def uv_cubico(o, escala=1.0, girar=False):
    """UV por proyeccion de caja a escala real: 1 repeticion = `escala` metros. girar: veta en vertical."""
    me = o.data
    uv = (me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")).data
    for p in me.polygons:
        n = p.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            c = o.matrix_world @ me.vertices[me.loops[li].vertex_index].co
            a, b = {0: (c.y, c.z), 1: (c.x, c.z), 2: (c.x, c.y)}[ax]
            uv[li].uv = ((b / escala, a / escala) if girar else (a / escala, b / escala))


def unir(objs, nombre):
    """Funde varios objetos en uno, con ese nombre."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = nombre
    o.data.name = nombre + "_malla"
    return o


def suavizar(o, angulo=35):
    """Sombreado suave con aristas vivas a partir de `angulo` grados y normales ponderadas por area."""
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angulo), keep_sharp_edges=True)
    m = o.modifiers.new("wn", "WEIGHTED_NORMAL")
    m.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=m.name)


def exportar(objs, glb=None, fbx=None):
    """Exporta esos objetos a GLB y/o FBX con los ajustes que espera Unreal (escala, tangentes, sin animacion)."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if glb:
        bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True, export_apply=True,
                                  export_lights=False, export_cameras=False)
    if fbx:
        bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True, object_types={"MESH"}, apply_unit_scale=True,
                                 apply_scale_options="FBX_SCALE_UNITS", mesh_smooth_type="FACE", use_tspace=False,
                                 path_mode="RELATIVE", add_leaf_bones=False, bake_anim=False)


def motor(s, nombre="CYCLES", muestras=64, res=(1024, 1024)):
    """Prepara el render: motor, muestras, tamano y, con Cycles, la GPU que haya."""
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    if nombre != "CYCLES":
        s.render.engine = "BLENDER_EEVEE"
        s.eevee.taa_render_samples = muestras
        return
    s.render.engine = "CYCLES"
    s.cycles.samples = muestras
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 8
    try:                                         # GPU si la hay (HIP en AMD, OptiX/CUDA en NVIDIA...)
        pr = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                pr.compute_device_type = t
            except TypeError:
                continue
            pr.get_devices()
            g = [d for d in pr.devices if d.type == t]
            if g:
                for d in pr.devices:
                    d.use = d.type == t
                s.cycles.device = "GPU"
                break
    except Exception as e:
        print("aviso GPU:", e)


def camara_estudio(s, o):
    """Vista 3/4 del objeto con luz neutra, para las revisiones."""
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    cen = sum(pts, Vector()) / 8
    r = max((p - cen).length for p in pts)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 60
    v = Vector((.55, -1, .45)).normalized()
    cam.location = cen + v * r * 3.9
    cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_start = r * .01
    s.collection.objects.link(cam)
    s.camera = cam
    sol = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
    sol.data.energy, sol.data.angle = 2.5, .3
    sol.rotation_euler = (math.radians(45), 0, math.radians(35))
    s.collection.objects.link(sol)
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.9, .9, .9, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .8
    s.world = w
    s.view_settings.view_transform = "Standard"
    return [cam, sol]


# ------------------------------------------------------------------ pixeles e imagenes de los materiales
def lin(c):
    """sRGB -> lineal, sobre una matriz de numpy (para una lista suelta de tres valores esta `lineal`)."""
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def srgb(c):
    """Lineal -> sRGB, recortado a 0..1."""
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def bsdf(m):
    """Nodo Principled de un material, o None."""
    return m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def imagen_de(s):
    """Imagen que alimenta una entrada de un nodo (saltando separadores y mezclas), o None si es un valor constante."""
    n = s.links[0].from_node if s.links else None
    while n is not None and n.type != "TEX_IMAGE":
        e = next((i for i in n.inputs if i.links), None)
        n = e.links[0].from_node if e else None
    return n.image if n else None


def leer_pixeles(im):
    """Pixeles de una imagen como matriz (alto, ancho, 4), tal como estan guardados."""
    px = np.empty(len(im.pixels), np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(im.size[1], im.size[0], 4)


def guardar_pixeles(im, px):
    """Devuelve a la imagen los pixeles cambiados y la empaqueta, para que el exportador use esa version."""
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()


def guardar_texturas(carpeta, nombre):
    """Deja en PNG sueltos todas las imagenes de la escena: el FBX las enlaza, no las lleva dentro."""
    carpeta.mkdir(parents=True, exist_ok=True)
    for im in bpy.data.images:
        if im.size[0]:
            im.filepath_raw = str(carpeta / f"T_{nombre}_{''.join(ch if ch.isalnum() else '_' for ch in im.name)}.png")
            im.file_format = "PNG"
            im.save()


def ver_por_camara():
    """En el Blender abierto: vista desde la camara y con materiales, para ver como avanza la escena."""
    if bpy.app.background:
        return
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.spaces.active.region_3d.view_perspective = "CAMERA"
                a.spaces.active.shading.type = "MATERIAL"
