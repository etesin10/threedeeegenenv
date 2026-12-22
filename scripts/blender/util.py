"""Shared utilities of the scripts that run inside Blender."""
import math
import os

import bpy
import numpy as np
from mathutils import Vector


def clear_scene():
    """New, empty scene. In the user's open Blender nothing is reset: a new scene is created and the previous one deleted."""
    token = os.environ.get("ESCENAS3D_MCP")
    if token:
        s = bpy.data.scenes.new("Scene3D")
        s["escenas3d"] = token
        for w in bpy.context.window_manager.windows:
            w.scene = s
        for other in [x for x in bpy.data.scenes if x != s]:
            bpy.data.scenes.remove(other)
        for group in ("objects", "collections", "meshes", "curves", "materials", "images", "lights", "cameras", "worlds", "node_groups"):
            bpy.data.batch_remove([x for x in getattr(bpy.data, group) if not x.library and x.name != "Render Result"])
        s.name = "Scene"
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    s.unit_settings.scale_length = 1.0
    return s


def linear(c):
    """sRGB -> linear for a single color [r, g, b]."""
    return [(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4) for x in c]


def material(name, s):
    """Exportable Principled (only images and constants). s: sRGB color 0..1, metal, rough, tex{base,rough,normal}, alpha, emission"""
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs[0], out.inputs[0])
    b.inputs["Base Color"].default_value = (*linear(s.get("color", [.6, .6, .6])[:3]), 1)
    b.inputs["Metallic"].default_value = s.get("metal", 0.0)
    b.inputs["Roughness"].default_value = s.get("rough", .5)
    if s.get("transmission"):
        b.inputs["Transmission Weight"].default_value = s["transmission"]
        b.inputs["IOR"].default_value = s.get("ior", 1.1)
    if s.get("emission"):
        b.inputs["Emission Strength"].default_value = s["emission"]
    tex = s.get("tex") or {}

    def img(route, data):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(route, check_existing=True)
        if data:
            n.image.colorspace_settings.name = "Non-Color"
        return n
    if tex.get("base"):
        n = img(tex["base"], False)
        nt.links.new(n.outputs[0], b.inputs["Base Color"])
        if s.get("emission"):
            nt.links.new(n.outputs[0], b.inputs["Emission Color"])
        if s.get("alpha"):
            nt.links.new(n.outputs[1], b.inputs["Alpha"])
    elif s.get("emission"):
        b.inputs["Emission Color"].default_value = (*linear(s["color"][:3]), 1)
    if tex.get("rough"):
        nt.links.new(img(tex["rough"], True).outputs[0], b.inputs["Roughness"])
    if tex.get("normal"):
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = s.get("relief", .6)
        nt.links.new(img(tex["normal"], True).outputs[0], nm.inputs["Color"])
        nt.links.new(nm.outputs[0], b.inputs["Normal"])
    return m


def uv_cubic(o, scale=1.0, rotate=False):
    """Box-projection UV at real scale: 1 repeat = `scale` meters. rotate: vertical grain."""
    me = o.data
    uv = (me.uv_layers.get("UVMap") or me.uv_layers.new(name="UVMap")).data
    for p in me.polygons:
        n = p.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            c = o.matrix_world @ me.vertices[me.loops[li].vertex_index].co
            a, b = {0: (c.y, c.z), 1: (c.x, c.z), 2: (c.x, c.y)}[ax]
            uv[li].uv = ((b / scale, a / scale) if rotate else (a / scale, b / scale))


def join(objs, name):
    """Merges several objects into one, with that name."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    o.data.name = name + "_mesh"
    return o


def smooth(o, angle=35):
    """Smooth shading with sharp edges from `angle` degrees and area-weighted normals."""
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle), keep_sharp_edges=True)
    m = o.modifiers.new("wn", "WEIGHTED_NORMAL")
    m.keep_sharp = True
    bpy.ops.object.modifier_apply(modifier=m.name)


def export(objs, glb=None, fbx=None):
    """Exports those objects to GLB and/or FBX with the settings Unreal expects (scale, tangents, no animation)."""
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


def engine(s, name="CYCLES", samples=64, res=(1024, 1024)):
    """Prepares the render: engine, samples, size and, with Cycles, whatever GPU there is."""
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    if name != "CYCLES":
        s.render.engine = "BLENDER_EEVEE"
        s.eevee.taa_render_samples = samples
        return
    s.render.engine = "CYCLES"
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 8
    try:                                         # GPU if there is one (HIP on AMD, OptiX/CUDA on NVIDIA...)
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
        print("GPU warning:", e)


def studio_camera(s, o):
    """3/4 view of the object with neutral light, for reviews."""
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
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 2.5, .3
    sun.rotation_euler = (math.radians(45), 0, math.radians(35))
    s.collection.objects.link(sun)
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.9, .9, .9, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .8
    s.world = w
    s.view_settings.view_transform = "Standard"
    return [cam, sun]


# ------------------------------------------------------------------ material pixels and images
def lin(c):
    """sRGB -> linear, on a numpy array (for a loose list of three values there is `linear`)."""
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def srgb(c):
    """Linear -> sRGB, clipped to 0..1."""
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def bsdf(m):
    """Principled node of a material, or None."""
    return m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def image_of(s):
    """Image that feeds a node input (skipping separators and mixes), or None if it is a constant value."""
    n = s.links[0].from_node if s.links else None
    while n is not None and n.type != "TEX_IMAGE":
        e = next((i for i in n.inputs if i.links), None)
        n = e.links[0].from_node if e else None
    return n.image if n else None


def read_pixels(im):
    """Pixels of an image as an array (height, width, 4), as they are stored."""
    px = np.empty(len(im.pixels), np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(im.size[1], im.size[0], 4)


def save_pixels(im, px):
    """Gives the changed pixels back to the image and packs it, so that the exporter uses that version."""
    im.pixels.foreach_set(px.ravel())
    im.update()
    im.pack()


def save_textures(folder, name):
    """Saves every image of the scene as a loose PNG: the FBX links them, it does not carry them inside."""
    folder.mkdir(parents=True, exist_ok=True)
    for im in bpy.data.images:
        if im.size[0]:
            im.filepath_raw = str(folder / f"T_{name}_{''.join(ch if ch.isalnum() else '_' for ch in im.name)}.png")
            im.file_format = "PNG"
            im.save()


def show_by_camera():
    """In the open Blender: view from the camera and with materials, to see how the scene progresses."""
    if bpy.app.background:
        return
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.spaces.active.region_3d.view_perspective = "CAMERA"
                a.spaces.active.shading.type = "MATERIAL"
