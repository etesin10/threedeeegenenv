"""Limpieza y exportacion para Unreal de una malla de TRELLIS. Se ejecuta con Blender sin interfaz:

  blender.exe -b --factory-startup -P limpiar_malla.py -- entrada.glb carpeta_salida nombre altura_cm tri_max fbx glb

Hace: importar GLB, unir piezas, fusionar vertices duplicados, borrar sueltos, recalcular normales,
limitar triangulos (decimate si pasa de tri_max), escalar a altura_cm, pivote en la base centrada,
aplicar transformaciones, exportar FBX (+texturas) y GLB, renderizar una vista previa y escribir stats.json.
"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out_dir, name = Path(argv[0]), Path(argv[1]), argv[2]
altura_cm, tri_max = float(argv[3]), int(argv[4])
do_fbx, do_glb = argv[5] == "1", argv[6] == "1"
out_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src))

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("ERROR: el GLB no tiene mallas")

# Aplicar transformaciones de la jerarquia y desemparentar
for o in bpy.context.scene.objects:
    o.select_set(False)
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
for o in [o for o in bpy.context.scene.objects if o.type != "MESH"]:
    bpy.data.objects.remove(o, do_unlink=True)
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
obj.name = name
obj.data.name = name + "_mesh"
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# Limpieza de malla
bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
loose = [v for v in bm.verts if not v.link_faces]
bmesh.ops.delete(bm, geom=loose, context="VERTS")
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bmesh.ops.triangulate(bm, faces=bm.faces)
bm.to_mesh(obj.data)
bm.free()


def decimate_to(target):
    """Reduce la malla hasta `target` triangulos, en tres pasadas como mucho."""
    for _ in range(3):
        n = len(obj.data.polygons)
        if n <= target:
            return
        mod = obj.modifiers.new("Decimate", "DECIMATE")
        mod.ratio = max(0.02, target / n * 0.98)
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        if len(obj.data.polygons) >= n * 0.98:  # atascado (malla no-manifold)
            return


decimate_to(tri_max)
if len(obj.data.polygons) > tri_max * 1.05 and not obj.data.uv_layers:
    # Malla sin UVs y no-manifold (p.ej. Hunyuan surface-net): voxel remesh y volver a decimar
    dims = max(obj.dimensions)
    mod = obj.modifiers.new("Remesh", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = dims / 160.0
    bpy.ops.object.modifier_apply(modifier=mod.name)
    decimate_to(tri_max)
if not obj.data.uv_layers:  # Unreal necesita UVs (lightmap / materiales)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")

# Escala a altura_cm (Unreal: 1 unidad = 1 cm; exportamos en metros con escala de unidad)
bpy.context.scene.unit_settings.system = "METRIC"
bpy.context.scene.unit_settings.scale_length = 1.0
coords = [obj.matrix_world @ v.co for v in obj.data.vertices]
mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
height = mx.z - mn.z
if height <= 0:
    raise SystemExit("ERROR: altura cero")
s = (altura_cm / 100.0) / height
obj.scale = (s, s, s)
bpy.ops.object.transform_apply(scale=True)
# Pivote: centro de la base
coords = [v.co for v in obj.data.vertices]
base = Vector(((min(c.x for c in coords) + max(c.x for c in coords)) / 2,
               (min(c.y for c in coords) + max(c.y for c in coords)) / 2,
               min(c.z for c in coords)))
obj.data.transform(__import__("mathutils").Matrix.Translation(-base))
obj.location = (0, 0, 0)
obj.data.update()
# Sombreado "hard-surface": suave por angulo (aristas > ANGULO quedan duras) + Weighted Normal
# (las caras grandes y planas mandan en la normal). Quita el aspecto de "plastilina" que deja
# fusionar vertices (se pierden las normales partidas que venian de ComfyUI).
ANGULO = float(argv[7]) if len(argv) > 7 else 35.0
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
try:
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(ANGULO), keep_sharp_edges=True)
except Exception:  # Blender antiguo
    bpy.ops.object.shade_smooth()
    if hasattr(obj.data, "use_auto_smooth"):
        obj.data.use_auto_smooth = True
        obj.data.auto_smooth_angle = math.radians(ANGULO)
wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
wn.mode = "FACE_AREA"
wn.weight = 50
wn.keep_sharp = True
bpy.ops.object.modifier_apply(modifier=wn.name)

# Texturas a disco (para el FBX)
tex_dir = out_dir / "texturas"
tex_dir.mkdir(exist_ok=True)


def texture_role(img):
    """Nombre del canal PBR segun a que entrada del material va conectada la imagen."""
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image != img:
                continue
            todo = [l for l in mat.node_tree.links if l.from_node == node]
            seen = 0
            while todo and seen < 20:
                seen += 1
                link = todo.pop(0)
                sock = link.to_socket.name
                if link.to_node.type == "BSDF_PRINCIPLED":
                    return {"Base Color": "BaseColor", "Roughness": "MetalRough", "Metallic": "MetalRough",
                            "Normal": "Normal"}.get(sock, sock.replace(" ", ""))
                if link.to_node.type == "NORMAL_MAP":
                    return "Normal"
                todo += [l for l in mat.node_tree.links if l.from_node == link.to_node]
            if "occlusion" in (node.label + node.name).lower():
                return "AO"
    return img.name.split(".")[0]


used = set()
for img in bpy.data.images:
    if img.size[0] == 0:
        continue
    role = texture_role(img)
    if role in used:
        role = f"{role}_{len(used)}"
    used.add(role)
    fname = f"T_{name}_{role}.png".replace(" ", "_")
    img.filepath_raw = str(tex_dir / fname)
    img.file_format = "PNG"
    try:
        img.save()
    except Exception as e:  # imagen empaquetada sin datos
        print("aviso textura:", img.name, e)

files = {}
if do_fbx:
    fbx = out_dir / f"SM_{name}.fbx"
    bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=False, object_types={"MESH"},
                             apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
                             mesh_smooth_type="FACE", use_tspace=True, path_mode="RELATIVE",
                             embed_textures=False, add_leaf_bones=False, bake_anim=False)
    files["fbx"] = str(fbx)
if do_glb:
    glb = out_dir / f"SM_{name}.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB")
    files["glb"] = str(glb)

# .blend listo para abrir con doble clic (los .fbx/.glb se importan, no se "abren")
blend = out_dir / f"{name}.blend"
bpy.ops.file.make_paths_relative()
bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True, relative_remap=True)
files["blend"] = str(blend)

# Render de vista previa (para revision visual del agente)
scene = bpy.context.scene
cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
h = altura_cm / 100.0
dist = h * 2.6 + 0.5
cam.location = (dist * math.sin(math.radians(35)), -dist * math.cos(math.radians(35)), h * 0.9)
direction = Vector((0, 0, h * 0.45)) - cam.location
cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(50), 0, math.radians(30))
scene.collection.objects.link(sun)
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.8, 0.8, 0.8, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
scene.world = world
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
    try:
        scene.render.engine = eng
        break
    except TypeError:
        continue
scene.render.resolution_x = scene.render.resolution_y = 768
render = out_dir / f"preview_{name}.png"
scene.render.filepath = str(render)
bpy.ops.render.render(write_still=True)
files["render"] = str(render)

stats = {"triangulos": len(obj.data.polygons), "vertices": len(obj.data.vertices),
         "dimensiones_cm": [round(d * 100, 1) for d in obj.dimensions],
         "materiales": len(obj.data.materials), "uv": len(obj.data.uv_layers) > 0,
         "texturas": sorted(p.name for p in tex_dir.glob("*.png")), "archivos": files}
(out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("STATS", json.dumps(stats))
