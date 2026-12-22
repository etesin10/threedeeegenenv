"""Imports an Escenas3D scene into Unreal (5.x, "Python Editor Script Plugin" enabled).

In the editor:  Tools > Execute Python Script... and choose this file in the scene folder (next to layout.json).
It imports each SM_*.glb once into /Game/Scenes/<name>, places the instances in the open level and creates the camera.
The objects go in the Outliner folder "Scenes/<name>"; running it again replaces them.

Scenes of a real place (location.json) also bring kilometres of ground and a forest:
- the ground as a static mesh (SM_terrain), placed only if the level has no Landscape yet. For a Landscape, create it
  by hand first (Landscape mode > Import from File > terrain/heightmap.png, with the location and scale this script
  prints, and the layers terrain/layer_*.png), name it Landscape_<scene> and run the script again: then SM_terrain
  is left out;
- the forest as instances of SM_conifer_<species> (terrain/foliage.json), in one actor with a component per species
  and square kilometre, and automatic LODs for each species.
"""
import json
import os

import unreal

ROOT = os.environ.get("SCENE3D_DIR") or os.environ.get("ESCENA3D_DIR") or os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(ROOT, "layout.json"), encoding="utf-8") as fh:
    L = json.load(fh)
TARGET = f"/Game/Scenes/{L['name']}"
FOLDER = f"Scenes/{L['name']}"
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def import_(file, asset):
    """Imports a file into the project and returns its mesh, or None."""
    folder = f"{TARGET}/{asset}"
    t = unreal.AssetImportTask()
    t.filename, t.destination_path = os.path.join(ROOT, file), folder
    t.automated = t.replace_existing = t.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=True):
        a = unreal.EditorAssetLibrary.load_asset(p)
        if isinstance(a, unreal.StaticMesh):
            return a
    unreal.log_warning(f"Escenas3D: {file} left no mesh")
    return None


def rot(r):
    """layout.json rotation -> Unreal Rotator."""
    return unreal.Rotator(roll=r["roll"], pitch=r["pitch"], yaw=r["yaw"])


for a in actors.get_all_level_actors():
    if str(a.get_folder_path()) == FOLDER:
        actors.destroy_actor(a)
# only a Landscape made for this scene replaces SM_terrain (an open-world level comes with a Landscape of its own)
landscape = any(isinstance(a, unreal.LandscapeProxy) and (a.get_actor_label().startswith(f"Landscape_{L['name']}") or str(a.get_folder_path()) == FOLDER)
                for a in actors.get_all_level_actors())

meshes = {}
with unreal.ScopedSlowTask(len(L["objects"]), "Escenas3D") as bar:
    bar.make_dialog(False)
    for o in L["objects"]:
        bar.enter_progress_frame(1, o["name"])
        if o.get("kind") == "terrain" and landscape:
            continue
        if o["asset"] not in meshes:
            meshes[o["asset"]] = import_(o["glb"], o["asset"]) if o.get("glb") else None
        if not meshes[o["asset"]]:
            continue
        ac = actors.spawn_actor_from_object(meshes[o["asset"]], unreal.Vector(*o["position"]), rot(o["rotation"]))
        if not ac:
            unreal.log_error("Escenas3D: there is no open level to place objects in. Open or create a level and repeat.")
            break
        e = o["scale"] if isinstance(o["scale"], list) else [o["scale"]] * 3
        ac.set_actor_scale3d(unreal.Vector(*e))
        ac.set_actor_label(o["name"])
        ac.set_folder_path(FOLDER)
for i, l in enumerate(L.get("lights", [])):
    category = {"sun": unreal.DirectionalLight, "lamp": unreal.PointLight}[l["kind"]]
    ac = actors.spawn_actor_from_class(category, unreal.Vector(*l.get("position", [0, 0, 0])), rot(l["rotation"]) if "rotation" in l else unreal.Rotator())
    ac.light_component.set_light_color(unreal.LinearColor(*l["color"], 1))
    ac.light_component.set_intensity(l["intensity"])
    ac.set_actor_label(f"light_{l['kind']}_{i}")
    ac.set_folder_path(FOLDER)
if L.get("exterior"):
    for category in (unreal.SkyAtmosphere, unreal.SkyLight):
        ac = actors.spawn_actor_from_class(category, unreal.Vector(0, 0, 0))
        ac.set_folder_path(FOLDER)


def forest(F):
    """The trees of foliage.json as hierarchical instances, one component per species and km square (they cull and
    stream better). Each species gets automatic LODs (100 %, 35 %, 12 % of the triangles)."""
    meshes = []
    sub = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for m in F["meshes"]:
        mesh = import_(m["glb"], m["asset"])
        if mesh:
            Opts = getattr(unreal, "StaticMeshReductionOptions", None) or unreal.EditorScriptingMeshReductionOptions   # renamed in 5.x
            Sett = getattr(unreal, "StaticMeshReductionSettings", None) or unreal.EditorScriptingMeshReductionSettings
            o = Opts()
            o.reduction_settings = [Sett(1.0, 1.0), Sett(.35, .25), Sett(.12, .08)]
            sub.set_lods(mesh, o)
        meshes.append(mesh)
    with open(os.path.join(ROOT, F["file"]), encoding="utf-8") as fh:
        I = json.load(fh)["instances"]
    ac = actors.spawn_actor_from_class(unreal.Actor, unreal.Vector(0, 0, 0))
    ac.set_actor_label(f"forest_{L['name']}")
    ac.set_folder_path(FOLDER)
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    root = sds.k2_gather_subobject_data_for_instance(ac)[0]
    cells = {}
    for x, y, z, yaw, s, *v in I:
        k = int(v[0]) if v else 0
        if k < len(meshes) and meshes[k]:
            cells.setdefault((k, int(x // 100000), int(y // 100000)), []).append(
                unreal.Transform(unreal.Vector(x, y, z), unreal.Rotator(roll=0, pitch=0, yaw=-yaw), unreal.Vector(s, s, s)))
    for k, T in cells.items():
        h, _ = sds.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=root, new_class=unreal.HierarchicalInstancedStaticMeshComponent))
        sds.rename_subobject(h, unreal.Text(f"trees_{k[0]}_{k[1]}_{k[2]}"))
        lib = unreal.SubobjectDataBlueprintFunctionLibrary
        data = lib.get_data(h)
        comp = lib.get_associated_object(data) if hasattr(lib, "get_associated_object") else lib.get_object(data)
        comp.set_static_mesh(meshes[k[0]])
        comp.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
        comp.add_instances(T, False, True)
    unreal.log(f"Escenas3D: {len(I)} trees, {len(meshes)} species, in {len(cells)} components")


if L.get("foliage"):
    forest(L["foliage"])
if L.get("landscape") and not landscape:
    g = L["landscape"]
    unreal.log_warning("Escenas3D: the ground is placed as SM_terrain. For a Landscape: Landscape mode > Import from File > "
                       f"{os.path.join(ROOT, g['heightmap'])}; Location {g['location_cm']}, Scale {g['scale']}, "
                       f"{g['verts']} x {g['verts']} vertices; layers {', '.join(g['layers'])} from terrain/layer_*.png. Name it Landscape_{L['name']} and run this script again.")
c = L["camera"]
cam = actors.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(*c["position"]), rot(c["rotation"]))
cam.camera_component.set_field_of_view(c["fov_horizontal"])
cam.set_actor_label(f"cam_{L['name']}")
cam.set_folder_path(FOLDER)
unreal.log(f"Escenas3D: {len(L['objects'])} objects placed in {FOLDER}")
