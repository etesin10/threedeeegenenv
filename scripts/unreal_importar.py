"""Importa una escena de Escenas3D en Unreal (5.x, plugin "Python Editor Script Plugin" activo).

En el editor:  Tools > Execute Python Script... y elige este archivo en la carpeta de la escena (junto a layout.json).
Importa cada SM_*.glb una vez en /Game/Escenas/<nombre>, coloca las instancias en el nivel abierto y crea la camara.
Los objetos van en la carpeta del Outliner "Escenas/<nombre>"; volver a ejecutarlo los sustituye.

Scenes of a real place (location.json) also bring kilometres of ground and a forest:
- the ground as a static mesh (SM_terrain), placed only if the level has no Landscape yet. For a Landscape, create it
  by hand first (Landscape mode > Import from File > terreno/heightmap.png, with the location and scale this script
  prints, and the layers terreno/layer_*.png), name it Landscape_<scene> and run the script again: then SM_terrain
  is left out;
- the forest as instances of SM_conifer_<species> (terreno/foliage.json), in one actor with a component per species
  and square kilometre, and automatic LODs for each species.
"""
import json
import os

import unreal

RAIZ = os.environ.get("ESCENA3D_DIR") or os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(RAIZ, "layout.json"), encoding="utf-8") as fh:
    L = json.load(fh)
DESTINO = f"/Game/Escenas/{L['nombre']}"
CARPETA = f"Escenas/{L['nombre']}"
actores = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)


def importar(archivo, asset):
    """Importa un archivo en el proyecto y devuelve su malla, o None."""
    carpeta = f"{DESTINO}/{asset}"
    t = unreal.AssetImportTask()
    t.filename, t.destination_path = os.path.join(RAIZ, archivo), carpeta
    t.automated = t.replace_existing = t.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    for p in unreal.EditorAssetLibrary.list_assets(carpeta, recursive=True):
        a = unreal.EditorAssetLibrary.load_asset(p)
        if isinstance(a, unreal.StaticMesh):
            return a
    unreal.log_warning(f"Escenas3D: {archivo} no dejo ninguna malla")
    return None


def rot(r):
    """Rotacion de layout.json -> Rotator de Unreal."""
    return unreal.Rotator(roll=r["roll"], pitch=r["pitch"], yaw=r["yaw"])


for a in actores.get_all_level_actors():
    if str(a.get_folder_path()) == CARPETA:
        actores.destroy_actor(a)
# solo un Landscape hecho para esta escena sustituye a SM_terreno (un nivel de mundo abierto trae su propio Landscape)
landscape = any(isinstance(a, unreal.LandscapeProxy) and (a.get_actor_label().startswith(f"Landscape_{L['nombre']}") or str(a.get_folder_path()) == CARPETA)
                for a in actores.get_all_level_actors())

mallas = {}
with unreal.ScopedSlowTask(len(L["objetos"]), "Escenas3D") as barra:
    barra.make_dialog(False)
    for o in L["objetos"]:
        barra.enter_progress_frame(1, o["nombre"])
        if o.get("tipo") == "terreno" and landscape:
            continue
        if o["asset"] not in mallas:
            mallas[o["asset"]] = importar(o["glb"], o["asset"]) if o.get("glb") else None
        if not mallas[o["asset"]]:
            continue
        ac = actores.spawn_actor_from_object(mallas[o["asset"]], unreal.Vector(*o["posicion"]), rot(o["rotacion"]))
        if not ac:
            unreal.log_error("Escenas3D: no hay un nivel abierto donde colocar objetos. Abre o crea un nivel y repite.")
            break
        e = o["escala"] if isinstance(o["escala"], list) else [o["escala"]] * 3
        ac.set_actor_scale3d(unreal.Vector(*e))
        ac.set_actor_label(o["nombre"])
        ac.set_folder_path(CARPETA)
for i, l in enumerate(L.get("luces", [])):
    clase = {"sol": unreal.DirectionalLight, "lampara": unreal.PointLight}[l["tipo"]]
    ac = actores.spawn_actor_from_class(clase, unreal.Vector(*l.get("posicion", [0, 0, 0])), rot(l["rotacion"]) if "rotacion" in l else unreal.Rotator())
    ac.light_component.set_light_color(unreal.LinearColor(*l["color"], 1))
    ac.light_component.set_intensity(l["intensidad"])
    ac.set_actor_label(f"luz_{l['tipo']}_{i}")
    ac.set_folder_path(CARPETA)
if L.get("exterior"):
    for clase in (unreal.SkyAtmosphere, unreal.SkyLight):
        ac = actores.spawn_actor_from_class(clase, unreal.Vector(0, 0, 0))
        ac.set_folder_path(CARPETA)


def bosque(F):
    """Los arboles de follaje.json como instancias jerarquicas, un componente por especie y km cuadrado (se descartan y
    se cargan mejor). Cada especie recibe LOD automaticos (100 %, 35 %, 12 % de los triangulos)."""
    meshes = []
    sub = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for m in F["meshes"]:
        mesh = importar(m["glb"], m["asset"])
        if mesh:
            Opts = getattr(unreal, "StaticMeshReductionOptions", None) or unreal.EditorScriptingMeshReductionOptions   # renombrado en 5.x
            Sett = getattr(unreal, "StaticMeshReductionSettings", None) or unreal.EditorScriptingMeshReductionSettings
            o = Opts()
            o.reduction_settings = [Sett(1.0, 1.0), Sett(.35, .25), Sett(.12, .08)]
            sub.set_lods(mesh, o)
        meshes.append(mesh)
    with open(os.path.join(RAIZ, F["archivo"]), encoding="utf-8") as fh:
        I = json.load(fh)["instancias"]
    ac = actores.spawn_actor_from_class(unreal.Actor, unreal.Vector(0, 0, 0))
    ac.set_actor_label(f"forest_{L['nombre']}")
    ac.set_folder_path(CARPETA)
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    raiz = sds.k2_gather_subobject_data_for_instance(ac)[0]
    cells = {}
    for x, y, z, yaw, s, *v in I:
        k = int(v[0]) if v else 0
        if k < len(meshes) and meshes[k]:
            cells.setdefault((k, int(x // 100000), int(y // 100000)), []).append(
                unreal.Transform(unreal.Vector(x, y, z), unreal.Rotator(roll=0, pitch=0, yaw=-yaw), unreal.Vector(s, s, s)))
    for k, T in cells.items():
        h, _ = sds.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=raiz, new_class=unreal.HierarchicalInstancedStaticMeshComponent))
        sds.rename_subobject(h, unreal.Text(f"trees_{k[0]}_{k[1]}_{k[2]}"))
        lib = unreal.SubobjectDataBlueprintFunctionLibrary
        data = lib.get_data(h)
        comp = lib.get_associated_object(data) if hasattr(lib, "get_associated_object") else lib.get_object(data)
        comp.set_static_mesh(meshes[k[0]])
        comp.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
        comp.add_instances(T, False, True)
    unreal.log(f"Escenas3D: {len(I)} arboles, {len(meshes)} especies, en {len(cells)} componentes")


if L.get("follaje"):
    bosque(L["follaje"])
if L.get("landscape") and not landscape:
    g = L["landscape"]
    unreal.log_warning("Escenas3D: el suelo se coloca como SM_terreno. Para un Landscape: modo Landscape > Import from File > "
                       f"{os.path.join(RAIZ, g['heightmap'])}; Location {g['posicion_cm']}, Scale {g['escala']}, "
                       f"{g['verts']} x {g['verts']} vertices; layers {', '.join(g['capas'])} de terreno/capa_*.png. Llamalo Landscape_{L['nombre']} y vuelve a ejecutar este script.")
c = L["camara"]
cam = actores.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(*c["posicion"]), rot(c["rotacion"]))
cam.camera_component.set_field_of_view(c["fov_horizontal"])
cam.set_actor_label(f"cam_{L['nombre']}")
cam.set_folder_path(CARPETA)
unreal.log(f"Escenas3D: {len(L['objetos'])} objetos colocados en {CARPETA}")
