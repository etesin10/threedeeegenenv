"""Importa una escena de Escenas3D en Unreal (5.x, plugin "Python Editor Script Plugin" activo).

En el editor:  Tools > Execute Python Script... y elige este archivo en la carpeta de la escena (junto a layout.json).
Importa cada SM_*.glb una vez en /Game/Escenas/<nombre>, coloca las instancias en el nivel abierto y crea la camara.
Los objetos van en la carpeta del Outliner "Escenas/<nombre>"; volver a ejecutarlo los sustituye.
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

mallas = {}
with unreal.ScopedSlowTask(len(L["objetos"]), "Escenas3D") as barra:
    barra.make_dialog(False)
    for o in L["objetos"]:
        barra.enter_progress_frame(1, o["nombre"])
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
c = L["camara"]
cam = actores.spawn_actor_from_class(unreal.CameraActor, unreal.Vector(*c["posicion"]), rot(c["rotacion"]))
cam.camera_component.set_field_of_view(c["fov_horizontal"])
cam.set_actor_label(f"cam_{L['nombre']}")
cam.set_folder_path(CARPETA)
unreal.log(f"Escenas3D: {len(L['objetos'])} objetos colocados en {CARPETA}")
