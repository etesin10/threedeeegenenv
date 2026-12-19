"""Construye un objeto y lo exporta:  blender -b -P construir_objeto.py -- espec.json

espec: {nombre, salida, medidas:[w,d,h], plantilla|codigo, params, materiales:{hueco: espec}, render: bool}
codigo: ruta a un .py (ya validado por objetos.validar_codigo) con la funcion construir(w, d, h) -> lista de objetos.
Varias especificaciones a la vez: {"lote": [espec, ...]} (un solo arranque de Blender).
"""
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).parent))
import plantillas  # noqa: E402
import util  # noqa: E402

POR_DEFECTO = {"color": [.6, .6, .6], "rug": .5}


def construir(e):
    """Construye un objeto segun su especificacion `e`, le pone UV y materiales, y lo exporta con su stats.json y su imagen."""
    s = util.vaciar()
    nombre, dst = e["nombre"], Path(e["salida"])
    dst.mkdir(parents=True, exist_ok=True)
    w, d, h = e["medidas"]
    if e.get("codigo"):
        ns = {"__name__": "modelo_llm"}
        exec(compile(Path(e["codigo"]).read_text(encoding="utf-8"), e["codigo"], "exec"), ns)
        r = ns["construir"](w, d, h)
        objs = [o for o in (r or []) if getattr(o, "type", "") == "MESH"] or [o for o in s.objects if o.type == "MESH"]
        for o in objs:
            if o.name not in s.collection.objects:
                s.collection.objects.link(o)
            for m in o.modifiers[:]:
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.modifier_apply(modifier=m.name)
            if not o.data.materials:
                o.data.materials.append(plantillas._mat("cuerpo"))
    else:
        objs = plantillas.PLANTILLAS[e["plantilla"]](w, d, h, e.get("params") or {})
    if not objs:
        raise RuntimeError("la construccion no devolvio mallas")
    bpy.context.view_layer.update()
    mats = e.get("materiales") or {}
    for o in objs:
        hueco = o.data.materials[0].name.split(".")[0]
        esp = mats.get(hueco) or mats.get("cuerpo") or POR_DEFECTO
        if not o.get("uv_lista"):
            util.uv_cubico(o, esp.get("escala_m", 1.0), esp.get("girar", False))
    for m in list(bpy.data.materials):
        hueco = m.name.split(".")[0]
        util.material(m.name, mats.get(hueco) or mats.get("cuerpo") or POR_DEFECTO)
        m.name = f"M_{nombre}_{hueco}"
    for o in objs:
        o.select_set(False)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    o = util.unir(objs, f"SM_{nombre}")
    if e.get("codigo"):                              # ajustar a la caja pedida, base centrada
        c = [v.co.copy() for v in o.data.vertices]
        lo, hi = [min(v[i] for v in c) for i in range(3)], [max(v[i] for v in c) for i in range(3)]
        k = [m / max(b - a, 1e-4) for m, a, b in zip((w, d, h), lo, hi)]
        if max(k) / min(k) < 1.25:                   # proporciones razonables: escala uniforme
            k = [sum(k) / 3] * 3
        for v in o.data.vertices:
            v.co = ((v.co.x - (lo[0] + hi[0]) / 2) * k[0], (v.co.y - (lo[1] + hi[1]) / 2) * k[1], (v.co.z - lo[2]) * k[2])
    if not any(x.get("follaje") for x in [o]):               # las hojas sueltas no llevan normales ponderadas
        util.suavizar(o)
    glb, fbx = dst / f"SM_{nombre}.glb", dst / f"SM_{nombre}.fbx"
    util.exportar([o], glb, fbx)
    o.data.calc_loop_triangles()
    info = {"triangulos": len(o.data.loop_triangles), "dimensiones_cm": [round(x * 100, 1) for x in o.dimensions],
            "materiales": [m.name for m in o.data.materials], "uv": bool(o.data.uv_layers)}
    if e.get("render", True):
        util.camara_estudio(s, o)
        util.motor(s, "CYCLES", 24, (512, 512))
        s.render.filepath = str(dst / f"preview_{nombre}.png")
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(dst / f"{nombre}.blend"), copy=True)
    (dst / "stats.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    datos = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    fallos = 0
    for e in datos.get("lote", [datos]):
        try:
            construir(e)
            print("OK", e["nombre"])
        except Exception as ex:
            import traceback
            traceback.print_exc()
            fallos += 1
            p = Path(e["salida"])
            p.mkdir(parents=True, exist_ok=True)
            (p / "error.txt").write_text(f"{type(ex).__name__}: {ex}", encoding="utf-8")
    if fallos and fallos == len(datos.get("lote", [datos])):
        raise SystemExit(3)
