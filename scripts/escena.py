"""Escenas3D: foto(s) o texto de un escenario -> escena 3D con objetos separados, lista para Unreal.

Uso:
  python escena.py                               # todas las carpetas pendientes de 01_entrada
  python escena.py --escena cocina_retro         # una escena
  python escena.py --escena X --llm ninguno      # cerebro: lmstudio | openai | claude | ninguno | otro de config.yaml
  python escena.py --escena X --revision pausas  # se detiene en maqueta, objetos y escena; seguir con --continuar
  python escena.py --escena X --continuar        # retoma donde se quedo (o tras un corte)
  python escena.py --escena X --desde objetos    # rehace desde una etapa
  python escena.py --grafo                       # guarda docs/grafo.md
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import TypedDict

# Con un LLM grande residente queda poca RAM: un hilo por nucleo hace fallar a numpy al importarse ("OpenBLAS error")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analisis  # noqa: E402
import comparar  # noqa: E402
import comun  # noqa: E402
import disposicion  # noqa: E402
import exterior  # noqa: E402
import geometria as geo  # noqa: E402
import materiales as mt  # noqa: E402
import objetos as ob  # noqa: E402
import vision  # noqa: E402
from cerebro import Cerebro  # noqa: E402
from comun import (ARMARIOS, D_IN, D_OUT, IMG_EXT, ROOT, BlenderError, Registro, Turno, blender, cargar_config, guardar_json,  # noqa: E402
                   leer_json, slug)

S_MONTAR = ROOT / "scripts" / "blender" / "montar_escena.py"
ETAPAS = ["preparar", "analizar", "medir", "maqueta", "objetos", "materiales", "ensamblar", "revisar", "exportar"]
PASADAS_COLOR = 7
PAUSAS = ("maqueta", "objetos", "revisar")

PROMPT_REVISOR = """Imagen 1: la foto de referencia. Imagen 2: el render de la escena 3D reconstruida con la misma camara.
Objetos de la escena (instancia: tipo): {lista}
{estructura}Compara y senala SOLO defectos claros y corregibles. Acciones posibles:
 - "girar": el objeto mira hacia otro lado. Indica "grados" (antihorario visto desde arriba).
 - "regenerar": el modelo no se parece en nada al objeto real. Indica "descripcion" en ingles para generarlo mejor.
 - "quitar": en la foto no existe ese objeto.
Los colores y la luz ya se corrigen aparte. Si el resultado es razonable, deja la lista vacia.
Responde: {{"puntuacion": 0-10, "resumen": "una frase", "problemas": ["..."],
"correcciones": [{{"instancia": "...", "accion": "girar|regenerar|quitar", "grados": 0, "descripcion": ""}}]}}"""


class Estado(TypedDict, total=False):
    """Lo poco que viaja por el grafo: por donde se sigue, la ronda de revision y en que etapa se ha pausado."""
    siguiente: str
    ronda: int
    pausado: str


class Ctx:
    """Todo lo que comparten los nodos. El estado pesado vive en disco (salida/<nombre>/trabajo)."""

    def __init__(self, cfg: dict, nombre: str):
        """Abre la carpeta de trabajo, los clientes (ComfyUI, LLM, Blender) y el informe de la escena."""
        self.cfg, self.nombre = cfg, nombre
        self.log = Registro(nombre)
        self.entrada, self.salida = D_IN / nombre, D_OUT / nombre
        self.tmp = self.salida / "trabajo"
        self.tmp.mkdir(parents=True, exist_ok=True)
        from comfy_client import Comfy
        self.comfy = Comfy(cfg, self.log)
        self.cerebro = Cerebro(cfg, self.log, antes_de_usar=self._soltar_comfy, lms_exe=cfg["llm"]["lms_exe"])
        self.bib = mt.Biblioteca(cfg, self.log)
        comun.SELECTOR = self.blender = comun.SelectorBlender(cfg, self.log)
        self.informe = leer_json(self.salida / "informe.json", {}) or {}
        self.informe.setdefault("historial", [])
        self.informe.setdefault("tiempos_s", {})

    def _soltar_comfy(self):
        """Vacia la memoria de ComfyUI, si esta abierto."""
        if self.comfy.alive():
            self.comfy.free_memory()

    def usar_comfy(self):
        """Deja ComfyUI listo para generar."""
        self.cerebro.lm.liberar()                      # memoria unificada: o LLM o ComfyUI
        self.comfy.ensure_running()

    def anotar(self, etapa: str, **datos):
        """Anade una etapa al historial de informe.json."""
        self.informe["historial"].append({"hora": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", "etapa": etapa, **datos})
        guardar_json(self.salida / "informe.json", self.informe)

    # archivos de estado
    @property
    def escena(self) -> dict:
        """Descripcion completa de la escena, leida de trabajo/escena.json."""
        return leer_json(self.tmp / "escena.json")

    def guardar(self, e: dict):
        """Escribe trabajo/escena.json."""
        guardar_json(self.tmp / "escena.json", e)

    @property
    def referencia(self) -> Path:
        """La foto con la que trabajan todas las etapas."""
        return self.tmp / "referencia.png"

    def img(self) -> np.ndarray:
        """La foto como matriz (alto, ancho, 3)."""
        return np.asarray(Image.open(self.referencia).convert("RGB"))


# ============================================================ etapas
def preparar(c: Ctx) -> dict:
    """Reune la entrada. Con solo texto, FLUX.2 genera la imagen de referencia."""
    imgs = sorted(p for p in c.entrada.glob("*") if p.suffix.lower() in IMG_EXT)
    imgs.sort(key=lambda p: not p.stem.lower().startswith("referencia"))
    origen = "imagen"
    if not imgs:
        textos = [p for p in sorted(c.entrada.glob("*.txt")) if p.name != "notas.txt"] or list(c.entrada.glob("notas.txt"))
        if not textos:
            raise SystemExit(f"{c.entrada} no tiene imagenes ni texto")
        import workflows
        desc = textos[0].read_text(encoding="utf-8", errors="ignore").strip()
        r = c.cerebro.preguntar("analista_vision", "Convierte esta descripcion de un escenario en un prompt en ingles para un generador de imagenes: "
                                "foto realista del espacio completo a la altura de los ojos, gran angular moderado, suelo visible (y dos paredes si es un interior), objetos bien "
                                f"separados, luz natural. Maximo 90 palabras.\nDescripcion: {desc}\nResponde: {{\"prompt\": \"...\"}}")
        prompt = (r or {}).get("prompt") or (f"Photorealistic wide outdoor photo at eye level, ground and sky visible, objects clearly separated: {desc}"
                                             if exterior.PALABRAS_EXT.search(desc) else
                                             f"Photorealistic wide interior photo at eye level, floor and two walls visible, objects clearly separated: {desc}")
        c.usar_comfy()
        out = c.comfy.run(workflows.flux_reference(c.cfg, prompt, c.cfg["agente"]["semilla"], f"escenas3d/{c.nombre}_esc"), c.cfg["comfyui"]["timeout_referencia_s"])
        g = c.comfy.collect(out, (".png",))
        if not g:
            raise RuntimeError("FLUX no genero la imagen del escenario")
        gen = c.tmp / "referencia_generada.png"
        shutil.copy2(g[-1], gen)
        imgs, origen = [gen], "texto"
    im = Image.open(imgs[0]).convert("RGB")
    im.thumbnail((1536, 1536))
    im.save(c.referencia)
    guardar_json(c.tmp / "entrada.json", {"origen": origen, "imagenes": [str(p) for p in imgs]})
    c.log(f"  entrada: {len(imgs)} imagen(es), origen {origen}, {im.size[0]}x{im.size[1]}")
    return {"origen": origen, "imagenes": len(imgs)}


def analizar(c: Ctx) -> dict:
    """Que objetos hay (LLM, objetos.json o catalogo) y si es un interior o un exterior."""
    ent = leer_json(c.tmp / "entrada.json")
    vistas = [c.referencia] + [Path(p) for p in ent["imagenes"][1:]]
    r = analisis.analizar(c.cerebro, vistas, c.entrada, c.log, ent["origen"] == "texto")
    _lugar(c, r)
    guardar_json(c.tmp / "analisis.json", r)
    c.log(f"  {len(r['objetos'])} tipos de objeto a buscar (fuente: {r['fuente']})")
    return {"fuente": r["fuente"], "tipos": [o["id"] for o in r["objetos"]] if r["fuente"] != "vocabulario" else len(r["objetos"])}


CONOCIDO = ("tree", "pine", "fir", "spruce", "bush", "shrub", "plant", "flower", "grass", "lawn", "lavender", "hedge", "car", "suv", "truck", "pickup", "vehicle", "van",
            "sedan", "building", "house", "roof", "window", "door", "facade", "wall", "siding", "cladding", "sky", "cloud", "road", "street", "asphalt", "parking", "sidewalk", "curb",
            "path", "walkway", "paver", "stone", "rock", "boulder", "soil", "mulch", "dirt", "ground", "gravel", "sign", "person", "people", "balcony", "hose", "marking", "line", "post",
            "bridge", "deck", "railing", "rail", "fascia", "pier", "girder", "river", "water", "lake", "stream", "mountain", "peak", "hill", "forest")


def _lugar(c: Ctx, r: dict) -> None:
    """Interior o exterior: lo dice el LLM; sin el, el cielo que ve SAM 3. En exteriores se busca un vocabulario propio."""
    if r["lugar"].startswith(("int", "ext")):
        r["exterior"] = r["lugar"].startswith("ext")
    else:
        c.usar_comfy()
        W, H = Image.open(c.referencia).size
        r["exterior"] = exterior.es_exterior(vision.segmentar(c.comfy, c.cfg, c.referencia, [("sky", 1)], c.tmp / "cielo", umbral=.5), H, W)
    if not r["exterior"]:
        return
    extra = []
    for o in r.get("lista_llm", []):                   # del LLM interesa lo que el vocabulario no conoce
        q = o["consulta"].lower().strip()[:40]
        if q and not any(p in f"{q} {o['nombre'].lower()}" for p in CONOCIDO) and len(extra) < 3:
            extra.append({**analisis._entrada(None, o["nombre"], q, o), "max": 4, "clase": "extra", "modelo": None, "ventaja": 0, "ruta": "trellis"})
    r["objetos"] = exterior.vocabulario() + extra
    c.log("  es un exterior" + (f"; ademas busco {', '.join(x['consulta'] for x in extra)}" if extra else ""))


def _medir_exterior(c: Ctx, an: dict) -> dict:
    """Como medir(), para exteriores: terreno, edificios, vegetacion, coches y cielo."""
    masc = c.tmp / "mascaras"
    if masc.exists():
        shutil.rmtree(masc)
    dets = vision.segmentar(c.comfy, c.cfg, c.referencia, [(o["consulta"], o["max"]) for o in an["objetos"]], masc, umbral=.4)
    P = np.load(vision.mapa_puntos(c.comfy, c.cfg, c.referencia, c.tmp / "puntos.npz"))["puntos"]
    c.comfy.free_memory()
    dets = exterior.repartir(dets, an["objetos"])
    img = c.img()
    conocido = c.entrada / "puente.json"                 # las medidas publicadas de un puente real mandan sobre lo que mide una foto
    cfg = {**c.cfg, "params_puente": leer_json(conocido)} if conocido.exists() else c.cfg
    e = exterior.construir(P, vision.focal_px(P), dets, cfg, img, c.log)
    if (c.entrada / "ubicacion.json").exists():          # un lugar real: suelo real de kilometros alrededor, de un modelo de elevacion
        import terreno
        loc = leer_json(c.entrada / "ubicacion.json")
        x = e["exterior"]
        x["dem"] = terreno.construir(e, loc, c.salida / "terreno", c.log)
        # un nivel para un juego, no una imagen: suelo real en todas partes, sin recortes de la foto (fichas, suelo proyectado,
        # fachadas), y lo que queda de la foto se apoya en el suelo real
        suelo = terreno.suelo_en(x["dem"])
        x["juego"], x["fondos"], x["edificios"], x["losas"] = True, [], [], []
        ends = x["dem"].get("extremos_puente_xy")
        if ends and len(ends) == 2 and x.get("puentes"):
            x["puentes"] = [exterior.puente_mapa(x["puentes"][0], cfg.get("params_puente") or {}, ends, suelo)]
            c.log(f"  puente: del mapa, {x['puentes'][0]['conocido']['largo_tablero_m']} m, orillas a {x['puentes'][0]['conocido']['orillas_m']} m")
            A = np.array(x["puentes"][0]["eje"])
            w_ = x["puentes"][0]["ancho"] / 2 * np.array(x["puentes"][0]["hacia_dentro"][0])
            terreno.terraplen(x["dem"], c.salida / "terreno", [(*(A[i, :2] + w_), A[i, 2] - .3) for i in (0, -1)], c.log)
            suelo = terreno.suelo_en(x["dem"])
        for o in e["objetos"]:
            o["pos"][2] = float(suelo(o["pos"][0], o["pos"][1]))
    e["camara"], e["nombre"], e["render"] = geo.matriz_camara_blender(e["marco"]), c.nombre, c.cfg["render"]
    cielo = np.zeros(img.shape[:2], bool)
    for d in dets:
        if d["obj"]["tipo"] == "cielo":
            cielo |= geo.cargar_mascara(d["mascara"])
    Image.fromarray((cielo * 255).astype(np.uint8)).save(c.tmp / "cielo.png")
    e["colores"], e["descripciones"] = dict(e["exterior"]["terreno"]["colores"]), {}
    c.guardar(e)
    x = e["exterior"]
    c.log(f"  {len(e['objetos'])} instancias, {len({o['asset'] for o in e['objetos']})} modelos distintos, {len(x['edificios'])} edificio(s), "
          f"{sum(len(b['huecos']) for b in x['edificios'])} huecos, {len(x['losas'])} losas")
    return {"instancias": len(e["objetos"]), "exterior": True, "altura_camara_m": round(e["marco"]["t"][2], 2), "edificios": len(x["edificios"])}


def medir(c: Ctx) -> dict:
    """SAM 3 + MoGe-2 -> habitacion, camara y cajas a escala real."""
    an = leer_json(c.tmp / "analisis.json")
    c.usar_comfy()
    if an.get("exterior"):
        return _medir_exterior(c, an)
    for f in [c.tmp / "madera_foto.json", *c.tmp.glob("vista*.png")]:
        f.unlink(missing_ok=True)
    masc = c.tmp / "mascaras"
    if masc.exists():
        shutil.rmtree(masc)
    pedir = [(o["consulta"], max(o["max"], 2) + (2 if o["max"] > 1 else 0) if o["ruta"] != "superficie" else o["max"]) for o in an["objetos"]]
    dets = vision.segmentar(c.comfy, c.cfg, c.referencia, pedir, masc, umbral=.35)
    dets = disposicion.filtrar(dets, an["objetos"], an["fuente"] == "vocabulario", c.cfg["vision"]["umbral_deteccion"])
    if an["fuente"] == "vocabulario":
        _concretar(c, dets, an["objetos"])
    P = np.load(vision.mapa_puntos(c.comfy, c.cfg, c.referencia, c.tmp / "puntos.npz"))["puntos"]
    c.comfy.free_memory()
    dets = disposicion.depurar(dets, an["objetos"], an["fuente"] == "vocabulario")
    e = disposicion.construir(P, vision.focal_px(P), dets, c.cfg, c.log)
    tope = c.cfg["objetos"]["max_objetos"]
    e["camara"], e["nombre"], e["render"] = geo.matriz_camara_blender(e["marco"]), c.nombre, c.cfg["render"]
    nt = sorted({o["asset"] for o in e["objetos"] if o["ruta"] in ("trellis", "codigo")},
                key=lambda a: -max(o["area"] for o in e["objetos"] if o["asset"] == a))
    fuera = set(nt[tope:])
    e["objetos"] = [o for o in e["objetos"] if o["asset"] not in fuera]
    img = c.img()
    col = {}
    for t in ("suelo", "pared", "encimera", "techo"):
        ds = [d for d in dets if d["obj"]["tipo"] == t]
        if ds:
            m = np.zeros(img.shape[:2], bool)
            for d in ds:
                m |= geo.cargar_mascara(d["mascara"])
            if t == "pared":                           # la mascara de pared suele incluir lo que tiene delante
                for d in dets:
                    if d["obj"]["tipo"] != "pared":
                        m &= ~geo.cargar_mascara(d["mascara"])
            if m.sum() > 200:
                Image.fromarray((m * 255).astype(np.uint8)).save(c.tmp / f"sup_{t}.png")
                col[t] = mt.color_mascara(img, m)
    e["colores"] = col
    e["descripciones"] = {o["tipo"]: o["descripcion"] for o in an["objetos"] if o["tipo"]}
    c.guardar(e)
    c.log(f"  {len(e['objetos'])} instancias, {len({o['asset'] for o in e['objetos']})} modelos distintos, {len(e['ventanas'])} ventana(s)")
    return {"instancias": len(e["objetos"]), "paredes": e["paredes"], "altura_camara_m": round(e["marco"]["t"][2], 2),
            "objetos": {o["instancia"]: [round(x * 100) for x in o["medidas"]] for o in e["objetos"]}}


def _concretar(c: Ctx, dets: list[dict], objs: list[dict]) -> None:
    """Sin LLM, una "figurilla" puede ser cualquier cosa: se pregunta a SAM 3 por nombres concretos y gana el que mejor casa."""
    for o in objs:
        subs = disposicion.CATALOGO_SUB.get(o["tipo"])
        mias = [d for d in dets if d["etiqueta"] == o["consulta"]]
        if not subs or not mias:
            continue
        m = geo.cargar_mascara(max(mias, key=lambda d: d["puntuacion"])["mascara"])
        mejor = (.5, None)
        for d in vision.segmentar(c.comfy, c.cfg, c.referencia, [(s, 3) for s in subs], c.tmp / "mascaras" / "sub", umbral=.4):
            x = geo.cargar_mascara(d["mascara"])
            dentro = .8 * x.sum() if o["tipo"] == "florero" else .6 * (m | x).sum()   # el jarron es solo una parte del florero
            p = d["puntuacion"]
            if "glass" in d["etiqueta"] and x.any():   # SAM casi empata entre materiales: sin color propio, lo normal es vidrio
                px = c.img()[x].astype(float)
                p += .03 * float(np.median((px.max(1) - px.min(1)) / np.maximum(px.max(1), 1)) < .30)
            if (m & x).sum() > dentro and p > mejor[0]:
                mejor = (p, d["etiqueta"])
        if mejor[1]:
            o["descripcion"] = f"{mejor[1]} with flowers" if o["tipo"] == "florero" else f"small {mejor[1]} {o['consulta']}"
            c.log(f"  {o['id']}: parece {mejor[1]} ({mejor[0]:.2f})")


def maqueta(c: Ctx) -> dict:
    """Caja gris por objeto con la camara igualada: control barato antes de generar nada."""
    blender(c.cfg, S_MONTAR, c.tmp / "escena.json", "cajas", c.tmp, log_nombre=f"maqueta_{c.nombre}")
    comparar.lado_a_lado(c.referencia, c.tmp / "maqueta.png", c.salida / "maqueta_vs_referencia.png", superponer=True)
    return {"archivo": "maqueta_vs_referencia.png"}


def _sin_pintar(e: dict, solo: set[str] | None = None) -> set[str] | None:
    """Al rehacer, los coches vuelven a su modelo comun: si no, se generaria uno por cada color."""
    for o in e["objetos"]:
        if o.get("asset_base"):
            if solo and o["asset"] in solo:
                solo = solo | {o["asset_base"]}
            o["asset"] = o.pop("asset_base")
    return solo


def objetos(c: Ctx, solo: set[str] | None = None) -> dict:
    """Un modelo por tipo (o por instancia si son unicos); los repetidos se instancian."""
    e, img = c.escena, c.img()
    H, W = img.shape[:2]
    solo = _sin_pintar(e, solo)
    grupos: dict[str, list[dict]] = {}
    for o in e["objetos"]:
        grupos.setdefault(o["asset"], []).append(o)
    if not solo:                                       # rehacer la etapa parte de lo medido, no de los ajustes de la vez anterior
        e["luz"] = {"color_ventana": [1, .96, .90]} if e.get("exterior") else {}
        for o in e["objetos"]:
            o.pop("tinte", None)
            o.update(o.setdefault("medido", {k: copy.deepcopy(o[k]) for k in ("pos", "giro", "medidas")}) | {"escala": 1.0})
    dirobj = c.salida / "objetos"
    res, fallidos = {}, []
    # 1) plantillas, planos y telas: segundos
    lote, pend = [], []
    col_armarios = mt.color_comun(img, [o for o in e["objetos"] if o["tipo"] in ARMARIOS])
    if col_armarios:
        e["colores"]["armario"] = col_armarios
    if not solo and not e.get("exterior"):
        _madera_de_foto(c, e, img)
    for a, insts in grupos.items():
        if solo and a not in solo:
            continue
        o = ob.mejor_instancia(insts, W, H)
        if o["ruta"] in ("plantilla", "plano", "tela"):
            lote.append(ob.especificacion(c, o, img, e, dirobj / a, c.bib, e["colores"]))
            lote[-1]["insts"] = a
            lote[-1]["render"] = not e.get("exterior")
        else:
            pend.append((a, insts, o))
    if lote:
        _construir_lote(c, lote)
        for s in lote:
            a, d = s["insts"], Path(s["salida"])
            if (d / f"SM_{a}.glb").exists():
                res[a] = {"glb": str(d / f"SM_{a}.glb"), "fbx": str(d / f"SM_{a}.fbx"), "stats": leer_json(d / "stats.json", {}), "ruta_real": s["plantilla"]}
            else:                                      # plan B automatico: generarlo
                c.log(f"    {a}: la plantilla fallo; plan B TRELLIS")
                pend.append((a, grupos[a], ob.mejor_instancia(grupos[a], W, H)))
        c.log(f"  {len(res)} modelos por plantilla")
    if e.get("exterior"):
        exterior.escalar_instancias(e, {s["insts"]: s["medidas"] for s in lote})
    fuente = (leer_json(c.tmp / "analisis.json", {}) or {}).get("fuente")
    # 2) codigo del LLM (antes de ceder la memoria a ComfyUI)
    tareas = []
    for a, insts, o in pend:
        med = [float(np.median([i["medidas"][k] for i in insts])) for k in range(3)]
        t = {"asset": a, "inst": o, "desc": o.get("descripcion_corregida") or o["descripcion"], "tipo": o["tipo"], "medidas": med,
             "vecinos": [x["mascara"] for x in e["objetos"] if x is not o and x["apoyo"] == "sobre"]}
        if fuente == "llm" and o["tipo"] and o.get("consulta") and o["ruta"] == "trellis" and not o.get("descripcion_corregida"):
            t["desc"] = ob.breve(o["consulta"], o["descripcion"])
        if o.get("clase") == "coche":                  # un solo modelo en plata por tipo de coche; el color se pone luego
            t["prompt"] = PROMPT_COCHE.format(tipo={"coche_suv": "compact SUV", "coche_pickup": "crew cab pickup truck"}.get(a, "four-door sedan car"))
        usr = next((p for p in (c.entrada / "objetos").glob("*") if p.suffix.lower() in IMG_EXT and slug(p.stem) in (a, slug(o["tipo"]))), None)
        if usr:
            t["ref_usuario"] = str(usr)
        if o["ruta"] == "codigo" and c.cerebro.disponible and not usr:
            r = ob.generar_codigo(c, t, dirobj / a, img)
            if r:
                res[a] = r
                continue
            c.log(f"    {a}: plan B TRELLIS")
        tareas.append(t)
    # 3) FLUX.2 + TRELLIS.2
    if tareas:
        c.log(f"  referencias limpias de {len(tareas)} objetos")
        try:
            ob.generar_referencias(c, tareas, Image.open(c.referencia), c.tmp / "referencias")
        except Exception as ex:
            c.log(f"    referencias: {type(ex).__name__}: {str(ex)[:200]}; uso los recortes")
        for n, t in enumerate(tareas, 1):
            c.log(f"  [{n}/{len(tareas)}] generando {t['asset']} en 3D")
            try:
                if not t.get("ref"):
                    t["ref"] = str(ob.recorte(Image.open(c.referencia), t["inst"], c.tmp / "referencias" / f"{t['asset']}_recorte.png", vecinos=t["vecinos"]))
                res[t["asset"]] = ob.generar_trellis(c, t, dirobj / t["asset"]) | {"ruta_real": "trellis", "ref": t["ref"]}
            except Exception as ex:
                c.log(f"    {t['asset']}: {type(ex).__name__}: {str(ex)[:200]}")
                fallidos.append(t["asset"])
        c._soltar_comfy()
    # 4) ultimo recurso: caja con su color, para no dejar hueco ni bloquear
    for a in fallidos:
        o = grupos[a][0]
        esp = {"nombre": a, "salida": str(dirobj / a), "plantilla": "generica", "medidas": o["medidas"], "params": {},
               "materiales": {"cuerpo": {"color": mt.color_mascara(img, geo.cargar_mascara(o["mascara"])), "rug": .6}}}
        _construir_lote(c, [esp])
        res[a] = {"glb": str(dirobj / a / f"SM_{a}.glb"), "fbx": str(dirobj / a / f"SM_{a}.fbx"), "ruta_real": "caja (fallo)", "stats": leer_json(dirobj / a / "stats.json", {})}
    prof = np.load(c.tmp / "puntos.npz")["puntos"][..., 2]
    for a, r in res.items():
        for o in grupos[a]:
            o.update(glb=r["glb"], fbx=r["fbx"], ruta_real=r["ruta_real"], triangulos=r["stats"].get("triangulos"))
        if r["ruta_real"] == "trellis":
            ob.ajustar_instancias(grupos[a], r["glb"], e, prof, c.log)
    if e.get("exterior"):
        _pintar_coches(c, e)
    else:
        _pulir(c, e, img, {a for a, r in res.items() if r["ruta_real"] == "trellis"})
    c.guardar(e)
    return {"modelos": {a: {"ruta": r["ruta_real"], "triangulos": r["stats"].get("triangulos")} for a, r in res.items()}, "fallidos": fallidos}


PROMPT_COCHE = ("Product photo of one single modern {tipo}, the same car model as in the input image if recognizable, complete vehicle fully visible from front bumper "
                "to rear bumper with all its wheels, body painted plain light silver white, dark tinted windows, black tires, no license plate text, no logos, "
                "front three-quarter view from slightly above, centered, plain pure white background, soft even studio lighting, no shadows, nothing else in the image.")


CROMADOS = ("silla", "taburete", "mesa", "nevera", "tostadora")
LATON = re.compile(r"\b(brass|gold\w*|copper|bronze)\b", re.I)


def _pulir(c: Ctx, e: dict, img, nuevos: set[str]) -> None:
    """Lo que TRELLIS no da: vidrio transparente, cromo neutro y lamparas encendidas."""
    lote = []
    for a in sorted(nuevos):
        insts = [o for o in e["objetos"] if o["asset"] == a]
        o, ops = insts[0], []
        desc = (o.get("descripcion_corregida") or o.get("descripcion") or "").lower()
        if o["tipo"] in CROMADOS and not LATON.search(desc):
            ops.append("metal")
        if o["tipo"] == "florero" and re.search(r"\b(glass|crystal|clear|transparent)\b", desc):
            ops.append("jarron")
        if o["tipo"].startswith("lampara"):
            for x in insts:
                x.pop("luz", None)
                l = _encendida(img, x)
                if l:
                    x["luz"] = l
            if any(x.get("luz") for x in insts):
                ops.append("pantalla")
        shutil.rmtree(Path(o["glb"]).parent / "original", ignore_errors=True)   # el modelo acaba de copiarse: ese es el original
        if ops:
            lote.append({"glb": o["glb"], "fbx": o["fbx"], "nombre": a, "ops": ops})
    if not lote:
        return
    try:
        blender(c.cfg, ROOT / "scripts" / "blender" / "pulir.py", guardar_json(c.tmp / "pulir.json", lote), log_nombre=f"pulir_{c.nombre}")
        c.log("  retoques: " + ", ".join(f"{t['nombre']} ({'+'.join(t['ops'])})" for t in lote))
    except BlenderError as ex:
        c.log(f"    retoques: {str(ex)[:200]}; sigo con los modelos como estaban")


def _encendida(img, o: dict) -> dict | None:
    """Una lampara esta encendida si su pantalla es de lo mas claro de la foto."""
    m = geo.erosionar(geo.cargar_mascara(o["mascara"]), 1)
    ys = np.where(m)[0]
    if len(ys) < 60:
        return None
    sup = m.copy()
    if o["tipo"] != "lampara_techo":
        sup[int(np.percentile(ys, 45)):] = False
    p = img[sup].astype(float) / 255
    lum = float(np.percentile(p.mean(1), 70))
    if lum < max(.72, float(np.percentile(img.mean(2) / 255, 88))):
        return None
    c = mt.a_lineal(np.median(p, 0))
    calido = np.array([1, .72, .42])                   # la pantalla sale casi quemada en la foto: se tira hacia bombilla
    return {"z": .3 if o["tipo"] == "lampara_techo" else .74, "color": (.5 * c / c.max() + .5 * calido).round(3).tolist(),
            "vatios": round(30 * float(np.clip(max(o["medidas"][:2]) / .35, .4, 2)), 1)}


def _pintar_coches(c: Ctx, e: dict) -> None:
    """Un GLB por color de carroceria, a partir del modelo en plata."""
    lote, dirobj = {}, c.salida / "objetos"
    for o in e["objetos"]:
        if o.get("clase") != "coche" or not o.get("glb") or o["ruta_real"] != "trellis":
            continue
        base = o.setdefault("asset_base", o["asset"])
        a = f"{base}_{o['pintura']}"
        lote.setdefault(a, {"glb": str(dirobj / base / f"SM_{base}.glb"), "nombre": a, "salida": str(dirobj / a), "color": exterior.PINTURAS[o["pintura"]]})
        o.update(asset=a, glb=str(dirobj / a / f"SM_{a}.glb"), fbx=str(dirobj / a / f"SM_{a}.fbx"))
    if lote:
        blender(c.cfg, ROOT / "scripts" / "blender" / "pintar.py", guardar_json(c.tmp / "pintura.json", list(lote.values())), log_nombre=f"pintura_{c.nombre}")
        c.log(f"  {len(lote)} colores de coche")


def _construir_lote(c: Ctx, lote: list[dict]):
    """Construye varias plantillas en un solo arranque de Blender. Las que fallen se quedan sin GLB."""
    for s in lote:
        for f in Path(s["salida"]).glob("SM_*.glb"):
            f.unlink()                                 # no confundir con un modelo anterior
    try:
        blender(c.cfg, ob.S_CONSTRUIR, guardar_json(c.tmp / "lote.json", {"lote": lote}), log_nombre=f"objetos_{c.nombre}")
    except BlenderError as ex:
        c.log(f"    aviso: {str(ex)[:300]}")


def materiales(c: Ctx) -> dict:
    """Materiales de la arquitectura: suelo, paredes, zocalo, ventana y lo que se ve por ella."""
    e, img = c.escena, c.img()
    if e.get("exterior"):
        return _materiales_exterior(c, e, img)
    _madera_de_foto(c, e, img)
    d = c.salida / "objetos" / "arquitectura" / "texturas"
    col, desc = e["colores"], e.get("descripciones", {})
    M = {"techo": {"color": col.get("techo", [.90, .87, .80]), "rug": .9}, "vidrio": {"color": [1, 1, 1], "rug": .02, "transmision": 1.0}}
    M["pared"] = _de_familia(c, mt.familia_de(desc.get("pared", "").lower().split(" with ")[0], "yeso"), col.get("pared", [.85, .8, .7]), d)
    M["suelo"] = _suelo(c, e, img, desc.get("suelo", ""), col.get("suelo", [.6, .52, .42]), d)
    madera = None
    for v in e["ventanas"]:                            # color del marco: borde de la mascara de la ventana
        cs = mt.colores_dominantes(img, geo.cargar_mascara(v["mascara"]), 4)
        madera = min(cs, key=lambda x: abs(sum(x) / 3 - .38))
    arm = [o for o in e["objetos"] if o["plantilla"] == "armario"]
    if madera is None and arm:
        madera = mt.color_mascara(img, geo.cargar_mascara(arm[0]["mascara"]))
    es_madera = madera is not None and madera[0] > madera[2] + .12
    mw = _de_familia(c, "madera", madera, d) if es_madera else {"color": madera or [.85, .83, .78], "rug": .5}
    M["marco_ventana"], M["zocalo"] = mw, mw
    M["hoja_ventana"] = {"color": [.80, .76, .68], "rug": .45}
    for i, v in enumerate(e["ventanas"]):
        M[f"exterior{i}"] = _vista_ventana(c, img, v, i, d / f"T_exterior{i}.jpg")
    c._soltar_comfy()
    e["materiales_arq"] = M
    c.guardar(e)
    return {k: v.get("origen") or v.get("familia") or "color" for k, v in M.items()}


def _materiales_exterior(c: Ctx, e: dict, img) -> dict:
    """Terreno de Poly Haven al color de la foto; fachada con su propio revestimiento; edificios lejanos con su foto; cielo HDRI."""
    d, x, col = c.salida / "objetos" / "arquitectura" / "texturas", e["exterior"], e["colores"]
    shutil.rmtree(d, ignore_errors=True)
    serie = {"asfalto": [.42, .42, .43], "cesped": [.35, .42, .18], "tierra": [.36, .30, .25], "acera": [.60, .59, .56], "grava": [.5, .48, .45]}
    M = {n: c.bib.familia(n, col.get(n, k), d) for n, k in serie.items()}
    M["vidrio"] = {"color": [.80, .86, .90], "rug": .03, "transmision": 1.0, "ior": 1.6}   # de dia se ve sobre todo el reflejo
    M["interior_ed"] = {"color": [.75, .73, .70], "rug": .9, "emision": .25}
    M["tejado"], M["fondo_ed"] = {"color": [.30, .28, .26], "rug": .8}, {"color": [.5, .5, .5], "rug": .8}
    M["agua"] = {"color": col.get("agua", [.34, .5, .52]), "rug": .3}
    T = x["terreno"]
    foto = c.cfg.get("texturas_foto", True)
    for n, rug in (("agua", .25), ("grava", .95), ("tierra", .95)):   # ondas, cantos sueltos, una orilla: ningun mosaico los repite; la foto si
        f = _suelo_foto(img, T, n, e, d, c.tmp / "cielo.png") if foto and n in T["colores"] else None
        if f:
            if n in M:                              # donde la camara no ve el suelo se queda el mosaico
                M[f"{n}_fuera_foto"] = M[n]
            M[n] = {"color": [1, 1, 1], "tex": {"base": str(f)}, "rug": rug, "uv_camara": True}
    for b in x.get("puentes", []):                 # madera y hormigon CC0 con los colores de la foto
        M["puente_viga"] = c.bib.familia("madera", b["color_viga"], d)
        M["puente_pila"] = c.bib.familia("hormigon", b.get("color_pilas", [.55, .55, .53]), d)
        M["puente_tablero"] = c.bib.familia("tablas", [.50, .48, .45], d)
        M["puente_cartela"] = {"color": b.get("color_cartela", [.30, .15, .08]), "metal": .5, "rug": .7}     # acero corten
    if x.get("dem"):                                  # el suelo lejano: texturas para gran escala, con los colores habituales de cada capa
        M["dem_agua"] = {"color": [.13, .24, .24], "rug": .05, "transmision": .5}     # verde glaciar, no lo que midio la foto
        # texturas CC0 de Poly Haven por capa (nunca recortes de la propia foto: es suelo de kilometros), tenidas con los
        # colores habituales de un valle de las Rocosas, con una repeticion lo bastante grande para no notarse desde el puente
        own, c.bib.propias = c.bib.propias, {}
        try:
            for n, fam, col_, rep in (("grava", "grava", [.40, .38, .34], 4.0), ("hierba", "cesped", [.25, .31, .15], 6.0),
                                      ("bosque", "tierra", [.20, .18, .13], 5.0), ("roca", "roca", [.34, .33, .31], 10.0),
                                      ("lecho", "grava", [.28, .26, .22], 4.0)):          # lecho: el fondo del rio bajo el agua
                M[f"dem_{n}"] = {**c.bib.familia(fam, col_, d), "escala_m": rep, "rug": .95}
        finally:
            c.bib.propias = own
        M["puente_barandilla"] = {"color": [.62, .63, .65], "metal": 1.0, "rug": .35}
    for b in x.get("fondos", []):              # lejos: la propia foto, con luz propia como la vista por una ventana
        if "cresta" in b:                           # sin pixeles de la foto: roca o bosque con el color medido
            M[f"relieve_{b['id']}"] = c.bib.familia("roca", b["color"], d) if b["tipo"] == "montana" else {"color": b["color"], "rug": .95}
            continue
        t = geo.rectificar(img, np.array(b["esquinas"]), e["marco"], e["f"], (1600, max(64, int(1600 * _ratio(b["esquinas"])))), geo.cargar_mascara(b["mascara"]))
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"T_{b['id']}.png"
        Image.fromarray(t).save(f)
        M[f"exterior_{b['id']}"] = {"color": [1, 1, 1], "tex": {"base": str(f)}, "emision": 1.0, "rug": 1, "alfa": True}
    if x["losas"]:
        M["losa"] = c.bib.familia("roca", np.median([l["color"] for l in x["losas"]], 0).tolist(), d)
    hs = [h for b in x["edificios"] for h in b["huecos"]]
    M["marco_ed"] = {"color": [.16, .15, .15], "rug": .5}
    M["porton"] = {"color": next((h["color"] for h in hs if h["tipo"] == "porton"), [.4, .42, .45]), "rug": .5}
    estorbos = np.zeros(img.shape[:2], bool)
    for o in e["objetos"]:
        estorbos |= geo.cargar_mascara(o["mascara"])
    for b in x["edificios"]:
        m = geo.erosionar(geo.cargar_mascara(b["mascara"]), 2) & ~estorbos
        for h in b["huecos"]:
            m &= ~geo.cargar_mascara(h["mascara"])
        for k, y in enumerate(b["volumenes"]):
            if not b["principal"]:
                t = _foto_fachada(img, geo.cargar_mascara(b["mascara"]) & ~estorbos, e, y, (y["u0"], y["u1"], 0.0, max(p[1] for p in y["perfil"])), 1600)
                d.mkdir(parents=True, exist_ok=True)
                f = d / f"T_{b['id']}_{k}.jpg"
                Image.fromarray(mt.rellenar(t, 2)).save(f, quality=92)
                M[f"foto_{b['id']}_{k}"] = {"color": [.6, .6, .6], "tex": {"base": str(f)}, "rug": .7}
                continue
            for i, s in enumerate(y.get("segmentos", [])):
                M[f"fachada_{k}_{i}"] = _revestimiento(c, img, m, e, y, s, d, f"fachada_{k}_{i}")
    ruta = (c.bib.cielo("kloofendal_overcast_puresky") if x.get("nublado") else None) or c.bib.cielo()     # foto gris, cielo gris
    if ruta:
        shutil.copy2(ruta, c.salida / "cielo.hdr")
        x["hdri"] = {"ruta": ruta}
    c._soltar_comfy()
    e["materiales_arq"] = M
    c.guardar(e)
    return {k: v.get("origen") or v.get("familia") or "color" for k, v in M.items()}


def _suelo_foto(img, T: dict, n: str, e: dict, d: Path, png_cielo: Path) -> Path | None:
    """La foto, con lo que no es este suelo (puente, pilas, plantas, otros suelos) relleno con su pixel mas cercano: textura para UV proyectadas desde la camara."""
    X, Y, C = np.array(T["x"]), np.array(T["y"]), np.array(T["clase"])
    k = T["clases"].index(n)
    gx, gy = np.meshgrid((X[:-1] + X[1:]) / 2, (Y[:-1] + Y[1:]) / 2, indexing="ij")
    pts = np.column_stack([gx[C == k], gy[C == k], np.zeros((C == k).sum())])
    if len(pts) < 20:
        return None
    H, W = img.shape[:2]
    uv = geo.proyectar(pts, e["marco"], e["f"], W, H)
    ok = (uv[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    m = np.zeros((H, W), bool)
    m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = True
    m = ndimage.binary_closing(ndimage.binary_dilation(m, iterations=6), iterations=10)
    zona = m & ~(np.asarray(Image.open(png_cielo).convert("L")) > 127) if png_cielo.exists() else m
    sueltos = np.zeros_like(zona)
    for x in e["objetos"]:
        sueltos |= geo.cargar_mascara(x["mascara"])
    if (zona & sueltos).sum() > .25 * zona.sum():
        return None                                   # un parterre: la foto es casi todo plantas, el mosaico queda mejor
    zona &= ~sueltos                                 # lo que esta sobre el suelo no es suelo
    for x in e["exterior"].get("puentes", []):
        zona &= ~geo.cargar_mascara(x["mascara"])
    if zona.sum() < 500:
        return None
    _, (iy, ix) = ndimage.distance_transform_edt(~zona, return_indices=True)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"T_{n}_foto.png"
    Image.fromarray(img[iy, ix]).save(f)
    return f


def _ratio(esquinas) -> float:
    """Alto / ancho de un rectangulo dado por sus esquinas (sup-izq, sup-der, inf-der, inf-izq)."""
    a, b, _, d = np.asarray(esquinas, float)
    return float(np.clip(np.linalg.norm(d - a) / max(np.linalg.norm(b - a), 1e-6), .05, 4))


def _foto_fachada(img, m, e, y, rect, lado_px=1024) -> np.ndarray:
    """Rectangulo (u0, u1, z0, z1) de una fachada, leido de la foto sin perspectiva. RGBA: alfa 0 donde algo la tapa."""
    u0, u1, z0, z1 = rect
    p = (lambda u, z: [u, y["plano"], z]) if y["cara"] == "frente" else (lambda u, z: [y["plano"], u, z])
    k = lado_px / max(u1 - u0, z1 - z0)
    return geo.rectificar(img, np.array([p(u0, z1), p(u1, z1), p(u1, z0), p(u0, z0)]), e["marco"], e["f"],
                          (max(16, int((u1 - u0) * k)), max(16, int((z1 - z0) * k))), m)


def _revestimiento(c: Ctx, img, m, e, y, s, d: Path, nombre: str) -> dict:
    """Trozo limpio de la fachada -> textura repetible con FLUX. Si algo falla, tablas de Poly Haven al mismo color."""
    pf, mejor = np.array(y["perfil"]), None
    for lado in (4.0, 3.0, 2.2, 1.5):
        for u in np.arange(s["u0"], s["u1"] - lado + .01, lado / 4):
            for z in np.arange(max(.4, y["z0"] or 0), np.interp(u + lado / 2, pf[:, 0], pf[:, 1]) - lado - .3, lado / 4):
                t = _foto_fachada(img, m, e, y, (u, u + lado, z, z + lado), 40)
                a = (t[..., 3] > 127).mean()
                raro = np.abs(t[..., :3] / 255 - np.array(s["color"])).mean()   # ventanas o barandillas que no se detectaron
                nota = a ** 6 * lado ** .6 * np.exp(-12 * raro)
                if mejor is None or nota > mejor[0]:
                    mejor = (nota, u, z, lado, a)
    base = c.bib.familia("tablas", s["color"], d)
    if not mejor or mejor[4] < .5:
        return base
    _, u, z, lado, _ = mejor
    try:
        t = _foto_fachada(img, m, e, y, (u, u + lado, z, z + lado))
        tex = _textura_flux(c, mt.rellenar(t), t[..., 3] > 127,
                            "Seamless tileable flat texture scan of this exact building wall cladding, same material, same board direction and width, same colors and "
                            "weathering, sharp high resolution detail, orthographic front view, uniform diffuse lighting, no windows, no doors, no plants, no shadows.", nombre)
        d.mkdir(parents=True, exist_ok=True)
        tex = mt.aplanar(tex)
        crudo = c.tmp / f"{nombre}_tex.png"
        tex.save(crudo)
        f = mt.tenir(crudo, s["color"], d / f"T_{nombre}.jpg")
        c.log(f"    {nombre}: revestimiento sacado de la foto ({lado:.1f} m)")
        return {"color": s["color"], "tex": {"base": str(f)}, "rug": .85, "origen": "foto + FLUX",
                "escala_m": max(lado, 3) * .45}                # FLUX dibuja las tablas mas anchas de lo que son
    except Exception as ex:
        c.log(f"    {nombre}: {type(ex).__name__}: {str(ex)[:150]}; uso {base.get('origen', 'color liso')}")
        return base


def _igualar_cielo(c: Ctx, e: dict, r: dict) -> None:
    """Brillo y tono del cielo visible, aparte de la luz que da."""
    f, g = r["foto"], r["render"]
    m = np.asarray(Image.open(c.tmp / "cielo.png").resize((f.shape[1], f.shape[0]))) > 127
    m &= comparar.leer_ids(c.tmp / "ids.png", (f.shape[1], f.shape[0])) == 0
    if m.sum() < 300:
        return
    q = np.log(np.maximum(mt.a_lineal(f[m]).mean(0), 2e-3) / np.maximum(mt.a_lineal(g[m]).mean(0), 2e-3))
    L = e["luz"]
    L["cielo_visible"] = float(np.clip(L.get("cielo_visible", 1.0) * np.exp(.8 * q.mean()), .05, 20))
    t = np.array(L.get("tono_cielo", [1, 1, 1])) * np.exp(.5 * (q - q.mean()))
    L["tono_cielo"] = np.clip(t, .6, 1.5).tolist()


def _de_familia(c, fam, color, d):
    """Material de una familia de texturas; si no existe, yeso."""
    return c.bib.familia(fam if fam in mt.FAMILIAS else "yeso", color, d)


def _vista_ventana(c: Ctx, img, v, i: int, dst: Path) -> dict:
    """FLUX completa lo que hay fuera a partir de lo que se ve por el cristal. Si falla, la zona clara desenfocada."""
    base = _exterior(img, v, dst)
    f = c.tmp / f"vista{i}.png"
    try:
        if not f.exists():
            import workflows
            x0, y0, x1, y1 = v["bbox"]
            crudo = c.tmp / f"vista{i}_parche.png"
            Image.fromarray(img).crop((x0, y0, x1, y1)).resize((768, int(768 * np.clip((y1 - y0) / max(x1 - x0, 1), .5, 2)) // 16 * 16), Image.LANCZOS).save(crudo)
            c.usar_comfy()
            out = c.comfy.run(workflows.flux_reference(c.cfg, "Photo of only the outdoor scenery that is visible through this window, same place, same season, same light and "
                                                       "colors, trees and garden slightly out of focus, natural contrast, correctly exposed, the camera is outside: no window, "
                                                       "no frame, no glass, no curtains, no indoor objects, no people.",
                                                       c.cfg["agente"]["semilla"], f"escenas3d/{c.nombre}_vista{i}", c.comfy.upload_image(crudo)), c.cfg["comfyui"]["timeout_referencia_s"])
            g = c.comfy.collect(out, (".png",))
            if not g:
                raise RuntimeError("FLUX no devolvio imagen")
            shutil.copy2(g[-1], f)
            c.log(f"  ventana {i + 1}: vista exterior completada con FLUX")
        from PIL import ImageFilter
        Image.open(f).convert("RGB").resize((1024, 1024), Image.LANCZOS).filter(ImageFilter.GaussianBlur(2)).save(dst, quality=93)
    except Exception as ex:
        c.log(f"    vista de la ventana: {type(ex).__name__}: {str(ex)[:150]}; uso la de la foto desenfocada")
    return base


def _exterior(img, v, dst: Path) -> dict:
    """Lo que se ve por el cristal: zona mas luminosa de la ventana, ampliada y desenfocada."""
    from PIL import ImageFilter
    from scipy import ndimage
    m = geo.erosionar(geo.cargar_mascara(v["mascara"]), 6)
    g = img.astype(float).mean(2)
    if m.any():
        m &= g > np.percentile(g[m], 35)
    a = img.copy()
    if m.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
        a = img[iy, ix]
    x0, y0, x1, y1 = v["bbox"]
    s = Image.fromarray(a).crop((x0, y0, x1, y1)).resize((768, 768), Image.LANCZOS).filter(ImageFilter.GaussianBlur(9))
    dst.parent.mkdir(parents=True, exist_ok=True)
    s.save(dst, quality=92)
    return {"color": [1, 1, 1], "tex": {"base": str(dst)}, "emision": 1.0, "rug": 1}


def _textura_flux(c: Ctx, parche: np.ndarray, m: np.ndarray, prompt: str, nombre: str) -> Image.Image:
    """Parche de la foto -> textura repetible con el mismo dibujo y el mismo contraste."""
    import workflows
    crudo = c.tmp / f"{nombre}_parche.png"
    Image.fromarray(parche).save(crudo)
    c.usar_comfy()
    out = c.comfy.run(workflows.flux_reference(c.cfg, prompt, c.cfg["agente"]["semilla"], f"escenas3d/{c.nombre}_{nombre}", c.comfy.upload_image(crudo)), c.cfg["comfyui"]["timeout_referencia_s"])
    g = c.comfy.collect(out, (".png",))
    if not g:
        raise RuntimeError("FLUX no devolvio imagen")
    return mt.hacer_mosaico(mt.igualar_contraste(Image.open(g[-1]), parche, m))


def _madera_de_foto(c: Ctx, e: dict, img) -> None:
    """Veta de los muebles de la foto, compartida por todos. Si algo falla, queda la madera de Poly Haven."""
    f = c.tmp / "madera_foto.json"
    if not f.exists():
        arm = [o for o in e["objetos"] if o["plantilla"] == "armario" and mt.familia_de(o.get("descripcion", ""), "madera") == "madera"]
        if not arm:
            return
        mejor = None
        for o, alto in ((o, z) for o in arm for z in (.35, .5, .65)):   # la puerta mejor vista: de frente, cerca, sin nada delante
            w, d, h = o["medidas"]
            hoja = w / max(1, round(w / .42))
            lado = min(hoja, h) * .7
            co, si = np.cos(o["giro"]), np.sin(o["giro"])
            ux, fr, up = np.array([co, si, 0]), np.array([si, -co, 0]), np.array([0, 0, lado / 2])
            p = np.array(o["pos"]) + fr * d / 2 + ux * (hoja - w) / 2 + np.array([0, 0, h * alto])
            esq = np.array([p - ux * lado / 2 + up, p + ux * lado / 2 + up, p + ux * lado / 2 - up, p - ux * lado / 2 - up])
            uv = geo.proyectar(esq, {k: np.array(v) for k, v in e["marco"].items()}, e["f"], img.shape[1], img.shape[0])
            x, y = uv[:, 0], uv[:, 1]
            px = abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2
            m = geo.cargar_mascara(o["mascara"])
            t = geo.rectificar(img, esq, e["marco"], e["f"], (1024, 1024), m)
            nota = px * float((t[..., 3] > 127).mean()) ** 8 * (.15 + t[..., :3].mean() / 255)
            if mejor is None or nota > mejor[0]:
                mejor = (nota, t, lado)
        _, t, lado = mejor
        try:
            t[..., :3] = mt.rellenar(t)                 # lo tapado se rellena con la madera de al lado
            tex = _textura_flux(c, t[..., :3], t[..., 3] > 127,
                                "Seamless tileable flat texture scan of this exact wood veneer, same wood species, same color and same visible grain, "
                                "grain running vertically, one continuous wood surface, uniform diffuse lighting, no doors, no handles, no joints, no shadows.", "madera")
            tex.transpose(Image.ROTATE_90).save(c.tmp / "madera_foto.png")   # la biblioteca guarda la veta en horizontal
            guardar_json(f, {"base": str(c.tmp / "madera_foto.png"), "escala_m": max(lado, .35)})
            c.log("  materiales: veta de la madera sacada de la foto")
        except Exception as ex:
            c.log(f"    madera: {type(ex).__name__}: {str(ex)[:150]}; uso Poly Haven")
            return
    c.bib.propias["madera"] = leer_json(f)


def _suelo(c: Ctx, e, img, desc, color, d: Path) -> dict:
    """Con patron propio: parche del suelo rectificado -> FLUX lo convierte en textura. Si no, Poly Haven."""
    fam = mt.familia_de(desc, "vinilo")
    if fam in ("madera_suelo", "madera", "hormigon", "alfombra"):
        return c.bib.familia("madera_suelo" if fam == "madera" else fam, color, d)
    base = c.bib.familia(fam, color, d)
    try:
        m = geo.cargar_mascara(c.tmp / "sup_suelo.png")
        P = np.load(c.tmp / "puntos.npz")["puntos"]
        Q = geo.a_habitacion(P, {k: np.array(v) for k, v in e["marco"].items()})
        mejor = _parche_suelo(Q, m)
        if not mejor:
            return base
        x, y, lado = mejor
        esq = np.array([[x, y + lado, 0], [x + lado, y + lado, 0], [x + lado, y, 0], [x, y, 0]])
        t = geo.rectificar(img, esq, e["marco"], e["f"], (1024, 1024), m)
        pr = (f"Seamless tileable top-down texture scan of this exact floor: {ob.sin_colores(desc) if desc else 'vinyl floor'}, same repeating pattern, same tile size "
              "and colors, perfectly flat orthographic view, sharp, uniform diffuse lighting, no shadows, no objects, no perspective.")
        d.mkdir(parents=True, exist_ok=True)
        tex = d / "T_suelo_generado.png"
        mt.aplanar(_textura_flux(c, mt.rellenar_repitiendo(t), t[..., 3] > 127, pr, "suelo")).save(tex)
        c._soltar_comfy()
        final = d / "T_suelo_BaseColor.jpg"
        final.unlink(missing_ok=True)
        mt.tenir(tex, color, final)
        return {**base, "color": color, "tex": {"base": str(final)}, "escala_m": lado * (1 - .18), "rug": .55, "origen": "foto + FLUX"}
    except Exception as ex:
        c.log(f"    suelo: {type(ex).__name__}: {str(ex)[:150]}; uso {base.get('origen', 'color liso')}")
        return base


def _parche_suelo(Q, m) -> tuple[float, float, float] | None:
    """Cuadrado mas grande del suelo (en planta) que se ve sin objetos encima."""
    p = Q[m & np.isfinite(Q).all(2)]
    if len(p) < 500:
        return None
    r = .04
    lo = p[:, :2].min(0)
    g = np.floor((p[:, :2] - lo) / r).astype(int)
    M = np.zeros(g.max(0) + 1, bool)
    M[g[:, 0], g[:, 1]] = True
    from scipy import ndimage
    M = ndimage.binary_closing(np.pad(M, 2))[2:-2, 2:-2]
    D = np.zeros(M.shape, int)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                D[i, j] = 1 + (min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1]) if i and j else 0)
    i, j = np.unravel_index(D.argmax(), D.shape)
    n = D[i, j]
    if n * r < .3:
        return None
    return float(lo[0] + (i - n + 1) * r), float(lo[1] + (j - n + 1) * r), float(n * r)


def ensamblar(c: Ctx) -> dict:
    """Monta la escena e iguala luz y colores con la foto (bucle medido, sin LLM)."""
    e = c.escena
    e.setdefault("luz", {})
    medidas = []
    for n in range(PASADAS_COLOR):
        c.guardar(e)
        blender(c.cfg, S_MONTAR, c.tmp / "escena.json", "render", c.tmp, log_nombre=f"montar_{c.nombre}")
        r = comparar.medir(c.referencia, c.tmp / "control.png", c.tmp / "ids.png", leer_json(c.tmp / "ids.json"), e)
        medidas.append(r["error_color"])
        c.log(f"  igualar luz y color, pasada {n + 1}: error {r['error_color']:.3f}")
        if e.get("exterior"):
            _igualar_cielo(c, e, r)
        if n == PASADAS_COLOR - 1 or (n > 2 and medidas[-2] - medidas[-1] < .002):
            break
        if n == 0:
            try:
                blender(c.cfg, S_MONTAR, c.tmp / "escena.json", "luces", c.tmp, log_nombre=f"luces_{c.nombre}")
                f = comparar.igualar_luces(c, e, r, leer_json(c.tmp / "ids.json"))
                c.log("  reparto de luz: " + ", ".join(f"{k} x{v:.2f}" for k, v in f.items()))
                continue
            except Exception as ex:
                c.log(f"    reparto de luz: {type(ex).__name__}: {str(ex)[:150]}; sigo con el de serie")
        if not comparar.corregir(c, e, r, primera=n <= 1):
            break
    e["metricas"] = {"error_color": medidas, "solape": r["solape"]}
    c.guardar(e)
    comparar.lado_a_lado(c.referencia, c.tmp / "control.png", c.tmp / "control_vs_referencia.png")
    return {"error_color": medidas, "solape_medio": r["solape_medio"]}


def _lista_estructuras(e: dict) -> str:
    """Lo que la escena tiene ademas de los objetos sueltos, para que el revisor no lo de por ausente."""
    x = e.get("exterior")
    if not x:
        return ""
    T = x["terreno"]
    tengo = sorted({T["clases"][k] for fila in T["clase"] for k in fila if k >= 0})
    partes = [f"terreno ({', '.join(tengo)})"] if tengo else []
    partes += [f"{len(x['edificios'])} edificio(s)"] if x.get("edificios") else []
    partes += [f"{len(x['puentes'])} puente(s) con tablero, viga, barandilla y pilas"] if x.get("puentes") else []
    lejos = sorted({b["tipo"] for b in x.get("fondos", []) if "cresta" not in b})
    partes += [f"a lo lejos {', '.join(lejos)} como fichas planas con la foto"] if lejos else []
    cresta = sorted({b["tipo"] for b in x.get("fondos", []) if "cresta" in b})
    partes += [f"a lo lejos {', '.join(cresta)} como relieve 3D sencillo"] if cresta else []
    return f"Tambien construido, no editable aqui: {'; '.join(partes)}.\n" if partes else ""


def revisar(c: Ctx, ronda: int) -> dict:
    """El LLM compara render y foto. Sin LLM, reglas: solape de silueta por objeto."""
    e, limite = c.escena, c.cfg["agente"]["max_rondas_revision"]
    lista = ", ".join(f"{o['instancia']}: {o['tipo']}" for o in e["objetos"])
    r = c.cerebro.preguntar("revisor", PROMPT_REVISOR.format(lista=lista, estructura=_lista_estructuras(e)), [c.referencia, c.tmp / "control.png"])
    sig, hechas = "exportar", []
    if r and ronda < limite:
        por = {o["instancia"]: o for o in e["objetos"]}
        regenerar = set()
        solape = (e.get("metricas") or {}).get("solape", {})
        for x in (r.get("correcciones") or [])[:6]:
            o = por.get(str(x.get("instancia")))
            if not o:
                continue
            s = solape.get(o["instancia"], 0)
            if x.get("accion") == "girar" and o["ruta_real"] == "trellis" and (o.get("ajuste") or 0) < .6:
                try:
                    o["giro"] += float(np.radians(float(x.get("grados") or 0)))
                    hechas.append(f"girar {o['instancia']} {x.get('grados')}")
                except (TypeError, ValueError):
                    pass
            elif x.get("accion") == "regenerar" and o["ruta_real"] in ("trellis", "codigo", "caja (fallo)") and not o.get("regenerado"):
                for k in e["objetos"]:
                    if k["asset"] == o["asset"]:
                        k["descripcion_corregida"], k["regenerado"] = str(x.get("descripcion") or o["descripcion"])[:200], True
                regenerar.add(o["asset"])
                hechas.append(f"regenerar {o['asset']}")
            elif x.get("accion") == "quitar" and o["puntuacion"] < .7 and s < .3:   # SAM la vio con claridad => no se quita
                e["objetos"].remove(o)
                hechas.append(f"quitar {o['instancia']}")
        if hechas:
            c.guardar(e)
            if regenerar:
                objetos(c, regenerar)
            sig = "ensamblar"
    elif not r:
        s = (e.get("metricas") or {}).get("solape", {})
        peso = {o["instancia"]: o["area"] ** .5 for o in e["objetos"]}   # entre 150 cosas, las lejanas cuentan poco
        media = np.average(list(s.values()), weights=[peso.get(k, 1) for k in s]) if s and e.get("exterior") else np.mean(list(s.values()) or [0])
        r = {"puntuacion": round(10 * float(media), 1), "resumen": "revision por reglas (solape de siluetas)",
             "problemas": [f"{k}: solape {v:.2f}" for k, v in s.items() if v < .35]}
    c.log(f"  revision {ronda + 1}: {r.get('puntuacion')}/10, {str(r.get('resumen'))[:120]} -> {hechas or 'sin cambios'}")
    c.informe["puntuacion"] = r.get("puntuacion")
    c.informe["problemas"] = r.get("problemas")
    return {"siguiente": sig, "llm": r, "correcciones": hechas}


def exportar(c: Ctx) -> dict:
    """Render final, .blend, .glb/.fbx, layout.json para Unreal e informe."""
    e = c.escena
    blender(c.cfg, S_MONTAR, c.tmp / "escena.json", "final", c.salida, log_nombre=f"final_{c.nombre}", timeout=3600)
    comparar.lado_a_lado(c.referencia, c.salida / "render_final.png", c.salida / "render_vs_referencia.png")
    shutil.copy2(c.referencia, c.salida / "referencia.png")
    guardar_json(c.salida / "layout.json", layout_unreal(e, c.salida))
    shutil.copy2(ROOT / "scripts" / "unreal_importar.py", c.salida / "importar_en_unreal.py")
    return {"archivos": sorted(p.name for p in c.salida.iterdir() if p.is_file())}


def luces_unreal(e: dict) -> list[dict]:
    """El sol de los exteriores y las lamparas encendidas, en unidades de Unreal (lux y candelas aproximadas)."""
    r = []
    x = e.get("exterior")
    if x:
        r.append({"tipo": "sol", "rotacion": {"pitch": -float(x.get("sol_altura", 48)), "yaw": round(-(float(x.get("sol_azimut", -130)) + 180), 1), "roll": 0.0},
                  "color": (e.get("luz") or {}).get("color_ventana", [1, .96, .9]), "intensidad": 10.0})
    for o in e["objetos"]:
        if o.get("luz"):
            p = o["pos"]
            r.append({"tipo": "lampara", "posicion": [round(p[0] * 100, 1), round(-p[1] * 100, 1), round((p[2] + o["medidas"][2] * o["luz"]["z"]) * 100, 1)],
                      "color": o["luz"]["color"], "intensidad": round(o["luz"]["vatios"] * 8, 1)})
    return r


def layout_unreal(e: dict, raiz: Path) -> dict:
    """Transformaciones en cm y grados para Unreal (Z arriba, mano izquierda: se invierte Y y el giro)."""
    def rel(p):
        return Path(p).relative_to(raiz).as_posix() if p else None
    cam = np.array(e["camara"])
    frente = -cam[:3, 2]
    lado = max(e["W"], e["H"])
    arq = raiz / "objetos" / "arquitectura" / "SM_arquitectura.glb"
    hab = [{"nombre": "arquitectura", "asset": "SM_arquitectura", "tipo": "arquitectura", "fbx": rel(arq.with_suffix(".fbx")), "glb": rel(arq),
            "posicion": [0.0, 0.0, 0.0], "rotacion": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "escala": 1.0}] if arq.exists() else []
    ter = raiz / "objetos" / "terreno" / "SM_terreno.glb"
    if ter.exists():                                   # el suelo del modelo de elevacion: solo si el nivel no tiene Landscape
        hab.append({"nombre": "terreno", "asset": "SM_terreno", "tipo": "terreno", "fbx": rel(ter.with_suffix(".fbx")), "glb": rel(ter),
                     "posicion": [0.0, 0.0, 0.0], "rotacion": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "escala": 1.0})
    wat = raiz / "objetos" / "agua" / "SM_agua.glb"
    if wat.exists():                                   # la superficie del rio: siempre, tambien sobre un Landscape
        hab.append({"nombre": "agua", "asset": "SM_agua", "tipo": "agua", "fbx": rel(wat.with_suffix(".fbx")), "glb": rel(wat),
                     "posicion": [0.0, 0.0, 0.0], "rotacion": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "escala": 1.0})
    dem = (e.get("exterior") or {}).get("dem") or {}
    extra = {}
    if dem:
        t = raiz / "terreno"
        extra["landscape"] = {**dem["unreal"], "heightmap": "terreno/heightmap.png", "mapas_capas": {n: f"terreno/capa_{n}.png" for n in dem["unreal"]["capas"]},
                              "verts": dem["verts"], "fuente": dem["fuente"]}
        if (t / "follaje.json").exists():
            sp = [n for n in leer_json(t / "follaje.json").get("especies", []) if (raiz / f"objetos/conifera_{n}/SM_conifera_{n}.glb").exists()]
            if sp:
                extra["follaje"] = {"archivo": "terreno/follaje.json",
                                    "meshes": [{"asset": f"SM_conifera_{n}", "glb": f"objetos/conifera_{n}/SM_conifera_{n}.glb"} for n in sp]}
    return {"unidades": "cm", "ejes": "Unreal: X=x, Y=-y, Z=z (mano izquierda); yaw en grados", "nombre": e["nombre"],
            "habitacion": {k: round(v * 100 * (-1 if k[0] == "y" else 1), 1) for k, v in e["limites"].items()} | {"techo": e["techo"] * 100},
            "objetos": hab + [{"nombre": o["instancia"], "asset": f"SM_{o['asset']}", "tipo": o["tipo"], "fbx": rel(o.get("fbx")), "glb": rel(o.get("glb")),
                         "posicion": [round(o["pos"][0] * 100, 2), round(-o["pos"][1] * 100, 2), round(o["pos"][2] * 100, 2)],
                         "rotacion": {"pitch": 0.0, "yaw": round(float(-np.degrees(o["giro"])), 2), "roll": 0.0}, "escala": [round(x, 4) for x in o["escala3"]] if o.get("escala3") else round(o.get("escala", 1.0), 4),
                         "medidas_cm": [round(x * 100, 1) for x in o["medidas"]]} for o in e["objetos"]],
            "exterior": bool(e.get("exterior")), "luces": luces_unreal(e), **extra,
            "camara": {"posicion": [round(cam[0, 3] * 100, 2), round(-cam[1, 3] * 100, 2), round(cam[2, 3] * 100, 2)],
                       "rotacion": {"pitch": round(float(np.degrees(np.arcsin(frente[2]))), 2),
                                    "yaw": round(float(np.degrees(np.arctan2(-frente[1], frente[0]))), 2), "roll": 0.0},
                       "fov_horizontal": round(float(2 * np.degrees(np.arctan(e["W"] / 2 / e["f"]))), 2), "aspecto": round(e["W"] / e["H"], 4), "lado_px": lado}}


# ============================================================ grafo
def construir_grafo(c: Ctx, revision: str = "nunca", desde: str | None = None):
    """Grafo de LangGraph con las nueve etapas, desde `desde`, con pausas si revision='pausas'."""
    def nodo(nombre, fn):
        """Envuelve una etapa: la cronometra, la apunta en el informe y guarda el progreso para --continuar."""
        def paso(s: Estado) -> Estado:
            c.log(f"== {nombre}")
            t0 = time.time()
            ronda = s.get("ronda", 0)
            r = fn(c, ronda) if nombre == "revisar" else fn(c)
            seg = round(time.time() - t0, 1)
            c.informe["tiempos_s"][nombre] = round(c.informe["tiempos_s"].get(nombre, 0) + seg, 1) if ronda else seg
            c.anotar(nombre, segundos=seg, **(r or {}))
            guardar_json(c.tmp / "progreso.json", {"hecha": nombre, "siguiente": (r or {}).get("siguiente"), "ronda": ronda})
            s2: Estado = {"ronda": ronda}
            if nombre == "revisar":
                s2["siguiente"], s2["ronda"] = r["siguiente"], ronda + 1
            if revision == "pausas" and nombre in PAUSAS and s2.get("siguiente") != "ensamblar":
                s2["pausado"] = nombre
            return s2
        return paso

    fns = {"preparar": preparar, "analizar": analizar, "medir": medir, "maqueta": maqueta, "objetos": objetos,
           "materiales": materiales, "ensamblar": ensamblar, "revisar": revisar, "exportar": exportar}
    g = StateGraph(Estado)
    for n, f in fns.items():
        g.add_node(n, nodo(n, f))
    g.add_edge(START, desde or "preparar")
    for a, b in zip(ETAPAS, ETAPAS[1:]):
        if a in PAUSAS and a != "revisar":
            g.add_conditional_edges(a, lambda s, b=b: "fin" if s.get("pausado") else b, {"fin": END, b: b})
        elif a == "revisar":
            g.add_conditional_edges(a, lambda s: "fin" if s.get("pausado") else s["siguiente"],
                                    {"fin": END, "ensamblar": "ensamblar", "exportar": "exportar"})
        else:
            g.add_edge(a, b)
    g.add_edge("exportar", END)
    return g.compile()


def procesar(cfg: dict, nombre: str, revision: str, desde: str | None = None, continuar: bool = False) -> dict:
    """Una escena de principio a fin. No lanza errores del pipeline: los deja en el informe que devuelve."""
    c = Ctx(cfg, nombre)
    if continuar:
        p = leer_json(c.tmp / "progreso.json")
        if p:
            i = ETAPAS.index(p["hecha"])
            desde = p.get("siguiente") or (ETAPAS[i + 1] if i + 1 < len(ETAPAS) else "exportar")
    if desde and desde != "preparar" and not (c.tmp / ("escena.json" if ETAPAS.index(desde) > 2 else "entrada.json")).exists():
        c.log(f"  no hay estado previo para empezar en '{desde}'; empiezo desde el principio")
        desde = None
    if not desde:
        c.informe = {"historial": [], "tiempos_s": {}}
    c.log(f"Escenas3D | {nombre} | cerebro: {cfg['llm']['proveedor']} | revision: {revision}" + (f" | desde: {desde}" if desde else ""))
    c.informe.pop("error", None)                       # el de la corrida anterior, si se retoma
    c.informe.update(nombre=nombre, llm=cfg["llm"]["proveedor"], estado="en_curso", texturas_foto=bool(cfg.get("texturas_foto", True)))
    t0, corte = time.time(), None
    try:
        s = construir_grafo(c, revision, desde).invoke({"ronda": 0}, {"recursion_limit": 60})
        if s.get("pausado"):
            c.informe["estado"] = f"pausa_{s['pausado']}"
            c.log(f"== PAUSA tras '{s['pausado']}'. Revisa {c.salida} y sigue con: scripts\\escena.py --escena {nombre} --revision pausas --continuar")
        else:
            c.informe["estado"] = "ok" if not any(h.get("fallidos") for h in c.informe["historial"]) else "con_avisos"
            c.log(f"== {nombre}: {c.informe['estado'].upper()} en {(time.time() - t0) / 60:.1f} min -> {c.salida}")
    except (Exception, SystemExit) as ex:
        c.informe["estado"], c.informe["error"] = "error", f"{type(ex).__name__}: {ex}"
        c.log(f"ERROR en {nombre}: {ex}\n{traceback.format_exc()}")
    except KeyboardInterrupt as ex:                    # Ctrl+C: se corta, pero el PC queda como estaba
        corte = ex
        c.informe["estado"] = "interrumpido"
        c.log(f"== {nombre}: INTERRUMPIDO. Para seguir: scripts\\escena.py --escena {nombre} --continuar")
        from api_procesos import limpiar_comfy
        limpiar_comfy(c.comfy.url, c.log)
    c.informe["total_s"] = round(time.time() - t0, 1)
    c.informe["blender"] = c.blender.resumen
    c.informe["llamadas_llm"] = c.cerebro.llamadas
    guardar_json(c.salida / "informe.json", c.informe)
    c.comfy.free_memory()                              # antes de volver a cargar el LLM: no caben los dos
    c.cerebro.lm.restaurar(cfg["llm"].get("modelo_residente"))
    if corte:
        raise corte
    return c.informe


def pendientes() -> list[str]:
    """Carpetas de 01_entrada con fotos o texto que aun no tienen una escena terminada."""
    r = []
    for d in sorted(p for p in D_IN.glob("*") if p.is_dir()):
        if any(f.suffix.lower() in IMG_EXT | {".txt"} for f in d.iterdir()):
            if (leer_json(D_OUT / d.name / "informe.json", {}) or {}).get("estado") not in ("ok", "con_avisos"):
                r.append(d.name)
    return r


def main() -> int:
    """Linea de comandos. Salida: 0 bien, 1 alguna escena con error, 2 no existe la carpeta, 3 ya hay otra corrida en marcha."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--escena", help="carpeta dentro de 01_entrada")
    ap.add_argument("--llm", help="proveedor de config.yaml (lmstudio, openai, claude...) o 'ninguno'")
    ap.add_argument("--revision", choices=["nunca", "pausas"])
    ap.add_argument("--blender", choices=["auto", "mcp", "headless"], help="ventana abierta con el addon MCP, o sin interfaz")
    ap.add_argument("--desde", choices=ETAPAS)
    ap.add_argument("--continuar", action="store_true")
    ap.add_argument("--sin-texturas-foto", action="store_true", help="nada sale de los pixeles de la foto: materiales CC0 y relieve 3D")
    ap.add_argument("--grafo", action="store_true")
    a = ap.parse_args()
    cfg = cargar_config()
    if a.llm:
        cfg["llm"]["proveedor"] = a.llm
    if a.blender:
        cfg["blender"]["modo"] = a.blender
    rev = a.revision or cfg.get("revision", "nunca")
    if a.sin_texturas_foto:
        cfg["texturas_foto"] = False
    if a.grafo:
        class _C:                                      # el dibujo no necesita servicios
            pass
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs" / "grafo.md").write_text("```mermaid\n" + construir_grafo(_C()).get_graph().draw_mermaid() + "\n```\n", encoding="utf-8")
        print("Guardado docs/grafo.md")
        return 0
    if a.escena and not (D_IN / a.escena).is_dir():
        print(f"No existe {D_IN / a.escena}")
        return 2
    nombres = [a.escena] if a.escena else pendientes()
    if not nombres:
        print("No hay escenas pendientes en 01_entrada. Crea una carpeta con una imagen (o un .txt) dentro.")
        return 0
    turno = Turno()
    if not turno.tomar():
        print("Ya hay otra escena en marcha. Espera a que termine (incluida la recarga de LM Studio).")
        return 3
    malos = 0
    for n in nombres:
        malos += procesar(cfg, n, rev, a.desde, a.continuar)["estado"] == "error"
    return 1 if malos else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
