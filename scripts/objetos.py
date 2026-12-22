"""Etapas 2 y 4: referencia limpia por objeto y construccion de cada modelo.

Rutas: plantilla (Blender parametrico) | plano/tela (geometria simple + foto rectificada) |
       trellis (FLUX.2 edita el recorte -> TRELLIS.2 -> limpieza en Blender) |
       codigo (el LLM escribe el modelo; si no hay LLM o falla dos veces -> trellis)
Los resultados van a library/objetos/<tipo>_<hash> y se reutilizan entre escenas.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

import geometria as geo
import materiales as mt
from comun import D_LIB, D_LOG, ROOT, BlenderError, blender, guardar_json, leer_json, slug

S_CONSTRUIR = ROOT / "scripts" / "blender" / "construir_objeto.py"
REDONDOS = ("azucarero", "tarro", "taza", "jarra", "maceta", "cuenco", "vaso", "botella")
CON_CONTEXTO = ("florero", "planta")                    # silueta calada: la mascara deja pegotes del fondo
VERSION = 3                                             # subirla invalida la biblioteca

SIMETRIA = {t: "left-right symmetrical with one single flat backrest, " for t in ("silla", "sillon", "taburete")}
SIMETRIA["florero"] = "the vase is intact, smooth and perfectly symmetrical, nothing attached to it, "
PROMPT_REF = ("Product photo of one single {desc}, the complete object fully visible, {extra}reconstruct any hidden or cropped parts, "
              "same design, shape, colors and materials as the input image, {sim}front three-quarter view from slightly above, centered, "
              "plain pure white background, soft even studio lighting, no shadows, nothing else in the image.")

COLORES = re.compile(r"\b(?:light|dark|pale|bright)?[ -]?(?:red|green|blue|yellow|orange|brown|white|black|gr[ae]y|beige|cream|pink|purple|gold(?:en)?|tan|avocado)"
                     r"(?:[ -]colou?red)?\b(?: and (?=\w+ed\b))?", re.I)


def sin_colores(desc: str) -> str:
    """El color lo manda el recorte: si el LLM lo describe mal, FLUX obedeceria al texto y no a la foto."""
    return " ".join(COLORES.sub(" ", desc).split()) or desc


MATERIALES = ("chrome", "steel", "brass", "copper", "iron", "metal", "glass", "terracotta", "marble", "stone", "leather",
              "vinyl", "velvet", "fabric", "linen", "wicker", "rattan", "wooden", "wood", "oak", "walnut", "pine", "plastic", "paper")
METALES = ("chrome", "steel", "brass", "copper", "iron", "metal")
FORMAS = ("upholstered", "padded", "lidded", "round", "square", "oval", "folding", "tubular")


def breve(consulta: str, desc: str) -> str:
    """Que es y de que esta hecho, nada mas: el dibujo, los adornos y el color se copian de la foto, y ahi el LLM se equivoca."""
    ps = re.findall(r"[a-z]+", re.sub(r"\blid\b", "lidded", desc.lower()))
    mats = [m for m in MATERIALES if m in ps and m not in consulta and not (m == "wood" and "wooden" in ps)]
    forma = [f for f in FORMAS if f in ps and f not in consulta]
    return " ".join(forma + [consulta]) + "".join(
        f" {con} {' and '.join(x)}{fin}" for con, x, fin in (("made of", [m for m in mats if m not in METALES][:2], ""),
                                                          ("with", [m for m in mats if m in METALES][:1], " parts")) if x)


PROMPT_HOJA = """La imagen es una hoja con {n} casillas numeradas. En cada casilla, a la IZQUIERDA el recorte de la foto original (puede estar tapado o borroso)
y a la DERECHA la referencia limpia. La referencia debe mostrar UN solo objeto completo, aislado sobre fondo blanco, listo para generar un modelo 3D. Lo que se espera en cada numero:
{lista}
Marca como malas SOLO las que tengan un defecto claro: objeto equivocado, partes cortadas o que faltan, varios objetos, fondo con escena,
piezas inventadas que no existen en el recorte, o un color basico equivocado (verde donde es marron). La foto tiene luz calida y sombras: las diferencias
de tono, brillo, limpieza o punto de vista son normales y NO son defecto. El ajuste describe el objeto correcto, sin hablar de la foto.
Responde: {{"malas": [{{"numero": 1, "problema": "...", "ajuste": "frase corta en ingles para corregir el prompt"}}]}}"""

PROMPT_CODIGO = """Escribe una funcion Python para Blender 5 que modele: {desc}
Firma exacta: def construir(w, d, h):  -> devuelve la lista de objetos de malla creados. Unidades: metros.
Reglas:
- Base centrada en (0,0,0), ancho w en X, frente hacia -Y, fondo d en Y, altura h en Z. Medidas pedidas: w={w:.3f}, d={d:.3f}, h={h:.3f}.
- Solo puedes importar bpy, bmesh, math y mathutils. No uses archivos, red, render ni bpy.ops salvo bpy.ops.mesh.primitive_* y bpy.ops.object.
- Pieza a pieza (cada parte, un objeto), con biseles pequenos y 1500-15000 triangulos en total.
- A cada objeto asignale un material con nombre que describa la pieza, en minusculas (p.ej. cuerpo, metal, vidrio, negro), creado con bpy.data.materials.new.
- Vincula cada objeto a bpy.context.scene.collection.
{error}"""


# ------------------------------------------------------------------ biblioteca
def huella(*partes) -> str:
    """Codigo corto que cambia si cambia algo de lo que se usa para generar el modelo."""
    h = hashlib.sha1(str(VERSION).encode())
    for p in partes:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:10]


def en_biblioteca(clave: str) -> Path | None:
    """Carpeta de un modelo ya generado antes, o None."""
    d = D_LIB / "objetos" / clave
    return d if (d / "stats.json").exists() and list(d.glob("SM_*.glb")) else None


def copiar_asset(clave_dir: Path, destino: Path, nombre: str) -> dict:
    """Copia de la biblioteca a la escena renombrando al nombre del asset."""
    destino.mkdir(parents=True, exist_ok=True)
    viejo = next(clave_dir.glob("SM_*.glb")).stem[3:]
    for f in clave_dir.rglob("*"):
        if f.is_file() and f.suffix != ".json":
            r = f.relative_to(clave_dir)
            d = destino / r.parent / (r.name if r.parent.name == "texturas" else r.name.replace(viejo, nombre))
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d)
    shutil.copy2(clave_dir / "stats.json", destino / "stats.json")
    return {"glb": str(destino / f"SM_{nombre}.glb"), "fbx": str(destino / f"SM_{nombre}.fbx"),
            "stats": leer_json(clave_dir / "stats.json", {})}


# ------------------------------------------------------------------ referencias
def distancia_color(ref: Path, crudo: Path) -> float:
    """Cuanto se aleja el color de la referencia del que tiene el objeto en la foto (cromaticidad y, menos, claridad)."""
    v = []
    for f in (ref, crudo):
        a = np.asarray(Image.open(f).convert("RGB").resize((256, 256), Image.BOX)).astype(float) / 255
        p = a[a.min(-1) < .93]
        if len(p) < 50:
            return 1.0
        v.append(np.append((p.sum(0) / p.sum())[:2] * 3, .35 * p.mean()))
    return float(np.linalg.norm(v[0] - v[1]))


def recorte(img: Image.Image, o: dict, destino: Path, lado=1024, margen=.12, vecinos=()) -> Path:
    """Recorte cuadrado del objeto, con todo lo demas en blanco."""
    m = geo.cargar_mascara(o["mascara"])
    x0, y0, x1, y1 = o["bbox"]
    t = int(max(x1 - x0, y1 - y0) * (1 + 2 * margen))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    a = np.asarray(img.convert("RGB")).copy()
    if o["tipo"] not in CON_CONTEXTO:
        a[~m] = 255
    if o["tipo"] in CON_CONTEXTO and len(vecinos):      # los de al lado no son parte del objeto: se tapan con lo que los rodea
        fuera = np.any([ndimage.binary_dilation(geo.cargar_mascara(v), iterations=4) for v in vecinos], axis=0)
        fuera &= ~ndimage.binary_erosion(m, iterations=2)
        _, (iy, ix) = ndimage.distance_transform_edt(fuera, return_indices=True)
        a = a[iy, ix]
    lienzo = Image.new("RGB", (t, t), "white")
    sub = Image.fromarray(a).crop((x0, y0, x1, y1))
    lienzo.paste(sub, (t // 2 - (cx - x0), t // 2 - (cy - y0)))
    destino.parent.mkdir(parents=True, exist_ok=True)
    lienzo.resize((lado, lado), Image.LANCZOS).save(destino)
    return destino


def mejor_instancia(insts: list[dict], W, H) -> dict:
    """La instancia mas visible: puntuacion x tamano, penalizando las cortadas por el encuadre."""
    def nota(o):
        b = o["bbox"]
        corte = sum((b[0] <= 2, b[1] <= 2, b[2] >= W - 2, b[3] >= H - 2))
        return o["puntuacion"] ** 2 * o["area"] ** .5 * (.6 ** corte)
    return max(insts, key=nota)


def generar_referencias(ctx, tareas: list[dict], img: Image.Image, carpeta: Path) -> None:
    """FLUX.2 edita cada recorte. Reglas + (si hay LLM) una hoja de contactos en una sola consulta."""
    import workflows
    from checks import check_reference
    from comfy_client import Comfy
    cfg = ctx.cfg
    pend = tareas
    for ronda in range(2):
        if not pend:
            return
        ctx.usar_comfy()
        for t in pend:
            crudo = recorte(img, t["inst"], carpeta / f"{t['asset']}_recorte.png", vecinos=t.get("vecinos") or ())
            usuario = t.get("ref_usuario")
            up = ctx.comfy.upload_image(Path(usuario) if usuario else crudo)
            mejor = None
            for k in range(2):
                wf = workflows.flux_reference(cfg, t.get("prompt") or PROMPT_REF.format(desc=sin_colores(t["desc"]), sim=SIMETRIA.get(t["tipo"], ""), extra=t.get("ajuste", "")),
                                              ctx.cfg["agente"]["semilla"] + 10 * ronda + k, f"escenas3d/{t['asset']}_ref", up)
                try:
                    r = ctx.comfy.collect(ctx.comfy.run(wf, cfg["comfyui"]["timeout_referencia_s"]), (".png",))
                except Exception as e:
                    ctx.log(f"    FLUX fallo en {t['asset']}: {str(e)[:150]}")
                    continue
                if not r:
                    continue
                p = Comfy.copy_to(r[-1], carpeta / f"{t['asset']}_ref{ronda}{k}.png")
                prob, _ = check_reference(p)
                if mejor is None or len(prob) < mejor[1]:
                    mejor = (p, len(prob), prob)
                if not prob:
                    break
            if ronda and mejor and t.get("ref") and not usuario and \
                    (d1 := distancia_color(mejor[0], crudo)) > 1.1 * (d0 := distancia_color(Path(t["ref"]), crudo)) + .01:
                ctx.log(f"    {t['asset']}: la version rehecha se aleja mas de la foto ({d1:.2f} > {d0:.2f}); me quedo con la primera")
                continue
            t["ref"], t["ref_problemas"] = (str(mejor[0]), mejor[2]) if mejor else (str(crudo), ["FLUX no disponible: uso el recorte"])
            ctx.log(f"    referencia {t['asset']}: {t['ref_problemas'] or 'ok'}")
        if ronda or not ctx.cerebro.disponible:
            return
        pend = [t for t in tareas if not t.get("prompt")]
        pend = _revisar_hoja(ctx, pend, carpeta) if pend else []


def _revisar_hoja(ctx, tareas, carpeta) -> list[dict]:
    """Ensena al LLM todos los recortes y referencias en una sola imagen. Devuelve las tareas que hay que repetir."""
    n = len(tareas)
    col = min(2, n) if n <= 8 else 3
    L = 320
    hoja = Image.new("RGB", (col * 2 * L, ((n - 1) // col + 1) * L), "white")
    dib = ImageDraw.Draw(hoja)
    for i, t in enumerate(tareas):
        x, y = i % col * 2 * L, i // col * L
        for k, f in enumerate((carpeta / f"{t['asset']}_recorte.png", t["ref"])):
            im = ImageOps.pad(Image.open(f).convert("RGB"), (L, L), color="white")
            hoja.paste(im, (x + k * L, y))
        dib.rectangle((x, y, x + 2 * L - 1, y + L - 1), outline="gray", width=3)
        dib.text((x + 8, y + 4), str(i + 1), fill="red", font_size=36)
    p = carpeta / "hoja_referencias.png"
    hoja.save(p)
    r = ctx.cerebro.preguntar("revisor", PROMPT_HOJA.format(n=n, lista="\n".join(f"{i + 1}: {sin_colores(t['desc'])}" for i, t in enumerate(tareas))), [p], max_tokens=5000, intentos=1)   # si divaga, valen las reglas
    malas = []
    for m in (r or {}).get("malas") or []:
        try:
            t = tareas[int(m["numero"]) - 1]
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        t["ajuste"] = str(m.get("ajuste") or "")[:160].rstrip(". ") + ", "
        ctx.log(f"    el revisor rechaza {t['asset']}: {str(m.get('problema'))[:120]}")
        malas.append(t)
    return malas


# ------------------------------------------------------------------ TRELLIS
def generar_trellis(ctx, t: dict, carpeta: Path) -> dict:
    """Referencia -> malla texturizada, pasada por la limpieza de Blender y guardada en la biblioteca."""
    import workflows
    from checks import check_mesh
    cfg = copy.deepcopy(ctx.cfg)
    alto = max(t["medidas"][2], .02)
    tam = "grande" if max(t["medidas"]) > .7 else "mediano" if max(t["medidas"]) > .25 else "pequeno"
    tri = ctx.cfg["objetos"]["triangulos"][tam]
    cfg["mid_poly"].update(triangulos_objetivo=tri, triangulos_max=int(tri * 1.2), triangulos_min=int(tri * .4))
    cfg["trellis"]["resolucion_forma"] = ctx.cfg["objetos"]["resolucion_forma"]
    cfg["texturas"]["resolucion"] = ctx.cfg["objetos"]["textura"] if tam != "pequeno" else 1024
    if tam == "pequeno":
        cfg["mid_poly"]["remesh_resolucion"] = 512
    clave = f"{slug(t['tipo'] or t['asset'])}_{huella(Path(t['ref']).read_bytes(), tri, cfg['trellis'], cfg['texturas'], cfg['mid_poly']['remesh_resolucion'])}"
    d = en_biblioteca(clave)
    if d:
        ctx.log(f"    {t['asset']}: ya estaba en la biblioteca ({clave})")
        return copiar_asset(d, carpeta, t["asset"]) | {"clave": clave}
    ultimo = "sin intentos"
    for n in range(ctx.cfg["agente"]["max_reintentos_objeto"] + 1):
        ctx.usar_comfy()
        ctx.comfy.free_memory()
        t0 = time.time()
        try:
            up = ctx.comfy.upload_image(Path(t["ref"]))
            wf = workflows.trellis_textured(cfg, up, ctx.cfg["agente"]["semilla"] + 7 * n, f"escenas3d/{t['asset']}")
            g = ctx.comfy.collect(ctx.comfy.run(wf, cfg["comfyui"]["timeout_3d_s"]), (".glb",))
            if not g:
                raise RuntimeError("TRELLIS no devolvio GLB")
        except Exception as e:
            ultimo = str(e)[:200]
            ctx.log(f"    TRELLIS fallo en {t['asset']}: {ultimo}")
            continue
        prob, _ = check_mesh(g[-1], cfg)
        ctx.log(f"    {t['asset']}: TRELLIS {time.time() - t0:.0f} s {prob or ''}")
        if prob and n < ctx.cfg["agente"]["max_reintentos_objeto"]:
            ultimo = "; ".join(prob)
            continue
        lib = D_LIB / "objetos" / clave
        cmd = [ctx.cfg["blender"]["exe"], "-b", "--factory-startup", "-P", str(Path(__file__).parent / "blender" / "limpiar_malla.py"), "--",
               str(g[-1]), str(lib), t["asset"], str(alto * 100), str(int(tri * 1.2)), "1", "1", "35"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=ctx.cfg["blender"]["timeout_s"])
        (D_LOG / f"limpieza_{t['asset']}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        if en_biblioteca(clave):
            shutil.copy2(t["ref"], lib / "referencia.png")
            return copiar_asset(lib, carpeta, t["asset"]) | {"clave": clave}
        ultimo = "la limpieza en Blender no exporto"
    raise RuntimeError(ultimo)


# ------------------------------------------------------------------ plantillas, planos y codigo del LLM
def especificacion(ctx, o: dict, img: np.ndarray, escena: dict, carpeta: Path, bib, extra: dict) -> dict:
    """Especificacion para construir_objeto.py de las rutas plantilla, plano y tela."""
    w, d, h = o["medidas"]
    if o["ruta"] in ("plano", "tela"):
        tex = textura_foto(o, img, escena, carpeta / "texturas")
        mats = {"foto": {"color": [.8, .8, .8], "tex": {"base": str(tex)}, "alfa": True, "rug": .85},
                "canto": {"color": [.8, .78, .72], "rug": .8}, "barra": {"color": [.75, .7, .6], "metal": .6, "rug": .4}}
        if o["ruta"] == "plano" and o["apoyo"] == "pared":   # colgado: se construye tumbado y se levanta al colocar
            return {"nombre": o["asset"], "salida": str(carpeta), "plantilla": "tela", "medidas": [w, .004, h], "params": {}, "materiales": mats}
        return {"nombre": o["asset"], "salida": str(carpeta), "plantilla": o["ruta"], "medidas": [w, d, h],
                "params": {"alfa": True}, "materiales": mats}
    mats, params = mt.para_objeto(o, img, bib, carpeta / "texturas", extra)
    return {"nombre": o["asset"], "salida": str(carpeta), "plantilla": o["plantilla"] or "generica", "medidas": [w, d, h],
            "params": {**params, **(o.get("params") or {})}, "materiales": mats}


def textura_foto(o: dict, img: np.ndarray, e: dict, destino: Path, px_m=1600) -> Path:
    """Lee de la foto la textura de un objeto plano (perspectiva corregida) con alfa de su mascara."""
    w, d, h = o["medidas"]
    c, s = np.cos(o["giro"]), np.sin(o["giro"])
    p = np.array(o["pos"])
    ux = np.array([c, s, 0])
    if o["ruta"] == "tela" or o["apoyo"] == "pared":
        uy, alto, base = np.array([0, 0, 1.0]), h, p
        esq = [base - ux * w / 2 + uy * alto, base + ux * w / 2 + uy * alto, base + ux * w / 2, base - ux * w / 2]
    else:
        uy, alto = np.array([-s, c, 0]), d
        esq = [p - ux * w / 2 + uy * d / 2, p + ux * w / 2 + uy * d / 2, p + ux * w / 2 - uy * d / 2, p - ux * w / 2 - uy * d / 2]
    k = min(px_m, 1600 / max(w, alto))
    tam = (max(64, int(w * k)), max(64, int(alto * k)))
    m = geo.cargar_mascara(o["mascara"])
    t = geo.rectificar(img, np.array(esq), e["marco"], e["f"], tam, m)
    rgb, al = t[..., :3].copy(), t[..., 3] > 110
    if al.any():                                       # lo que no se ve en la foto se rellena con lo visible
        al2 = al
        if o["ruta"] == "tela":
            col_ok = np.where(al.mean(0) > .35)[0]
            if len(col_ok) and (col_ok[0] > 3 or col_ok[-1] < tam[0] - 4) and any((o.get("cortado") or {}).values()):
                a, b = col_ok[0], col_ok[-1]
                idx = np.arange(tam[0])
                per = max(2 * (b - a), 1)
                q = (idx - a) % per
                idx = a + np.where(q > b - a, per - q, q)   # espejo
                rgb, al2 = rgb[:, idx], al[:, idx]
        from scipy import ndimage
        al2 = ndimage.binary_closing(np.pad(al2, 12), iterations=8)[12:-12, 12:-12] | al2
        _, (iy, ix) = ndimage.distance_transform_edt(~ndimage.binary_erosion(al2, iterations=2, border_value=1), return_indices=True)
        rgb = rgb[iy, ix]
        al = al2
    destino.mkdir(parents=True, exist_ok=True)
    f = destino / f"T_{o['asset']}_BaseColor.png"
    Image.fromarray(np.dstack([rgb, (al * 255).astype(np.uint8)])).save(f)
    return f


PERMITIDOS = {"bpy", "bmesh", "math", "mathutils"}
OPERADORES = {"mesh", "object"}                         # de bpy.ops solo se puede llamar a estos dos grupos
VETADOS = {"exec", "eval", "open", "compile", "__import__", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr", "breakpoint"}
VETADOS_ATTR = {"wm", "save_as_mainfile", "open_mainfile", "read_factory_settings", "script", "text", "render", "app", "utils", "handlers",
                "export_scene", "import_scene", "preferences", "libraries", "driver_add", "save", "save_render", "load", "path", "msgbus"}


def validar_codigo(c: str) -> str | None:
    """Motivo de rechazo, o None. El codigo del LLM solo puede crear geometria."""
    try:
        arbol = ast.parse(c)
    except SyntaxError as e:
        return f"error de sintaxis: {e}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "construir" for n in arbol.body):
        return "falta la funcion construir(w, d, h)"
    bien = {id(n.value) for n in ast.walk(arbol) if isinstance(n, ast.Attribute) and n.attr in OPERADORES}
    for n in ast.walk(arbol):
        if isinstance(n, ast.Attribute) and n.attr == "ops" and id(n) not in bien and not (isinstance(n.value, ast.Name) and n.value.id == "bmesh"):
            return "de bpy.ops solo se permite mesh y object"
        if (isinstance(n, ast.Import) and any(a.name.startswith("bpy.") for a in n.names)) or (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("bpy")):
            return "usa 'import bpy', sin importar partes sueltas"
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in PERMITIDOS for a in n.names):
            return "solo se permite importar bpy, bmesh, math y mathutils"
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in PERMITIDOS:
            return "solo se permite importar bpy, bmesh, math y mathutils"
        if isinstance(n, ast.Name) and (n.id in VETADOS or n.id.startswith("__")):
            return f"nombre no permitido: {n.id}"
        if isinstance(n, ast.Attribute) and (n.attr in VETADOS_ATTR or n.attr.startswith("__")):
            return f"atributo no permitido: {n.attr}"
    return None


def generar_codigo(ctx, t: dict, carpeta: Path, img: np.ndarray) -> dict | None:
    """El LLM programa el modelo. None => usar TRELLIS."""
    w, d, h = t["medidas"]
    error = ""
    for n in range(2):
        c = ctx.cerebro.programar(PROMPT_CODIGO.format(desc=t["desc"], w=w, d=d, h=h, error=error))
        if not c:
            return None
        carpeta.mkdir(parents=True, exist_ok=True)
        f = carpeta / f"modelo_{n}.py"
        f.write_text(c, encoding="utf-8")
        motivo = validar_codigo(c)
        if not motivo:
            col = mt.color_mascara(img, geo.cargar_mascara(t["inst"]["mascara"]))
            mats = {"cuerpo": {"color": col, "rug": .5}, "metal": mt.CROMO, "negro": mt.NEGRO}
            esp = {"nombre": t["asset"], "salida": str(carpeta), "codigo": str(f), "medidas": t["medidas"], "materiales": mats}
            try:
                blender(ctx.cfg, S_CONSTRUIR, guardar_json(carpeta / "espec.json", esp), log_nombre=f"codigo_{t['asset']}", timeout=180, aislado=True)
                st = leer_json(carpeta / "stats.json", {})
                if 12 <= st.get("triangulos", 0) <= 200000:
                    ctx.log(f"    {t['asset']}: modelo escrito por el LLM ({st['triangulos']} triangulos)")
                    return {"glb": str(carpeta / f"SM_{t['asset']}.glb"), "fbx": str(carpeta / f"SM_{t['asset']}.fbx"), "stats": st, "ruta_real": "codigo"}
                motivo = f"malla con {st.get('triangulos', 0)} triangulos"
            except BlenderError as e:
                motivo = str(e)[-500:]
        ctx.log(f"    codigo de {t['asset']} rechazado: {motivo[:140]}")
        error = f"Tu intento anterior fallo con: {motivo}\nCorrigelo."
    return None


# ------------------------------------------------------------------ ajuste de pose con la malla real
def es_de_revolucion(pts: np.ndarray) -> bool:
    """Tarros, tazas, botellas...: el mismo radio en todas las direcciones, se llamen como se llamen."""
    c = (pts[:, :2].max(0) + pts[:, :2].min(0)) / 2
    d = pts[:, :2] - c
    r, k = np.hypot(*d.T), ((np.arctan2(d[:, 1], d[:, 0]) / np.pi + 1) * 8).astype(int) % 16
    p = np.array([np.percentile(r[k == i], 97) if (k == i).sum() > 20 else 0 for i in range(16)])
    return bool(p.min() > 0 and p.std() / p.mean() < .05)


def escala_base(insts: list[dict], pts: np.ndarray) -> float:
    """Un modelo de la biblioteca conserva la altura con la que se creo: aqui se lleva a la que toca en esta escena."""
    k = float(np.median([o["medidas"][2] for o in insts]) / max(np.ptp(pts[:, 2]), 1e-3))
    return k if abs(k - 1) > .1 else 1.0


def ajustar_instancias(insts: list[dict], glb: str, escena: dict, prof: np.ndarray, log=print) -> None:
    """Coloca cada instancia: giro, posicion y (si va al suelo) escala comun, por silueta y profundidad."""
    pts = geo.puntos_malla(glb)
    mesas = [o for o in escena["objetos"] if o["plantilla"] == "mesa"]
    esc, k = [], escala_base(insts, pts)
    for o in insts:
        m = geo.cargar_mascara(o["mascara"])
        chico = o["apoyo"] == "sobre"
        radio = max(.03, min(.22, .45 * max(o["medidas"][:2])))
        giros = np.radians(np.arange(0, 360, 30))
        if escena.get("exterior"):                     # a 10-40 m: mas margen, y los coches aparcan alineados con el edificio
            b = max(o["bbox"][2] - o["bbox"][0], o["bbox"][3] - o["bbox"][1])
            coche = o.get("clase") == "coche"
            r = geo.ajustar_pose(pts, m, prof, escena["marco"], escena["f"], o["pos"], k, np.radians([0, 90, 180, 270]) if coche and b < 130 else giros,
                                 radio=1.4 if coche else .4, escalas=(1.0,) if coche else (.93, 1.0, 1.07),
                                 res=int(np.clip(55 * max(m.shape) / b, 160, 420)), tol=.35 if coche else .2)
        else:
            r = geo.ajustar_pose(pts, m, prof, escena["marco"], escena["f"], o["pos"], k, giros, radio=radio,
                                 escalas=(.95, 1.0, 1.05) if not chico else (.92, 1.0, 1.08))
        g = r["giro"]
        cam = escena["marco"]["t"]
        frente = float(np.arctan2(cam[0] - r["x"], -(cam[1] - r["y"])))   # giro con el que su cara (-Y) mira a la camara
        if chico and (o["tipo"] in REDONDOS or es_de_revolucion(pts)):            # la silueta no distingue el giro: que se vea el dibujo, como en la foto
            g = frente
        if o.get("mira_a") and mesas:                  # una silla mira a la mesa si la foto no lo contradice
            t = min(mesas, key=lambda t: np.hypot(t["pos"][0] - o["pos"][0], t["pos"][1] - o["pos"][1]))
            o["hacia_mesa"] = round(float(np.degrees(np.arctan2(t["pos"][1] - r["y"], t["pos"][0] - r["x"]))), 1)
        o["pos"][0], o["pos"][1], o["giro"], o["ajuste"] = r["x"], r["y"], g, r["puntuacion"]
        if escena.get("exterior"):
            pf = np.array(escena["exterior"]["terreno"]["perfil"])
            o["pos"][2] = float(np.interp(r["y"], pf[:, 0], pf[:, 1]))
        esc.append((r["escala"], r["puntuacion"]))
        log(f"    {o['instancia']}: encaje {r['puntuacion']:.2f}, giro {np.degrees(g):.0f}, escala {r['escala']:.2f}")
    e = float(np.average([a for a, _ in esc], weights=[max(b, .05) ** 2 for _, b in esc]))
    for o in insts:                                    # objetos iguales, mismo tamano
        o["escala"] = float(np.clip(e, .75 * k, 1.3 * k))
