"""Etapa 1: que hay en la escena. Autoridad, de mayor a menor:
  objetos.json del usuario > LLM con vision > vocabulario del catalogo detectado con SAM 3 (modo sin LLM).
El catalogo manda en ruta y plantilla para los tipos que conoce."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml

from comun import leer_json, slug

CATALOGO: dict = yaml.safe_load((Path(__file__).parent / "catalogo.yaml").read_text(encoding="utf-8"))
ARQUITECTURA = ("suelo", "pared", "ventana")
POR_SEGMENTACION = ("superficie", "ventana", "tela")     # el numero de instancias lo da la segmentacion

PROMPT = """Analiza este escenario para reconstruirlo en 3D. Lista TODOS los objetos y elementos de arquitectura visibles,
incluidos los pequenos. Cada tipo distinto va UNA sola vez, con su numero de instancias iguales.
Un jarron con flores es un solo objeto. Separa muebles altos (upper cabinet) y bajos (base cabinet).
{notas}
Formato:
{{"descripcion": "una frase", "ambiente": "iluminacion y estilo en una frase en ingles", "lugar": "interior | exterior",
 "objetos": [{{"nombre": "nombre corto en espanol",
   "consulta": "sustantivo en ingles para un detector, 1 a 3 palabras",
   "ruta": "modelar_blender (superficie dura simple) | generar_trellis (organico o detallado) | arquitectura",
   "instancias": 1, "medidas_cm": [ancho, fondo, alto],
   "apoyo": "suelo | pared | techo | encima de <nombre>",
   "descripcion": "forma, color y material en ingles, maximo 20 palabras"}}]}}"""


def tipo_de(texto: str) -> str | None:
    """Tipo del catalogo que nombra un texto (gana la palabra mas larga), o None si no conoce ninguno."""
    t = " " + texto.lower().replace("_", " ") + " "
    mejor, largo = None, 0
    for tipo, c in CATALOGO.items():
        if any(e in t for e in c.get("excluye", [])):
            continue
        for p in c["palabras"]:
            if p in t and len(p) > largo:
                mejor, largo = tipo, len(p)
    return mejor


def _entrada(tipo: str | None, nombre: str, consulta: str, o: dict) -> dict:
    """Ficha completa de un tipo de objeto: lo que dice el LLM o el usuario, corregido y completado con el catalogo."""
    c = CATALOGO.get(tipo, {})
    try:
        med = [max(0.2, float(x)) for x in o["medidas_cm"]][:3]
        if len(med) != 3:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        med = list(c.get("medidas", [40, 40, 40]))
    if c:                                   # el catalogo acota las medidas disparatadas del LLM
        med = [min(max(m, 0.5 * r), 2.0 * r) for m, r in zip(med, c["medidas"])]
    ruta = c.get("ruta") or ("trellis" if "trellis" in str(o.get("ruta")) else "codigo")
    apoyo = c.get("apoyo")
    if not apoyo:
        a = str(o.get("apoyo", "suelo")).lower()
        apoyo = "sobre" if "encima" in a else next((x for x in ("pared", "techo") if x in a), "suelo")
    try:
        n = max(1, int(o.get("instancias", 1)))
    except (TypeError, ValueError):
        n = 1
    return {"id": slug(nombre), "nombre": nombre, "tipo": tipo, "consulta": consulta, "max": n,
            "ruta": ruta, "plantilla": c.get("plantilla"), "apoyo": apoyo, "adosado": c.get("adosado", False),
            "unico": c.get("unico", False), "mira_a": c.get("mira_a"), "medidas_cm": med,
            "descripcion": str(o.get("descripcion") or o.get("material") or consulta)}


def normalizar(objetos: list[dict]) -> list[dict]:
    """Pasa la lista del LLM/usuario por el catalogo y fusiona tipos repetidos."""
    res: dict[str, dict] = {}
    for o in objetos:
        if not isinstance(o, dict):
            continue
        consulta = str(o.get("consulta") or o.get("nombre") or "").strip().lower()[:40]
        nombre = str(o.get("nombre") or consulta).strip()
        if not consulta:
            continue
        tipo = tipo_de(consulta) or tipo_de(nombre)
        e = _entrada(tipo, nombre, consulta, o)
        clave = consulta
        if tipo:
            c = CATALOGO[tipo]
            if e["unico"] or c["ruta"] in POR_SEGMENTACION:
                e["max"], e["consulta"] = c["max"], c["consulta"]
            if e["unico"] or c["ruta"] in POR_SEGMENTACION + ("plantilla",) or tipo == "florero":
                clave = tipo
                if c["ruta"] != "trellis":
                    e["consulta"] = c["consulta"]
            if tipo == "florero":           # jarron y ramo suelen venir por separado: son una pieza
                e["consulta"] = c["consulta"]
        if clave in res:
            res[clave]["max"] = max(res[clave]["max"], e["max"])
        else:
            res[clave] = e
    usados: dict[str, int] = {}
    for e in res.values():
        base = e["id"]
        usados[base] = usados.get(base, 0) + 1
        if usados[base] > 1:
            e["id"] = f"{base}_{usados[base]}"
    return list(res.values())


def mencionados(texto: str) -> set[str]:
    """Tipos del catalogo que nombra el texto del usuario. La palabra mas larga se lleva lo suyo: 'lampara de mesa' no es una mesa."""
    t = " " + "".join(ch for ch in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(ch) != "Mn") + " "
    res = set()
    for p, tipo in sorted(((p, tipo) for tipo, c in CATALOGO.items() for p in c["palabras"]), key=lambda x: -len(x[0])):
        t, n = re.subn(rf"\b{re.escape(p)}(?:e?s)?\b", "#", t)
        if n:
            res.add(tipo)
    return res


def vocabulario() -> list[dict]:
    """Sin LLM: probar todo el catalogo; la segmentacion descarta lo que no esta."""
    return [_entrada(t, t, c["consulta"], {"descripcion": c["consulta"] + (", any exposed metal frame is polished neutral silver chrome" if t in ("silla", "taburete") else "")}) | {"max": c["max"]} for t, c in CATALOGO.items()]


def analizar(cerebro, imagenes: list[Path], carpeta: Path, log, solo_texto: bool = False) -> dict:
    """Inventario de la escena: lista de tipos de objeto que buscar, de donde sale (`fuente`) y si el lugar es interior o exterior."""
    p = carpeta / "notas.txt"
    notas = p.read_text(encoding="utf-8", errors="ignore").strip() if p.exists() else ""
    manual = leer_json(carpeta / "objetos.json")
    r = None
    if manual:
        log("  objetos: lista manual (objetos.json)")
        r, fuente = (manual if isinstance(manual, dict) else {"objetos": manual}), "manual"
    else:
        r = cerebro.preguntar("analista_vision", PROMPT.format(notas=f"Notas del usuario: {notas}" if notas else ""),
                              imagenes[:4])
        fuente = "llm"
    objetos = normalizar((r or {}).get("objetos") or [])
    if len(objetos) < 2:
        log("  objetos: sin lista del LLM; uso el vocabulario del catalogo")
        objetos, fuente = vocabulario(), "vocabulario"
        texto = " ".join(f.read_text(encoding="utf-8", errors="ignore") for f in sorted(carpeta.glob("*.txt")))
        ms = mencionados(texto)
        suelo = re.search(r"\b(?:suelo|piso) de (\w+)", texto.lower()) or re.search(r"\b(\w+) floor\b", texto.lower())
        redonda = re.search(r"\bmes(?:a|ita)s?\b(?: \w+){0,3} redond|\bround (?:\w+ ){0,3}table", texto.lower())
        for o in objetos:                              # sin foto del usuario, su texto es el inventario
            if redonda and o["plantilla"] == "mesa":
                o["descripcion"] = "round " + o["descripcion"]
            if o["tipo"] == "suelo" and suelo:
                o["descripcion"] = f"{suelo[1]} floor"
            if o["tipo"] == "estanteria" and re.search(r"\blibros?\b|\bbooks?\b", texto.lower()):
                o["descripcion"] += " with books"
            o["mencion"] = 1 if o["tipo"] in ms else -1 if ms and solo_texto else 0
        if ms:
            log("  el texto nombra: " + ", ".join(sorted(ms)))
    hay = {o["tipo"] for o in objetos}
    if fuente == "llm" and hay & {"cocina", "nevera"} and hay & {"armario_alto", "armario_bajo"}:
        for t in {"armario_alto", "armario_bajo"} - hay:   # el LLM suele juntar los altos y los bajos: se buscan ambos y la altura decide
            objetos.append(_entrada(t, t, CATALOGO[t]["consulta"], {}) | {"max": CATALOGO[t]["max"]})
    for t in ARQUITECTURA:
        if t not in hay:
            objetos.append(_entrada(t, t, CATALOGO[t]["consulta"], {}) | {"max": CATALOGO[t]["max"]})
    return {"fuente": fuente, "descripcion": (r or {}).get("descripcion", ""), "ambiente": (r or {}).get("ambiente", ""), "lugar": str((r or {}).get("lugar") or "").lower(),
            "lista_llm": [{k: str(o.get(k) or "") for k in ("nombre", "consulta", "descripcion")} for o in (r or {}).get("objetos") or [] if isinstance(o, dict)] if fuente == "llm" else [],
            "notas": notas, "objetos": objetos}
