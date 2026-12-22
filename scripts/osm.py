"""Agua de OpenStreetMap alrededor de un lugar real: contornos de rios y lagos, para excavar el modelo de elevacion donde se ve borroso.

Datos (c) colaboradores de OpenStreetMap, bajo la Open Database Licence (ODbL 1.0): https://www.openstreetmap.org/copyright
Se descargan de la API publica (api.openstreetmap.org) una vez por zona y se guardan en library/osm (fuera del repositorio).
Lo que sale de ellos (la mascara del rio, el suelo excavado) lleva esa atribucion en terreno/SOURCE.md.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from comun import D_LIB

API = "https://api.openstreetmap.org/api/0.6"
UA = "Escenas3D/1.0 (generador de escenas)"
CREDITO = "Contornos de agua (c) colaboradores de OpenStreetMap, ODbL 1.0 (https://www.openstreetmap.org/copyright)"


def _get(url: str, f: Path, log=print) -> dict:
    """Descarga una respuesta JSON de la API una vez; las siguientes llamadas leen la copia."""
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        log(f"  osm: {url.split('/api/0.6/')[1][:80]}")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            f.write_bytes(r.read())
    return json.loads(f.read_text(encoding="utf-8"))


def _es_agua(t: dict) -> bool:
    """Etiquetas de area de agua abierta."""
    return t.get("natural") == "water" or t.get("waterway") == "riverbank" or t.get("landuse") == "reservoir"


def agua(lat0: float, lon0: float, half_deg=(.012, .02), folder: Path | None = None, log=print) -> list:
    """Zonas de agua cerca de (lat0, lon0) como anillos de (lat, lon): [(anillo, es_hueco)]. Vacio si no se llega a la API."""
    folder = folder or D_LIB / "osm"
    b = (round(lon0 - half_deg[1], 4), round(lat0 - half_deg[0], 4), round(lon0 + half_deg[1], 4), round(lat0 + half_deg[0], 4))
    try:
        d = _get(f"{API}/map.json?bbox={','.join(map(str, b))}", folder / f"map_{'_'.join(map(str, b))}.json", log)
    except Exception as e:                            # sin red o la zona esta saturada: se usa el agua del propio modelo
        log(f"  osm: no data ({type(e).__name__}: {str(e)[:120]})")
        return []
    nodes, ways, rels = {}, {}, []
    for e in d["elements"]:
        if e["type"] == "node":
            nodes[e["id"]] = (e["lat"], e["lon"])
        elif e["type"] == "way":
            ways[e["id"]] = e
        elif _es_agua(e.get("tags", {})) and e.get("tags", {}).get("type") == "multipolygon":
            rels.append(e["id"])
    rings = []
    for w in ways.values():                           # vias cerradas etiquetadas como agua
        nd = w.get("nodes", [])
        if _es_agua(w.get("tags", {})) and len(nd) > 3 and nd[0] == nd[-1] and all(n in nodes for n in nd):
            rings.append(([nodes[n] for n in nd], False))
    for rid in rels:                                  # multipoligonos: la relacion entera, con sus trozos unidos en anillos
        try:
            r = _get(f"{API}/relation/{rid}/full.json", folder / f"relation_{rid}.json", log)
        except Exception as e:
            log(f"  osm: relation {rid} no se pudo leer ({type(e).__name__})")
            continue
        rn = {e["id"]: (e["lat"], e["lon"]) for e in r["elements"] if e["type"] == "node"}
        rw = {e["id"]: e["nodes"] for e in r["elements"] if e["type"] == "way"}
        rel = next(e for e in r["elements"] if e["type"] == "relation")
        for role in ("outer", "inner"):
            parts = [rw[m["ref"]] for m in rel["members"] if m["type"] == "way" and m["role"] == role and m["ref"] in rw]
            for ring in _unir(parts):
                rings.append(([rn[n] for n in ring if n in rn], role == "inner"))
    return rings


def _unir(parts: list) -> list:
    """Trozos de via (listas de ids de nodo) unidos extremo con extremo en anillos cerrados; los restos abiertos se descartan."""
    parts = [list(p) for p in parts if len(p) > 1]
    rings = []
    while parts:
        cur = parts.pop(0)
        changed = True
        while cur[0] != cur[-1] and changed:
            changed = False
            for i, p in enumerate(parts):
                if p[0] == cur[-1]:
                    cur += p[1:]
                elif p[-1] == cur[-1]:
                    cur += p[::-1][1:]
                elif p[-1] == cur[0]:
                    cur = p + cur[1:]
                elif p[0] == cur[0]:
                    cur = p[::-1] + cur[1:]
                else:
                    continue
                parts.pop(i)
                changed = True
                break
        if cur[0] == cur[-1] and len(cur) > 3:
            rings.append(cur)
    return rings
