"""Water from OpenStreetMap around a real place: river and lake outlines, to carve the elevation model where it is blurred.

Data (c) OpenStreetMap contributors, under the Open Database Licence (ODbL 1.0): https://www.openstreetmap.org/copyright
It is downloaded from the public API (api.openstreetmap.org) once per area and kept in library/osm (not in the repository).
What comes out of it (the river mask, the carved ground) carries that attribution in terrain/SOURCE.md.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from common import D_LIB

API = "https://api.openstreetmap.org/api/0.6"
UA = "Escenas3D/1.0 (scene generator)"
CREDIT = "Water outlines (c) OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)"


def _get(url: str, f: Path, log=print) -> dict:
    """Downloads a JSON answer of the API once; later calls read the copy."""
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        log(f"  osm: {url.split('/api/0.6/')[1][:80]}")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            f.write_bytes(r.read())
    return json.loads(f.read_text(encoding="utf-8"))


def _is_water(t: dict) -> bool:
    """Area tags of open water."""
    return t.get("natural") == "water" or t.get("waterway") == "riverbank" or t.get("landuse") == "reservoir"


def water(lat0: float, lon0: float, half_deg=(.012, .02), folder: Path | None = None, log=print) -> list:
    """Water areas near (lat0, lon0) as rings of (lat, lon): [(ring, is_hole)]. Empty if the API cannot be reached."""
    folder = folder or D_LIB / "osm"
    b = (round(lon0 - half_deg[1], 4), round(lat0 - half_deg[0], 4), round(lon0 + half_deg[1], 4), round(lat0 + half_deg[0], 4))
    try:
        d = _get(f"{API}/map.json?bbox={','.join(map(str, b))}", folder / f"map_{'_'.join(map(str, b))}.json", log)
    except Exception as e:                            # offline or the area is too busy: the model's own water is used
        log(f"  osm: no data ({type(e).__name__}: {str(e)[:120]})")
        return []
    nodes, ways, rels = {}, {}, []
    for e in d["elements"]:
        if e["type"] == "node":
            nodes[e["id"]] = (e["lat"], e["lon"])
        elif e["type"] == "way":
            ways[e["id"]] = e
        elif _is_water(e.get("tags", {})) and e.get("tags", {}).get("type") == "multipolygon":
            rels.append(e["id"])
    rings = []
    for w in ways.values():                           # closed ways tagged as water
        nd = w.get("nodes", [])
        if _is_water(w.get("tags", {})) and len(nd) > 3 and nd[0] == nd[-1] and all(n in nodes for n in nd):
            rings.append(([nodes[n] for n in nd], False))
    for rid in rels:                                  # multipolygons: the whole relation, its pieces joined into rings
        try:
            r = _get(f"{API}/relation/{rid}/full.json", folder / f"relation_{rid}.json", log)
        except Exception as e:
            log(f"  osm: relation {rid} not read ({type(e).__name__})")
            continue
        rn = {e["id"]: (e["lat"], e["lon"]) for e in r["elements"] if e["type"] == "node"}
        rw = {e["id"]: e["nodes"] for e in r["elements"] if e["type"] == "way"}
        rel = next(e for e in r["elements"] if e["type"] == "relation")
        for role in ("outer", "inner"):
            parts = [rw[m["ref"]] for m in rel["members"] if m["type"] == "way" and m["role"] == role and m["ref"] in rw]
            for ring in _join(parts):
                rings.append(([rn[n] for n in ring if n in rn], role == "inner"))
    return rings


def _join(parts: list) -> list:
    """Pieces of way (lists of node ids) joined end to end into closed rings; open leftovers are dropped."""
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
