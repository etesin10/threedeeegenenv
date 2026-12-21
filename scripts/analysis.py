"""Stage 1: what is in the scene. Authority, from highest to lowest:
  the user's objects.json > LLM with vision > catalog vocabulary detected with SAM 3 (no-LLM mode).
The catalog decides route and template for the kinds it knows."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml

from common import read_json, slug
import legacy_names

CATALOG: dict = yaml.safe_load((Path(__file__).parent / "catalog.yaml").read_text(encoding="utf-8"))
ARCHITECTURE = ("floor", "wall", "window")
BY_SEGMENTATION = ("surface", "window", "fabric")     # the number of instances comes from segmentation

PROMPT = """Analyze this scene to rebuild it in 3D. List ALL visible objects and architectural elements,
including small ones. Each distinct kind appears ONCE, with its number of identical instances.
A vase with flowers is a single object. Separate tall cabinets (upper cabinet) from low ones (base cabinet).
{notes}
Format:
{{"description": "one sentence", "ambience": "lighting and style in one sentence", "place": "interior | exterior",
 "objects": [{{"name": "short name",
   "query": "English noun for a detector, 1 to 3 words",
   "route": "model_blender (simple hard surface) | generate_trellis (organic or detailed) | architecture",
   "instances": 1, "size_cm": [width, depth, height],
   "support": "floor | wall | ceiling | on top of <name>",
   "description": "shape, color and material, at most 20 words"}}]}}"""


def kind_of(text: str) -> str | None:
    """Catalog kind named by a text (the longest word wins), or None if it knows none."""
    t = " " + text.lower().replace("_", " ") + " "
    best, length = None, 0
    for kind, c in CATALOG.items():
        if any(e in t for e in c.get("excludes", [])):
            continue
        for p in c["words"]:
            if p in t and len(p) > length:
                best, length = kind, len(p)
    return best


def _input(kind: str | None, name: str, query: str, o: dict) -> dict:
    """Full card of an object kind: what the LLM or the user says, corrected and completed with the catalog."""
    c = CATALOG.get(kind, {})
    try:
        med = [max(0.2, float(x)) for x in o["size_cm"]][:3]
        if len(med) != 3:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        med = list(c.get("size", [40, 40, 40]))
    if c:                                   # the catalog bounds the LLM's absurd sizes
        med = [min(max(m, 0.5 * r), 2.0 * r) for m, r in zip(med, c["size"])]
    route = c.get("route") or ("trellis" if "trellis" in str(o.get("route")) else "code")
    support = c.get("support")
    if not support:
        a = str(o.get("support", "floor")).lower()
        if re.search(r"\bon\b|encima|sobre", a):                 # "on top of <name>" (Spanish answers too)
            support = "on"
        else:
            support = "wall" if re.search("wall|pared", a) else "ceiling" if re.search("ceiling|techo", a) else "floor"
    try:
        n = max(1, int(o.get("instances", 1)))
    except (TypeError, ValueError):
        n = 1
    return {"id": slug(name), "name": name, "kind": kind, "query": query, "max": n,
            "route": route, "template": c.get("template"), "support": support, "against_wall": c.get("against_wall", False),
            "unique": c.get("unique", False), "faces_toward": c.get("faces_toward"), "size_cm": med,
            "description": str(o.get("description") or o.get("material") or query)}


def normalize(objects: list[dict]) -> list[dict]:
    """Runs the LLM/user list through the catalog and merges repeated kinds."""
    res: dict[str, dict] = {}
    for o in objects:
        if not isinstance(o, dict):
            continue
        query = str(o.get("query") or o.get("name") or "").strip().lower()[:40]
        name = str(o.get("name") or query).strip()
        if not query:
            continue
        kind = kind_of(query) or kind_of(name)
        e = _input(kind, name, query, o)
        key = query
        if kind:
            c = CATALOG[kind]
            if e["unique"] or c["route"] in BY_SEGMENTATION:
                e["max"], e["query"] = c["max"], c["query"]
            if e["unique"] or c["route"] in BY_SEGMENTATION + ("template",) or kind == "vase":
                key = kind
                if c["route"] != "trellis":
                    e["query"] = c["query"]
            if kind == "vase":           # vase and bouquet usually come separately: they are one piece
                e["query"] = c["query"]
        if key in res:
            res[key]["max"] = max(res[key]["max"], e["max"])
        else:
            res[key] = e
    used: dict[str, int] = {}
    for e in res.values():
        base = e["id"]
        used[base] = used.get(base, 0) + 1
        if used[base] > 1:
            e["id"] = f"{base}_{used[base]}"
    return list(res.values())


def mentioned(text: str) -> set[str]:
    """Catalog kinds named by the user's text. The longest word takes its part: 'table lamp' is not a table."""
    t = " " + "".join(ch for ch in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(ch) != "Mn") + " "
    res = set()
    for p, kind in sorted(((p, kind) for kind, c in CATALOG.items() for p in c["words"]), key=lambda x: -len(x[0])):
        t, n = re.subn(rf"\b{re.escape(p)}(?:e?s)?\b", "#", t)
        if n:
            res.add(kind)
    return res


def vocabulary() -> list[dict]:
    """Without LLM: try the whole catalog; segmentation discards what is not there."""
    return [_input(t, t, c["query"], {"description": c["query"] + (", any exposed metal frame is polished neutral silver chrome" if t in ("chair", "stool") else "")}) | {"max": c["max"]} for t, c in CATALOG.items()]


def analyze(brain, images: list[Path], folder: Path, log, text_only: bool = False) -> dict:
    """Scene inventory: list of object kinds to look for, where it comes from (`source`) and whether the place is interior or exterior."""
    p = next((folder / n for n in ("notes.txt", "notas.txt") if (folder / n).exists()), None)   # notas.txt: Spanish version
    notes = p.read_text(encoding="utf-8", errors="ignore").strip() if p else ""
    manual = read_json(folder / "objects.json") or read_json(folder / "objetos.json")
    if manual:                                                # old Spanish keys (nombre, consulta...) still work
        manual = [legacy_names.upgrade_config(o) for o in manual] if isinstance(manual, list) else legacy_names.upgrade_config(manual)
    r = None
    if manual:
        log("  objects: manual list (objects.json)")
        r, source = (manual if isinstance(manual, dict) else {"objects": manual}), "manual"
    else:
        r = brain.ask("vision_analyst", PROMPT.format(notes=f"User notes: {notes}" if notes else ""),
                              images[:4])
        source = "llm"
    objects = normalize((r or {}).get("objects") or [])
    if len(objects) < 2:
        log("  objects: no LLM list; using the catalog vocabulary")
        objects, source = vocabulary(), "vocabulary"
        text = " ".join(f.read_text(encoding="utf-8", errors="ignore") for f in sorted(folder.glob("*.txt")))
        ms = mentioned(text)
        floor = re.search(r"\b(?:suelo|piso) de (\w+)", text.lower()) or re.search(r"\b(\w+) floor\b", text.lower())
        round_ = re.search(r"\bmes(?:a|ita)s?\b(?: \w+){0,3} redond|\bround (?:\w+ ){0,3}table", text.lower())
        for o in objects:                              # without a user photo, their text is the inventory
            if round_ and o["template"] == "table":
                o["description"] = "round " + o["description"]
            if o["kind"] == "floor" and floor:
                o["description"] = f"{floor[1]} floor"
            if o["kind"] == "bookshelf" and re.search(r"\blibros?\b|\bbooks?\b", text.lower()):
                o["description"] += " with books"
            o["mention"] = 1 if o["kind"] in ms else -1 if ms and text_only else 0
        if ms:
            log("  the text names: " + ", ".join(sorted(ms)))
    present = {o["kind"] for o in objects}
    if source == "llm" and present & {"stove", "fridge"} and present & {"tall_cabinet", "base_cabinet"}:
        for t in {"tall_cabinet", "base_cabinet"} - present:   # the LLM tends to merge tall and low ones: both are searched and the height decides
            objects.append(_input(t, t, CATALOG[t]["query"], {}) | {"max": CATALOG[t]["max"]})
    for t in ARCHITECTURE:
        if t not in present:
            objects.append(_input(t, t, CATALOG[t]["query"], {}) | {"max": CATALOG[t]["max"]})
    return {"source": source, "description": (r or {}).get("description", ""), "ambience": (r or {}).get("ambience", ""), "place": str((r or {}).get("place") or "").lower(),
            "llm_list": [{k: str(o.get(k) or "") for k in ("name", "query", "description")} for o in (r or {}).get("objects") or [] if isinstance(o, dict)] if source == "llm" else [],
            "notes": notes, "objects": objects}
