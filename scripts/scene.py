"""Escenas3D: photo(s) or text of a place -> 3D scene with separate objects, ready for Unreal.

Usage:
  python scene.py                               # every pending folder in 01_input
  python scene.py --scene retro_kitchen         # one scene
  python scene.py --scene X --llm none          # brain: lmstudio | openai | claude | none | another in config.yaml
  python scene.py --scene X --review-mode pauses  # stops at blockout, objects and scene; continue with --resume
  python scene.py --scene X --resume            # picks up where it stopped (or after a cut)
  python scene.py --scene X --from-stage objects  # redoes from a stage
  python scene.py --graph                       # saves docs/graph.md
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

# With a big resident LLM little RAM is left: one thread per core makes numpy fail on import ("OpenBLAS error")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis  # noqa: E402
import compare  # noqa: E402
import common  # noqa: E402
import layout  # noqa: E402
import exterior  # noqa: E402
import geometry as geo  # noqa: E402
import materials as mt  # noqa: E402
import objects as ob  # noqa: E402
import vision  # noqa: E402
from brain import Brain  # noqa: E402
from common import (CABINETS, D_IN, D_OUT, IMG_EXT, ROOT, BlenderError, Logger, RunLock, blender, load_config, save_json,  # noqa: E402
                   read_json, slug)
import legacy_names  # noqa: E402

S_ASSEMBLE = ROOT / "scripts" / "blender" / "assemble_scene.py"
STAGES = ["prepare", "analyze", "measure", "blockout", "objects", "materials", "assemble", "review", "export"]
COLOR_PASSES = 7
PAUSES = ("blockout", "objects", "review")

PROMPT_REVIEWER = """Image 1: the reference photo. Image 2: the render of the reconstructed 3D scene with the same camera.
Scene objects (instance: kind): {listing}
{structure}Compare and point out ONLY clear, fixable defects. Possible actions:
 - "rotate": the object faces another way. Give "degrees" (counterclockwise seen from above).
 - "regenerate": the model looks nothing like the real object. Give an English "description" to generate it better.
 - "remove": that object does not exist in the photo.
Colors and light are already corrected separately. If the result is reasonable, leave the list empty.
Answer: {{"score": 0-10, "summary": "one sentence", "problems": ["..."],
"corrections": [{{"instance": "...", "action": "rotate|regenerate|remove", "degrees": 0, "description": ""}}]}}"""


class State(TypedDict, total=False):
    """The little that travels through the graph: where to go next, the review round and at which stage it paused."""
    next_: str
    review_round: int
    paused: str


class Ctx:
    """Everything the nodes share. The heavy state lives on disk (output/<name>/work)."""

    def __init__(self, cfg: dict, name: str):
        """Opens the work folder, the clients (ComfyUI, LLM, Blender) and the scene report."""
        self.cfg, self.name = cfg, name
        self.log = Logger(name)
        self.entry, self.output = D_IN / name, D_OUT / name
        self.tmp = self.output / "work"
        self.tmp.mkdir(parents=True, exist_ok=True)
        from comfy_client import Comfy
        self.comfy = Comfy(cfg, self.log)
        self.brain = Brain(cfg, self.log, before_use=self._release_comfy, lms_exe=cfg["llm"]["lms_exe"])
        self.bib = mt.Library(cfg, self.log)
        common.SELECTOR = self.blender = common.SelectorBlender(cfg, self.log)
        self.report = read_json(self.output / "report.json", {}) or {}
        self.report.setdefault("history", [])
        self.report.setdefault("times_s", {})

    def _release_comfy(self):
        """Empties ComfyUI's memory, if it is open."""
        if self.comfy.alive():
            self.comfy.free_memory()

    def use_comfy(self):
        """Leaves ComfyUI ready to generate."""
        self.brain.lm.free()                      # unified memory: either LLM or ComfyUI
        self.comfy.ensure_running()

    def annotate(self, stage: str, **data):
        """Adds a stage to the report.json history."""
        self.report["history"].append({"hour": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", "stage": stage, **data})
        save_json(self.output / "report.json", self.report)

    # state files
    @property
    def scene(self) -> dict:
        """Full description of the scene, read from work/scene.json."""
        return read_json(self.tmp / "scene.json")

    def save(self, e: dict):
        """Writes work/scene.json."""
        save_json(self.tmp / "scene.json", e)

    @property
    def reference(self) -> Path:
        """The photo all stages work with."""
        return self.tmp / "reference.png"

    def img(self) -> np.ndarray:
        """The photo as an array (height, width, 3)."""
        return np.asarray(Image.open(self.reference).convert("RGB"))


# ============================================================ stages
def prepare(c: Ctx) -> dict:
    """Gathers the input. With text only, FLUX.2 generates the reference image."""
    imgs = sorted(p for p in c.entry.glob("*") if p.suffix.lower() in IMG_EXT)
    imgs.sort(key=lambda p: not p.stem.lower().startswith(("reference", "referencia")))   # referencia: Spanish version
    origin = "image"
    if not imgs:
        texts = [p for p in sorted(c.entry.glob("*.txt")) if p.name not in ("notes.txt", "notas.txt")] or [*c.entry.glob("notes.txt"), *c.entry.glob("notas.txt")]
        if not texts:
            raise SystemExit(f"{c.entry} has no images or text")
        import workflows
        desc = texts[0].read_text(encoding="utf-8", errors="ignore").strip()
        r = c.brain.ask("vision_analyst", "Turn this description of a place into an English prompt for an image generator: "
                                "realistic photo of the whole space at eye level, moderate wide angle, visible floor (and two walls if it is an interior), objects well "
                                f"separated, natural light. At most 90 words.\nDescription: {desc}\nAnswer: {{\"prompt\": \"...\"}}")
        prompt = (r or {}).get("prompt") or (f"Photorealistic wide outdoor photo at eye level, ground and sky visible, objects clearly separated: {desc}"
                                             if exterior.WORDS_EXT.search(desc) else
                                             f"Photorealistic wide interior photo at eye level, floor and two walls visible, objects clearly separated: {desc}")
        c.use_comfy()
        out = c.comfy.run(workflows.flux_reference(c.cfg, prompt, c.cfg["agent"]["seed"], f"escenas3d/{c.name}_esc"), c.cfg["comfyui"]["reference_timeout_s"])
        g = c.comfy.collect(out, (".png",))
        if not g:
            raise RuntimeError("FLUX did not generate the image of the place")
        gen = c.tmp / "generated_reference.png"
        shutil.copy2(g[-1], gen)
        imgs, origin = [gen], "text"
    im = Image.open(imgs[0]).convert("RGB")
    im.thumbnail((1536, 1536))
    im.save(c.reference)
    save_json(c.tmp / "input.json", {"origin": origin, "images": [str(p) for p in imgs]})
    c.log(f"  input: {len(imgs)} image(s), origin {origin}, {im.size[0]}x{im.size[1]}")
    return {"origin": origin, "images": len(imgs)}


def analyze(c: Ctx) -> dict:
    """Which objects there are (LLM, objects.json or catalog) and whether it is an interior or an exterior."""
    ent = read_json(c.tmp / "input.json")
    views = [c.reference] + [Path(p) for p in ent["images"][1:]]
    r = analysis.analyze(c.brain, views, c.entry, c.log, ent["origin"] == "text")
    _place(c, r)
    save_json(c.tmp / "analysis.json", r)
    c.log(f"  {len(r['objects'])} object kinds to look for (source: {r['source']})")
    return {"source": r["source"], "kinds": [o["id"] for o in r["objects"]] if r["source"] != "vocabulary" else len(r["objects"])}


KNOWN = ("tree", "pine", "fir", "spruce", "bush", "shrub", "plant", "flower", "grass", "lawn", "lavender", "hedge", "car", "suv", "truck", "pickup", "vehicle", "van",
            "sedan", "building", "house", "roof", "window", "door", "facade", "wall", "siding", "cladding", "sky", "cloud", "road", "street", "asphalt", "parking", "sidewalk", "curb",
            "path", "walkway", "paver", "stone", "rock", "boulder", "soil", "mulch", "dirt", "ground", "gravel", "sign", "person", "people", "balcony", "hose", "marking", "line", "post",
            "bridge", "deck", "railing", "rail", "fascia", "pier", "girder", "river", "water", "lake", "stream", "mountain", "peak", "hill", "forest")


def _place(c: Ctx, r: dict) -> None:
    """Interior or exterior: the LLM says; without it, the sky SAM 3 sees. Outdoors its own vocabulary is searched."""
    if r["place"].startswith(("int", "ext")):
        r["exterior"] = r["place"].startswith("ext")
    else:
        c.use_comfy()
        W, H = Image.open(c.reference).size
        r["exterior"] = exterior.is_exterior(vision.segment(c.comfy, c.cfg, c.reference, [("sky", 1)], c.tmp / "sky", threshold=.5), H, W)
    if not r["exterior"]:
        return
    extra = []
    for o in r.get("llm_list", []):                   # from the LLM, what matters is what the vocabulary does not know
        q = o["query"].lower().strip()[:40]
        if q and not any(p in f"{q} {o['name'].lower()}" for p in KNOWN) and len(extra) < 3:
            extra.append({**analysis._input(None, o["name"], q, o), "max": 4, "category": "extra", "model": None, "advantage": 0, "route": "trellis"})
    r["objects"] = exterior.vocabulary() + extra
    c.log("  it is an exterior" + (f"; also looking for {', '.join(x['query'] for x in extra)}" if extra else ""))


def _measure_exterior(c: Ctx, an: dict) -> dict:
    """Like measure(), for exteriors: terrain, buildings, vegetation, cars and sky."""
    masks_ = c.tmp / "masks"
    if masks_.exists():
        shutil.rmtree(masks_)
    dets = vision.segment(c.comfy, c.cfg, c.reference, [(o["query"], o["max"]) for o in an["objects"]], masks_, threshold=.4)
    P = np.load(vision.point_map(c.comfy, c.cfg, c.reference, c.tmp / "points.npz"))["points"]
    c.comfy.free_memory()
    dets = exterior.assign(dets, an["objects"])
    img = c.img()
    known = c.entry / "bridge.json"                 # published dimensions of a real bridge win over what one photo measures
    cfg = {**c.cfg, "bridge_params": read_json(known)} if known.exists() else c.cfg
    e = exterior.build(P, vision.focal_px(P), dets, cfg, img, c.log)
    if (c.entry / "location.json").exists():          # a real place: real ground for kilometres around, from an elevation model
        import terrain
        loc = read_json(c.entry / "location.json")
        x = e["exterior"]
        x["dem"] = terrain.build(e, loc, c.output / "terrain", c.log)
        # a level for a game, not a picture: real ground everywhere, no cut-outs of the photo (cards, projected ground,
        # facades), and what stays from the photo stands on the real ground
        ground = terrain.ground_at(x["dem"])
        x["game"], x["backdrops"], x["buildings"], x["slabs"] = True, [], [], []
        ends = x["dem"].get("bridge_ends_xy")
        if ends and len(ends) == 2 and x.get("bridges"):
            x["bridges"] = [exterior.mapped_bridge(x["bridges"][0], cfg.get("bridge_params") or {}, ends, ground)]
            c.log(f"  bridge: from the map, {x['bridges'][0]['known']['deck_length_m']} m, banks at {x['bridges'][0]['known']['banks_m']} m")
            A = np.array(x["bridges"][0]["axis"])
            w_ = x["bridges"][0]["width"] / 2 * np.array(x["bridges"][0]["inward"][0])
            terrain.embank(x["dem"], c.output / "terrain", [(*(A[i, :2] + w_), A[i, 2] - .3) for i in (0, -1)], c.log)
            ground = terrain.ground_at(x["dem"])
        for o in e["objects"]:
            o["pos"][2] = float(ground(o["pos"][0], o["pos"][1]))
    e["camera"], e["name"], e["render"] = geo.blender_camera_matrix(e["frame"]), c.name, c.cfg["render"]
    sky = np.zeros(img.shape[:2], bool)
    for d in dets:
        if d["obj"]["kind"] == "sky":
            sky |= geo.load_mask(d["mask"])
    Image.fromarray((sky * 255).astype(np.uint8)).save(c.tmp / "sky.png")
    e["colors"], e["descriptions"] = dict(e["exterior"]["terrain"]["colors"]), {}
    c.save(e)
    x = e["exterior"]
    c.log(f"  {len(e['objects'])} instances, {len({o['asset'] for o in e['objects']})} different models, {len(x['buildings'])} building(s), "
          f"{sum(len(b['openings']) for b in x['buildings'])} openings, {len(x['slabs'])} slabs")
    return {"instances": len(e["objects"]), "exterior": True, "camera_height_m": round(e["frame"]["t"][2], 2), "buildings": len(x["buildings"])}


def measure(c: Ctx) -> dict:
    """SAM 3 + MoGe-2 -> room, camera and boxes at real scale."""
    an = read_json(c.tmp / "analysis.json")
    c.use_comfy()
    if an.get("exterior"):
        return _measure_exterior(c, an)
    for f in [c.tmp / "wood_photo.json", *c.tmp.glob("view*.png")]:
        f.unlink(missing_ok=True)
    masks_ = c.tmp / "masks"
    if masks_.exists():
        shutil.rmtree(masks_)
    request = [(o["query"], max(o["max"], 2) + (2 if o["max"] > 1 else 0) if o["route"] != "surface" else o["max"]) for o in an["objects"]]
    dets = vision.segment(c.comfy, c.cfg, c.reference, request, masks_, threshold=.35)
    dets = layout.filter_dets(dets, an["objects"], an["source"] == "vocabulary", c.cfg["vision"]["detection_threshold"])
    if an["source"] == "vocabulary":
        _refine(c, dets, an["objects"])
    P = np.load(vision.point_map(c.comfy, c.cfg, c.reference, c.tmp / "points.npz"))["points"]
    c.comfy.free_memory()
    dets = layout.dedupe(dets, an["objects"], an["source"] == "vocabulary")
    e = layout.build(P, vision.focal_px(P), dets, c.cfg, c.log)
    cap = c.cfg["objects"]["max_objects"]
    e["camera"], e["name"], e["render"] = geo.blender_camera_matrix(e["frame"]), c.name, c.cfg["render"]
    nt = sorted({o["asset"] for o in e["objects"] if o["route"] in ("trellis", "code")},
                key=lambda a: -max(o["area"] for o in e["objects"] if o["asset"] == a))
    outside = set(nt[cap:])
    e["objects"] = [o for o in e["objects"] if o["asset"] not in outside]
    img = c.img()
    col = {}
    for t in ("floor", "wall", "counter", "ceiling"):
        ds = [d for d in dets if d["obj"]["kind"] == t]
        if ds:
            m = np.zeros(img.shape[:2], bool)
            for d in ds:
                m |= geo.load_mask(d["mask"])
            if t == "wall":                           # the wall mask usually includes what is in front of it
                for d in dets:
                    if d["obj"]["kind"] != "wall":
                        m &= ~geo.load_mask(d["mask"])
            if m.sum() > 200:
                Image.fromarray((m * 255).astype(np.uint8)).save(c.tmp / f"surface_{t}.png")
                col[t] = mt.mask_color(img, m)
    e["colors"] = col
    e["descriptions"] = {o["kind"]: o["description"] for o in an["objects"] if o["kind"]}
    c.save(e)
    c.log(f"  {len(e['objects'])} instances, {len({o['asset'] for o in e['objects']})} different models, {len(e['windows'])} window(s)")
    return {"instances": len(e["objects"]), "walls": e["walls"], "camera_height_m": round(e["frame"]["t"][2], 2),
            "objects": {o["instance"]: [round(x * 100) for x in o["size"]] for o in e["objects"]}}


def _refine(c: Ctx, dets: list[dict], objs: list[dict]) -> None:
    """Without LLM, a "figurine" can be anything: SAM 3 is asked about concrete names and the best match wins."""
    for o in objs:
        subs = layout.CATALOG_SUB.get(o["kind"])
        mine = [d for d in dets if d["label"] == o["query"]]
        if not subs or not mine:
            continue
        m = geo.load_mask(max(mine, key=lambda d: d["score"])["mask"])
        best = (.5, None)
        for d in vision.segment(c.comfy, c.cfg, c.reference, [(s, 3) for s in subs], c.tmp / "masks" / "sub", threshold=.4):
            x = geo.load_mask(d["mask"])
            inside = .8 * x.sum() if o["kind"] == "vase" else .6 * (m | x).sum()   # the vase is only part of the flower vase
            p = d["score"]
            if "glass" in d["label"] and x.any():   # SAM almost ties between materials: with no color of its own, glass is the usual
                px = c.img()[x].astype(float)
                p += .03 * float(np.median((px.max(1) - px.min(1)) / np.maximum(px.max(1), 1)) < .30)
            if (m & x).sum() > inside and p > best[0]:
                best = (p, d["label"])
        if best[1]:
            o["description"] = f"{best[1]} with flowers" if o["kind"] == "vase" else f"small {best[1]} {o['query']}"
            c.log(f"  {o['id']}: looks like {best[1]} ({best[0]:.2f})")


def blockout(c: Ctx) -> dict:
    """Grey box per object with the matched camera: a cheap check before generating anything."""
    blender(c.cfg, S_ASSEMBLE, c.tmp / "scene.json", "boxes", c.tmp, log_name=f"blockout_{c.name}")
    compare.side_by_side(c.reference, c.tmp / "blockout.png", c.output / "blockout_vs_reference.png", overlay=True)
    return {"file": "blockout_vs_reference.png"}


def _unpainted(e: dict, only: set[str] | None = None) -> set[str] | None:
    """When redoing, cars go back to their common model: otherwise one would be generated per color."""
    for o in e["objects"]:
        if o.get("asset_base"):
            if only and o["asset"] in only:
                only = only | {o["asset_base"]}
            o["asset"] = o.pop("asset_base")
    return only


def objects(c: Ctx, only: set[str] | None = None) -> dict:
    """One model per kind (or per instance if they are unique); repeated ones are instanced."""
    e, img = c.scene, c.img()
    H, W = img.shape[:2]
    only = _unpainted(e, only)
    groups: dict[str, list[dict]] = {}
    for o in e["objects"]:
        groups.setdefault(o["asset"], []).append(o)
    if not only:                                       # redoing the stage starts from what was measured, not from the previous adjustments
        e["light"] = {"window_color": [1, .96, .90]} if e.get("exterior") else {}
        for o in e["objects"]:
            o.pop("tint", None)
            o.update(o.setdefault("measured", {k: copy.deepcopy(o[k]) for k in ("pos", "rot", "size")}) | {"scale": 1.0})
    dirobj = c.output / "objects"
    res, failed = {}, []
    # 1) templates, flat pieces and fabrics: seconds
    batch, pend = [], []
    col_cabinets = mt.common_color(img, [o for o in e["objects"] if o["kind"] in CABINETS])
    if col_cabinets:
        e["colors"]["cabinet"] = col_cabinets
    if not only and not e.get("exterior"):
        _wood_from_photo(c, e, img)
    for a, insts in groups.items():
        if only and a not in only:
            continue
        o = ob.best_instance(insts, W, H)
        if o["route"] in ("template", "flat", "fabric"):
            batch.append(ob.spec(c, o, img, e, dirobj / a, c.bib, e["colors"]))
            batch[-1]["insts"] = a
            batch[-1]["render"] = not e.get("exterior")
        else:
            pend.append((a, insts, o))
    if batch:
        _build_batch(c, batch)
        for s in batch:
            a, d = s["insts"], Path(s["output"])
            if (d / f"SM_{a}.glb").exists():
                res[a] = {"glb": str(d / f"SM_{a}.glb"), "fbx": str(d / f"SM_{a}.fbx"), "stats": read_json(d / "stats.json", {}), "real_path": s["template"]}
            else:                                      # automatic plan B: generate it
                c.log(f"    {a}: the template failed; plan B TRELLIS")
                pend.append((a, groups[a], ob.best_instance(groups[a], W, H)))
        c.log(f"  {len(res)} template models")
    if e.get("exterior"):
        exterior.scale_instances(e, {s["insts"]: s["size"] for s in batch})
    source = (read_json(c.tmp / "analysis.json", {}) or {}).get("source")
    # 2) LLM code (before giving the memory to ComfyUI)
    jobs = []
    for a, insts, o in pend:
        med = [float(np.median([i["size"][k] for i in insts])) for k in range(3)]
        t = {"asset": a, "inst": o, "desc": o.get("corrected_description") or o["description"], "kind": o["kind"], "size": med,
             "neighbours": [x["mask"] for x in e["objects"] if x is not o and x["support"] == "on"]}
        if source == "llm" and o["kind"] and o.get("query") and o["route"] == "trellis" and not o.get("corrected_description"):
            t["desc"] = ob.brief(o["query"], o["description"])
        if o.get("category") == "car":                  # a single silver model per car kind; the color is applied later
            t["prompt"] = PROMPT_CAR.format(kind={"car_suv": "compact SUV", "car_pickup": "crew cab pickup truck"}.get(a, "four-door sedan car"))
        usr = next((p for p in [*(c.entry / "objects").glob("*"), *(c.entry / "objetos").glob("*")] if p.suffix.lower() in IMG_EXT and slug(p.stem) in (a, slug(o["kind"]))), None)
        if usr:
            t["ref_user"] = str(usr)
        if o["route"] == "code" and c.brain.available and not usr:
            r = ob.generate_code(c, t, dirobj / a, img)
            if r:
                res[a] = r
                continue
            c.log(f"    {a}: plan B TRELLIS")
        jobs.append(t)
    # 3) FLUX.2 + TRELLIS.2
    if jobs:
        c.log(f"  clean references of {len(jobs)} objects")
        try:
            ob.generate_references(c, jobs, Image.open(c.reference), c.tmp / "references")
        except Exception as ex:
            c.log(f"    references: {type(ex).__name__}: {str(ex)[:200]}; using the crops")
        for n, t in enumerate(jobs, 1):
            c.log(f"  [{n}/{len(jobs)}] generating {t['asset']} in 3D")
            try:
                if not t.get("ref"):
                    t["ref"] = str(ob.crop(Image.open(c.reference), t["inst"], c.tmp / "references" / f"{t['asset']}_crop.png", neighbours=t["neighbours"]))
                res[t["asset"]] = ob.generate_trellis(c, t, dirobj / t["asset"]) | {"real_path": "trellis", "ref": t["ref"]}
            except Exception as ex:
                c.log(f"    {t['asset']}: {type(ex).__name__}: {str(ex)[:200]}")
                failed.append(t["asset"])
        c._release_comfy()
    # 4) last resort: a box with its color, so as not to leave a gap or block
    for a in failed:
        o = groups[a][0]
        esp = {"name": a, "output": str(dirobj / a), "template": "generic", "size": o["size"], "params": {},
               "materials": {"body": {"color": mt.mask_color(img, geo.load_mask(o["mask"])), "rough": .6}}}
        _build_batch(c, [esp])
        res[a] = {"glb": str(dirobj / a / f"SM_{a}.glb"), "fbx": str(dirobj / a / f"SM_{a}.fbx"), "real_path": "box (failed)", "stats": read_json(dirobj / a / "stats.json", {})}
    depth_ = np.load(c.tmp / "points.npz")["points"][..., 2]
    for a, r in res.items():
        for o in groups[a]:
            o.update(glb=r["glb"], fbx=r["fbx"], real_path=r["real_path"], triangles=r["stats"].get("triangles"))
        if r["real_path"] == "trellis":
            ob.fit_instances(groups[a], r["glb"], e, depth_, c.log)
    if e.get("exterior"):
        _paint_cars(c, e)
    else:
        _polish(c, e, img, {a for a, r in res.items() if r["real_path"] == "trellis"})
    c.save(e)
    return {"models": {a: {"route": r["real_path"], "triangles": r["stats"].get("triangles")} for a, r in res.items()}, "failed": failed}


PROMPT_CAR = ("Product photo of one single modern {kind}, the same car model as in the input image if recognizable, complete vehicle fully visible from front bumper "
                "to rear bumper with all its wheels, body painted plain light silver white, dark tinted windows, black tires, no license plate text, no logos, "
                "front three-quarter view from slightly above, centered, plain pure white background, soft even studio lighting, no shadows, nothing else in the image.")


CHROMED = ("chair", "stool", "table", "fridge", "toaster")
BRASS = re.compile(r"\b(brass|gold\w*|copper|bronze)\b", re.I)


def _polish(c: Ctx, e: dict, img, new_ones: set[str]) -> None:
    """What TRELLIS does not give: clear glass, neutral chrome and lit lamps."""
    batch = []
    for a in sorted(new_ones):
        insts = [o for o in e["objects"] if o["asset"] == a]
        o, ops = insts[0], []
        desc = (o.get("corrected_description") or o.get("description") or "").lower()
        if o["kind"] in CHROMED and not BRASS.search(desc):
            ops.append("metal")
        if o["kind"] == "vase" and re.search(r"\b(glass|crystal|clear|transparent)\b", desc):
            ops.append("vase")
        if o["kind"].startswith("lamp"):
            for x in insts:
                x.pop("light", None)
                l = _lit(img, x)
                if l:
                    x["light"] = l
            if any(x.get("light") for x in insts):
                ops.append("shade")
        shutil.rmtree(Path(o["glb"]).parent / "original", ignore_errors=True)   # the model was just copied: that is the original
        if ops:
            batch.append({"glb": o["glb"], "fbx": o["fbx"], "name": a, "ops": ops})
    if not batch:
        return
    try:
        blender(c.cfg, ROOT / "scripts" / "blender" / "polish.py", save_json(c.tmp / "polish.json", batch), log_name=f"polish_{c.name}")
        c.log("  touch-ups: " + ", ".join(f"{t['name']} ({'+'.join(t['ops'])})" for t in batch))
    except BlenderError as ex:
        c.log(f"    touch-ups: {str(ex)[:200]}; going on with the models as they were")


def _lit(img, o: dict) -> dict | None:
    """A lamp is lit if its shade is among the lightest parts of the photo."""
    m = geo.erode(geo.load_mask(o["mask"]), 1)
    ys = np.where(m)[0]
    if len(ys) < 60:
        return None
    sup = m.copy()
    if o["kind"] != "ceiling_lamp":
        sup[int(np.percentile(ys, 45)):] = False
    p = img[sup].astype(float) / 255
    lum = float(np.percentile(p.mean(1), 70))
    if lum < max(.72, float(np.percentile(img.mean(2) / 255, 88))):
        return None
    c = mt.to_linear(np.median(p, 0))
    warm = np.array([1, .72, .42])                   # the shade comes out almost burnt in the photo: pull toward a bulb
    return {"z": .3 if o["kind"] == "ceiling_lamp" else .74, "color": (.5 * c / c.max() + .5 * warm).round(3).tolist(),
            "watts": round(30 * float(np.clip(max(o["size"][:2]) / .35, .4, 2)), 1)}


def _paint_cars(c: Ctx, e: dict) -> None:
    """One GLB per body color, from the silver model."""
    batch, dirobj = {}, c.output / "objects"
    for o in e["objects"]:
        if o.get("category") != "car" or not o.get("glb") or o["real_path"] != "trellis":
            continue
        base = o.setdefault("asset_base", o["asset"])
        a = f"{base}_{o['paint']}"
        batch.setdefault(a, {"glb": str(dirobj / base / f"SM_{base}.glb"), "name": a, "output": str(dirobj / a), "color": exterior.PAINTS[o["paint"]]})
        o.update(asset=a, glb=str(dirobj / a / f"SM_{a}.glb"), fbx=str(dirobj / a / f"SM_{a}.fbx"))
    if batch:
        blender(c.cfg, ROOT / "scripts" / "blender" / "paint.py", save_json(c.tmp / "paint.json", list(batch.values())), log_name=f"paint_{c.name}")
        c.log(f"  {len(batch)} car colors")


def _build_batch(c: Ctx, batch: list[dict]):
    """Builds several templates in a single Blender start. Those that fail are left without a GLB."""
    for s in batch:
        for f in Path(s["output"]).glob("SM_*.glb"):
            f.unlink()                                 # not to be confused with a previous model
    try:
        blender(c.cfg, ob.S_BUILD, save_json(c.tmp / "batch.json", {"batch": batch}), log_name=f"objects_{c.name}")
    except BlenderError as ex:
        c.log(f"    warning: {str(ex)[:300]}")


def materials(c: Ctx) -> dict:
    """Architecture materials: floor, walls, baseboard, window and what is seen through it."""
    e, img = c.scene, c.img()
    if e.get("exterior"):
        return _exterior_materials(c, e, img)
    _wood_from_photo(c, e, img)
    d = c.output / "objects" / "architecture" / "textures"
    col, desc = e["colors"], e.get("descriptions", {})
    M = {"ceiling": {"color": col.get("ceiling", [.90, .87, .80]), "rough": .9}, "glass": {"color": [1, 1, 1], "rough": .02, "transmission": 1.0}}
    M["wall"] = _of_family(c, mt.family_of(desc.get("wall", "").lower().split(" with ")[0], "plaster"), col.get("wall", [.85, .8, .7]), d)
    M["floor"] = _floor(c, e, img, desc.get("floor", ""), col.get("floor", [.6, .52, .42]), d)
    wood = None
    for v in e["windows"]:                            # frame color: edge of the window mask
        cs = mt.dominant_colors(img, geo.load_mask(v["mask"]), 4)
        wood = min(cs, key=lambda x: abs(sum(x) / 3 - .38))
    arm = [o for o in e["objects"] if o["template"] == "cabinet"]
    if wood is None and arm:
        wood = mt.mask_color(img, geo.load_mask(arm[0]["mask"]))
    is_wood = wood is not None and wood[0] > wood[2] + .12
    mw = _of_family(c, "wood", wood, d) if is_wood else {"color": wood or [.85, .83, .78], "rough": .5}
    M["window_frame"], M["baseboard"] = mw, mw
    M["window_leaf"] = {"color": [.80, .76, .68], "rough": .45}
    for i, v in enumerate(e["windows"]):
        M[f"exterior{i}"] = _window_view(c, img, v, i, d / f"T_exterior{i}.jpg")
    c._release_comfy()
    e["arch_materials"] = M
    c.save(e)
    return {k: v.get("origin") or v.get("family") or "color" for k, v in M.items()}


def _exterior_materials(c: Ctx, e: dict, img) -> dict:
    """Poly Haven terrain in the photo color; facade with its own cladding; far buildings with their photo; HDRI sky."""
    d, x, col = c.output / "objects" / "architecture" / "textures", e["exterior"], e["colors"]
    shutil.rmtree(d, ignore_errors=True)
    series = {"asphalt": [.42, .42, .43], "lawn": [.35, .42, .18], "soil": [.36, .30, .25], "sidewalk": [.60, .59, .56], "gravel": [.5, .48, .45]}
    M = {n: c.bib.family(n, col.get(n, k), d) for n, k in series.items()}
    M["glass"] = {"color": [.80, .86, .90], "rough": .03, "transmission": 1.0, "ior": 1.6}   # by day mostly the reflection is seen
    M["interior_ed"] = {"color": [.75, .73, .70], "rough": .9, "emission": .25}
    M["roof"], M["back_bld"] = {"color": [.30, .28, .26], "rough": .8}, {"color": [.5, .5, .5], "rough": .8}
    M["water"] = {"color": col.get("water", [.34, .5, .52]), "rough": .3}
    T = x["terrain"]
    photo = c.cfg.get("photo_textures", True)
    for n, rough in (("water", .25), ("gravel", .95), ("soil", .95)):   # ripples, loose stones, a river bank: no tile repeats them; the photo does
        f = _ground_photo(img, T, n, e, d, c.tmp / "sky.png") if photo and n in T["colors"] else None
        if f:
            if n in M:                              # where the camera does not see the ground, the tile stays
                M[f"{n}_off_photo"] = M[n]
            M[n] = {"color": [1, 1, 1], "tex": {"base": str(f)}, "rough": rough, "camera_uv": True}
    for b in x.get("bridges", []):                 # CC0 wood and concrete in the colors of the photo
        M["bridge_fascia"] = c.bib.family("wood", b["fascia_color"], d)
        M["bridge_pier"] = c.bib.family("concrete", b.get("pier_color", [.55, .55, .53]), d)
        M["bridge_deck"] = c.bib.family("boards", [.50, .48, .45], d)
        M["bridge_haunch"] = {"color": b.get("haunch_color", [.30, .15, .08]), "metal": .5, "rough": .7}     # weathering steel
    if x.get("dem"):                                  # the far ground: tiles for a large scale, in the usual colors of each layer
        M["dem_water"] = {"color": [.13, .24, .24], "rough": .05, "transmission": .5}     # glacial green, not what the photo measured
        # CC0 Poly Haven textures per layer (never the photo's own crops: this is ground for kilometres), tinted to the
        # usual colors of a Rockies valley, with a repeat large enough not to show from the bridge
        own, c.bib.own = c.bib.own, {}
        try:
            for n, fam, col_, rep in (("gravel", "gravel", [.40, .38, .34], 4.0), ("grass", "lawn", [.25, .31, .15], 6.0),
                                      ("forest", "soil", [.20, .18, .13], 5.0), ("rock", "rock", [.34, .33, .31], 10.0),
                                      ("bed", "gravel", [.28, .26, .22], 4.0)):          # bed: the riverbed under the water
                M[f"dem_{n}"] = {**c.bib.family(fam, col_, d), "scale_m": rep, "rough": .95}
        finally:
            c.bib.own = own
        M["bridge_rail"] = {"color": [.62, .63, .65], "metal": 1.0, "rough": .35}
    for b in x.get("backdrops", []):              # far away: the photo itself, glowing like the view through a window
        if "ridge" in b:                           # without photo pixels: rock or forest in the measured color
            M[f"far_{b['id']}"] = c.bib.family("rock", b["color"], d) if b["kind"] == "mountain" else {"color": b["color"], "rough": .95}
            continue
        t = geo.rectify(img, np.array(b["corners"]), e["frame"], e["f"], (1600, max(64, int(1600 * _ratio(b["corners"])))), geo.load_mask(b["mask"]))
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"T_{b['id']}.png"
        Image.fromarray(t).save(f)
        M[f"exterior_{b['id']}"] = {"color": [1, 1, 1], "tex": {"base": str(f)}, "emission": 1.0, "rough": 1, "alpha": True}
    if x["slabs"]:
        M["slab"] = c.bib.family("rock", np.median([l["color"] for l in x["slabs"]], 0).tolist(), d)
    hs = [h for b in x["buildings"] for h in b["openings"]]
    M["frame_bld"] = {"color": [.16, .15, .15], "rough": .5}
    M["gate"] = {"color": next((h["color"] for h in hs if h["kind"] == "gate"), [.4, .42, .45]), "rough": .5}
    clutter = np.zeros(img.shape[:2], bool)
    for o in e["objects"]:
        clutter |= geo.load_mask(o["mask"])
    for b in x["buildings"]:
        m = geo.erode(geo.load_mask(b["mask"]), 2) & ~clutter
        for h in b["openings"]:
            m &= ~geo.load_mask(h["mask"])
        for k, y in enumerate(b["volumes"]):
            if not b["principal"]:
                t = _facade_photo(img, geo.load_mask(b["mask"]) & ~clutter, e, y, (y["u0"], y["u1"], 0.0, max(p[1] for p in y["profile"])), 1600)
                d.mkdir(parents=True, exist_ok=True)
                f = d / f"T_{b['id']}_{k}.jpg"
                Image.fromarray(mt.fill(t, 2)).save(f, quality=92)
                M[f"photo_{b['id']}_{k}"] = {"color": [.6, .6, .6], "tex": {"base": str(f)}, "rough": .7}
                continue
            for i, s in enumerate(y.get("segments", [])):
                M[f"facade_{k}_{i}"] = _cladding(c, img, m, e, y, s, d, f"facade_{k}_{i}")
    route = (c.bib.sky("kloofendal_overcast_puresky") if x.get("overcast") else None) or c.bib.sky()     # grey photo, grey sky
    if route:
        shutil.copy2(route, c.output / "sky.hdr")
        x["hdri"] = {"route": route}
    c._release_comfy()
    e["arch_materials"] = M
    c.save(e)
    return {k: v.get("origin") or v.get("family") or "color" for k, v in M.items()}


def _ground_photo(img, T: dict, n: str, e: dict, d: Path, sky_png: Path) -> Path | None:
    """The photo, with what is not this ground (bridge, piers, plants, other grounds) filled with its nearest pixel: texture for UVs projected from the camera."""
    X, Y, C = np.array(T["x"]), np.array(T["y"]), np.array(T["category"])
    k = T["categories"].index(n)
    gx, gy = np.meshgrid((X[:-1] + X[1:]) / 2, (Y[:-1] + Y[1:]) / 2, indexing="ij")
    pts = np.column_stack([gx[C == k], gy[C == k], np.zeros((C == k).sum())])
    if len(pts) < 20:
        return None
    H, W = img.shape[:2]
    uv = geo.project(pts, e["frame"], e["f"], W, H)
    ok = (uv[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    m = np.zeros((H, W), bool)
    m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = True
    m = ndimage.binary_closing(ndimage.binary_dilation(m, iterations=6), iterations=10)
    water = m & ~(np.asarray(Image.open(sky_png).convert("L")) > 127) if sky_png.exists() else m
    loose = np.zeros_like(water)
    for x in e["objects"]:
        loose |= geo.load_mask(x["mask"])
    if (water & loose).sum() > .25 * water.sum():
        return None                                   # a flower bed: the photo is mostly plants, the tile works better
    water &= ~loose                                   # what stands on the ground is not the ground
    for x in e["exterior"].get("bridges", []):
        water &= ~geo.load_mask(x["mask"])
    if water.sum() < 500:
        return None
    _, (iy, ix) = ndimage.distance_transform_edt(~water, return_indices=True)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"T_{n}_photo.png"
    Image.fromarray(img[iy, ix]).save(f)
    return f


def _ratio(corners) -> float:
    """Height / width of a rectangle given by its corners (top-left, top-right, bottom-right, bottom-left)."""
    a, b, _, d = np.asarray(corners, float)
    return float(np.clip(np.linalg.norm(d - a) / max(np.linalg.norm(b - a), 1e-6), .05, 4))


def _facade_photo(img, m, e, y, rect, side_px=1024) -> np.ndarray:
    """Rectangle (u0, u1, z0, z1) of a facade, read from the photo without perspective. RGBA: alpha 0 where something covers it."""
    u0, u1, z0, z1 = rect
    p = (lambda u, z: [u, y["flat"], z]) if y["face"] == "front" else (lambda u, z: [y["flat"], u, z])
    k = side_px / max(u1 - u0, z1 - z0)
    return geo.rectify(img, np.array([p(u0, z1), p(u1, z1), p(u1, z0), p(u0, z0)]), e["frame"], e["f"],
                          (max(16, int((u1 - u0) * k)), max(16, int((z1 - z0) * k))), m)


def _cladding(c: Ctx, img, m, e, y, s, d: Path, name: str) -> dict:
    """Clean piece of the facade -> tileable texture with FLUX. If anything fails, Poly Haven planks in the same color."""
    pf, best = np.array(y["profile"]), None
    for side in (4.0, 3.0, 2.2, 1.5):
        for u in np.arange(s["u0"], s["u1"] - side + .01, side / 4):
            for z in np.arange(max(.4, y["z0"] or 0), np.interp(u + side / 2, pf[:, 0], pf[:, 1]) - side - .3, side / 4):
                t = _facade_photo(img, m, e, y, (u, u + side, z, z + side), 40)
                a = (t[..., 3] > 127).mean()
                odd = np.abs(t[..., :3] / 255 - np.array(s["color"])).mean()   # windows or railings that were not detected
                note = a ** 6 * side ** .6 * np.exp(-12 * odd)
                if best is None or note > best[0]:
                    best = (note, u, z, side, a)
    base = c.bib.family("boards", s["color"], d)
    if not best or best[4] < .5:
        return base
    _, u, z, side, _ = best
    try:
        t = _facade_photo(img, m, e, y, (u, u + side, z, z + side))
        tex = _flux_texture(c, mt.fill(t), t[..., 3] > 127,
                            "Seamless tileable flat texture scan of this exact building wall cladding, same material, same board direction and width, same colors and "
                            "weathering, sharp high resolution detail, orthographic front view, uniform diffuse lighting, no windows, no doors, no plants, no shadows.", name)
        d.mkdir(parents=True, exist_ok=True)
        tex = mt.flatten(tex)
        raw = c.tmp / f"{name}_tex.png"
        tex.save(raw)
        f = mt.tint(raw, s["color"], d / f"T_{name}.jpg")
        c.log(f"    {name}: cladding taken from the photo ({side:.1f} m)")
        return {"color": s["color"], "tex": {"base": str(f)}, "rough": .85, "origin": "photo + FLUX",
                "scale_m": max(side, 3) * .45}                # FLUX draws the planks wider than they are
    except Exception as ex:
        c.log(f"    {name}: {type(ex).__name__}: {str(ex)[:150]}; using {base.get('origin', 'plain color')}")
        return base


def _match_sky(c: Ctx, e: dict, r: dict) -> None:
    """Brightness and tone of the visible sky, apart from the light it gives."""
    f, g = r["photo"], r["render"]
    m = np.asarray(Image.open(c.tmp / "sky.png").resize((f.shape[1], f.shape[0]))) > 127
    m &= compare.read_ids(c.tmp / "ids.png", (f.shape[1], f.shape[0])) == 0
    if m.sum() < 300:
        return
    q = np.log(np.maximum(mt.to_linear(f[m]).mean(0), 2e-3) / np.maximum(mt.to_linear(g[m]).mean(0), 2e-3))
    L = e["light"]
    L["visible_sky"] = float(np.clip(L.get("visible_sky", 1.0) * np.exp(.8 * q.mean()), .05, 20))
    t = np.array(L.get("sky_tone", [1, 1, 1])) * np.exp(.5 * (q - q.mean()))
    L["sky_tone"] = np.clip(t, .6, 1.5).tolist()


def _of_family(c, fam, color, d):
    """Material of a texture family; if it does not exist, plaster."""
    return c.bib.family(fam if fam in mt.FAMILIES else "plaster", color, d)


def _window_view(c: Ctx, img, v, i: int, dst: Path) -> dict:
    """FLUX completes what is outside from what is seen through the glass. If it fails, the blurred light area."""
    base = _exterior(img, v, dst)
    f = c.tmp / f"view{i}.png"
    try:
        if not f.exists():
            import workflows
            x0, y0, x1, y1 = v["bbox"]
            raw = c.tmp / f"view{i}_patch.png"
            Image.fromarray(img).crop((x0, y0, x1, y1)).resize((768, int(768 * np.clip((y1 - y0) / max(x1 - x0, 1), .5, 2)) // 16 * 16), Image.LANCZOS).save(raw)
            c.use_comfy()
            out = c.comfy.run(workflows.flux_reference(c.cfg, "Photo of only the outdoor scenery that is visible through this window, same place, same season, same light and "
                                                       "colors, trees and garden slightly out of focus, natural contrast, correctly exposed, the camera is outside: no window, "
                                                       "no frame, no glass, no curtains, no indoor objects, no people.",
                                                       c.cfg["agent"]["seed"], f"escenas3d/{c.name}_view{i}", c.comfy.upload_image(raw)), c.cfg["comfyui"]["reference_timeout_s"])
            g = c.comfy.collect(out, (".png",))
            if not g:
                raise RuntimeError("FLUX returned no image")
            shutil.copy2(g[-1], f)
            c.log(f"  window {i + 1}: exterior view completed with FLUX")
        from PIL import ImageFilter
        Image.open(f).convert("RGB").resize((1024, 1024), Image.LANCZOS).filter(ImageFilter.GaussianBlur(2)).save(dst, quality=93)
    except Exception as ex:
        c.log(f"    window view: {type(ex).__name__}: {str(ex)[:150]}; using the blurred one from the photo")
    return base


def _exterior(img, v, dst: Path) -> dict:
    """What is seen through the glass: brightest area of the window, enlarged and blurred."""
    from PIL import ImageFilter
    from scipy import ndimage
    m = geo.erode(geo.load_mask(v["mask"]), 6)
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
    return {"color": [1, 1, 1], "tex": {"base": str(dst)}, "emission": 1.0, "rough": 1}


def _flux_texture(c: Ctx, patch: np.ndarray, m: np.ndarray, prompt: str, name: str) -> Image.Image:
    """Photo patch -> tileable texture with the same pattern and the same contrast."""
    import workflows
    raw = c.tmp / f"{name}_patch.png"
    Image.fromarray(patch).save(raw)
    c.use_comfy()
    out = c.comfy.run(workflows.flux_reference(c.cfg, prompt, c.cfg["agent"]["seed"], f"escenas3d/{c.name}_{name}", c.comfy.upload_image(raw)), c.cfg["comfyui"]["reference_timeout_s"])
    g = c.comfy.collect(out, (".png",))
    if not g:
        raise RuntimeError("FLUX returned no image")
    return mt.make_tiling(mt.match_contrast(Image.open(g[-1]), patch, m))


def _wood_from_photo(c: Ctx, e: dict, img) -> None:
    """Grain of the furniture in the photo, shared by all. If anything fails, the Poly Haven wood stays."""
    f = c.tmp / "wood_photo.json"
    if not f.exists():
        arm = [o for o in e["objects"] if o["template"] == "cabinet" and mt.family_of(o.get("description", ""), "wood") == "wood"]
        if not arm:
            return
        best = None
        for o, height in ((o, z) for o in arm for z in (.35, .5, .65)):   # the best seen door: frontal, close, with nothing in front
            w, d, h = o["size"]
            sash = w / max(1, round(w / .42))
            side = min(sash, h) * .7
            co, si = np.cos(o["rot"]), np.sin(o["rot"])
            ux, fr, up = np.array([co, si, 0]), np.array([si, -co, 0]), np.array([0, 0, side / 2])
            p = np.array(o["pos"]) + fr * d / 2 + ux * (sash - w) / 2 + np.array([0, 0, h * height])
            corner = np.array([p - ux * side / 2 + up, p + ux * side / 2 + up, p + ux * side / 2 - up, p - ux * side / 2 - up])
            uv = geo.project(corner, {k: np.array(v) for k, v in e["frame"].items()}, e["f"], img.shape[1], img.shape[0])
            x, y = uv[:, 0], uv[:, 1]
            px = abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2
            m = geo.load_mask(o["mask"])
            t = geo.rectify(img, corner, e["frame"], e["f"], (1024, 1024), m)
            note = px * float((t[..., 3] > 127).mean()) ** 8 * (.15 + t[..., :3].mean() / 255)
            if best is None or note > best[0]:
                best = (note, t, side)
        _, t, side = best
        try:
            t[..., :3] = mt.fill(t)                 # what is covered is filled with the wood next to it
            tex = _flux_texture(c, t[..., :3], t[..., 3] > 127,
                                "Seamless tileable flat texture scan of this exact wood veneer, same wood species, same color and same visible grain, "
                                "grain running vertically, one continuous wood surface, uniform diffuse lighting, no doors, no handles, no joints, no shadows.", "wood")
            tex.transpose(Image.ROTATE_90).save(c.tmp / "wood_photo.png")   # the library keeps the grain horizontal
            save_json(f, {"base": str(c.tmp / "wood_photo.png"), "scale_m": max(side, .35)})
            c.log("  materials: wood grain taken from the photo")
        except Exception as ex:
            c.log(f"    wood: {type(ex).__name__}: {str(ex)[:150]}; using Poly Haven")
            return
    c.bib.own["wood"] = read_json(f)


def _floor(c: Ctx, e, img, desc, color, d: Path) -> dict:
    """With its own pattern: rectified floor patch -> FLUX turns it into a texture. Otherwise, Poly Haven."""
    fam = mt.family_of(desc, "vinyl")
    if fam in ("wood_floor", "wood", "concrete", "rug_mat"):
        return c.bib.family("wood_floor" if fam == "wood" else fam, color, d)
    base = c.bib.family(fam, color, d)
    try:
        m = geo.load_mask(c.tmp / "surface_floor.png")
        P = np.load(c.tmp / "points.npz")["points"]
        Q = geo.to_room(P, {k: np.array(v) for k, v in e["frame"].items()})
        best = _floor_patch(Q, m)
        if not best:
            return base
        x, y, side = best
        corner = np.array([[x, y + side, 0], [x + side, y + side, 0], [x + side, y, 0], [x, y, 0]])
        t = geo.rectify(img, corner, e["frame"], e["f"], (1024, 1024), m)
        pr = (f"Seamless tileable top-down texture scan of this exact floor: {ob.no_colors(desc) if desc else 'vinyl floor'}, same repeating pattern, same tile size "
              "and colors, perfectly flat orthographic view, sharp, uniform diffuse lighting, no shadows, no objects, no perspective.")
        d.mkdir(parents=True, exist_ok=True)
        tex = d / "T_floor_generated.png"
        mt.flatten(_flux_texture(c, mt.fill_by_repeating(t), t[..., 3] > 127, pr, "floor")).save(tex)
        c._release_comfy()
        final = d / "T_floor_BaseColor.jpg"
        final.unlink(missing_ok=True)
        mt.tint(tex, color, final)
        return {**base, "color": color, "tex": {"base": str(final)}, "scale_m": side * (1 - .18), "rough": .55, "origin": "photo + FLUX"}
    except Exception as ex:
        c.log(f"    floor: {type(ex).__name__}: {str(ex)[:150]}; using {base.get('origin', 'plain color')}")
        return base


def _floor_patch(Q, m) -> tuple[float, float, float] | None:
    """Largest floor square (in plan) seen with no objects on it."""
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


def assemble(c: Ctx) -> dict:
    """Assembles the scene and matches light and colors to the photo (measured loop, no LLM)."""
    e = c.scene
    e.setdefault("light", {})
    size = []
    for n in range(COLOR_PASSES):
        c.save(e)
        blender(c.cfg, S_ASSEMBLE, c.tmp / "scene.json", "render", c.tmp, log_name=f"assemble_{c.name}")
        r = compare.measure(c.reference, c.tmp / "control.png", c.tmp / "ids.png", read_json(c.tmp / "ids.json"), e)
        size.append(r["color_error"])
        c.log(f"  match light and color, pass {n + 1}: error {r['color_error']:.3f}")
        if e.get("exterior"):
            _match_sky(c, e, r)
        if n == COLOR_PASSES - 1 or (n > 2 and size[-2] - size[-1] < .002):
            break
        if n == 0:
            try:
                blender(c.cfg, S_ASSEMBLE, c.tmp / "scene.json", "lights", c.tmp, log_name=f"lights_{c.name}")
                f = compare.match_lights(c, e, r, read_json(c.tmp / "ids.json"))
                c.log("  light distribution: " + ", ".join(f"{k} x{v:.2f}" for k, v in f.items()))
                continue
            except Exception as ex:
                c.log(f"    light distribution: {type(ex).__name__}: {str(ex)[:150]}; going on with the default one")
        if not compare.correct(c, e, r, first=n <= 1):
            break
    e["metrics"] = {"color_error": size, "overlap": r["overlap"]}
    c.save(e)
    compare.side_by_side(c.reference, c.tmp / "control.png", c.tmp / "control_vs_reference.png")
    return {"color_error": size, "mean_overlap": r["mean_overlap"]}


def _structure_listing(e: dict) -> str:
    """What the scene also has besides loose objects, so the reviewer does not report it as missing."""
    x = e.get("exterior")
    if not x:
        return ""
    T = x["terrain"]
    have = sorted({T["categories"][k] for row in T["category"] for k in row if k >= 0})
    parts = [f"terrain ({', '.join(have)})"] if have else []
    parts += [f"{len(x['buildings'])} building(s)"] if x.get("buildings") else []
    parts += [f"{len(x['bridges'])} bridge(s) with deck, girder, railing and piers"] if x.get("bridges") else []
    far = sorted({b["kind"] for b in x.get("backdrops", []) if "ridge" not in b})
    parts += [f"far away {', '.join(far)} as flat photo cards"] if far else []
    ridge = sorted({b["kind"] for b in x.get("backdrops", []) if "ridge" in b})
    parts += [f"far away {', '.join(ridge)} as simple 3D relief"] if ridge else []
    return f"Also built, not editable here: {'; '.join(parts)}.\n" if parts else ""


def review(c: Ctx, review_round: int) -> dict:
    """The LLM compares render and photo. Without LLM, rules: silhouette overlap per object."""
    e, limit = c.scene, c.cfg["agent"]["max_review_rounds"]
    listing = ", ".join(f"{o['instance']}: {o['kind']}" for o in e["objects"])
    r = c.brain.ask("reviewer", PROMPT_REVIEWER.format(listing=listing, structure=_structure_listing(e)), [c.reference, c.tmp / "control.png"])
    sig, done_ = "export", []
    if r and review_round < limit:
        by = {o["instance"]: o for o in e["objects"]}
        regenerate = set()
        overlap = (e.get("metrics") or {}).get("overlap", {})
        for x in (r.get("corrections") or [])[:6]:
            o = by.get(str(x.get("instance")))
            if not o:
                continue
            s = overlap.get(o["instance"], 0)
            if x.get("action") == "rotate" and o["real_path"] == "trellis" and (o.get("fit") or 0) < .6:
                try:
                    o["rot"] += float(np.radians(float(x.get("degrees") or 0)))
                    done_.append(f"rotate {o['instance']} {x.get('degrees')}")
                except (TypeError, ValueError):
                    pass
            elif x.get("action") == "regenerate" and o["real_path"] in ("trellis", "code", "box (failed)") and not o.get("regenerated"):
                for k in e["objects"]:
                    if k["asset"] == o["asset"]:
                        k["corrected_description"], k["regenerated"] = str(x.get("description") or o["description"])[:200], True
                regenerate.add(o["asset"])
                done_.append(f"regenerate {o['asset']}")
            elif x.get("action") == "remove" and o["score"] < .7 and s < .3:   # SAM saw it clearly => it is not removed
                e["objects"].remove(o)
                done_.append(f"remove {o['instance']}")
        if done_:
            c.save(e)
            if regenerate:
                objects(c, regenerate)
            sig = "assemble"
    elif not r:
        s = (e.get("metrics") or {}).get("overlap", {})
        weight = {o["instance"]: o["area"] ** .5 for o in e["objects"]}   # among 150 things, the far ones count little
        mean = np.average(list(s.values()), weights=[weight.get(k, 1) for k in s]) if s and e.get("exterior") else np.mean(list(s.values()) or [0])
        r = {"score": round(10 * float(mean), 1), "summary": "rule-based review (silhouette overlap)",
             "problems": [f"{k}: overlap {v:.2f}" for k, v in s.items() if v < .35]}
    c.log(f"  review {review_round + 1}: {r.get('score')}/10, {str(r.get('summary'))[:120]} -> {done_ or 'no changes'}")
    c.report["score"] = r.get("score")
    c.report["problems"] = r.get("problems")
    return {"next": sig, "llm": r, "corrections": done_}


def export(c: Ctx) -> dict:
    """Final render, .blend, .glb/.fbx, layout.json for Unreal and report."""
    e = c.scene
    blender(c.cfg, S_ASSEMBLE, c.tmp / "scene.json", "final", c.output, log_name=f"final_{c.name}", timeout=3600)
    compare.side_by_side(c.reference, c.output / "render_final.png", c.output / "render_vs_reference.png")
    shutil.copy2(c.reference, c.output / "reference.png")
    save_json(c.output / "layout.json", layout_unreal(e, c.output))
    shutil.copy2(ROOT / "scripts" / "unreal_import.py", c.output / "import_into_unreal.py")
    return {"files": sorted(p.name for p in c.output.iterdir() if p.is_file())}


def unreal_lights(e: dict) -> list[dict]:
    """The sun of exteriors and the lit lamps, in Unreal units (approximate lux and candelas)."""
    r = []
    x = e.get("exterior")
    if x:
        r.append({"kind": "sun", "rotation": {"pitch": -float(x.get("sun_elevation", 48)), "yaw": round(-(float(x.get("sun_azimuth", -130)) + 180), 1), "roll": 0.0},
                  "color": (e.get("light") or {}).get("window_color", [1, .96, .9]), "intensity": 10.0})
    for o in e["objects"]:
        if o.get("light"):
            p = o["pos"]
            r.append({"kind": "lamp", "position": [round(p[0] * 100, 1), round(-p[1] * 100, 1), round((p[2] + o["size"][2] * o["light"]["z"]) * 100, 1)],
                      "color": o["light"]["color"], "intensity": round(o["light"]["watts"] * 8, 1)})
    return r


def layout_unreal(e: dict, root: Path) -> dict:
    """Transforms in cm and degrees for Unreal (Z up, left-handed: Y and the rotation are flipped)."""
    def rel(p):
        return Path(p).relative_to(root).as_posix() if p else None
    cam = np.array(e["camera"])
    front = -cam[:3, 2]
    side = max(e["W"], e["H"])
    arch = root / "objects" / "architecture" / "SM_architecture.glb"
    room = [{"name": "architecture", "asset": "SM_architecture", "kind": "architecture", "fbx": rel(arch.with_suffix(".fbx")), "glb": rel(arch),
            "position": [0.0, 0.0, 0.0], "rotation": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "scale": 1.0}] if arch.exists() else []
    ter = root / "objects" / "terrain" / "SM_terrain.glb"
    if ter.exists():                                   # the elevation model's ground: placed only if the level has no Landscape
        room.append({"name": "terrain", "asset": "SM_terrain", "kind": "terrain", "fbx": rel(ter.with_suffix(".fbx")), "glb": rel(ter),
                     "position": [0.0, 0.0, 0.0], "rotation": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "scale": 1.0})
    wat = root / "objects" / "water" / "SM_water.glb"
    if wat.exists():                                   # the river's surface: always placed, also over a Landscape
        room.append({"name": "water", "asset": "SM_water", "kind": "water", "fbx": rel(wat.with_suffix(".fbx")), "glb": rel(wat),
                     "position": [0.0, 0.0, 0.0], "rotation": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}, "scale": 1.0})
    dem = (e.get("exterior") or {}).get("dem") or {}
    extra = {}
    if dem:
        t = root / "terrain"
        extra["landscape"] = {**dem["unreal"], "heightmap": "terrain/heightmap.png", "layer_maps": {n: f"terrain/layer_{n}.png" for n in dem["unreal"]["layers"]},
                              "verts": dem["verts"], "source": dem["source"]}
        if (t / "foliage.json").exists():
            sp = [n for n in read_json(t / "foliage.json").get("species", []) if (root / f"objects/conifer_{n}/SM_conifer_{n}.glb").exists()]
            if sp:
                extra["foliage"] = {"file": "terrain/foliage.json",
                                    "meshes": [{"asset": f"SM_conifer_{n}", "glb": f"objects/conifer_{n}/SM_conifer_{n}.glb"} for n in sp]}
    return {"units": "cm", "axes": "Unreal: X=x, Y=-y, Z=z (left-handed); yaw in degrees", "name": e["name"],
            "room": {k: round(v * 100 * (-1 if k[0] == "y" else 1), 1) for k, v in e["limits"].items()} | {"ceiling": e["ceiling"] * 100},
            "objects": room + [{"name": o["instance"], "asset": f"SM_{o['asset']}", "kind": o["kind"], "fbx": rel(o.get("fbx")), "glb": rel(o.get("glb")),
                         "position": [round(o["pos"][0] * 100, 2), round(-o["pos"][1] * 100, 2), round(o["pos"][2] * 100, 2)],
                         "rotation": {"pitch": 0.0, "yaw": round(float(-np.degrees(o["rot"])), 2), "roll": 0.0}, "scale": [round(x, 4) for x in o["scale3"]] if o.get("scale3") else round(o.get("scale", 1.0), 4),
                         "size_cm": [round(x * 100, 1) for x in o["size"]]} for o in e["objects"]],
            "exterior": bool(e.get("exterior")), "lights": unreal_lights(e), **extra,
            "camera": {"position": [round(cam[0, 3] * 100, 2), round(-cam[1, 3] * 100, 2), round(cam[2, 3] * 100, 2)],
                       "rotation": {"pitch": round(float(np.degrees(np.arcsin(front[2]))), 2),
                                    "yaw": round(float(np.degrees(np.arctan2(-front[1], front[0]))), 2), "roll": 0.0},
                       "fov_horizontal": round(float(2 * np.degrees(np.arctan(e["W"] / 2 / e["f"]))), 2), "aspect": round(e["W"] / e["H"], 4), "side_px": side}}


# ============================================================ graph
def build_graph(c: Ctx, review_mode: str = "never", from_stage: str | None = None):
    """LangGraph graph with the nine stages, from `from_stage`, with pauses if review_mode='pauses'."""
    def node(name, fn):
        """Wraps a stage: times it, records it in the report and saves progress for --resume."""
        def step(s: State) -> State:
            c.log(f"== {name}")
            t0 = time.time()
            review_round = s.get("review_round", 0)
            r = fn(c, review_round) if name == "review" else fn(c)
            seg = round(time.time() - t0, 1)
            c.report["times_s"][name] = round(c.report["times_s"].get(name, 0) + seg, 1) if review_round else seg
            c.annotate(name, seconds=seg, **(r or {}))
            save_json(c.tmp / "progress.json", {"done": name, "next": (r or {}).get("next"), "review_round": review_round})
            s2: State = {"review_round": review_round}
            if name == "review":
                s2["next"], s2["review_round"] = r["next"], review_round + 1
            if review_mode == "pauses" and name in PAUSES and s2.get("next") != "assemble":
                s2["paused"] = name
            return s2
        return step

    fns = {"prepare": prepare, "analyze": analyze, "measure": measure, "blockout": blockout, "objects": objects,
           "materials": materials, "assemble": assemble, "review": review, "export": export}
    g = StateGraph(State)
    for n, f in fns.items():
        g.add_node(n, node(n, f))
    g.add_edge(START, from_stage or "prepare")
    for a, b in zip(STAGES, STAGES[1:]):
        if a in PAUSES and a != "review":
            g.add_conditional_edges(a, lambda s, b=b: "end" if s.get("paused") else b, {"end": END, b: b})
        elif a == "review":
            g.add_conditional_edges(a, lambda s: "end" if s.get("paused") else s["next"],
                                    {"end": END, "assemble": "assemble", "export": "export"})
        else:
            g.add_edge(a, b)
    g.add_edge("export", END)
    return g.compile()


def process(cfg: dict, name: str, review_mode: str, from_stage: str | None = None, resume: bool = False) -> dict:
    """One scene from start to end. It does not raise pipeline errors: it leaves them in the report it returns."""
    c = Ctx(cfg, name)
    if resume:
        p = read_json(c.tmp / "progress.json")
        if p:
            i = STAGES.index(p["done"])
            from_stage = p.get("next") or (STAGES[i + 1] if i + 1 < len(STAGES) else "export")
    if from_stage and from_stage != "prepare" and not (c.tmp / ("scene.json" if STAGES.index(from_stage) > 2 else "input.json")).exists():
        c.log(f"  there is no previous state to start at '{from_stage}'; starting from the beginning")
        from_stage = None
    if not from_stage:
        c.report = {"history": [], "times_s": {}}
    c.log(f"Escenas3D | {name} | brain: {cfg['llm']['provider']} | review: {review_mode}" + (f" | from: {from_stage}" if from_stage else ""))
    c.report.pop("error", None)                       # the previous run's one, if resuming
    c.report.update(name=name, llm=cfg["llm"]["provider"], status="in_progress", photo_textures=bool(cfg.get("photo_textures", True)))
    t0, cut = time.time(), None
    try:
        s = build_graph(c, review_mode, from_stage).invoke({"review_round": 0}, {"recursion_limit": 60})
        if s.get("paused"):
            c.report["status"] = f"paused_{s['paused']}"
            c.log(f"== PAUSE after '{s['paused']}'. Check {c.output} and continue with: scripts\\scene.py --scene {name} --review-mode pauses --resume")
        else:
            c.report["status"] = "ok" if not any(h.get("failed") for h in c.report["history"]) else "with_warnings"
            c.log(f"== {name}: {c.report['status'].upper()} at {(time.time() - t0) / 60:.1f} min -> {c.output}")
    except (Exception, SystemExit) as ex:
        c.report["status"], c.report["error"] = "error", f"{type(ex).__name__}: {ex}"
        c.log(f"ERROR in {name}: {ex}\n{traceback.format_exc()}")
    except KeyboardInterrupt as ex:                    # Ctrl+C: it is cut, but the PC stays as it was
        cut = ex
        c.report["status"] = "interrupted"
        c.log(f"== {name}: INTERRUPTED. To continue: scripts\\scene.py --scene {name} --resume")
        from api_processes import clean_comfy
        clean_comfy(c.comfy.url, c.log)
    c.report["total_s"] = round(time.time() - t0, 1)
    c.report["blender"] = c.blender.summary
    c.report["llm_calls"] = c.brain.calls
    save_json(c.output / "report.json", c.report)
    c.comfy.free_memory()                              # before reloading the LLM: both do not fit
    c.brain.lm.restore(cfg["llm"].get("resident_model"))
    if cut:
        raise cut
    return c.report


def pending() -> list[str]:
    """Folders of 01_input with photos or text that do not have a finished scene yet."""
    r = []
    for d in sorted(p for p in D_IN.glob("*") if p.is_dir()):
        if any(f.suffix.lower() in IMG_EXT | {".txt"} for f in d.iterdir()):
            if (read_json(D_OUT / d.name / "report.json", {}) or {}).get("status") not in ("ok", "with_warnings"):
                r.append(d.name)
    return r


def main() -> int:
    """Command line. Exit: 0 fine, 1 some scene with an error, 2 the folder does not exist, 3 another run is already going."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", help="folder inside 01_input")
    ap.add_argument("--llm", help="provider in config.yaml (lmstudio, openai, claude...) or 'none'")
    ap.add_argument("--review-mode", choices=["never", "pauses"])
    ap.add_argument("--blender", choices=["auto", "mcp", "headless"], help="open window with the MCP addon, or headless")
    ap.add_argument("--from-stage", choices=STAGES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-photo-textures", action="store_true", help="nothing made of the photo's pixels: CC0 materials and 3D relief instead")
    ap.add_argument("--graph", action="store_true")
    argv, old = legacy_names.upgrade_argv(sys.argv[1:], STAGES)
    if old:
        print("warning: options from the Spanish version still work, but please use the new ones: " + ", ".join(old), file=sys.stderr)
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.llm:
        cfg["llm"]["provider"] = a.llm
    if a.blender:
        cfg["blender"]["mode"] = a.blender
    rev = a.review_mode or cfg.get("review_mode", "never")
    if a.no_photo_textures:
        cfg["photo_textures"] = False
    if a.graph:
        class _C:                                      # the drawing needs no services
            pass
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs" / "graph.md").write_text("```mermaid\n" + build_graph(_C()).get_graph().draw_mermaid() + "\n```\n", encoding="utf-8")
        print("Saved docs/graph.md")
        return 0
    if a.scene and not (D_IN / a.scene).is_dir():
        print(f"Does not exist: {D_IN / a.scene}")
        return 2
    names = [a.scene] if a.scene else pending()
    if not names:
        print("There are no pending scenes in 01_input. Create a folder with an image (or a .txt) inside.")
        return 0
    run_lock = RunLock()
    if not run_lock.take():
        print("Another scene is already running. Wait until it finishes (including the LM Studio reload).")
        return 3
    bad_ones = 0
    for n in names:
        bad_ones += process(cfg, n, rev, a.from_stage, a.resume)["status"] == "error"
    return 1 if bad_ones else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
