"""Tests without network, GPU or Blender:  .venv\\Scripts\\python.exe -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import analysis  # noqa: E402
import brain  # noqa: E402
import compare  # noqa: E402
import common  # noqa: E402
import layout  # noqa: E402
import scene  # noqa: E402
import geometry as geo  # noqa: E402
import materials as mt  # noqa: E402
import objects as ob  # noqa: E402

CFG = common.load_config()


@pytest.fixture
def png(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (64, 48), (200, 30, 30)).save(p)
    return p


# ---------------------------------------------------------------- providers
def test_request_openai_lmstudio(png):
    prov = CFG["llm"]["providers"]["lmstudio"]
    r = brain.openai_request(prov, "m", "sis", "hello", [png], 100)
    assert r["url"] == "http://127.0.0.1:1234/v1/chat/completions"
    assert "Authorization" not in r["headers"]
    c = r["json"]["messages"][1]["content"]
    assert c[0] == {"type": "text", "text": "hello"} and c[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert r["json"]["max_tokens"] == 100


def test_request_openai_official(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    r = brain.openai_request(CFG["llm"]["providers"]["openai"], "m", "s", "p", [], 50)
    assert r["headers"]["Authorization"] == "Bearer test-key"
    assert r["json"]["max_completion_tokens"] == 50 and "max_tokens" not in r["json"]
    assert r["json"]["messages"][1]["content"] == "p"


def test_request_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        brain.openai_request(CFG["llm"]["providers"]["openai"], "m", "s", "p", [], 50)


def test_request_claude(png):
    r = brain.claude_request(CFG["llm"]["providers"]["claude"], "model-x", "sis", "hello", [png], 100)
    assert r["model"] == "model-x" and r["system"] == "sis" and r["max_tokens"] == 100
    c = r["messages"][0]["content"]
    assert c[0]["source"]["media_type"] == "image/jpeg" and c[-1] == {"type": "text", "text": "hello"}


def test_config_without_keys():
    for n, p in CFG["llm"]["providers"].items():
        assert p["kind"] in ("openai", "anthropic"), n
        assert set(p["models"]) == {"vision_analyst", "code_modeler", "reviewer"}, n
        assert p.get("key_env") is None or p["key_env"].isupper()


def test_none_does_not_call(monkeypatch):
    monkeypatch.setattr(brain.requests, "post", lambda *a, **k: pytest.fail("there must be no network"))
    c = brain.Brain({"llm": {**CFG["llm"], "provider": "none"}})
    assert c.ask("reviewer", "x") is None and c.schedule("x") is None


def test_llm_failure_does_not_stop(monkeypatch):
    def fails(*a, **k):
        raise brain.requests.ConnectionError("fallen")
    monkeypatch.setattr(brain.requests, "post", fails)
    c = brain.Brain({"llm": {**CFG["llm"], "provider": "ollama"}}, log=lambda m: None)
    assert c.ask("reviewer", "x") is None
    assert [x["ok"] for x in c.calls] == [False, False]


@pytest.mark.parametrize("t", ['{"a": 1}', '<think>{"b":2}</think>\n```json\n{"a": 1}\n```', 'Sure: {"a": 1,} end', '{"a": 1} {"c": 3}'])
def test_extract_json(t):
    assert brain.extract_json(t) == {"a": 1}


def test_extract_invalid_json():
    with pytest.raises(ValueError):
        brain.extract_json("nothing here")


# ---------------------------------------------------------------- analysis
@pytest.mark.parametrize("text,kind", [
    ("window curtain", "curtain"), ("window", "window"), ("dining chair", "chair"), ("upper cabinet", "tall_cabinet"), ("base cabinet", "base_cabinet"),
    ("rooster figurine", "figurine"), ("wall outlet", "outlet"), ("floor lamp", "lamp"), ("table lamp", "lamp"), ("coffee table", "coffee_table"),
    ("placemat", "placemat"), ("floor tile", "floor"), ("wall", "wall"), ("mantel individual", "placemat"), ("kitchen stove", "stove"), ("unicorn", None)])
def test_kind_of(text, kind):
    assert analysis.kind_of(text) == kind


def test_normalize_merges_and_corrects():
    o = analysis.normalize([
        {"name": "vase", "query": "vase", "instances": 1}, {"name": "bouquet", "query": "flower bouquet", "instances": 1},
        {"name": "rooster", "query": "rooster figurine", "route": "model_blender", "instances": 2, "size_cm": [8, 8, 900]},
        {"name": "robot", "query": "toy robot", "route": "model_blender", "support": "on top of table", "instances": "two"}, "trash", {}])
    by = {x["id"]: x for x in o}
    assert set(by) == {"vase", "rooster", "robot"}
    assert by["rooster"]["route"] == "trellis" and by["rooster"]["max"] == 2 and by["rooster"]["size_cm"][2] <= 18
    assert by["robot"]["route"] == "code" and by["robot"]["support"] == "on" and by["robot"]["max"] == 1


def test_catalog_is_consistent():
    from pathlib import Path as P
    src = (P(scene.ROOT) / "scripts/blender/templates.py").read_text(encoding="utf-8")
    for t, c in analysis.CATALOG.items():
        assert c["route"] in ("template", "trellis", "flat", "fabric", "window", "surface"), t
        assert c["support"] in ("floor", "wall", "ceiling", "on"), t
        if c["route"] == "template":
            assert f"def {c['template']}(" in src, t


def test_analyze_uses_vocabulary_without_llm(tmp_path):
    c = brain.Brain({"llm": {**CFG["llm"], "provider": "none"}})
    r = analysis.analyze(c, [], tmp_path, lambda m: None)
    assert r["source"] == "vocabulary" and len(r["objects"]) == len(analysis.CATALOG)


def test_analyze_manual_list(tmp_path):
    (tmp_path / "objects.json").write_text(json.dumps([{"name": "chair", "query": "chair", "instances": 4}, {"name": "table", "query": "table"}]))
    r = analysis.analyze(None, [], tmp_path, lambda m: None)
    assert r["source"] == "manual" and {"chair", "table", "floor", "wall", "window"} <= {o["kind"] for o in r["objects"]}


# ---------------------------------------------------------------- geometry: synthetic room
F, W, H = 700.0, 640, 480


@pytest.fixture(scope="module")
def synthetic_room():
    """Camera at 1.5 m rotated 35 degrees and tilted 12; left wall at x=-2, back at y=4, and a 0.6 m cube."""
    g, i = np.radians(35), np.radians(12)
    front = np.array([-np.sin(g) * np.cos(i), np.cos(g) * np.cos(i), -np.sin(i)])
    right = np.array([np.cos(g), np.sin(g), 0])
    R = np.stack([right, np.cross(front, right), front], 1)        # columns: OpenCV axes in the room
    t = np.array([0, 0, 1.5])
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u + .5 - W / 2) / F, (v + .5 - H / 2) / F, np.ones((H, W))], -1) @ R.T
    k, et = np.full((H, W), np.inf), np.zeros((H, W), int)

    def flat(axis, val, e, lim=None):
        with np.errstate(all="ignore"):
            q = (val - t[axis]) / d[..., axis]
            ok = (q > 0) & (q < k)
            if lim is not None:
                p = t + d * np.nan_to_num(q)[..., None]
                for a, (lo, hi) in lim.items():
                    ok &= (p[..., a] >= lo) & (p[..., a] <= hi)
        k[ok], et[ok] = q[ok], e
    flat(2, 0, 1)
    flat(0, -2, 2)
    flat(1, 4, 2)
    c = {0: (-1.3, -.7), 1: (2.2, 2.8), 2: (0, .6)}
    for axis, val in ((1, 2.2), (0, -.7), (2, .6)):
        flat(axis, val, 3, {a: l for a, l in c.items() if a != axis})
    P = np.stack([(u + .5 - W / 2) / F, (v + .5 - H / 2) / F, np.ones((H, W))], -1) * k[..., None]
    return P, et


def test_frame_and_walls(synthetic_room):
    P, et = synthetic_room
    m = geo.room_frame(P, et == 1, et == 2)
    assert m["t"][2] == pytest.approx(1.5, abs=.02)
    Q, N = geo.to_room(P, m), geo.normals(P) @ m["R"].T
    p = geo.find_walls(Q, N, et == 2)
    assert p["left"] == pytest.approx(-2, abs=.05) and p["back"] == pytest.approx(4, abs=.05)
    box = geo.object_box(Q, et == 3)
    assert box["max"][2] == pytest.approx(.6, abs=.03) and box["min"][1] == pytest.approx(2.2, abs=.04)


def test_projection_round_trip(synthetic_room):
    P, et = synthetic_room
    m = geo.room_frame(P, et == 1, et == 2)
    Q = geo.to_room(P, m)
    uv = geo.project(Q[300:301, 400], m, F, W, H)[0]
    assert uv[:2] == pytest.approx([400.5, 300.5], abs=.1)
    M = np.array(geo.blender_camera_matrix(m))
    assert np.linalg.det(M[:3, :3]) == pytest.approx(1) and M[2, 1] > .9      # camera Y upward


def test_fit_pose(synthetic_room):
    P, et = synthetic_room
    m = geo.room_frame(P, et == 1, et == 2)
    rng = np.random.default_rng(0)
    p = rng.random((6000, 3)) * .6 - [.3, .3, 0]
    face = rng.integers(0, 3, 6000)
    side = rng.integers(0, 2, 6000)
    p[np.arange(6000), face] = np.where(face == 2, side * .6, side * .6 - .3)
    r = geo.fit_pose(p, et == 3, P[..., 2], m, F, [-.85, 2.4, 0], 1.0, np.radians(np.arange(0, 90, 30)))
    assert r["x"] == pytest.approx(-1, abs=.05) and r["y"] == pytest.approx(2.5, abs=.06) and r["score"] > .8


def test_min_rect():
    q = np.random.default_rng(1).random((4000, 2)) * [1.2, .7] - [.6, .35]
    g = np.radians(20)
    q = q @ np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]]) + [3, 1]
    c, w, d, a = layout.min_rect(q)
    assert c == pytest.approx([3, 1], abs=.03) and (w, d) == pytest.approx((1.2, .7), abs=.05) and np.degrees(a) == pytest.approx(20, abs=2)


def test_fit_closes_gaps():
    def arm(a, b, pl="cabinet", wall="back"):
        return {"wall": wall, "route": "template", "template": pl, "support": "floor", "pos": [(a + b) / 2, -.3, 0], "size": [b - a, .6, .9]}
    e = {"walls": {"back": 0.0, "left": 0.0}, "objects": [arm(.05, .5), arm(.56, 1.28, "stove"), arm(1.3, 1.7)]}
    layout._fit(e)
    lim = [layout._lim(o, 0) for o in e["objects"]]
    assert lim[0] == pytest.approx((0, .56)) and lim[1] == pytest.approx((.56, 1.28)) and lim[2] == pytest.approx((1.28, 1.7))


def test_filter():
    o = [{"query": "chair", "route": "trellis", "template": None, "max": 4}, {"query": "door", "route": "template", "template": "door", "max": 3}]
    d = [{"label": "chair", "score": x} for x in (.95, .5, .4, .3)] + [{"label": "door", "score": .69}]
    assert len(layout.filter_dets(d, o, False, .5)) == 4            # 3 chairs + door
    assert [x["score"] for x in layout.filter_dets(d, o, True, .5)] == [.95, .5]


# ---------------------------------------------------------------- LLM code, materials, output
@pytest.mark.parametrize("c,ok", [
    ("import bpy\ndef build(w,d,h):\n    return []", True), ("import os\ndef build(w,d,h):\n    return []", False),
    ("def build(w,d,h):\n    open('x')", False), ("import bpy\ndef build(w,d,h):\n    bpy.ops.wm.save_as_mainfile()", False),
    ("def build(w,d,h):\n    return ().__class__", False), ("from subprocess import run\ndef build(w,d,h): pass", False),
    ("import bpy", False), ("def build(:", False)])
def test_validate_code(c, ok):
    assert (ob.validate_code(c) is None) == ok


def test_color_round_trip():
    c = np.array([.01, .2, .5, .9])
    assert mt.a_srgb(mt.to_linear(c)) == pytest.approx(c, abs=1e-6)


def test_tint_reaches_the_color(tmp_path):
    Image.fromarray(np.random.default_rng(0).integers(90, 160, (64, 64, 3), np.uint8)).save(tmp_path / "t.png")
    r = mt.tint(tmp_path / "t.png", [.55, .33, .15], tmp_path / "o.png")
    m = mt.a_srgb(mt.to_linear(np.asarray(Image.open(r)) / 255).reshape(-1, 3).mean(0))
    assert m == pytest.approx([.55, .33, .15], abs=.02)


def test_tileable_mosaic():
    g = Image.fromarray(np.tile(np.linspace(0, 255, 256).astype(np.uint8)[None, :, None], (256, 1, 3)))
    a = np.asarray(mt.make_tiling(g)).astype(int)
    assert np.abs(a[:, 0] - a[:, -1]).max() < 12


def test_library_without_network_does_not_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(mt, "D_LIB", tmp_path)
    b = mt.Library({"materials": {"polyhaven": False}}, lambda m: None)
    assert b.family("wood", [.5, .3, .1], tmp_path)["color"] == [.5, .3, .1]


def test_layout_unreal(tmp_path):
    o = {"instance": "chair_1", "asset": "chair", "kind": "chair", "pos": [1, -2, 0], "rot": np.pi / 2, "size": [.5, .5, .9],
         "glb": str(tmp_path / "objects/chair/SM_chair.glb")}
    M = np.eye(4)
    M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                   # Blender camera looking at +Y
    M[:3, 3] = [0, -4, 1.5]
    e = {"name": "x", "limits": {"x0": 0, "x1": 3, "y0": -4, "y1": 0}, "ceiling": 2.4, "objects": [o], "camera": M.tolist(), "W": 100, "H": 100, "f": 100}
    l = scene.layout_unreal(e, tmp_path)
    assert l["objects"][0]["position"] == [100, 200, 0] and l["objects"][0]["rotation"]["yaw"] == -90
    assert l["objects"][0]["glb"] == "objects/chair/SM_chair.glb"
    assert l["camera"]["rotation"]["yaw"] == -90 and l["camera"]["position"] == [0, 400, 150]


def test_read_ids(tmp_path):
    a = np.zeros((4, 4, 3), np.uint8)
    n = 300
    a[1, 1] = [round((n % 16) / 15 * 255), round((n // 16 % 16) / 15 * 255), round((n // 256) / 15 * 255)]
    Image.fromarray(a).save(tmp_path / "i.png")
    assert compare.read_ids(tmp_path / "i.png", (4, 4))[1, 1] == n


def test_graph_retries_and_finishes(monkeypatch, tmp_path):
    """The full graph with simulated stages: a correction assembles again and then exports."""
    order = []
    for n in scene.STAGES:
        if n != "review":
            monkeypatch.setattr(scene, n, lambda c, n=n: order.append(n) or {})
    monkeypatch.setattr(scene, "review", lambda c, r: order.append("review") or {"next": "assemble" if r == 0 else "export"})

    class C:
        report, tmp = {"times_s": {}}, tmp_path
        log = staticmethod(lambda m: None)
        annotate = staticmethod(lambda *a, **k: None)
    scene.build_graph(C()).invoke({"review_round": 0})
    assert order == scene.STAGES[:-1] + ["assemble", "review", "export"]
    order.clear()
    s = scene.build_graph(C(), "pauses").invoke({"review_round": 0})
    assert s["paused"] == "blockout" and order[-1] == "blockout"
    order.clear()
    scene.build_graph(C(), from_stage="materials").invoke({"review_round": 1})
    assert order[0] == "materials" and order[-1] == "export"


def test_no_colors_lets_the_photo_rule():
    import objects
    assert objects.no_colors("small ceramic rooster figurine with red comb and green body") == "small ceramic rooster figurine with comb and body"
    assert objects.no_colors("cream colored metal range hood") == "metal range hood"
    assert objects.no_colors("wooden chair, carved legs") == "wooden chair, carved legs"
    assert objects.no_colors("red") == "red"


def test_review_sheet_pairs_crop_and_reference(tmp_path):
    import objects
    from types import SimpleNamespace as NS
    from PIL import Image
    for a, col in (("a_crop", "red"), ("a_r", "blue")):
        Image.new("RGB", (50, 80), col).save(tmp_path / f"{a}.png")
    seen = {}
    def ask(role_, prompt, imgs, **k):
        seen["im"] = Image.open(imgs[0]).convert("RGB")
        return {"bad": [{"number": 1, "problem": "color", "fit": "brown body."}, {"number": 9}]}
    t = {"asset": "a", "desc": "x", "ref": str(tmp_path / "a_r.png")}
    bad = objects._review_sheet(NS(brain=NS(ask=ask), log=lambda *_: None), [t], tmp_path)
    assert bad == [t] and t["fit"] == "brown body, "
    assert seen["im"].getpixel((160, 160)) == (255, 0, 0) and seen["im"].getpixel((480, 160)) == (0, 0, 255)


def test_restore_lmstudio_does_not_break_and_keeps_the_state(tmp_path, monkeypatch):
    import brain
    g = brain.LMStudioManager(str(tmp_path), log=lambda *_: None)
    g.STATE_FILE = tmp_path / "state.json"
    g.STATE_FILE.write_text('[{"key": "m", "ctx": 8}]', encoding="utf-8")
    monkeypatch.setattr(brain.time, "sleep", lambda s: None)
    def mal(*a, **k):
        raise RuntimeError("lms load: aborted")
    g._run, g.loaded = mal, lambda: []
    g.restore()
    assert g.STATE_FILE.exists()
    g._run = lambda *a, **k: ""
    g.restore()
    assert not g.STATE_FILE.exists()


def test_color_factor_careful_with_hue():
    import compare
    import numpy as np
    f = compare._factor(np.log([1.5, 1.0, 1 / 1.5]))
    assert 1 < f[0] < 1.5 and abs(f[1] - 1) < 1e-6
    assert compare._factor(np.array([9.0, 9, 9])).max() == 1.8


def test_match_contrast_only_increases():
    import materials
    import numpy as np
    from PIL import Image
    r = np.random.default_rng(0)
    weak = Image.fromarray(np.repeat(r.integers(118, 138, (128, 128, 1)), 3, 2).astype(np.uint8))
    strong = np.repeat(r.integers(80, 176, (128, 128, 1)), 3, 2).astype(np.uint8)
    m = np.ones((128, 128), bool)
    assert np.asarray(materials.match_contrast(weak, strong, m)).std() > 1.8 * np.asarray(weak).std()
    assert abs(np.asarray(materials.match_contrast(Image.fromarray(strong), np.asarray(weak), m)).std() - strong.std()) < 2


def test_wood_from_photo_does_not_reuse_an_old_texture(tmp_path):
    import materials
    from PIL import Image
    b = materials.Library({"materials": {"polyhaven": False}})
    routes = []
    for c in ("red", "green"):
        Image.new("RGB", (8, 8), c).save(tmp_path / "wood.png")
        b.own["wood"] = {"base": str(tmp_path / "wood.png"), "scale_m": .4}
        m = b.family("wood", [.5, .3, .2], tmp_path / "t")
        assert m["scale_m"] == .4
        routes.append(m["tex"]["base"])
    assert routes[0] != routes[1]


def test_solve_lights_recovers_the_distribution():
    import compare
    import materials as mt
    import numpy as np
    h = w = 96
    x = np.linspace(0, 1, w)[None, :, None] * np.ones((h, 1, 3))
    layers = {"interior": .3 + 0 * x, "window": .02 + .5 * x ** 2}
    photo = mt.a_srgb(.6 * (1.0 * layers["interior"] + .3 * layers["window"]))     # grey material .6, window at 30 %
    f = compare.solve_lights(layers, photo, [("wall", np.ones((h, w), bool))])
    assert .2 < f["window"] / f["interior"] < .5
    assert compare.solve_lights(layers, photo, [])["window"] == 1.0


def test_only_one_run_at_a_time(tmp_path):
    import common
    a, b = common.RunLock(tmp_path / "x.lock"), common.RunLock(tmp_path / "x.lock")
    assert a.take() and not b.take()
    a.release()
    assert b.take()
    b.release()


def test_common_color_of_a_furniture_set(tmp_path):
    import materials
    import numpy as np
    from PIL import Image
    img = np.zeros((60, 90, 3), np.uint8)
    img[:, :30], img[:, 30:60], img[:, 60:] = (60, 30, 10), (120, 60, 20), (240, 200, 150)
    objs = []
    for i, a in enumerate((900, 1800, 900)):
        m = np.zeros((60, 90), np.uint8)
        m[:, i * 30:(i + 1) * 30] = 255
        Image.fromarray(m).save(tmp_path / f"{i}.png")
        objs.append({"mask": str(tmp_path / f"{i}.png"), "area": a})
    c = np.array(materials.common_color(img, objs)) * 255
    Y = np.array([.2126, .7152, .0722])
    lum = lambda x: float(materials.to_linear(np.array(x) / 255) @ Y)
    assert abs(lum(c) - lum((120, 60, 20))) < .004 and c[0] > c[1] > c[2] > 20     # median level, hue of what is lit
    assert materials.common_color(img, []) is None


def test_vocabulary_resolves_competing_names(tmp_path):
    import layout as D
    import numpy as np
    from PIL import Image
    def mask(n, x0, x1):
        m = np.zeros((100, 100), np.uint8)
        m[20:80, x0:x1] = 255
        Image.fromarray(m).save(tmp_path / f"{n}.png")
        return str(tmp_path / f"{n}.png")
    def obj(q, mx=4):
        return {"id": q, "query": q, "route": "trellis", "template": None, "max": mx}
    objs = [obj("chair"), obj("armchair"), obj("stove", 1), obj("bed", 1)]
    A, B, C = mask("a", 0, 30), mask("b", 35, 60), mask("c", 65, 95)
    d = lambda q, p, m: {"label": q, "score": p, "mask": m, "bbox": [0, 0, 1, 1]}
    dets = [d("chair", .95, A), d("armchair", .83, A), d("armchair", .53, B), d("chair", .46, B), d("stove", .79, C), d("bed", .76, A)]
    r = D.dedupe(D.filter_dets(dets, objs, True, .5), objs, True)
    assert sorted((x["label"], x["score"]) for x in r) == [("chair", .46), ("chair", .95), ("stove", .79)]


def test_plant_and_its_pot_are_one_object(tmp_path):
    import layout as D
    import numpy as np
    from PIL import Image
    def det(n, query, x0, y0, x1, y1):
        m = np.zeros((100, 100), np.uint8)
        m[y0:y1, x0:x1] = 255
        Image.fromarray(m).save(tmp_path / f"{n}.png")
        return {"label": query, "score": .9, "mask": str(tmp_path / f"{n}.png"), "bbox": [x0, y0, x1, y1],
                "area": int((m > 0).sum()), "obj": {"kind": "plant", "query": query, "name": n}}
    plant, pot = det("plant", "potted plant", 30, 10, 60, 70), det("pot", "flower pot", 38, 70, 52, 90)
    far, other = det("pot2", "flower pot", 80, 70, 95, 90), det("ficus", "potted plant", 38, 70, 52, 90)
    r = D._with_pot([plant, pot, far])
    assert [x["label"] for x in r] == ["potted plant", "flower pot"]
    assert r[0]["bbox"] == [30, 10, 60, 90] and r[0]["area"] == 30 * 60 + 14 * 20 and r[1] is far
    assert len(D._with_pot([plant, other])) == 2     # two plants together are still two


def test_tall_plant_rests_on_the_floor_and_books_go_with_the_bookshelf(tmp_path):
    import layout as D
    import numpy as np
    from PIL import Image
    m = np.zeros((200, 100), bool)
    m[10:120, 10:90], m[120:190, 48:52] = True, True               # huge crown and barely a thread of trunk and pot
    Q = np.zeros((200, 100, 3))
    Q[..., 2] = np.linspace(2.0, 0.0, 200)[:, None]
    assert D._base_height(m, {"Q": Q}) < .2 < .45 < np.percentile(Q[m][:, 2], 2) + .2
    m[120:] = False
    assert D._base_height(m, {"Q": Q}) > .7                        # on a ledge it stays on the ledge
    def det(q, template, x0, y0, x1, y1):
        z = np.zeros((100, 100), np.uint8)
        z[y0:y1, x0:x1] = 255
        if q == "bookshelf":
            z[8:22, 55:95] = 0                                     # where the books are, the photo shows no furniture
        Image.fromarray(z).save(tmp_path / f"{q}{x0}.png")
        return {"label": q, "score": .9, "mask": str(tmp_path / f"{q}{x0}.png"), "bbox": [x0, y0, x1, y1]}
    objs = [{"id": q, "query": q, "route": "trellis", "template": t, "max": 9} for q, t in (("bookshelf", "bookshelf"), ("books", None))]
    dets = [det("bookshelf", "", 50, 0, 100, 100), det("books", "", 60, 10, 80, 20), det("books", "", 5, 50, 20, 60)]
    assert [(d["label"], d["bbox"][0]) for d in D._assign(dets, objs)] == [("bookshelf", 50), ("books", 5)]


def test_crop_with_context_erases_the_neighbours(tmp_path):
    import objects
    import numpy as np
    from PIL import Image
    for n, (a, b) in {"me": (20, 50), "neighbour": (60, 80)}.items():
        m = np.zeros((100, 100), np.uint8)
        m[20:80, a:b] = 255
        Image.fromarray(m).save(tmp_path / f"{n}.png")
    img = Image.new("RGB", (100, 100), (10, 120, 10))
    img.paste((250, 0, 0), (60, 20, 80, 80))
    o = {"kind": "vase", "mask": str(tmp_path / "me.png"), "bbox": [20, 20, 80, 80]}
    f = objects.crop(img, o, tmp_path / "r.png", margin=0, neighbours=[str(tmp_path / "neighbour.png")])
    r = np.asarray(Image.open(f))
    assert r[512, 200, 1] < 130 and np.allclose(r[512, 900], (10, 120, 10), atol=3)


def _fake_addon(answers):
    """Server with the MCP addon protocol; each connection uses up one answer (None = hangs up the connection)."""
    import json
    import socket
    import threading
    srv = socket.create_server(("127.0.0.1", 0))
    codes = []

    def loop():
        for r in answers:
            c, _ = srv.accept()
            with c:
                b = b""
                while True:
                    b += c.recv(65536)
                    try:
                        codes.append(json.loads(b)["params"]["code"])
                        break
                    except ValueError:
                        continue
                if r is not None:
                    t = json.dumps({"status": "success", "result": {"executed": True, "result": "hello\n##ESCENAS3D##" + json.dumps(r)}}).encode()
                    c.sendall(t[:9])
                    c.sendall(t[9:])
        srv.close()
    threading.Thread(target=loop, daemon=True).start()
    return srv.getsockname()[1], codes


def _selector(monkeypatch, port, mode="auto"):
    import common
    monkeypatch.setattr(common, "_blender_headless", lambda *a: "headless")
    return common.SelectorBlender({"blender": {"mode": mode, "mcp_port": port}}, lambda m: None)


FREE_BLENDER = {"reason": "", "version": "5.2", "release": False}


def test_blender_auto_uses_mcp_if_it_answers(monkeypatch):
    from pathlib import Path
    p, code_ = _fake_addon([FREE_BLENDER, {"error": ""}])
    s = _selector(monkeypatch, p)
    assert s.run({}, Path("x.py"), ["a b"], "mcp_test", 5).startswith("hello")
    assert s.summary["mcp_steps"] == 1 and s.summary["headless_steps"] == 0 and "a b" in code_[1]


def test_blender_auto_without_addon_goes_headless(monkeypatch):
    import socket
    from pathlib import Path
    with socket.create_server(("127.0.0.1", 0)) as x:
        p = x.getsockname()[1]
    s = _selector(monkeypatch, p)
    assert s.run({}, Path("x.py"), [], "mcp_test", 5) == "headless" and s.summary["warnings"]


def test_blender_does_not_touch_user_work(monkeypatch):
    from pathlib import Path
    p, code_ = _fake_addon([{**FREE_BLENDER, "reason": "a user file is open", "release": True}])
    s = _selector(monkeypatch, p)
    assert s.run({}, Path("x.py"), [], "mcp_test", 5) == "headless" and len(code_) == 1


def test_blender_failure_halfway_does_not_break_or_insist(monkeypatch):
    from pathlib import Path
    for r in (None, {"error": "Traceback..."}):
        p, code_ = _fake_addon([FREE_BLENDER, r])
        s = _selector(monkeypatch, p)
        assert [s.run({}, Path("x.py"), [], "mcp_test", 5) for _ in range(2)] == ["headless"] * 2
        assert s.summary["headless_steps"] == 2 and len(code_) == 2


def test_blender_headless_does_not_even_ask(monkeypatch):
    from pathlib import Path
    s = _selector(monkeypatch, 1, "headless")
    assert s.run({}, Path("x.py"), [], "mcp_test", 5) == "headless" and not s.summary["warnings"]


def test_common_color_takes_the_hue_of_the_lit_part(monkeypatch):
    import materials as mt
    cols = iter([[.66, .42, .22], [.36, .17, .03], [.35, .16, .03]])
    monkeypatch.setattr(mt, "mask_color", lambda *a: next(cols))
    monkeypatch.setattr(mt.geo, "load_mask", lambda r: None)
    c = mt.common_color(None, [{"mask": "", "area": a} for a in (10, 20, 10)])
    assert c[0] < .45 and 1 - c[2] / c[0] < .85


def test_fill_covers_what_is_not_floor():
    import materials as mt
    import numpy as np
    t = np.full((60, 60, 4), 255, np.uint8)
    t[..., :3] = 200
    t[20:30, :, :3], t[20:30, :, 3] = 0, 0
    assert mt.fill(t, 3).min() == 200


def test_grey_table_is_not_wood(tmp_path):
    import materials as mt
    import numpy as np
    from PIL import Image
    Image.fromarray(np.full((80, 80), 255, np.uint8)).save(tmp_path / "m.png")
    o = {"mask": str(tmp_path / "m.png"), "kind": "table", "template": "table", "description": "dining table"}
    img = np.full((80, 80, 3), (165, 150, 125), np.uint8)
    assert mt.for_object(o, img, None, tmp_path, {})[0]["top"].get("tex") is None
    img[40:, ::4] = (20, 20, 20)
    img[40:, 1::4] = 250
    assert mt.for_object(o, img, None, tmp_path, {})[1]["style"] == "dinette"


def test_fill_by_repeating_continues_the_pattern():
    import materials as mt
    import numpy as np
    y, x = np.mgrid[:384, :384]
    d = np.where((x // 64 + y // 64) % 2, 210, 120).astype(np.uint8)
    t = np.dstack([d, d, d, np.full_like(d, 255)])
    t[150:190, :300, :3], t[150:190, :300, 3] = 0, 0
    r = mt.fill_by_repeating(t, 4)
    assert np.corrcoef(r[150:190, 8:290, 0].ravel(), d[150:190, 8:290].ravel())[0, 1] > .8


def test_round_table_is_told_from_square():
    import layout as D
    import numpy as np
    from PIL import Image, ImageDraw
    c = {"W": 800, "H": 800, "f": 800.0}
    # camera at 1.4 m looking at +Y, 20 degrees down (x right, y down, z forward -> room)
    a = np.radians(20)
    R = np.array([[1, 0, 0], [0, -np.sin(a), np.cos(a)], [0, -np.cos(a), -np.sin(a)]])
    c["frame"] = {"R": R, "t": np.array([0, -2.0, 1.4])}

    def mask(p2, z=.5):
        q = (np.column_stack([p2, np.full(len(p2), z)]) - c["frame"]["t"]) @ R
        im = Image.new("L", (800, 800))
        ImageDraw.Draw(im).polygon([(800 * x / w + 400, 800 * y / w + 400) for x, y, w in q], fill=255)
        return np.asarray(im) > 127
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    red = np.column_stack([np.cos(t), np.sin(t)]) * .3
    assert D._is_round(mask(red), red, c, .5)
    for g in (0, 15, 30, 45):
        s = np.radians(g)
        cu = np.array([[-.3, -.3], [.3, -.3], [.3, .3], [-.3, .3]]) @ np.array([[np.cos(s), np.sin(s)], [-np.sin(s), np.cos(s)]])
        assert not D._is_round(mask(cu), cu, c, .5), g


def test_text_acts_as_inventory(tmp_path):
    import analysis
    t = "Un sillón de cuero, una mesita redonda con una lampara de mesa y dos plantas; estantería con libros"
    assert analysis.mentioned(t) == {"armchair", "coffee_table", "lamp", "plant", "bookshelf"}
    (tmp_path / "description.txt").write_text(t, encoding="utf-8")

    class NoLLM:
        def ask(self, *a, **k):
            return None
    r = {o["kind"]: o.get("mention", 0) for o in analysis.analyze(NoLLM(), [], tmp_path, print, True)["objects"]}
    assert r["armchair"] == 1 and r["chair"] == -1
    d = {o["kind"]: o["description"] for o in analysis.analyze(NoLLM(), [], tmp_path, print, True)["objects"]}
    assert d["coffee_table"] == "round coffee table"
    r = {o["kind"]: o.get("mention", 0) for o in analysis.analyze(NoLLM(), [], tmp_path, print, False)["objects"]}
    assert r["chair"] == 0


def test_two_very_different_sizes_are_two_models():
    import layout as D
    os_ = [{"object_id": "plant", "unique": False, "route": "trellis", "size": [.4, .4, z]} for z in (1.44, .14, 1.3, .16)]
    D._number(os_)
    assert [o["asset"] for o in os_] == ["plant", "plant_kind2", "plant", "plant_kind2"]


def test_flatten_removes_patches_and_keeps_the_pattern():
    import materials as mt
    import numpy as np
    from PIL import Image
    y, x = np.mgrid[:256, :256]
    base = np.where((x // 8) % 2, 150, 110).astype(float)
    a = np.dstack([base * (1 + .3 * np.sin(x / 256 * 2 * np.pi)), base, base]).clip(0, 255).astype(np.uint8)
    r = np.asarray(mt.flatten(Image.fromarray(a))).astype(float)
    columns = r[:, :, 0].reshape(256, 16, 16).mean((0, 2))
    assert np.ptp(columns) < 40 and r[..., 1].std() > 12


def test_library_model_takes_the_scene_height():
    import objects
    import numpy as np
    pts = np.random.default_rng(0).uniform([0, 0, 0], [.3, .3, .8], (5000, 3))
    assert abs(objects.base_scale([{"size": [.6, .6, 1.44]}], pts) - 1.8) < .02
    assert objects.base_scale([{"size": [.6, .6, .82]}], pts) == 1.0


def test_the_llm_names_cabinets_however_it_likes(tmp_path):
    import analysis

    class LLM:
        def ask(self, *a, **k):
            return {"objects": [{"name": n, "query": q, "instances": 3} for n, q in
                                (("tall_cabinet_", "cabinet"), ("stove", "stove"), ("table", "dining table"))]}
    r = {o["kind"]: o for o in analysis.analyze(LLM(), [], tmp_path, print)["objects"]}
    assert r["tall_cabinet"]["max"] == 24 and "base_cabinet" in r
    assert analysis.kind_of("kitchen base cabinet") == "base_cabinet" and analysis.kind_of("gabinete inferior") == "base_cabinet"
    assert analysis.kind_of("wooden wall cabinet") == "tall_cabinet"


def test_brief_does_not_repeat_llm_ornaments():
    import objects
    assert objects.brief("jar", "cream ceramic lidded jar with painted orange butterfly motif") == "lidded jar"
    assert objects.brief("chair", "green upholstered vinyl chair with chrome frame") == "upholstered chair made of vinyl with chrome parts"
    assert objects.brief("rooster", "small ceramic rooster figurine with red comb and multicolor body") == "rooster"


def test_color_distance_prefers_the_similar_reference(tmp_path):
    import objects
    from PIL import Image
    for n, c in {"photo": (70, 60, 20), "green": (90, 95, 40), "chrome": (180, 180, 185)}.items():
        im = Image.new("RGB", (256, 256), "white")
        im.paste(c, (60, 60, 200, 200))
        im.save(tmp_path / f"{n}.png")
    d = {n: objects.color_distance(tmp_path / f"{n}.png", tmp_path / "photo.png") for n in ("green", "chrome")}
    assert d["green"] * 2 < d["chrome"]


def test_request_with_extra_fields():
    import brain
    p = brain.openai_request({"base_url": "http://x/v1", "extra": {"reasoning_effort": "none"}}, "m", "s", "p", [], 10)
    assert p["json"]["reasoning_effort"] == "none"


def test_a_jar_is_a_solid_of_revolution_and_a_box_is_not():
    import objects
    import numpy as np
    a = np.random.default_rng(0).uniform(0, 2 * np.pi, 6000)
    z = np.linspace(0, 1, 6000)
    assert objects.is_revolved(np.column_stack([np.cos(a), np.sin(a), z]))
    q = np.random.default_rng(1).uniform(-1, 1, (6000, 3))
    assert not objects.is_revolved(q)


def test_cabinet_set_names_exist_in_the_catalog():
    assert all(analysis.CATALOG[k]["template"] == "cabinet" for k in common.CABINETS)


def test_photo_textures_is_on_by_default_and_the_cli_turns_it_off(monkeypatch, tmp_path):
    from common import load_config
    assert load_config().get("photo_textures") is True
    seen = {}
    monkeypatch.setattr(scene, "pending", lambda: [])
    monkeypatch.setattr(scene, "load_config", lambda: seen.setdefault("cfg", load_config()))
    monkeypatch.setattr(sys, "argv", ["scene.py", "--no-photo-textures"])
    scene.main()
    assert seen["cfg"]["photo_textures"] is False
