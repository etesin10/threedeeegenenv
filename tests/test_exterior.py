"""Exteriors: geometry and rules, without models or Blender."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import analysis  # noqa: E402
import scene  # noqa: E402
import exterior as X  # noqa: E402


def mask(tmp_path, name, m):
    f = tmp_path / f"{name}.png"
    Image.fromarray((m * 255).astype(np.uint8)).save(f)
    return str(f)


def det(tmp_path, label, m, p=.9, n=0):
    ys, xs = np.where(m)
    return {"label": label, "score": p, "mask": mask(tmp_path, f"{label}{n}".replace(" ", "_"), m),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "area": int(m.sum())}


def test_wide_sky_is_exterior_and_window_is_not(tmp_path):
    sky, window = np.zeros((100, 200), bool), np.zeros((100, 200), bool)
    sky[:30] = True
    window[20:60, 20:70] = True
    assert X.is_exterior([det(tmp_path, "sky", sky)], 100, 200)
    assert not X.is_exterior([det(tmp_path, "sky", window, n=1)], 100, 200)
    assert not X.is_exterior([], 100, 200)


def test_share_out_prefers_the_specific_name(tmp_path):
    m = np.zeros((100, 100), bool)
    m[20:80, 30:60] = True
    r = X.assign([det(tmp_path, "tree", m, .90), det(tmp_path, "conifer tree", m, .88)], X.vocabulary())
    assert [d["obj"]["kind"] for d in r] == ["conifer"]


def test_share_out_car_that_is_suv(tmp_path):
    m = np.zeros((100, 100), bool)
    m[40:80, 10:90] = True
    r = X.assign([det(tmp_path, "car", m, .92), det(tmp_path, "suv", m, .7)], X.vocabulary())
    assert [d["obj"]["kind"] for d in r] == ["suv"]


@pytest.mark.parametrize("rgb,name", [((240, 240, 238), "white"), ((190, 25, 35), "red"), ((25, 25, 27), "black"), ((90, 92, 95), "gray"), ((30, 60, 140), "blue")])
def test_car_color(rgb, name):
    img = np.zeros((40, 60, 3), np.uint8) + np.array(rgb, np.uint8)
    assert X.car_color(img, np.ones((40, 60), bool)) == name


def test_thin_leaf_tells_vertical():
    img = np.zeros((80, 80, 3), np.uint8)
    img[:, ::6] = 200
    m = np.ones((80, 80), bool)
    assert X._thin_sheet(img, m) and not X._thin_sheet(img.transpose(1, 0, 2), m)


def test_outline_and_simplify():
    m = np.zeros((60, 60), bool)
    m[10:40, 15:50] = True
    c = X._outline(m)
    assert 4 <= len(c) <= 14 and abs(np.ptp(c[:, 0]) - 34) < 2
    p = np.column_stack([np.linspace(0, 10, 50), np.r_[np.zeros(25), np.ones(25)]])
    assert len(X._simplify(p, .1)) <= 5


def test_windows_of_one_storey_share_height():
    hs = [{"vol": 0, "kind": "window", "z0": z, "z1": z + 1.5, "u0": i * 3, "u1": i * 3 + 2} for i, z in enumerate((1.0, 1.1, 1.05, 4.0))]
    X._match(hs)
    assert len({h["z0"] for h in hs[:3]}) == 1 and hs[3]["z0"] == 4.0


def test_scale_per_axis():
    e = {"objects": [{"asset": "rock_a", "route": "template", "size": [1.0, .5, .4]}, {"asset": "car", "route": "trellis", "size": [2, 4, 1.5]}]}
    X.scale_instances(e, {"rock_a": [.5, .5, .4]})
    assert e["objects"][0]["scale3"] == [2.0, 1.0, 1.0] and "scale3" not in e["objects"][1]


def test_build_synthetic_scene(tmp_path):
    """Flat ground, facade at 20 m and a bush at 5 m: a building, its size and the plant in its place come out."""
    H, W, f, height = 240, 400, 200.0, 1.6
    v, u = np.mgrid[:H, :W] + .5
    x, y = (u - W / 2) / f, (v - H / 2) / f
    zs = np.where(y > 1e-6, height / np.maximum(y, 1e-6), np.inf)
    facade = (zs > 20) & (y * 20 > height - 8) & (np.abs(x * 20) < 8)
    z = np.where(facade, 20.0, np.where(zs < 60, zs, np.nan))
    arb = (np.abs(x * 5 - 1) < .5) & (y * 5 > height - .8) & (y * 5 < height)
    z = np.where(arb, 5.0, z)
    P = np.stack([x * z, y * z, z], -1)
    img = np.full((H, W, 3), 120, np.uint8)
    sky = ~np.isfinite(z)
    ds = X.assign([det(tmp_path, "building", facade & ~arb), det(tmp_path, "asphalt parking lot", (zs < 20) & ~arb), det(tmp_path, "bush", arb),
                     det(tmp_path, "sky", sky)], X.vocabulary())
    e = X.build(P, f, ds, {}, img, log=lambda *_: None)
    b = e["exterior"]["buildings"][0]["volumes"][0]
    assert b["face"] == "front" and abs(b["flat"] - 20) < .6 and abs(b["u1"] - b["u0"] - 16) < 1
    assert abs(max(p[1] for p in b["profile"]) - 8) < .6
    o = next(o for o in e["objects"] if o["category"] == "plant")
    assert abs(o["pos"][0] - 1) < .4 and abs(o["pos"][1] - 5) < 1.2 and .5 < o["size"][2] < 1.1
    t = e["exterior"]["terrain"]
    assert len(t["category"]) == len(t["x"]) - 1 and len(t["category"][0]) == len(t["y"]) - 1


def test_lamp_lit_only_if_it_is_the_lightest(tmp_path):
    img = np.full((100, 100, 3), 60, np.uint8)
    m = np.zeros((100, 100), bool)
    m[20:80, 40:60] = True
    o = {"kind": "lamp", "mask": mask(tmp_path, "lamp", m), "size": [.3, .3, .5]}
    assert scene._lit(img, o) is None
    img[20:50, 40:60] = (255, 235, 190)
    l = scene._lit(img, o)
    assert l and l["color"][0] > l["color"][2] and l["watts"] > 5


def test_lights_for_unreal():
    e = {"exterior": {"sun_elevation": 48}, "objects": [{"pos": [1, 2, 0], "size": [.3, .3, .5], "light": {"z": .8, "color": [1, .8, .6], "watts": 20}}]}
    r = scene.unreal_lights(e)
    assert [x["kind"] for x in r] == ["sun", "lamp"] and r[0]["rotation"]["pitch"] == -48
    assert r[1]["position"] == [100, -200, 40.0]


def test_vocabulary_has_the_catalog_fields():
    v = X.vocabulary()
    assert len({o["query"] for o in v}) == len(v)
    assert set(analysis._input(None, "x", "y", {})) <= set(v[0]) | {"max"}


def test_redo_does_not_generate_one_car_per_color():
    e = {"objects": [{"asset": "car_suv_red", "asset_base": "car_suv"}, {"asset": "car_suv_gray", "asset_base": "car_suv"}, {"asset": "rock_a"}]}
    assert scene._unpainted(e, {"car_suv_red"}) >= {"car_suv"}
    assert [o["asset"] for o in e["objects"]] == ["car_suv", "car_suv", "rock_a"]


def test_bridge_fit_ignores_outliers():
    t = np.linspace(-20, 20, 60)
    y = .01 * t ** 2 + 3
    y[::9] += 15                                          # MoGe misses on a thin railing
    assert np.allclose(np.polyval(X._fit(t, y), t), .01 * t ** 2 + 3, atol=.05)


def test_a_tree_standing_on_the_bridge_mask_is_behind_it():
    s = np.zeros((100, 100), bool)
    s[60:80] = True                                       # the bridge
    m = np.zeros_like(s)
    m[30:59, 40:50] = True                                # a crown that ends on the railing
    assert X._behind(m, s, [40, 30, 50, 59])
    assert not X._behind(m, s, [40, 10, 50, 30])          # ends on sky or ground: it is where it is


def test_girder_bottom_ignores_what_hangs_below():
    t = np.linspace(-30, 30, 80)
    z = -.002 * t ** 2 + 2.0
    z[5:20] -= 3.0                                        # a pier and its cap, joined to the girder in the mask
    assert np.allclose(np.polyval(X._fit_upper(t, z), t), -.002 * t ** 2 + 2.0, atol=.1)


def test_steps_find_the_levels_of_a_stepped_girder_and_ignore_a_smooth_one():
    z = np.concatenate([np.full(6, -2.0), np.full(8, -1.4), np.full(10, -.9), np.full(8, -1.4), np.full(6, -2.0)])
    s = X._steps(z + np.random.default_rng(0).normal(0, .03, len(z)))
    assert s is not None and len(np.unique(np.round(s, 1))) == 3
    assert X._steps(np.linspace(-1.2, -1.0, 40)) is None


class _FlatView:
    frame = {"t": [0.0, 0.0, 1.7]}

    def z(self, y):
        return 0.0 * np.asarray(y)


def test_known_bridge_takes_span_rise_and_depth_from_the_document():
    P = np.column_stack([np.linspace(-20, 25, 30), np.full(30, 40.0)])
    b = {"axis": np.column_stack([P, np.full(30, 4.0), np.full(30, 2.5)]).tolist(), "inward": [[0, 1]] * 30, "width": 3.6,
         "piers": [], "rail": 1.1}
    k = {"span_m": 80, "rise_to_span": .05, "span_to_depth": 65, "girder_steps": 3}
    r = X._known_bridge(b, k, _FlatView())
    A = np.array(r["axis"])
    assert abs(np.linalg.norm(A[-1, :2] - A[0, :2]) - 80) < .5
    assert abs((A[:, 2].max() - A[[0, -1], 2].max()) - 4.0) < .2          # rise = span / 20
    mid = len(A) // 2
    assert abs(A[mid, 2] - .25 - A[mid, 3] - 80 / 65) < .05                # depth at mid-span = span / 65
    assert (A[0, 2] - A[0, 3]) > 1.8 * (A[mid, 2] - A[mid, 3])             # deeper at the ends
    assert len(r["abutments"]) == 2 and r["piers"] == []


def test_terrain_frame_turns_the_scene_so_the_bridge_and_the_view_match_the_map():
    import terrain
    s = {"exterior": {"bridges": [{"axis": [[-10, 50, 0, 0], [10, 50, 0, 0]]}]}}      # the bridge runs across the photo
    f = terrain.frame(s, {"bearing_deg": 90, "view_bearing_deg": 0})               # really west-east, and the photo looks north
    R = terrain._rot(f["angle"])
    assert np.allclose(R @ [0, 1], [0, 1], atol=1e-6) and np.allclose(R @ [1, 0], [1, 0], atol=1e-6)
    f = terrain.frame(s, {"bearing_deg": 0, "view_bearing_deg": 90})              # north-south, the photo looks east
    assert np.allclose(terrain._rot(f["angle"]) @ [0, 1], [1, 0], atol=1e-6)


def test_mapped_bridge_is_straight_level_and_symmetric_between_the_map_ends():
    b = {"width": 3.6, "rail": 1.1, "axis": [[0, 0, 0, 0]], "inward": [[0, 1]], "piers": []}
    k = {"span_m": 80, "rise_to_span": .05, "span_to_depth": 65, "girder_steps": 3}
    ground = lambda x, y: np.where(np.asarray(x) < 45, -5.0, 1.0)            # one bank lower than the other
    r = X.mapped_bridge(b, k, [(0, 0), (90, 0)], ground)
    A, IN = np.array(r["axis"]), np.array(r["inward"])
    assert np.allclose(A[:, 1] + IN[:, 1] * 1.8, 0, atol=1e-6)             # centred on the map's line, straight
    s0, s1 = r["supports"]
    assert abs(A[s0, 2] - A[s1, 2]) < 1e-6                                  # both span ends at one level
    mid = (s0 + s1) // 2
    assert abs(A[mid, 2] - A[s0, 2] - 4.0) < .2                             # rise = span / 20
    assert A[s0, 3] > 1.0 and r["piers"] == [] and len(r["abutments"]) == 2   # clear of the higher bank, no river piers
