"""What makes it work on another PC: layered configuration, model download, ComfyUI client and clean shutdowns. No network."""
import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import brain  # noqa: E402
import comfy_client  # noqa: E402
import check_setup  # noqa: E402
import common  # noqa: E402
import download_models as dm  # noqa: E402
import scene  # noqa: E402
import objects as ob  # noqa: E402
import vision  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def server():
    """Local server that answers with `s.route(method, path, headers, body) -> (code, headers, bytes)`."""
    s = NS(requested=[])

    class H(BaseHTTPRequestHandler):
        def _ir(self):
            n = int(self.headers.get("Content-Length") or 0)
            b = self.rfile.read(n)
            s.requested.append((self.command, self.path))
            code_, cab, body = s.route(self.command, self.path.split("?")[0], self.headers, b)
            self.send_response(code_)
            for k, v in {"Content-Length": str(len(body)), **cab}.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        do_GET = do_POST = do_HEAD = _ir

        def log_message(self, *a):
            pass
    h = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=h.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{h.server_port}"
    yield s
    h.shutdown()


# ---------------------------------------------------------------- configuration
def test_local_config_only_changes_its_own_keys():
    base = {"llm": {"provider": "lmstudio", "timeout_s": 9}, "a": 1}
    r = common.merge(base, {"llm": {"provider": "none"}, "b": 2})
    assert r == {"llm": {"provider": "none", "timeout_s": 9}, "a": 1, "b": 2}
    assert base["llm"]["provider"] == "lmstudio"
    assert common.merge(base, None) == base


def test_local_config_is_read_and_errors_are_reported(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text((ROOT / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    (tmp_path / "config.local.yaml").write_text("blender: {exe: D:/b/blender.exe}", encoding="utf-8")
    c = common.load_config()
    assert c["blender"]["exe"] == "D:/b/blender.exe" and c["blender"]["mcp_port"] == 9876
    (tmp_path / "config.local.yaml").write_text("blender: [", encoding="utf-8")
    with pytest.raises(SystemExit, match="config.local.yaml"):
        common.load_config()


def test_picks_the_newest_blender(tmp_path, monkeypatch):
    for v in ("4.5", "5.2", "5.10"):
        d = tmp_path / "Blender Foundation" / f"Blender {v}"
        d.mkdir(parents=True)
        (d / "blender.exe").touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramW6432", raising=False)
    assert "5.10" in common.find_blender()


def test_nothing_versioned_depends_on_this_pc():
    bad = ("Pipeline3D" + "/", "Pipeline3D" + "\\", "Users" + "\\", "Users" + "/")
    for f in [*ROOT.glob("scripts/**/*.py"), *ROOT.glob("*.cmd"), *ROOT.glob("scripts/*.cmd"), ROOT / "config.yaml", ROOT / "config.local.example.yaml"]:
        t = f.read_text(encoding="utf-8")
        assert not [m for m in bad if m in t], f


def test_all_code_is_documented():
    import ast
    for f in ROOT.glob("scripts/**/*.py"):
        a = ast.parse(f.read_text(encoding="utf-8"))
        assert ast.get_docstring(a), f
        for n in a.body + [m for c in a.body if isinstance(c, ast.ClassDef) for m in c.body]:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                assert ast.get_docstring(n), f"{f.name}: {n.name}"


# ---------------------------------------------------------------- models
def test_download_in_chunks_and_resume(server, tmp_path, monkeypatch):
    data = bytes(range(256)) * 40
    sha = hashlib.sha256(data).hexdigest()

    def route(method, path_, cab, _):
        if method == "HEAD":
            return 200, {"x-linked-size": str(len(data)), "x-linked-etag": f'"{sha}"'}, b""
        a, b = cab["Range"][6:].split("-")
        return 206, {}, data[int(a):int(b) + 1]
    server.route = route
    monkeypatch.setattr(dm, "HF", server.url + "/{}/{}")
    monkeypatch.setattr(dm, "CHUNK", 1000)
    monkeypatch.setitem(dm.MODELS, "vae/x.safetensors", ("yo/x", "x", len(data)))
    d = tmp_path / "vae" / "x.safetensors"
    d.parent.mkdir()
    part = d.with_name(d.name + ".part")               # a cut download, with the first two chunks
    part.write_bytes(data[:2000] + bytes(len(data) - 2000))
    common.save_json(d.with_name(d.name + ".part.json"), [0, 1000])
    dm.download("vae/x.safetensors", d)
    assert d.read_bytes() == data and not part.exists()
    assert len([p for p in server.requested if p[0] == "GET"]) == len(range(0, len(data), 1000)) - 2
    assert dm.installed("vae/x.safetensors", [d]) == d


def test_a_damaged_download_is_not_accepted(server, tmp_path, monkeypatch):
    server.route = lambda m, *_: (200, {"x-linked-size": "5", "x-linked-etag": "0" * 64}, b"") if m == "HEAD" else (206, {}, b"hola!")
    monkeypatch.setattr(dm, "HF", server.url + "/{}/{}")
    monkeypatch.setitem(dm.MODELS, "vae/x.safetensors", ("yo/x", "x", 5))
    with pytest.raises(RuntimeError, match="damaged"):
        dm.download("vae/x.safetensors", tmp_path / "x.safetensors")
    assert not (tmp_path / "x.safetensors").exists()


def test_config_models_can_be_downloaded():
    c = common.load_config(ROOT / "config.yaml")
    wants = {*c["models"].values(), c["vision"]["sam3"], c["vision"]["moge"]}
    assert wants == {m.split("/")[1] for m in dm.MODELS}


def test_check_says_what_is_missing(monkeypatch):
    c = common.load_config(ROOT / "config.yaml")
    c["blender"]["exe"], c["comfyui"]["url"], c["llm"]["provider"] = "", "http://127.0.0.1:9", "none"
    monkeypatch.delenv("COMFY_MODELS", raising=False)
    r = {q.split(" ")[0]: n for n, q, _ in check_setup.review(c)}
    assert r["Blender"] == "missing" and r["ComfyUI"] == "missing" and r["Models"] == "warning" and r["LLM:"] == "ok"
    assert {"SAM3_Detect", "MoGeInference", "SaveImage"} <= check_setup.required_nodes()


# ---------------------------------------------------------------- ComfyUI and LM Studio
def test_comfyui_client_downloads_the_results(server):
    outputs = {"7": {"images": [{"filename": "a.png", "subfolder": "escenas3d", "type": "output"}, {"filename": "b.png", "subfolder": "", "type": "temp"}]}}
    server.route = lambda m, c, *_: (200, {}, {
        "/system_stats": b"{}", "/prompt": b'{"prompt_id": "p"}', "/view": b"image",
        "/history/p": json.dumps({"p": {"status": {"completed": True}, "outputs": outputs}}).encode()}[c])
    client = comfy_client.Comfy({"comfyui": {"url": server.url}}, lambda *_: None)
    fs = client.collect(client.run({}, 10), (".png",))
    assert [f.name for f in fs] == ["a.png"] and fs[0].read_bytes() == b"image"


def test_if_comfyui_crashes_it_does_not_look_like_an_empty_photo(monkeypatch, tmp_path):
    def cae(*a):
        raise comfy_client.ComfyError("fallen")
    monkeypatch.setattr(vision, "_segment_batch", cae)
    cfg = {"vision": {"detection_threshold": .5}}
    is_alive = NS(upload_image=lambda p: "x", alive=lambda: True)
    assert vision.segment(is_alive, cfg, tmp_path / "f.png", [("chair", 1)], tmp_path / "m") == []      # the label fails, not the server
    with pytest.raises(comfy_client.ComfyError):
        vision.segment(NS(upload_image=lambda p: "x", alive=lambda: False), cfg, tmp_path / "f.png", [("chair", 1)], tmp_path / "m")


def test_if_lmstudio_was_empty_it_is_left_empty(tmp_path):
    g = brain.LMStudioManager(str(tmp_path), log=lambda *_: None)
    g.STATE_FILE, hay, orders = tmp_path / "e.json", [], []

    def run(*a, **k):
        orders.append(a)
        if a[0] == "load":
            hay.append({"modelKey": a[1], "contextLength": 8})
        return ""
    g._run, g.loaded = run, lambda: list(hay)
    g.ensure("vision")
    g.restore()
    assert orders[-1] == ("unload", "vision") and not g.STATE_FILE.exists()


@pytest.mark.parametrize("c,ok", [
    ("    bpy.ops.export_mesh.stl()", False), ("    o = bpy.ops\n    o.image.save_as()", False), ("    bpy.ops.mesh.primitive_cube_add()", True),
    ("    bmesh.ops.create_cube(None, size=1)", True), ("    from bpy import ops", False), ("    import bpy.ops as x", False)])
def test_llm_code_only_uses_mesh_operators(c, ok):
    assert (ob.validate_code("import bpy, bmesh\ndef build(w, d, h):\n" + c) is None) == ok


def test_ctrl_c_leaves_the_pc_as_it_was(monkeypatch, tmp_path):
    import api_processes
    done_list = []
    c = NS(report={"history": [], "times_s": {}, "error": "old_"}, tmp=tmp_path, output=tmp_path, log=lambda *_: None, blender=NS(summary={}),
           comfy=NS(url="u", free_memory=lambda: done_list.append("free")), brain=NS(calls=[], lm=NS(restore=lambda m: done_list.append("lm"))))

    def cuts(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(scene, "Ctx", lambda *a: c)
    monkeypatch.setattr(scene, "build_graph", cuts)
    monkeypatch.setattr(api_processes, "clean_comfy", lambda *a: done_list.append("comfy"))
    with pytest.raises(KeyboardInterrupt):
        scene.process({"llm": {"provider": "none"}}, "x", "never")
    i = common.read_json(tmp_path / "report.json")
    assert done_list == ["comfy", "free", "lm"] and i["status"] == "interrupted" and "error" not in i
