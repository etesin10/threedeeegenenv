"""Local API: contract, queue and downloads, with a simulated pipeline (no GPU or services)."""
import io
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import api  # noqa: E402
import api_queue  # noqa: E402
import api_processes  # noqa: E402
import scene  # noqa: E402
from common import RunLock, load_config  # noqa: E402

FAKE_PIPELINE = '''
import json, pathlib, subprocess, sys, time
a = sys.argv; n = a[a.index("--scene") + 1]; root = pathlib.Path(__file__).parent
d = root / "output" / n; (d / "objects" / "chair").mkdir(parents=True, exist_ok=True); (d / "work").mkdir(exist_ok=True)
with open(root / "order.txt", "a") as f: f.write(" ".join(a[1:]) + "\\n")
print("[10:00:00] == prepare", flush=True)
i = {"status": "in_progress", "times_s": {"prepare": 0.1}}
(d / "report.json").write_text(json.dumps(i))
print("[10:00:01] == measure", flush=True)
if (root / "wait").exists():
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); (root / "grandchild.txt").write_text(str(grandchild.pid))
while (root / "wait").exists(): time.sleep(.02)
if "dies" in n: print("out of memory"); sys.exit(9)
pause = "pauses" in a and "--resume" not in a
i.update(status="error" if "fails" in n else "paused_blockout" if pause else "ok", total_s=1, score=8)
if "fails" in n: i["error"] = "RuntimeError: no camera"
(d / "scene.blend").write_bytes(b"blend"); (d / "scene.blend1").write_bytes(b"x"); (d / "work" / "scene.json").write_text("{}")
(d / "objects" / "chair" / "SM_chair.fbx").write_bytes(b"fbx")
(d / "report.json").write_text(json.dumps(i))
sys.exit(i["status"] == "error")
'''


def photo(fmt="PNG", side=80):
    b = io.BytesIO()
    Image.new("RGB", (side, side), "red").save(b, fmt)
    return b.getvalue()


@pytest.fixture
def e(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE_PIPELINE, encoding="utf-8")
    (tmp_path / "output").mkdir()

    class E:
        root = tmp_path

        def job_queue(self):
            return api_queue.JobQueue(tmp_path / "api", [sys.executable, "-u", str(tmp_path / "fake.py")], .05,
                                 tmp_path / "input", tmp_path / "output", tmp_path / "run.lock",
                                 [sys.executable, "-c", "open('clean.txt', 'a').write('x')".replace("clean.txt", (tmp_path / "clean.txt").as_posix())])

        def client(self):
            return TestClient(api.create_app(self.job_queue(), load_config()), base_url="http://127.0.0.1")

        def retain(self, si=True):
            (tmp_path / "wait").touch() if si else (tmp_path / "wait").unlink()
    return E()


def wait(c, id, *statuses, seg=15):
    end = time.time() + seg
    while time.time() < end:
        t = c.get(f"/scenes/{id}").json()
        if t["status"] in statuses:
            return t
        time.sleep(.03)
    raise AssertionError(t)


def submit(c, name=None, **d):
    d.setdefault("llm", "none")
    return c.post("/scenes", files={"photos": ("x.png", photo())}, data={**({"name": name} if name else {}), **d})


def test_stages_are_the_pipeline_ones():
    assert api_queue.STAGES == scene.STAGES


def test_from_photo_to_result(e):
    with e.client() as c:
        r = submit(c, "Retró Kitchen", notes="50s style")
        assert r.status_code == 202 and r.json()["name"] == "retro_kitchen"
        t = wait(c, r.json()["id"], "done", "error")
        assert t["status"] == "done" and t["score"] == 8 and t["stages_done"] == {"prepare": .1}
        assert {p.name for p in (e.root / "input/retro_kitchen").iterdir()} == {"reference.png", "notes.txt"}
        res = c.get(t["links"]["result"]).json()
        assert {a["path"] for a in res["files"]} == {"scene.blend", "report.json", "objects/chair/SM_chair.fbx"}
        assert all(c.get(a["url"]).status_code == 200 for a in res["files"])
        assert c.get(t["links"]["result"] + "/scene.blend").content == b"blend"
        assert "== measure" in c.get(t["links"]["log"]).text
        assert "--scene retro_kitchen --llm none --review-mode never --blender auto" in (e.root / "order.txt").read_text()


def test_text_only(e):
    with e.client() as c:
        t = c.post("/scenes", data={"text": "a café with chairs", "llm": "none"}).json()
        assert (e.root / "input" / t["name"] / "description.txt").read_text(encoding="utf-8") == "a café with chairs"


@pytest.mark.parametrize("data,code", [
    ({}, 422), ({"text": "  "}, 422), ({"text": "x", "llm": "invented"}, 422), ({"text": "x", "llm": "claude"}, 422),
    ({"text": "x", "review_mode": "sometimes"}, 422), ({"text": "x", "name": "con"}, 422), ({"text": "x", "name": "///"}, 422)])
def test_contract_rejects(e, data, code):
    with e.client() as c:
        assert c.post("/scenes", data={"llm": "none", **data}).status_code == code
        assert not (e.root / "input").exists() and c.get("/scenes").json() == []


def test_bad_photos_and_photo_with_text(e):
    with e.client() as c:
        def f(b, **d):
            return c.post("/scenes", files={"photos": ("x.png", b)}, data={"llm": "none", **d}).status_code
        assert f(b"hello") == 422 and f(photo("GIF")) == 422 and f(photo(side=10)) == 422 and f(photo(), text="x") == 422


def test_extension_comes_from_content(e):
    with e.client() as c:
        t = c.post("/scenes", files=[("photos", ("../../a.png", photo("JPEG"))), ("photos", ("b.png", photo()))], data={"llm": "none"}).json()
        assert {p.name for p in (e.root / "input" / t["name"]).iterdir()} == {"reference.jpg", "view_2.png"}


def test_does_not_overwrite_an_existing_scene(e):
    (e.root / "output" / "old").mkdir()
    with e.client() as c:
        assert submit(c, "old").status_code == 409
        assert submit(c, "new").status_code == 202 and submit(c, "new").status_code == 409


def test_one_at_a_time_and_cancel(e):
    e.retain()
    with e.client() as c:
        a, b, d = (submit(c, n).json()["id"] for n in ("a", "b", "d"))
        assert wait(c, a, "running")
        time.sleep(.5)
        assert c.get(f"/scenes/{a}").json()["stage"] == "measure"
        assert [c.get(f"/scenes/{x}").json()["position"] for x in (b, d)] == [1, 2]
        assert c.get(f"/scenes/{b}/result").status_code == 409
        assert c.delete(f"/scenes/{a}").status_code == 409
        assert c.delete(f"/scenes/{b}").json()["status"] == "cancelled" and not (e.root / "input/b").exists()
        e.retain(False)
        wait(c, d, "done")
        assert [x.split()[1] for x in (e.root / "order.txt").read_text().splitlines()] == ["a", "d"]


def test_errors_with_reason(e):
    with e.client() as c:
        a, b = submit(c, "fails").json()["id"], submit(c, "dies").json()["id"]
        assert wait(c, a, "error")["error"] == "RuntimeError: no camera"
        assert "out of memory" in wait(c, b, "error")["error"]


def test_pause_and_resume(e):
    with e.client() as c:
        t = submit(c, "p", review_mode="pauses").json()
        t = wait(c, t["id"], "paused")
        assert t["reason"] == "blockout"
        assert c.post(t["links"]["resume"]).status_code == 202
        wait(c, t["id"], "done")
        assert c.post(f"/scenes/{t['id']}/resume").status_code == 409


def test_waits_if_another_scene_runs_outside(e):
    x = RunLock(e.root / "run.lock")
    assert x.take()
    with e.client() as c:
        id = submit(c, "a").json()["id"]
        time.sleep(.4)
        t = c.get(f"/scenes/{id}").json()
        assert t["status"] == "queued" and "wait" in t["reason"] and c.get("/health").json()["busy"]
        x.release()
        assert wait(c, id, "done")["reason"] is None


def is_alive(pid):
    if sys.platform == "win32":
        import subprocess
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    import os
    try:
        os.kill(pid, 0)
        return "Z" not in Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except OSError:
        return False


def until(f, seg=10):
    end = time.time() + seg
    while not f():
        assert time.time() < end
        time.sleep(.05)


def test_on_close_cuts_everything_and_does_not_rerun_by_itself(e):
    e.retain()
    grandchild = e.root / "grandchild.txt"
    with e.client() as c:
        a, b = submit(c, "a").json()["id"], submit(c, "b").json()["id"]
        until(lambda: grandchild.exists() and grandchild.read_text())
        pid = int(grandchild.read_text())
        assert is_alive(pid)
    until(lambda: not is_alive(pid))                        # also what the pipeline had started
    until((e.root / "clean.txt").exists)
    e.retain(False)
    with e.client() as c:
        t = c.get(f"/scenes/{a}").json()
        assert t["status"] == "interrupted" and "measure" in t["reason"]
        wait(c, b, "done")                      # the queue goes on, but what was interrupted does not
        assert c.get(f"/scenes/{a}").json()["status"] == "interrupted"
        assert c.post(t["links"]["retry"]).status_code == 202
        wait(c, a, "done")
        assert (e.root / "order.txt").read_text().splitlines()[-1].endswith("--resume")
        assert c.post(f"/scenes/{a}/retry").status_code == 409


def test_if_the_api_died_suddenly(e):
    q = e.job_queue()
    t = q.enqueue("a", {"llm": "none", "review_mode": "never", "blender": "auto"}, [])
    q._switch(t["id"], status="running", started=time.time())
    with e.client() as c:
        assert c.get(f"/scenes/{t['id']}").json()["status"] == "interrupted"
        until((e.root / "clean.txt").exists)


def test_closing_with_nothing_running_does_not_clean(e):
    with e.client() as c:
        wait(c, submit(c, "a").json()["id"], "done")
        time.sleep(.3)
    assert not (e.root / "clean.txt").exists()


def test_shutdown_over_http(e):
    app = api.create_app(e.job_queue(), load_config())
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.post("/shutdown").status_code == 501
        warnings = []
        app.state.shutdown = lambda: warnings.append(1)
        assert c.post("/shutdown", headers={"origin": "https://evil.com"}).status_code == 403 and not warnings
        assert c.post("/shutdown").status_code == 202 and warnings


def test_only_our_comfyui_jobs_are_cut():
    assert api_processes.is_ours({"1": {"inputs": {"filename_prefix": "escenas3d/chair"}}})
    assert not api_processes.is_ours({"1": {"inputs": {"filename_prefix": "ComfyUI"}}, "2": {"inputs": {}}})


def test_no_two_servers(e):
    with e.client(), pytest.raises(RuntimeError, match="another Escenas3D API"):
        with e.client():
            pass


def test_only_this_pc(e):
    with e.client() as c:
        assert c.get("/scenes", headers={"host": "evil.com"}).status_code == 400
        assert c.post("/scenes", data={"text": "x"}, headers={"origin": "https://evil.com"}).status_code == 403
        assert c.get("/scenes", headers={"origin": "http://localhost:3000"}).status_code == 200


def test_does_not_escape_the_folder(e):
    with e.client() as c:
        id = submit(c, "a").json()["id"]
        wait(c, id, "done")
        for r in ("work/scene.json", "..%2F..%2Ffake.py", "%2E%2E/a", "C:/Windows/win.ini"):
            assert c.get(f"/scenes/{id}/result/{r}").status_code == 404
        assert c.get("/scenes/nothing").status_code == 404


def test_openapi_publishes_the_contract(e):
    with e.client() as c:
        s = c.get("/openapi.json").json()
        assert set(s["paths"]) == {"/scenes", "/scenes/{id}", "/scenes/{id}/resume", "/scenes/{id}/log", "/scenes/{id}/retry", "/shutdown",
                                   "/scenes/{id}/result", "/scenes/{id}/result/{path}", "/health"}


def test_health_does_not_accept_a_missing_blender(e):
    cfg = load_config()
    cfg["blender"]["exe"] = ""
    with TestClient(api.create_app(e.job_queue(), cfg), base_url="http://127.0.0.1") as c:
        s = c.get("/health").json()
    assert s["blender"] is False and s["ok"] is False


def test_photo_textures_travels_from_the_request_to_the_command_line(e):
    with e.client() as c:
        t = submit(c, "plain", photo_textures="false").json()
        assert t["options"]["photo_textures"] is False
        wait(c, t["id"], "done")
        t2 = submit(c, "photo").json()
        assert t2["options"]["photo_textures"] is True
        wait(c, t2["id"], "done")
        lines = (e.root / "order.txt").read_text().splitlines()
    assert lines[0].endswith("--no-photo-textures") and "--no-photo-textures" not in lines[1]
    schema = api.create_app(e.job_queue(), load_config()).openapi()
    form = next(s for k, s in schema["components"]["schemas"].items() if "photo_textures" in s.get("properties", {}) and "photos" in s["properties"])
    assert form["properties"]["photo_textures"]["default"] is True
