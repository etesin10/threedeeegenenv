"""Runs the scripts of scripts/blender in the Blender the user has open, through the MCP addon.

It is the same Python as in headless mode: only where it runs changes. It talks to the addon socket
(JSON {"type": "execute_code"}), without going through an MCP client, so it works with any LLM or with none.

Golden rule: do not touch other people's work. That Blender is only used if its scene is the startup one, is empty or was created by Escenas3D.
"""
from __future__ import annotations

import json
import os
import socket
import time
import uuid
from pathlib import Path

MARK = "escenas3d"
END = "##ESCENAS3D##"

CHECK = '''
import bpy, json, os
ROOT, TOKEN = {root!r}, {token!r}
def reason():
    if bpy.app.background:
        return "Blender is running headless"
    if bpy.app.is_job_running("RENDER"):
        return "Blender is rendering"
    if any(s.get("{mark}") == TOKEN for s in bpy.data.scenes):
        return ""
    f = bpy.data.filepath
    if not f and not bpy.data.is_dirty and any(s.get("{mark}") for s in bpy.data.scenes):
        return ""                                      # leftover of another run that nobody has touched
    if f:
        ours = os.path.normcase(os.path.abspath(f)).startswith(os.path.normcase(os.path.abspath(ROOT)) + os.sep)
        if not ours:
            return "a user file is open"
        return "the open scene has unsaved changes" if bpy.data.is_dirty else ""
    if not bpy.data.objects:
        return ""
    factory = {{"Cube": 8, "Light": 0, "Camera": 0}}
    for o in bpy.data.objects:
        if o.name not in factory or (o.type == "MESH" and (len(o.data.vertices) != 8 or o.modifiers)):
            return "the open scene has unsaved work"
    return ""
mine = any(s.get("{mark}") == TOKEN for s in bpy.data.scenes)
print({end!r} + json.dumps({{"reason": reason(), "version": bpy.app.version_string, "release": bool(bpy.data.filepath) and not mine}}))
'''

RELEASE = '''
import bpy, json
bpy.ops.wm.read_homefile(use_empty=True, load_ui=False)
print({end!r} + json.dumps({{}}))
'''

RUN = '''
import bpy, json, os, runpy, sys, traceback
def run():
    folder, argv0 = os.path.dirname({script!r}), sys.argv[:]
    pr = bpy.context.preferences.addons["cycles"].preferences if "cycles" in bpy.context.preferences.addons else None
    devs = (pr.compute_device_type, [(d.id, d.type, d.use) for d in pr.devices]) if pr else None
    dirty = bpy.context.preferences.is_dirty
    foreign = {{k: sys.modules.pop(k) for k in ("util", "templates", "nature", "exterior_bl") if k in sys.modules}}
    os.environ["ESCENAS3D_MCP"] = {token!r}
    sys.argv = ["blender", "--"] + json.loads({args!r})
    try:
        runpy.run_path({script!r}, run_name="__main__")
        return ""
    except SystemExit as e:
        return "" if not e.code else f"the script exited with code {{e.code}}"
    except BaseException:
        return traceback.format_exc()[-1500:]
    finally:
        sys.argv = argv0
        os.environ.pop("ESCENAS3D_MCP", None)
        for k in ("util", "templates", "nature", "exterior_bl"):
            sys.modules.pop(k, None)
        sys.modules.update(foreign)
        while folder in sys.path:
            sys.path.remove(folder)
        if pr:                                         # the render preferences belong to the user
            try:
                pr.compute_device_type = devs[0]
                for d in pr.devices:
                    for i, t, u in devs[1]:
                        if (d.id, d.type) == (i, t):
                            d.use = u
                bpy.context.preferences.is_dirty = dirty
            except Exception as e:
                print("warning: Cycles preferences:", e)
error = run()
for w in bpy.context.window_manager.windows:
    for a in w.screen.areas:
        a.tag_redraw()
print({end!r} + json.dumps({{"error": error}}))
'''


class Unavailable(RuntimeError):
    """The open Blender cannot (or should not) be used."""


class MCPBridge:
    """Connection to the MCP addon of the open Blender."""

    def __init__(self, root: Path, host="127.0.0.1", port=9876):
        """`root` is the scenes folder: an open file from inside it is ours and can be replaced."""
        self.root, self.host, self.port = Path(root), host, int(port)
        self.token = uuid.uuid4().hex

    def _ask(self, code: str, timeout: float) -> tuple[str, dict]:
        """(printed text, data of the END line)."""
        limit = time.monotonic() + timeout
        with socket.create_connection((self.host, self.port), timeout=min(3, timeout)) as s:
            s.sendall(json.dumps({"type": "execute_code", "params": {"code": code}}).encode("utf-8"))
            buf = b""
            while True:
                left_over = limit - time.monotonic()
                if left_over <= 0:
                    raise TimeoutError(f"Blender did not answer in {timeout:.0f} s")
                s.settimeout(left_over)
                t = s.recv(65536)
                if not t:
                    raise ConnectionError("Blender closed the connection")
                buf += t
                try:
                    r = json.loads(buf.decode("utf-8"))
                    break
                except ValueError:                     # half an answer
                    continue
        if r.get("status") != "success":
            raise RuntimeError(str(r.get("message"))[:800])
        text = str((r.get("result") or {}).get("result") or "")
        if END not in text:
            raise RuntimeError("unexpected answer from the addon")
        before, _, job_queue = text.rpartition(END)
        return before, json.loads(job_queue.strip().splitlines()[0])

    def check(self, timeout=8) -> str:
        """Blender version if it can be used; otherwise, NotAvailable with the reason."""
        try:
            _, d = self._ask(CHECK.format(root=str(self.root), token=self.token, mark=MARK, end=END), timeout)
        except (OSError, RuntimeError, ValueError) as e:
            nobody = isinstance(e, (ConnectionRefusedError, TimeoutError))
            raise Unavailable(f"the MCP addon does not answer at {self.host}:{self.port}" if nobody else f"addon MCP: {str(e)[:200]}") from e
        if d["reason"]:
            raise Unavailable(d["reason"])
        if d["release"]:                                # scene already saved: it is closed, so that a Ctrl+S does not overwrite it with the new one
            try:
                self._ask(RELEASE.format(end=END), 60)
            except (OSError, RuntimeError, ValueError) as e:
                raise Unavailable(f"could not close the previous scene: {str(e)[:200]}") from e
        return d["version"]

    def run(self, script: Path, args, timeout: float) -> str:
        """Runs a script in that Blender and returns what it prints. RuntimeError if it fails."""
        code_ = RUN.format(script=os.path.abspath(script), args=json.dumps([str(a) for a in args]), token=self.token, end=END)
        text, d = self._ask(code_, timeout)
        if d["error"]:
            raise RuntimeError(d["error"])
        return text
