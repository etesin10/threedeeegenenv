"""Minimal client of the ComfyUI HTTP API (upload image, queue, wait, collect outputs)."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import requests


class ComfyError(RuntimeError):
    """ComfyUI does not start, rejects the workflow or fails to run it."""


class Comfy:
    """Connection to a ComfyUI server. Results are downloaded over HTTP: there is no need to know where it saves them."""

    def __init__(self, cfg: dict, log=print):
        """`cfg` is the full configuration; its `comfyui` section is used."""
        c = cfg["comfyui"]
        self.url = c["url"].rstrip("/")
        self.cfg = c
        self.log = log
        self.client_id = uuid.uuid4().hex
        self._tmp: tempfile.TemporaryDirectory | None = None

    # -------------------------------------------------------------- server
    def alive(self) -> bool:
        """The server answers."""
        try:
            return requests.get(self.url + "/system_stats", timeout=3).ok
        except requests.RequestException:
            return False

    def ensure_running(self, wait_s: int = 240) -> None:
        """Starts ComfyUI with comfyui.start_command if it does not answer, and waits until it is ready."""
        if self.alive():
            return
        cmd = self.cfg.get("start_command")
        if not cmd:
            raise ComfyError(f"ComfyUI does not answer at {self.url}. Open it, or set comfyui.start_command in config.local.yaml (docs/configuration.md)")
        self.log(f"ComfyUI is not running; starting: {cmd}")
        flag = "CREATE_NO_WINDOW" if self.cfg.get("hidden") else "CREATE_NEW_CONSOLE"
        subprocess.Popen(cmd, shell=True, creationflags=getattr(subprocess, flag, 0))
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if self.alive():
                self.log("ComfyUI ready.")
                return
            time.sleep(3)
        raise ComfyError("ComfyUI did not start in time")

    def free_memory(self) -> None:
        """Asks ComfyUI to unload its models."""
        try:
            requests.post(self.url + "/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        except requests.RequestException:
            pass

    # -------------------------------------------------------------- jobs
    def upload_image(self, path: Path) -> str:
        """Uploads an image to the ComfyUI input folder and returns the name for LoadImage."""
        with open(path, "rb") as f:
            r = requests.post(self.url + "/upload/image",
                              files={"image": (path.name, f, "image/png")},
                              data={"type": "input", "overwrite": "true"}, timeout=60)
        r.raise_for_status()
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def run(self, prompt: dict, timeout_s: int, crash_retries: int = 1) -> dict:
        """Runs the workflow. If ComfyUI crashes halfway, it restarts it and resends the job."""
        for attempt in range(crash_retries + 1):
            self.ensure_running()
            try:
                return self._run(prompt, timeout_s)
            except requests.RequestException as e:
                if attempt >= crash_retries:
                    raise ComfyError(f"ComfyUI crashed during the job ({type(e).__name__}); "
                                     "check its window or its log (it is usually lack of memory)") from e
                self.log("  ComfyUI crashed during the job; restarting it and resending the job")
                time.sleep(5)

    def _run(self, prompt: dict, timeout_s: int) -> dict:
        """Queues a workflow and waits for its outputs, polling the history."""
        r = requests.post(self.url + "/prompt", json={"prompt": prompt, "client_id": self.client_id}, timeout=60)
        if not r.ok:
            raise ComfyError(f"ComfyUI rejected the workflow: {r.text[:1500]}")
        pid = r.json()["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            h = requests.get(f"{self.url}/history/{pid}", timeout=30).json()
            if pid in h:
                entry = h[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                    detail = msgs[0][1] if msgs else st
                    raise ComfyError(f"Error in ComfyUI: {json.dumps(detail)[:1500]}")
                if st.get("completed"):
                    return entry.get("outputs", {})
            time.sleep(2)
        try:
            requests.post(self.url + "/interrupt", json={"prompt_id": pid}, timeout=10)
        except requests.RequestException:
            pass
        raise ComfyError(f"ComfyUI took more than {timeout_s}s")

    def collect(self, outputs: dict, suffixes: tuple[str, ...]) -> list[Path]:
        """Downloads to a temporary folder the output files with those extensions (deleted when the program ends)."""
        self._tmp = self._tmp or tempfile.TemporaryDirectory(prefix="escenas3d_")
        found: list[Path] = []

        def lower(o: dict) -> Path:
            sub = o.get("subfolder", "").replace("\\", "/")
            r = requests.get(self.url + "/view", params={"filename": o["filename"], "subfolder": sub, "type": "output"}, timeout=300)
            r.raise_for_status()
            p = Path(self._tmp.name) / uuid.uuid4().hex[:8] / Path(o["filename"]).name
            p.parent.mkdir()
            p.write_bytes(r.content)
            return p

        def walk(o):
            if isinstance(o, dict):
                fn = o.get("filename")
                if isinstance(fn, str) and fn.lower().endswith(suffixes) and o.get("type", "output") == "output":
                    found.append(lower(o))
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(outputs)
        return found

    @staticmethod
    def copy_to(src: Path, dst: Path) -> Path:
        """Copies a result to its final place, creating the folder."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst
