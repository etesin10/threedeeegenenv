"""API job queue: SQLite + a thread that launches `scripts/scene.py`, one at a time.

The pipeline does not know it exists: it is called by command line and what it already leaves on disk is read
(`output/<name>/report.json` and its log). If the API closes, the running scene is cut entirely and stays "interrupted":
it does not start again by itself, it has to be asked (`retry`). What was queued does continue when it is opened again.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

from api_processes import HIDDEN, Tree
from common import D_IN, D_LOG, D_OUT, ROOT, RunLock, read_json

D_API = D_LOG / "api"
STAGES = ["prepare", "analyze", "measure", "blockout", "objects", "materials", "assemble", "review", "export"]
RE_STAGE = re.compile(r"== (" + "|".join(STAGES) + r")\s*$", re.M)
BUSY = 3                                             # exit code of scene.py if another run is already going


class JobQueue:
    """Pending and finished jobs, and the thread that runs them one at a time."""

    def __init__(self, folder: Path = D_API, launcher: list[str] | None = None, wait_: float = 2.0,
                 entry: Path = D_IN, output: Path = D_OUT, run_lock: Path | None = None,
                 cleanup: list[str] | None = None):
        """Everything can be replaced (folders, command that launches the pipeline, wait) to test without generating anything."""
        self.dir, self.wait_, self.entry, self.output, self.run_lock = folder, wait_, entry, output, run_lock
        self.launcher = launcher or [sys.executable, "-u", str(ROOT / "scripts" / "scene.py")]
        self.cleanup = cleanup or [sys.executable, "-u", str(ROOT / "scripts" / "api_processes.py")]
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock, self._running = threading.RLock(), None   # _running: (job, Tree, already finished) of the current scene
        self._wake, self._stop, self._thread = threading.Event(), threading.Event(), None
        with self._bd() as bd:
            bd.execute("""CREATE TABLE IF NOT EXISTS jobs (n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE, name TEXT, status TEXT,
                          options TEXT, files TEXT, resume INTEGER DEFAULT 0, created REAL, started REAL, finished REAL, error TEXT, reason TEXT)""")

    # -------------------------------------------------------------- database
    def _bd(self):
        """One connection per operation (commits and closes): used by the server and the thread."""
        bd = sqlite3.connect(self.dir / "queue.db", timeout=20)
        bd.row_factory = sqlite3.Row

        class _Session(closing):
            def __exit__(s, kind, *a):
                bd.rollback() if kind else bd.commit()
                bd.close()
        return _Session(bd)

    def _switch(self, id: str, only_if: str | None = None, **c) -> bool:
        """Updates columns of a job. With `only_if`, only if it is still in that state; returns whether something changed."""
        with self._bd() as bd:
            sql = f"UPDATE jobs SET {', '.join(f'{k}=?' for k in c)} WHERE id=?" + (" AND status=?" if only_if else "")
            return bd.execute(sql, [*c.values(), id, *([only_if] if only_if else [])]).rowcount == 1

    def _row(self, r) -> dict | None:
        """SQLite row -> dictionary with the options and files already parsed."""
        return {**dict(r), "options": json.loads(r["options"]), "files": json.loads(r["files"])} if r else None

    def enqueue(self, name: str, options: dict, files: list[str]) -> dict:
        """Adds a new job at the end of the queue and wakes the thread."""
        id = uuid.uuid4().hex[:12]
        with self._bd() as bd:
            bd.execute("INSERT INTO jobs (id, name, status, options, files, created) VALUES (?,?,?,?,?,?)",
                       (id, name, "queued", json.dumps(options), json.dumps(files), time.time()))
        self._wake.set()
        return self.get(id)

    def get(self, id: str) -> dict | None:
        """A job by its id, or None."""
        with self._bd() as bd:
            return self._row(bd.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone())

    def listing(self, limit: int = 50) -> list[dict]:
        """The latest jobs, from newest to oldest."""
        with self._bd() as bd:
            return [self._row(r) for r in bd.execute("SELECT * FROM jobs ORDER BY n DESC LIMIT ?", (limit,))]

    def position(self, t: dict) -> int:
        """Place in the queue; 1 is next."""
        with self._bd() as bd:
            return 1 + bd.execute("SELECT COUNT(*) FROM jobs WHERE status='queued' AND n<?", (t["n"],)).fetchone()[0]

    def cancel(self, id: str) -> bool:
        """Only what is still queued. Removes from 01_input only the files the API put there."""
        if not self._switch(id, "queued", status="cancelled", finished=time.time(), reason=None):
            return False
        t = self.get(id)
        if not t["resume"]:                          # after a pause, the input already belongs to a half-done scene: it stays
            d = self.entry / t["name"]
            for a in t["files"]:
                (d / a).unlink(missing_ok=True)
            try:
                d.rmdir()
            except OSError:
                pass                                    # there is something else inside: it is not ours
        return True

    def resume(self, id: str) -> bool:
        """Puts a paused job back in the queue. False if it was not paused."""
        ok = self._switch(id, "paused", status="queued", resume=1, finished=None)
        self._wake.set()
        return ok

    def retry(self, id: str) -> bool:
        """Continues from the last complete stage (the pipeline starts from scratch if there is none)."""
        ok = any(self._switch(id, e, status="queued", resume=1, finished=None, error=None, reason=None) for e in ("interrupted", "error"))
        self._wake.set()
        return ok

    # -------------------------------------------------------------- what the pipeline leaves
    def run_log(self, t: dict) -> Path:
        """File where what the pipeline prints goes."""
        return self.dir / f"{t['id']}.log"

    def report(self, t: dict) -> dict:
        """report.json, only if it belongs to this job."""
        f = self.output / t["name"] / "report.json"
        try:
            if t["started"] and f.stat().st_mtime >= t["started"]:
                return read_json(f, {}) or {}
        except (OSError, ValueError):                   # it is being written right now
            pass
        return {}

    def stage(self, t: dict) -> str | None:
        """Last stage announced by the log, or None if it has not started yet."""
        try:
            e = RE_STAGE.findall(self.run_log(t).read_text(encoding="utf-8", errors="replace").replace("\r", ""))
        except OSError:
            return None
        return e[-1] if e else None

    def _close(self, t: dict, code: int | None) -> None:
        """Final state according to the pipeline report; the exit code only decides if there is no report."""
        i = self.report(t)
        e = str(i.get("status") or "")
        if e in ("ok", "with_warnings"):
            self._switch(t["id"], "running", status="done", finished=time.time(), reason=None)
        elif e.startswith("paused_"):
            self._switch(t["id"], "running", status="paused", finished=time.time(), reason=e[len("paused_"):])
        else:
            m = i.get("error") if e == "error" else None
            if not m:
                try:
                    m = self.run_log(t).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1]
                except (OSError, IndexError):
                    m = "no log"
                m = f"the process ended early (code {code}). Last line: {m}"
            self._switch(t["id"], "running", status="error", finished=time.time(), error=str(m)[:1000], reason=None)

    def _finish(self, t: dict) -> bool:
        """The report is already final even if the process is still reloading the LM Studio model."""
        i = self.report(t)
        return i.get("total_s") is not None and i.get("status") not in (None, "in_progress")

    # -------------------------------------------------------------- execution
    def free(self) -> bool:
        """Nobody else (double click, another agent) is generating a scene."""
        x = RunLock(self.run_lock)
        ok = x.take()
        x.release()
        return ok

    def order(self, t: dict) -> list[str]:
        """Command line that runs the job."""
        o = t["options"]
        r = [*self.launcher, "--scene", t["name"], "--llm", o["llm"], "--review-mode", o["review_mode"], "--blender", o["blender"]]
        if not o.get("photo_textures", True):
            r.append("--no-photo-textures")
        return r + (["--resume"] if t["resume"] else [])

    def _run(self, t: dict) -> None:
        """Launches the pipeline, watches it until it ends and records how it ended."""
        with self._lock:
            if self._stop.is_set() or not self._switch(t["id"], "queued", status="running", started=time.time(), finished=None, error=None, reason=None):
                return                                  # the API is closing, or it was cancelled just now
            t = self.get(t["id"])
            with open(self.run_log(t), "ab") as log:
                a = Tree(self.order(t), cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            self._running = (t, a, False)
        marked = False
        while a.p.poll() is None:
            if self._stop.wait(min(self.wait_, 1)):
                return                                  # _cut takes care of the scene
            if not marked and self._finish(t):
                with self._lock:
                    if self._stop.is_set():
                        return
                    self._close(t, None)
                    self._running, marked = (t, a, True), True
        with self._lock:
            if self._stop.is_set():
                return
            a.release()
            self._running = None
            if marked:
                return
            if a.p.returncode == BUSY and not self.report(t):
                self._switch(t["id"], "running", status="queued", started=None, reason="another scene is running outside the API")
            else:
                self._close(t, a.p.returncode)

    def _interrupt(self, t: dict) -> None:
        """Marks the job as interrupted and records the stage it was in."""
        e = self.stage(t)
        self._switch(t["id"], "running", status="interrupted", finished=time.time(),
                      reason="the API was closed" + (f" during '{e}'" if e else "") + "; use /retry to continue")

    def _clean(self) -> None:
        """Separate process, which outlives the API: reloading the LM Studio model takes minutes."""
        with open(self.dir / "cleanup.log", "ab") as log:
            subprocess.Popen(self.cleanup, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **HIDDEN)

    def _cut(self) -> None:
        """Stops the running scene with all its processes. If it had already finished, it counts as good."""
        with self._lock:
            if not self._running:
                return
            (t, a, finish), self._running = self._running, None
            if finish or self._finish(t):             # the scene is complete: it only has to give the model back to LM Studio
                self._close(t, None)
                a.release()
                return
            self._interrupt(t)
            a.kill()
            self._clean()

    def _collect(self) -> None:
        """If the API died suddenly (Task Manager, power cut), Windows already stopped the scene: it is recorded here."""
        with self._bd() as bd:
            ts = [self._row(r) for r in bd.execute("SELECT * FROM jobs WHERE status='running'")]
        for t in ts:
            if self._finish(t):
                self._close(t, None)
            else:
                self._interrupt(t)
                self._clean()

    def _loop(self) -> None:
        """Queue thread: takes the first one, runs it and looks again, until stop_() is called."""
        while not self._stop.is_set():
            self._wake.clear()
            with self._bd() as bd:
                t = self._row(bd.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY n LIMIT 1").fetchone())
            if t and self.free():
                try:
                    self._run(t)
                    continue
                except Exception as ex:                 # a broken job does not stop the queue
                    self._switch(t["id"], "running", status="error", finished=time.time(), error=f"{type(ex).__name__}: {ex}"[:1000])
            elif t:
                self._switch(t["id"], "queued", reason="waiting for the running scene to end (or for LM Studio to reload its model)")
            self._wake.wait(self.wait_)

    def start(self) -> None:
        """Collects what was left halfway last time and starts the thread."""
        self._stop.clear()
        self._collect()
        self._thread = threading.Thread(target=self._loop, name="job_queue", daemon=True)
        self._thread.start()

    def stop_(self) -> None:
        """Cuts the running scene. Can be called twice (window close and normal close)."""
        self._stop.set()
        self._wake.set()
        self._cut()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(10)
