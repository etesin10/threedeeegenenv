"""Start the pipeline so that it can be stopped entirely, and leave the PC as it was if it is cut halfway.

On Windows each scene runs in a "job object": cutting it brings down all its processes (Python, headless Blender, lms.exe), and if the API
dies suddenly Windows does the same. ComfyUI and your open Blender are not touched, unless the scene itself started them.

As a program (`python scripts/api_processes.py`) it does the cleanup after a cut: removes the Escenas3D jobs from ComfyUI
and gives LM Studio back the model it had. It holds the run lock meanwhile, so that nobody starts a scene at the same time.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

HIDDEN = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}

if os.name == "nt":
    import ctypes
    from ctypes import wintypes as w

    k32, ntdll = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")
    k32.CreateJobObjectW.restype = w.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k32.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
    k32.CloseHandle.argtypes = [w.HANDLE]
    ntdll.NtResumeProcess.argtypes = [w.HANDLE]
    SUSPENDED, LIMITS, KILL_ON_CLOSE = 0x4, 9, 0x2000

    class _Basic(ctypes.Structure):
        """Windows JOBOBJECT_BASIC_LIMIT_INFORMATION; only LimitFlags is used."""
        _fields_ = [("a", w.LARGE_INTEGER), ("b", w.LARGE_INTEGER), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class _Limits(ctypes.Structure):
        """Windows JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""
        _fields_ = [("basic", _Basic), ("io", ctypes.c_ulonglong * 6), ("m", ctypes.c_size_t * 4)]


class Tree:
    """A process and everything it starts."""

    def __init__(self, order: list[str], **k):
        """Starts the command. `k` are the subprocess.Popen arguments; the process is kept in `self.p`."""
        self._job = None
        if os.name != "nt":
            self.p = subprocess.Popen(order, **k, **HIDDEN)
            return
        # born suspended: it joins the group before it can start anyone
        self.p = subprocess.Popen(order, creationflags=HIDDEN["creationflags"] | SUSPENDED, **{a: b for a, b in k.items()})
        try:
            self._job = k32.CreateJobObjectW(None, None)
            if not self._job or not self._clamp(KILL_ON_CLOSE) or not k32.AssignProcessToJobObject(self._job, int(self.p._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            if ntdll.NtResumeProcess(int(self.p._handle)):
                raise OSError("could not start the process")
        except BaseException:
            self.p.kill()
            self._close()
            raise

    def _clamp(self, marks: int) -> int:
        """Sets what happens to the group's processes when it is closed. Non-zero if it worked."""
        x = _Limits()
        x.basic.LimitFlags = marks
        return k32.SetInformationJobObject(self._job, LIMITS, ctypes.byref(x), ctypes.sizeof(x))

    def _close(self):
        """Releases the group. With KILL_ON_CLOSE set, Windows stops all its processes at once."""
        if self._job:
            k32.CloseHandle(self._job)
            self._job = None

    def kill(self):
        """Stops the process and all its descendants."""
        if os.name == "nt":
            if self._job:
                k32.TerminateJobObject(self._job, 1)
                self._close()
        else:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def release(self):
        """Lets whatever is left live (e.g. a ComfyUI that the scene started)."""
        if self._job:
            self._clamp(0)
            self._close()


def on_window_close(fn) -> None:
    """Calls fn if the window, the session or the PC is closed. Windows gives about 5 seconds. Ctrl+C is handled by the server."""
    if os.name != "nt":
        return
    kind = ctypes.WINFUNCTYPE(w.BOOL, w.DWORD)

    def handle_request(event):
        if event not in (2, 5, 6):                     # CLOSE, LOGOFF, SHUTDOWN
            return False
        fn()
        return True
    on_window_close.ref = kind(handle_request)               # so the garbage collector does not take it
    k32.SetConsoleCtrlHandler(on_window_close.ref, True)


def is_ours(prompt: dict) -> bool:
    """All workflows of this project save to escenas3d/ (other programs' ones are not touched)."""
    return any(str(n.get("inputs", {}).get("filename_prefix", "")).startswith("escenas3d/") for n in prompt.values())


def clean_comfy(url: str, log=print) -> None:
    """Cancels the Escenas3D jobs in ComfyUI, waits for it to release the running one and frees its memory."""
    import requests
    try:
        c = requests.get(url + "/queue", timeout=10).json()
        pend = [q[1] for q in c.get("queue_pending", []) if is_ours(q[2])]
        if pend:
            requests.post(url + "/queue", json={"delete": pend}, timeout=10)
        running_ = [q[1] for q in c.get("queue_running", []) if is_ours(q[2])]
        for i in running_:
            requests.post(url + "/interrupt", json={"prompt_id": i}, timeout=10)
        end = time.time() + 180                         # TRELLIS only honours the cut between steps
        while running_ and time.time() < end and any(q[1] in running_ for q in requests.get(url + "/queue", timeout=30).json()["queue_running"]):
            time.sleep(1)
        if running_ or pend:
            log(f"ComfyUI: {len(running_) + len(pend)} scene job(s) cut")
        if not c.get("queue_pending") and len(c.get("queue_running", [])) == len(running_):
            requests.post(url + "/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except (requests.RequestException, ValueError, KeyError) as ex:
        log(f"ComfyUI does not answer ({type(ex).__name__}); going on")


def main() -> int:
    """Cleanup after a cut (see the file header)."""
    from brain import LMStudioManager
    from common import RunLock, load_config

    def log(m):
        print(time.strftime("[%Y-%m-%d %H:%M:%S] "), m, flush=True)
    run_lock, end = RunLock(), time.time() + 60
    while not run_lock.take():                            # cut processes take a moment to release it
        if time.time() > end:
            log("another scene is running: it will take care of LM Studio")
            return 0
        time.sleep(.2)
    cfg = load_config()
    clean_comfy(cfg["comfyui"]["url"].rstrip("/"), log)
    if LMStudioManager.STATE_FILE.exists():                  # only if the scene had changed the model
        time.sleep(3)
        LMStudioManager(cfg["llm"]["lms_exe"], log).restore(cfg["llm"].get("resident_model"))
    log("cleanup finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
