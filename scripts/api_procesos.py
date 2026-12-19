"""Arrancar el pipeline de forma que se pueda parar entero, y dejar el PC como estaba si se corta a medias.

En Windows cada escena va en un "job object": al cortarla caen todos sus procesos (Python, Blender sin interfaz, lms.exe), y si la API
muere de golpe Windows hace lo mismo. ComfyUI y tu Blender abierto no se tocan, salvo que los haya arrancado la propia escena.

Como programa (`python scripts/api_procesos.py`) hace la limpieza posterior a un corte: retira de ComfyUI los trabajos de Escenas3D
y devuelve a LM Studio el modelo que tenia. Guarda el turno mientras tanto, para que nadie empiece una escena a la vez.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

OCULTO = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}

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
    SUSPENDIDO, LIMITES, MATAR_AL_CERRAR = 0x4, 9, 0x2000

    class _Basico(ctypes.Structure):
        """JOBOBJECT_BASIC_LIMIT_INFORMATION de Windows; solo se usa LimitFlags."""
        _fields_ = [("a", w.LARGE_INTEGER), ("b", w.LARGE_INTEGER), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class _Limites(ctypes.Structure):
        """JOBOBJECT_EXTENDED_LIMIT_INFORMATION de Windows."""
        _fields_ = [("basico", _Basico), ("io", ctypes.c_ulonglong * 6), ("m", ctypes.c_size_t * 4)]


class Arbol:
    """Un proceso y todo lo que arranque."""

    def __init__(self, orden: list[str], **k):
        """Arranca la orden. `k` son los argumentos de subprocess.Popen; el proceso queda en `self.p`."""
        self._job = None
        if os.name != "nt":
            self.p = subprocess.Popen(orden, **k, **OCULTO)
            return
        # nace suspendido: entra en el grupo antes de poder arrancar a nadie
        self.p = subprocess.Popen(orden, creationflags=OCULTO["creationflags"] | SUSPENDIDO, **{a: b for a, b in k.items()})
        try:
            self._job = k32.CreateJobObjectW(None, None)
            if not self._job or not self._limitar(MATAR_AL_CERRAR) or not k32.AssignProcessToJobObject(self._job, int(self.p._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            if ntdll.NtResumeProcess(int(self.p._handle)):
                raise OSError("no pude poner en marcha el proceso")
        except BaseException:
            self.p.kill()
            self._cerrar()
            raise

    def _limitar(self, marcas: int) -> int:
        """Fija que pasa con los procesos del grupo cuando se cierra. Distinto de 0 si ha funcionado."""
        x = _Limites()
        x.basico.LimitFlags = marcas
        return k32.SetInformationJobObject(self._job, LIMITES, ctypes.byref(x), ctypes.sizeof(x))

    def _cerrar(self):
        """Suelta el grupo. Con MATAR_AL_CERRAR puesto, Windows para a la vez todos sus procesos."""
        if self._job:
            k32.CloseHandle(self._job)
            self._job = None

    def matar(self):
        """Para el proceso y todos sus descendientes."""
        if os.name == "nt":
            if self._job:
                k32.TerminateJobObject(self._job, 1)
                self._cerrar()
        else:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def soltar(self):
        """Deja vivir lo que quede (p. ej. un ComfyUI que arranco la escena)."""
        if self._job:
            self._limitar(0)
            self._cerrar()


def al_cerrar_ventana(fn) -> None:
    """Llama a fn si se cierra la ventana, la sesion o el PC. Windows da unos 5 segundos. Ctrl+C lo gestiona el servidor."""
    if os.name != "nt":
        return
    tipo = ctypes.WINFUNCTYPE(w.BOOL, w.DWORD)

    def manejar(suceso):
        if suceso not in (2, 5, 6):                     # CLOSE, LOGOFF, SHUTDOWN
            return False
        fn()
        return True
    al_cerrar_ventana.ref = tipo(manejar)               # que no se lo lleve el recolector
    k32.SetConsoleCtrlHandler(al_cerrar_ventana.ref, True)


def es_nuestro(prompt: dict) -> bool:
    """Todos los workflows de este proyecto guardan en escenas3d/ (los de otros programas no se tocan)."""
    return any(str(n.get("inputs", {}).get("filename_prefix", "")).startswith("escenas3d/") for n in prompt.values())


def limpiar_comfy(url: str, log=print) -> None:
    """Cancela los trabajos de Escenas3D en ComfyUI, espera a que suelte el que tenga en marcha y libera su memoria."""
    import requests
    try:
        c = requests.get(url + "/queue", timeout=10).json()
        pend = [q[1] for q in c.get("queue_pending", []) if es_nuestro(q[2])]
        if pend:
            requests.post(url + "/queue", json={"delete": pend}, timeout=10)
        marcha = [q[1] for q in c.get("queue_running", []) if es_nuestro(q[2])]
        for i in marcha:
            requests.post(url + "/interrupt", json={"prompt_id": i}, timeout=10)
        fin = time.time() + 180                         # TRELLIS solo atiende el corte entre pasos
        while marcha and time.time() < fin and any(q[1] in marcha for q in requests.get(url + "/queue", timeout=30).json()["queue_running"]):
            time.sleep(1)
        if marcha or pend:
            log(f"ComfyUI: {len(marcha) + len(pend)} trabajo(s) de la escena cortados")
        if not c.get("queue_pending") and len(c.get("queue_running", [])) == len(marcha):
            requests.post(url + "/free", json={"unload_models": True, "free_memory": True}, timeout=30)
    except (requests.RequestException, ValueError, KeyError) as ex:
        log(f"ComfyUI no responde ({type(ex).__name__}); sigo")


def main() -> int:
    """Limpieza posterior a un corte (ver la cabecera del archivo)."""
    from cerebro import GestorLMStudio
    from comun import Turno, cargar_config

    def log(m):
        print(time.strftime("[%Y-%m-%d %H:%M:%S] "), m, flush=True)
    turno, fin = Turno(), time.time() + 60
    while not turno.tomar():                            # los procesos cortados tardan un instante en soltarlo
        if time.time() > fin:
            log("hay otra escena en marcha: ella se ocupara de LM Studio")
            return 0
        time.sleep(.2)
    cfg = cargar_config()
    limpiar_comfy(cfg["comfyui"]["url"].rstrip("/"), log)
    if GestorLMStudio.ESTADO.exists():                  # solo si la escena habia cambiado el modelo
        time.sleep(3)
        GestorLMStudio(cfg["llm"]["lms_exe"], log).restaurar(cfg["llm"].get("modelo_residente"))
    log("limpieza terminada")
    return 0


if __name__ == "__main__":
    sys.exit(main())
