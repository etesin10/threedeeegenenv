"""Cliente minimo de la API HTTP de ComfyUI (subir imagen, encolar, esperar, recoger salidas)."""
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
    """ComfyUI no arranca, rechaza el workflow o falla al ejecutarlo."""


class Comfy:
    """Conexion con un servidor de ComfyUI. Los resultados se bajan por HTTP: no hace falta saber donde los guarda."""

    def __init__(self, cfg: dict, log=print):
        """`cfg` es la configuracion completa; se usa su apartado `comfyui`."""
        c = cfg["comfyui"]
        self.url = c["url"].rstrip("/")
        self.cfg = c
        self.log = log
        self.client_id = uuid.uuid4().hex
        self._tmp: tempfile.TemporaryDirectory | None = None

    # -------------------------------------------------------------- servidor
    def alive(self) -> bool:
        """Responde el servidor."""
        try:
            return requests.get(self.url + "/system_stats", timeout=3).ok
        except requests.RequestException:
            return False

    def ensure_running(self, wait_s: int = 240) -> None:
        """Arranca ComfyUI con comfyui.comando_arranque si no responde, y espera a que este listo."""
        if self.alive():
            return
        cmd = self.cfg.get("comando_arranque")
        if not cmd:
            raise ComfyError(f"ComfyUI no responde en {self.url}. Abrelo, o pon comfyui.comando_arranque en config.local.yaml (docs/configuracion.md)")
        self.log(f"ComfyUI no esta activo; arrancando: {cmd}")
        flag = "CREATE_NO_WINDOW" if self.cfg.get("oculto") else "CREATE_NEW_CONSOLE"
        subprocess.Popen(cmd, shell=True, creationflags=getattr(subprocess, flag, 0))
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if self.alive():
                self.log("ComfyUI listo.")
                return
            time.sleep(3)
        raise ComfyError("ComfyUI no arranco a tiempo")

    def free_memory(self) -> None:
        """Pide a ComfyUI que descargue sus modelos."""
        try:
            requests.post(self.url + "/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        except requests.RequestException:
            pass

    # -------------------------------------------------------------- trabajos
    def upload_image(self, path: Path) -> str:
        """Sube una imagen a la carpeta de entrada de ComfyUI y devuelve el nombre para LoadImage."""
        with open(path, "rb") as f:
            r = requests.post(self.url + "/upload/image",
                              files={"image": (path.name, f, "image/png")},
                              data={"type": "input", "overwrite": "true"}, timeout=60)
        r.raise_for_status()
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def run(self, prompt: dict, timeout_s: int, reintentos_caida: int = 1) -> dict:
        """Ejecuta el workflow. Si ComfyUI se cae a mitad, lo reinicia y reenvia el trabajo."""
        for intento in range(reintentos_caida + 1):
            self.ensure_running()
            try:
                return self._run(prompt, timeout_s)
            except requests.RequestException as e:
                if intento >= reintentos_caida:
                    raise ComfyError(f"ComfyUI se cayo durante el trabajo ({type(e).__name__}); "
                                     "revisa su ventana o su registro (suele ser falta de memoria)") from e
                self.log("  ComfyUI se cayo durante el trabajo; lo reinicio y reenvio el trabajo")
                time.sleep(5)

    def _run(self, prompt: dict, timeout_s: int) -> dict:
        """Encola un workflow y espera sus salidas, consultando el historial."""
        r = requests.post(self.url + "/prompt", json={"prompt": prompt, "client_id": self.client_id}, timeout=60)
        if not r.ok:
            raise ComfyError(f"ComfyUI rechazo el workflow: {r.text[:1500]}")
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
                    raise ComfyError(f"Error en ComfyUI: {json.dumps(detail)[:1500]}")
                if st.get("completed"):
                    return entry.get("outputs", {})
            time.sleep(2)
        try:
            requests.post(self.url + "/interrupt", json={"prompt_id": pid}, timeout=10)
        except requests.RequestException:
            pass
        raise ComfyError(f"ComfyUI tardo mas de {timeout_s}s")

    def collect(self, outputs: dict, suffixes: tuple[str, ...]) -> list[Path]:
        """Baja a una carpeta temporal los archivos de las salidas con esas extensiones (se borra al acabar el programa)."""
        self._tmp = self._tmp or tempfile.TemporaryDirectory(prefix="escenas3d_")
        found: list[Path] = []

        def bajar(o: dict) -> Path:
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
                    found.append(bajar(o))
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(outputs)
        return found

    @staticmethod
    def copy_to(src: Path, dst: Path) -> Path:
        """Copia un resultado a su sitio definitivo, creando la carpeta."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst
