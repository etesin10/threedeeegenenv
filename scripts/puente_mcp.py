"""Ejecuta los scripts de scripts/blender en el Blender que el usuario tiene abierto, a traves del addon MCP.

Es el mismo Python que en modo headless: aqui solo cambia donde corre. Se habla con el socket del addon
(JSON {"type": "execute_code"}), sin pasar por un cliente MCP, asi que funciona con cualquier LLM o sin ninguno.

Regla de oro: no tocar trabajo ajeno. Solo se usa ese Blender si su escena es la de arranque, esta vacia o la creo Escenas3D.
"""
from __future__ import annotations

import json
import os
import socket
import time
import uuid
from pathlib import Path

MARCA = "escenas3d"
FIN = "##ESCENAS3D##"

COMPROBAR = '''
import bpy, json, os
RAIZ, TOKEN = {raiz!r}, {token!r}
def motivo():
    if bpy.app.background:
        return "Blender esta sin interfaz"
    if bpy.app.is_job_running("RENDER"):
        return "Blender esta renderizando"
    if any(s.get("{marca}") == TOKEN for s in bpy.data.scenes):
        return ""
    f = bpy.data.filepath
    if not f and not bpy.data.is_dirty and any(s.get("{marca}") for s in bpy.data.scenes):
        return ""                                      # resto de otra corrida que nadie ha tocado
    if f:
        nuestro = os.path.normcase(os.path.abspath(f)).startswith(os.path.normcase(os.path.abspath(RAIZ)) + os.sep)
        if not nuestro:
            return "hay un archivo del usuario abierto"
        return "la escena abierta tiene cambios sin guardar" if bpy.data.is_dirty else ""
    if not bpy.data.objects:
        return ""
    de_serie = {{"Cube": 8, "Light": 0, "Camera": 0}}
    for o in bpy.data.objects:
        if o.name not in de_serie or (o.type == "MESH" and (len(o.data.vertices) != 8 or o.modifiers)):
            return "la escena abierta tiene trabajo sin guardar"
    return ""
mia = any(s.get("{marca}") == TOKEN for s in bpy.data.scenes)
print({fin!r} + json.dumps({{"motivo": motivo(), "version": bpy.app.version_string, "soltar": bool(bpy.data.filepath) and not mia}}))
'''

SOLTAR = '''
import bpy, json
bpy.ops.wm.read_homefile(use_empty=True, load_ui=False)
print({fin!r} + json.dumps({{}}))
'''

EJECUTAR = '''
import bpy, json, os, runpy, sys, traceback
def correr():
    carpeta, argv0 = os.path.dirname({script!r}), sys.argv[:]
    pr = bpy.context.preferences.addons["cycles"].preferences if "cycles" in bpy.context.preferences.addons else None
    disp = (pr.compute_device_type, [(d.id, d.type, d.use) for d in pr.devices]) if pr else None
    sucio = bpy.context.preferences.is_dirty
    ajenos = {{k: sys.modules.pop(k) for k in ("util", "plantillas", "naturaleza", "exterior_bl") if k in sys.modules}}
    os.environ["ESCENAS3D_MCP"] = {token!r}
    sys.argv = ["blender", "--"] + json.loads({args!r})
    try:
        runpy.run_path({script!r}, run_name="__main__")
        return ""
    except SystemExit as e:
        return "" if not e.code else f"el script salio con codigo {{e.code}}"
    except BaseException:
        return traceback.format_exc()[-1500:]
    finally:
        sys.argv = argv0
        os.environ.pop("ESCENAS3D_MCP", None)
        for k in ("util", "plantillas", "naturaleza", "exterior_bl"):
            sys.modules.pop(k, None)
        sys.modules.update(ajenos)
        while carpeta in sys.path:
            sys.path.remove(carpeta)
        if pr:                                         # las preferencias de render son del usuario
            try:
                pr.compute_device_type = disp[0]
                for d in pr.devices:
                    for i, t, u in disp[1]:
                        if (d.id, d.type) == (i, t):
                            d.use = u
                bpy.context.preferences.is_dirty = sucio
            except Exception as e:
                print("aviso: preferencias de Cycles:", e)
error = correr()
for w in bpy.context.window_manager.windows:
    for a in w.screen.areas:
        a.tag_redraw()
print({fin!r} + json.dumps({{"error": error}}))
'''


class NoDisponible(RuntimeError):
    """No se puede (o no se debe) usar el Blender abierto."""


class PuenteMCP:
    """Conexion con el addon MCP del Blender abierto."""

    def __init__(self, raiz: Path, host="127.0.0.1", puerto=9876):
        """`raiz` es la carpeta de las escenas: un archivo abierto de ahi dentro es nuestro y se puede sustituir."""
        self.raiz, self.host, self.puerto = Path(raiz), host, int(puerto)
        self.token = uuid.uuid4().hex

    def _pedir(self, codigo: str, timeout: float) -> tuple[str, dict]:
        """(texto impreso, datos de la linea FIN)."""
        limite = time.monotonic() + timeout
        with socket.create_connection((self.host, self.puerto), timeout=min(3, timeout)) as s:
            s.sendall(json.dumps({"type": "execute_code", "params": {"code": codigo}}).encode("utf-8"))
            buf = b""
            while True:
                queda = limite - time.monotonic()
                if queda <= 0:
                    raise TimeoutError(f"Blender no respondio en {timeout:.0f} s")
                s.settimeout(queda)
                t = s.recv(65536)
                if not t:
                    raise ConnectionError("Blender cerro la conexion")
                buf += t
                try:
                    r = json.loads(buf.decode("utf-8"))
                    break
                except ValueError:                     # respuesta a medias
                    continue
        if r.get("status") != "success":
            raise RuntimeError(str(r.get("message"))[:800])
        texto = str((r.get("result") or {}).get("result") or "")
        if FIN not in texto:
            raise RuntimeError("respuesta inesperada del addon")
        antes, _, cola = texto.rpartition(FIN)
        return antes, json.loads(cola.strip().splitlines()[0])

    def comprobar(self, timeout=8) -> str:
        """Version de Blender si se puede usar; si no, NoDisponible con el motivo."""
        try:
            _, d = self._pedir(COMPROBAR.format(raiz=str(self.raiz), token=self.token, marca=MARCA, fin=FIN), timeout)
        except (OSError, RuntimeError, ValueError) as e:
            nadie = isinstance(e, (ConnectionRefusedError, TimeoutError))
            raise NoDisponible(f"el addon MCP no responde en {self.host}:{self.puerto}" if nadie else f"addon MCP: {str(e)[:200]}") from e
        if d["motivo"]:
            raise NoDisponible(d["motivo"])
        if d["soltar"]:                                # escena ya guardada: se cierra, para que un Ctrl+S no la pise con la nueva
            try:
                self._pedir(SOLTAR.format(fin=FIN), 60)
            except (OSError, RuntimeError, ValueError) as e:
                raise NoDisponible(f"no pude cerrar la escena anterior: {str(e)[:200]}") from e
        return d["version"]

    def ejecutar(self, script: Path, args, timeout: float) -> str:
        """Corre un script en ese Blender y devuelve lo que imprime. RuntimeError si falla."""
        cod = EJECUTAR.format(script=os.path.abspath(script), args=json.dumps([str(a) for a in args]), token=self.token, fin=FIN)
        texto, d = self._pedir(cod, timeout)
        if d["error"]:
            raise RuntimeError(d["error"])
        return texto
