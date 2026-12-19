"""Cola de trabajos de la API: SQLite + un hilo que lanza `scripts/escena.py`, de uno en uno.

El pipeline no sabe que existe: se le llama por linea de comandos y se lee lo que ya deja en disco
(`salida/<nombre>/informe.json` y su registro). Si la API se cierra, la escena en marcha sigue; al volver, se retoma.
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

from comun import D_IN, D_LOG, D_OUT, ROOT, Turno, leer_json

D_API = D_LOG / "api"
ETAPAS = ["preparar", "analizar", "medir", "maqueta", "objetos", "materiales", "ensamblar", "revisar", "exportar"]
RE_ETAPA = re.compile(r"== (" + "|".join(ETAPAS) + r")\s*$", re.M)
OCUPADO = 3                                             # codigo de salida de escena.py si ya hay otra corrida


class Cola:
    def __init__(self, carpeta: Path = D_API, lanzador: list[str] | None = None, espera: float = 2.0,
                 entrada: Path = D_IN, salida: Path = D_OUT, turno: Path | None = None):
        self.dir, self.espera, self.entrada, self.salida, self.turno = carpeta, espera, entrada, salida, turno
        self.lanzador = lanzador or [sys.executable, "-u", str(ROOT / "scripts" / "escena.py")]
        self.dir.mkdir(parents=True, exist_ok=True)
        self._despierta, self._parar, self._hilo = threading.Event(), threading.Event(), None
        with self._bd() as bd:
            bd.execute("""CREATE TABLE IF NOT EXISTS trabajos (n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE, nombre TEXT, estado TEXT,
                          opciones TEXT, archivos TEXT, continuar INTEGER DEFAULT 0, creado REAL, inicio REAL, fin REAL, error TEXT, motivo TEXT)""")

    # -------------------------------------------------------------- base de datos
    def _bd(self):
        """Una conexion por operacion (confirma y cierra): la usan el servidor y el hilo."""
        bd = sqlite3.connect(self.dir / "cola.db", timeout=20)
        bd.row_factory = sqlite3.Row

        class _Sesion(closing):
            def __exit__(s, tipo, *a):
                bd.rollback() if tipo else bd.commit()
                bd.close()
        return _Sesion(bd)

    def _cambiar(self, id: str, solo_si: str | None = None, **c) -> bool:
        with self._bd() as bd:
            sql = f"UPDATE trabajos SET {', '.join(f'{k}=?' for k in c)} WHERE id=?" + (" AND estado=?" if solo_si else "")
            return bd.execute(sql, [*c.values(), id, *([solo_si] if solo_si else [])]).rowcount == 1

    def _fila(self, r) -> dict | None:
        return {**dict(r), "opciones": json.loads(r["opciones"]), "archivos": json.loads(r["archivos"])} if r else None

    def encolar(self, nombre: str, opciones: dict, archivos: list[str]) -> dict:
        id = uuid.uuid4().hex[:12]
        with self._bd() as bd:
            bd.execute("INSERT INTO trabajos (id, nombre, estado, opciones, archivos, creado) VALUES (?,?,?,?,?,?)",
                       (id, nombre, "en_cola", json.dumps(opciones), json.dumps(archivos), time.time()))
        self._despierta.set()
        return self.ver(id)

    def ver(self, id: str) -> dict | None:
        with self._bd() as bd:
            return self._fila(bd.execute("SELECT * FROM trabajos WHERE id=?", (id,)).fetchone())

    def lista(self, limite: int = 50) -> list[dict]:
        with self._bd() as bd:
            return [self._fila(r) for r in bd.execute("SELECT * FROM trabajos ORDER BY n DESC LIMIT ?", (limite,))]

    def posicion(self, t: dict) -> int:
        with self._bd() as bd:
            return 1 + bd.execute("SELECT COUNT(*) FROM trabajos WHERE estado='en_cola' AND n<?", (t["n"],)).fetchone()[0]

    def cancelar(self, id: str) -> bool:
        """Solo lo que sigue en cola. Retira de 01_entrada unicamente los archivos que puso la API."""
        if not self._cambiar(id, "en_cola", estado="cancelado", fin=time.time(), motivo=None):
            return False
        t = self.ver(id)
        if not t["continuar"]:                          # tras una pausa, la entrada ya es de una escena a medias: se queda
            d = self.entrada / t["nombre"]
            for a in t["archivos"]:
                (d / a).unlink(missing_ok=True)
            try:
                d.rmdir()
            except OSError:
                pass                                    # hay algo mas dentro: no es nuestro
        return True

    def continuar(self, id: str) -> bool:
        ok = self._cambiar(id, "pausado", estado="en_cola", continuar=1, fin=None)
        self._despierta.set()
        return ok

    # -------------------------------------------------------------- lo que deja el pipeline
    def registro(self, t: dict) -> Path:
        return self.dir / f"{t['id']}.log"

    def informe(self, t: dict) -> dict:
        """informe.json, solo si es de este trabajo."""
        f = self.salida / t["nombre"] / "informe.json"
        try:
            if t["inicio"] and f.stat().st_mtime >= t["inicio"]:
                return leer_json(f, {}) or {}
        except (OSError, ValueError):                   # se esta escribiendo en este instante
            pass
        return {}

    def etapa(self, t: dict) -> str | None:
        try:
            e = RE_ETAPA.findall(self.registro(t).read_text(encoding="utf-8", errors="replace").replace("\r", ""))
        except OSError:
            return None
        return e[-1] if e else None

    def _cerrar(self, t: dict, codigo: int | None) -> None:
        """Estado final segun el informe del pipeline; el codigo de salida solo decide si no hay informe."""
        i = self.informe(t)
        e = str(i.get("estado") or "")
        if e in ("ok", "con_avisos"):
            self._cambiar(t["id"], estado="terminado", fin=time.time(), motivo=None)
        elif e.startswith("pausa_"):
            self._cambiar(t["id"], estado="pausado", fin=time.time(), motivo=e[6:])
        else:
            m = i.get("error") if e == "error" else None
            if not m:
                try:
                    m = self.registro(t).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1]
                except (OSError, IndexError):
                    m = "sin registro"
                m = f"el proceso acabo antes de tiempo (codigo {codigo}). Ultima linea: {m}"
            self._cambiar(t["id"], estado="error", fin=time.time(), error=str(m)[:1000], motivo=None)

    def _acabado(self, t: dict) -> bool:
        """El informe ya es definitivo aunque el proceso siga recargando el modelo de LM Studio."""
        i = self.informe(t)
        return i.get("total_s") is not None and i.get("estado") not in (None, "en_curso")

    # -------------------------------------------------------------- ejecucion
    def libre(self) -> bool:
        """Nadie mas (doble clic, otro agente) esta generando una escena."""
        x = Turno(self.turno)
        ok = x.tomar()
        x.soltar()
        return ok

    def orden(self, t: dict) -> list[str]:
        o = t["opciones"]
        r = [*self.lanzador, "--escena", t["nombre"], "--llm", o["llm"], "--revision", o["revision"], "--blender", o["blender"]]
        return r + (["--continuar"] if t["continuar"] else [])

    def _ejecutar(self, t: dict) -> None:
        if not self._cambiar(t["id"], "en_cola", estado="ejecutando", inicio=time.time(), fin=None, error=None, motivo=None):
            return                                      # lo cancelaron justo ahora
        t = self.ver(t["id"])
        # consola propia y oculta: cerrar la ventana de la API no mata la escena
        extra = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with open(self.registro(t), "ab") as log:
            p = subprocess.Popen(self.orden(t), cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **extra)
        marcado = False
        while p.poll() is None:
            if self._parar.wait(min(self.espera, 1)):
                return                                  # la API se cierra; la escena sigue y se retoma al volver
            if not marcado and self._acabado(t):
                self._cerrar(t, None)
                marcado = True
        if marcado:
            return
        if p.returncode == OCUPADO and not self.informe(t):
            self._cambiar(t["id"], estado="en_cola", inicio=None, motivo="hay otra escena en marcha fuera de la API")
        else:
            self._cerrar(t, p.returncode)

    def _retomar(self) -> None:
        """Trabajos que quedaron en marcha al cerrarse la API: se espera a que suelten el turno y se lee su informe."""
        with self._bd() as bd:
            ts = [self._fila(r) for r in bd.execute("SELECT * FROM trabajos WHERE estado='ejecutando'")]
        for t in ts:
            limite = time.time() + 5 * self.espera      # por si el proceso aun estaba arrancando
            while time.time() < limite or not self.libre():
                if self._acabado(t):
                    break
                if self._parar.wait(min(self.espera, 1)):
                    return
            self._cerrar(t, None)

    def _bucle(self) -> None:
        self._retomar()
        while not self._parar.is_set():
            self._despierta.clear()
            with self._bd() as bd:
                t = self._fila(bd.execute("SELECT * FROM trabajos WHERE estado='en_cola' ORDER BY n LIMIT 1").fetchone())
            if t and self.libre():
                try:
                    self._ejecutar(t)
                    continue
                except Exception as ex:                 # un trabajo roto no para la cola
                    self._cambiar(t["id"], estado="error", fin=time.time(), error=f"{type(ex).__name__}: {ex}"[:1000])
            elif t:
                self._cambiar(t["id"], "en_cola", motivo="espera a que acabe la escena en marcha (o a que LM Studio recargue su modelo)")
            self._despierta.wait(self.espera)

    def arrancar(self) -> None:
        self._parar.clear()
        self._hilo = threading.Thread(target=self._bucle, name="cola", daemon=True)
        self._hilo.start()

    def parar(self) -> None:
        self._parar.set()
        self._despierta.set()
        if self._hilo:
            self._hilo.join(10)
