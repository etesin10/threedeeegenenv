"""Cola de trabajos de la API: SQLite + un hilo que lanza `scripts/escena.py`, de uno en uno.

El pipeline no sabe que existe: se le llama por linea de comandos y se lee lo que ya deja en disco
(`salida/<nombre>/informe.json` y su registro). Si la API se cierra, la escena en marcha se corta entera y queda "interrumpido":
no vuelve a empezar sola, hay que pedirlo (`reintentar`). Lo que estaba en cola si sigue al abrirla de nuevo.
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

from api_procesos import OCULTO, Arbol
from comun import D_IN, D_LOG, D_OUT, ROOT, Turno, leer_json

D_API = D_LOG / "api"
ETAPAS = ["preparar", "analizar", "medir", "maqueta", "objetos", "materiales", "ensamblar", "revisar", "exportar"]
RE_ETAPA = re.compile(r"== (" + "|".join(ETAPAS) + r")\s*$", re.M)
OCUPADO = 3                                             # codigo de salida de escena.py si ya hay otra corrida


class Cola:
    """Trabajos pendientes y acabados, y el hilo que los ejecuta de uno en uno."""

    def __init__(self, carpeta: Path = D_API, lanzador: list[str] | None = None, espera: float = 2.0,
                 entrada: Path = D_IN, salida: Path = D_OUT, turno: Path | None = None,
                 limpieza: list[str] | None = None):
        """Todo se puede sustituir (carpetas, orden que lanza el pipeline, espera) para probar sin generar nada."""
        self.dir, self.espera, self.entrada, self.salida, self.turno = carpeta, espera, entrada, salida, turno
        self.lanzador = lanzador or [sys.executable, "-u", str(ROOT / "scripts" / "escena.py")]
        self.limpieza = limpieza or [sys.executable, "-u", str(ROOT / "scripts" / "api_procesos.py")]
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cerrojo, self._marcha = threading.RLock(), None   # _marcha: (trabajo, Arbol, ya acabado) de la escena en curso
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
        """Actualiza columnas de un trabajo. Con `solo_si`, unicamente si sigue en ese estado; devuelve si cambio algo."""
        with self._bd() as bd:
            sql = f"UPDATE trabajos SET {', '.join(f'{k}=?' for k in c)} WHERE id=?" + (" AND estado=?" if solo_si else "")
            return bd.execute(sql, [*c.values(), id, *([solo_si] if solo_si else [])]).rowcount == 1

    def _fila(self, r) -> dict | None:
        """Fila de SQLite -> diccionario con las opciones y los archivos ya leidos."""
        return {**dict(r), "opciones": json.loads(r["opciones"]), "archivos": json.loads(r["archivos"])} if r else None

    def encolar(self, nombre: str, opciones: dict, archivos: list[str]) -> dict:
        """Apunta un trabajo nuevo al final de la cola y despierta al hilo."""
        id = uuid.uuid4().hex[:12]
        with self._bd() as bd:
            bd.execute("INSERT INTO trabajos (id, nombre, estado, opciones, archivos, creado) VALUES (?,?,?,?,?,?)",
                       (id, nombre, "en_cola", json.dumps(opciones), json.dumps(archivos), time.time()))
        self._despierta.set()
        return self.ver(id)

    def ver(self, id: str) -> dict | None:
        """Un trabajo por su id, o None."""
        with self._bd() as bd:
            return self._fila(bd.execute("SELECT * FROM trabajos WHERE id=?", (id,)).fetchone())

    def lista(self, limite: int = 50) -> list[dict]:
        """Los ultimos trabajos, del mas nuevo al mas antiguo."""
        with self._bd() as bd:
            return [self._fila(r) for r in bd.execute("SELECT * FROM trabajos ORDER BY n DESC LIMIT ?", (limite,))]

    def posicion(self, t: dict) -> int:
        """Puesto en la cola; 1 es el siguiente."""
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
        """Devuelve a la cola un trabajo en pausa. False si no lo estaba."""
        ok = self._cambiar(id, "pausado", estado="en_cola", continuar=1, fin=None)
        self._despierta.set()
        return ok

    def reintentar(self, id: str) -> bool:
        """Sigue desde la ultima etapa completa (el pipeline empieza de cero si no hay ninguna)."""
        ok = any(self._cambiar(id, e, estado="en_cola", continuar=1, fin=None, error=None, motivo=None) for e in ("interrumpido", "error"))
        self._despierta.set()
        return ok

    # -------------------------------------------------------------- lo que deja el pipeline
    def registro(self, t: dict) -> Path:
        """Archivo donde va lo que escribe el pipeline por pantalla."""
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
        """Ultima etapa que anuncia el registro, o None si aun no ha empezado."""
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
            self._cambiar(t["id"], "ejecutando", estado="terminado", fin=time.time(), motivo=None)
        elif e.startswith("pausa_"):
            self._cambiar(t["id"], "ejecutando", estado="pausado", fin=time.time(), motivo=e[6:])
        else:
            m = i.get("error") if e == "error" else None
            if not m:
                try:
                    m = self.registro(t).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1]
                except (OSError, IndexError):
                    m = "sin registro"
                m = f"el proceso acabo antes de tiempo (codigo {codigo}). Ultima linea: {m}"
            self._cambiar(t["id"], "ejecutando", estado="error", fin=time.time(), error=str(m)[:1000], motivo=None)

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
        """Linea de comandos con la que se ejecuta el trabajo."""
        o = t["opciones"]
        r = [*self.lanzador, "--escena", t["nombre"], "--llm", o["llm"], "--revision", o["revision"], "--blender", o["blender"]]
        if not o.get("texturas_foto", True):
            r.append("--sin-texturas-foto")
        return r + (["--continuar"] if t["continuar"] else [])

    def _ejecutar(self, t: dict) -> None:
        """Lanza el pipeline, lo vigila hasta que acaba y apunta como ha terminado."""
        with self._cerrojo:
            if self._parar.is_set() or not self._cambiar(t["id"], "en_cola", estado="ejecutando", inicio=time.time(), fin=None, error=None, motivo=None):
                return                                  # se cierra la API, o lo cancelaron justo ahora
            t = self.ver(t["id"])
            with open(self.registro(t), "ab") as log:
                a = Arbol(self.orden(t), cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            self._marcha = (t, a, False)
        marcado = False
        while a.p.poll() is None:
            if self._parar.wait(min(self.espera, 1)):
                return                                  # de la escena se encarga _cortar
            if not marcado and self._acabado(t):
                with self._cerrojo:
                    if self._parar.is_set():
                        return
                    self._cerrar(t, None)
                    self._marcha, marcado = (t, a, True), True
        with self._cerrojo:
            if self._parar.is_set():
                return
            a.soltar()
            self._marcha = None
            if marcado:
                return
            if a.p.returncode == OCUPADO and not self.informe(t):
                self._cambiar(t["id"], "ejecutando", estado="en_cola", inicio=None, motivo="hay otra escena en marcha fuera de la API")
            else:
                self._cerrar(t, a.p.returncode)

    def _interrumpir(self, t: dict) -> None:
        """Marca el trabajo como interrumpido y apunta en que etapa estaba."""
        e = self.etapa(t)
        self._cambiar(t["id"], "ejecutando", estado="interrumpido", fin=time.time(),
                      motivo="se cerro la API" + (f" durante '{e}'" if e else "") + "; usa /reintentar para seguir")

    def _limpiar(self) -> None:
        """Proceso aparte, que sobrevive a la API: volver a cargar el modelo de LM Studio tarda minutos."""
        with open(self.dir / "limpieza.log", "ab") as log:
            subprocess.Popen(self.limpieza, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **OCULTO)

    def _cortar(self) -> None:
        """Para la escena en marcha con todos sus procesos. Si ya habia terminado, la da por buena."""
        with self._cerrojo:
            if not self._marcha:
                return
            (t, a, acabado), self._marcha = self._marcha, None
            if acabado or self._acabado(t):             # la escena esta completa: solo falta que devuelva el modelo a LM Studio
                self._cerrar(t, None)
                a.soltar()
                return
            self._interrumpir(t)
            a.matar()
            self._limpiar()

    def _recoger(self) -> None:
        """Si la API murio de golpe (Administrador de tareas, corte de luz), Windows ya paro la escena: aqui se anota."""
        with self._bd() as bd:
            ts = [self._fila(r) for r in bd.execute("SELECT * FROM trabajos WHERE estado='ejecutando'")]
        for t in ts:
            if self._acabado(t):
                self._cerrar(t, None)
            else:
                self._interrumpir(t)
                self._limpiar()

    def _bucle(self) -> None:
        """Hilo de la cola: coge el primero, lo ejecuta y vuelve a mirar, hasta que se llame a parar()."""
        while not self._parar.is_set():
            self._despierta.clear()
            with self._bd() as bd:
                t = self._fila(bd.execute("SELECT * FROM trabajos WHERE estado='en_cola' ORDER BY n LIMIT 1").fetchone())
            if t and self.libre():
                try:
                    self._ejecutar(t)
                    continue
                except Exception as ex:                 # un trabajo roto no para la cola
                    self._cambiar(t["id"], "ejecutando", estado="error", fin=time.time(), error=f"{type(ex).__name__}: {ex}"[:1000])
            elif t:
                self._cambiar(t["id"], "en_cola", motivo="espera a que acabe la escena en marcha (o a que LM Studio recargue su modelo)")
            self._despierta.wait(self.espera)

    def arrancar(self) -> None:
        """Recoge lo que dejo a medias la vez anterior y pone en marcha el hilo."""
        self._parar.clear()
        self._recoger()
        self._hilo = threading.Thread(target=self._bucle, name="cola", daemon=True)
        self._hilo.start()

    def parar(self) -> None:
        """Corta la escena en marcha. Se puede llamar dos veces (cierre de ventana y cierre normal)."""
        self._parar.set()
        self._despierta.set()
        self._cortar()
        if self._hilo and self._hilo is not threading.current_thread():
            self._hilo.join(10)
