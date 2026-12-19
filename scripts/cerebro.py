"""Cerebro intercambiable por rol. Proveedores definidos en config.yaml (llm.proveedores):

  tipo: openai     cualquier servidor con /chat/completions (LM Studio, OpenAI, Ollama, OpenRouter, vLLM, Gemini)
  tipo: anthropic  API de Claude (SDK oficial)
  ninguno          sin LLM: preguntar() devuelve None y el flujo usa reglas

Las claves se leen solo de la variable de entorno `clave_env`. Un fallo del LLM nunca detiene el flujo.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import time
from pathlib import Path

import requests

from comun import D_LOG, guardar_json, leer_json

SISTEMA = ("Eres el director tecnico de un flujo que reconstruye escenarios en 3D para Unreal Engine a partir de "
           "imagenes. Respondes SIEMPRE con un unico objeto JSON valido, sin texto alrededor.")
SISTEMA_CODIGO = ("Eres un modelador 3D experto en la API de Python de Blender 5 (bpy/bmesh). "
                  "Respondes SOLO con un bloque de codigo Python, sin explicaciones.")


def imagen_b64(p: Path, lado_max=1024) -> tuple[str, str]:
    """JPEG reescalado: menos memoria y menos tokens."""
    from PIL import Image
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        fondo = Image.new("RGBA", im.size, "white")
        im = Image.alpha_composite(fondo, im)
    im = im.convert("RGB")
    im.thumbnail((lado_max, lado_max))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return base64.standard_b64encode(b.getvalue()).decode(), "image/jpeg"


def extraer_json(t: str) -> dict:
    """Primer objeto JSON de una respuesta, aunque venga con texto, pensamiento o comas de mas. ValueError si no hay."""
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    i = t.find("{")
    if i < 0:
        raise ValueError(f"sin JSON en la respuesta: {t[:160]!r}")
    cuerpo = t[i:]
    for intento in (cuerpo, re.sub(r",\s*([}\]])", r"\1", cuerpo)):     # tolerar comas finales
        try:
            return json.JSONDecoder().raw_decode(intento)[0]
        except ValueError as e:
            err = e
    raise ValueError(f"JSON invalido: {err}")


def extraer_codigo(t: str) -> str:
    """Codigo Python de una respuesta, con o sin bloque ```."""
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, flags=re.S)
    return (m.group(1) if m else t).strip()


def peticion_openai(prov: dict, modelo: str, sistema: str, prompt: str, imagenes: list[Path], max_tokens: int) -> dict:
    """Construye la peticion HTTP (sin enviarla), para poder probarla sin red."""
    contenido: list | str = prompt
    if imagenes:
        contenido = [{"type": "text", "text": prompt}]
        for p in imagenes:
            d, mt = imagen_b64(p)
            contenido.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{d}"}})
    cab = {"Content-Type": "application/json"}
    if prov.get("clave_env"):
        clave = os.environ.get(prov["clave_env"])
        if not clave:
            raise RuntimeError(f"falta la variable de entorno {prov['clave_env']}")
        cab["Authorization"] = f"Bearer {clave}"
    cuerpo = {"model": modelo,
              "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": contenido}]}
    if "api.openai.com" in prov["base_url"]:
        cuerpo["max_completion_tokens"] = max_tokens      # los modelos nuevos de OpenAI no aceptan max_tokens
    else:
        cuerpo.update(max_tokens=max_tokens, temperature=0.2)
    cuerpo.update(prov.get("extra") or {})
    return {"url": prov["base_url"].rstrip("/") + "/chat/completions", "headers": cab, "json": cuerpo}


def peticion_claude(prov: dict, modelo: str, sistema: str, prompt: str, imagenes: list[Path], max_tokens: int) -> dict:
    """Argumentos para anthropic.Anthropic().messages.create(**kwargs)."""
    contenido = []
    for p in imagenes:
        d, mt = imagen_b64(p)
        contenido.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": d}})
    contenido.append({"type": "text", "text": prompt})
    return {"model": modelo, "max_tokens": max_tokens, "system": sistema,
            "output_config": {"effort": prov.get("esfuerzo", "medium")},
            "messages": [{"role": "user", "content": contenido}]}


class GestorLMStudio:
    """Carga un modelo a la vez y devuelve LM Studio a su estado original al terminar.

    El estado original se guarda en disco: si el proceso muere, la siguiente ejecucion lo recupera.
    """
    ESTADO = D_LOG / "lmstudio_estado.json"

    def __init__(self, lms: str, log=print, contexto=16384):
        """`lms` es la ruta del programa de LM Studio; vacia = no se gestiona nada."""
        self.lms, self.log, self.ctx = lms, log, contexto
        self.activo = bool(lms) and Path(lms).exists()
        self.mio: str | None = None                     # modelo que ha cargado esta corrida

    def _run(self, *a, timeout=900) -> str:
        """Ejecuta `lms` y devuelve lo que escribe. RuntimeError si falla."""
        r = subprocess.run([self.lms, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"lms {a[0]}: {(r.stderr or r.stdout).strip()[-300:]}")
        return r.stdout

    def cargados(self) -> list[dict]:
        """Modelos en memoria ahora; lista vacia si LM Studio no responde."""
        if not self.activo:
            return []
        try:
            return json.loads(self._run("ps", "--json", timeout=60) or "[]")
        except Exception:
            return []

    def _recordar(self, lista):
        """Apunta en disco lo que habia cargado antes de tocar nada, una sola vez por corrida."""
        if not self.ESTADO.exists():
            guardar_json(self.ESTADO, [{"key": x["modelKey"], "ctx": x.get("contextLength")} for x in lista if not x.get("ttlMs")])

    def liberar(self):
        """Vacia LM Studio para dejar la memoria a ComfyUI."""
        c = self.cargados()
        self._recordar(c)
        if c:
            self.log(f"  memoria: descargo {[x['modelKey'] for x in c]} de LM Studio")
            self._run("unload", "--all", timeout=120)

    def asegurar(self, modelo: str):
        """Deja cargado ese modelo y ninguno mas."""
        c = self.cargados()
        self._recordar(c)
        if [x["modelKey"] for x in c] == [modelo]:
            return
        if c:
            self._run("unload", "--all", timeout=120)
        self.log(f"  memoria: cargo {modelo} en LM Studio")
        self._run("load", modelo, "-y", "-c", str(self.ctx), "--parallel", "1", "--gpu", "max")
        self.mio = modelo

    def restaurar(self, por_defecto: str | None = None):
        """Vuelve a cargar lo que habia al empezar o, si no habia nada, `por_defecto`."""
        if not self.activo:
            return
        quiero = leer_json(self.ESTADO, [])
        if not quiero and por_defecto:
            quiero = [{"key": por_defecto, "ctx": None}]
        for n in range(2):                             # que LM Studio falle no estropea una escena terminada
            try:
                hay = {(x["modelKey"], x.get("contextLength")) for x in self.cargados()}
                if not all(any(q["key"] == k and q["ctx"] in (None, c) for k, c in hay) for q in quiero):
                    self._run("unload", "--all", timeout=120)
                    for q in quiero:
                        self.log(f"memoria: vuelvo a cargar {q['key']} en LM Studio")
                        self._run("load", q["key"], "-y", *(["-c", str(q["ctx"])] if q.get("ctx") else []))
                elif not quiero and self.mio in {k for k, _ in hay}:   # no habia nada cargado: tampoco se deja
                    self._run("unload", self.mio, timeout=120)
                break
            except Exception as e:
                self.log(f"aviso: no pude restaurar LM Studio ({str(e)[:150]})")
                if n:
                    return                             # el estado queda en disco para la proxima ejecucion
                time.sleep(5)
        self.ESTADO.unlink(missing_ok=True)


class Cerebro:
    """Punto unico para hablar con el LLM. Los roles (analista_vision, revisor, modelador_codigo) se asignan a modelos en config.yaml."""

    def __init__(self, cfg: dict, log=print, antes_de_usar=None, lms_exe: str | None = None):
        """`antes_de_usar` se llama antes de cargar un modelo local, para que ComfyUI suelte la memoria."""
        self.cfg, self.log = cfg["llm"], log
        self.proveedor = self.cfg["proveedor"]
        self.antes = antes_de_usar                        # p.ej. liberar la VRAM de ComfyUI
        self.llamadas: list[dict] = []
        self.prov = None
        if self.proveedor != "ninguno":
            if self.proveedor not in self.cfg["proveedores"]:
                raise SystemExit(f"Proveedor '{self.proveedor}' no definido en config.yaml (llm.proveedores)")
            self.prov = self.cfg["proveedores"][self.proveedor]
        self.lm = GestorLMStudio(lms_exe or "", log,
                                 (self.prov or {}).get("contexto", 16384))

    @property
    def disponible(self) -> bool:
        """Hay un LLM configurado. Con 'ninguno', False."""
        return self.prov is not None

    def _texto(self, rol: str, sistema: str, prompt: str, imagenes: list[Path], max_tokens: int) -> str:
        """Una pregunta al proveedor. Devuelve el texto tal cual; lanza excepcion si falla."""
        modelo = self.prov["modelos"][rol]
        if self.prov.get("gestionar_memoria"):
            if self.antes:
                self.antes()
            self.lm.asegurar(modelo)
        if self.prov["tipo"] == "anthropic":
            import anthropic
            r = anthropic.Anthropic().messages.create(**peticion_claude(self.prov, modelo, sistema, prompt, imagenes, max_tokens))
            if r.stop_reason == "refusal":
                raise RuntimeError("el modelo rechazo la peticion")
            return "".join(b.text for b in r.content if b.type == "text")
        pet = peticion_openai(self.prov, modelo, sistema, prompt, imagenes, max_tokens)
        r = requests.post(**pet, timeout=self.cfg.get("timeout_s", 900))
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        eleccion = r.json()["choices"][0]
        if eleccion.get("finish_reason") == "length":
            self.log("  [LLM] aviso: respuesta cortada por longitud")
        return eleccion["message"].get("content") or ""

    def _intentar(self, rol, sistema, prompt, imagenes, max_tokens, extraer, intentos=2):
        """Pregunta y extrae la respuesta, con reintentos. None si no hay LLM o no responde algo valido."""
        if not self.disponible:
            return None
        for n in range(intentos):
            t0 = time.time()
            try:
                res = extraer(self._texto(rol, sistema, prompt, imagenes or [], max_tokens))
                self.llamadas.append({"rol": rol, "modelo": self.prov["modelos"][rol], "s": round(time.time() - t0, 1), "ok": True})
                return res
            except Exception as e:
                self.llamadas.append({"rol": rol, "s": round(time.time() - t0, 1), "ok": False, "error": str(e)[:200]})
                self.log(f"  [LLM {self.proveedor}/{rol}] intento {n + 1}: {type(e).__name__}: {str(e)[:200]}")
        self.log("  [LLM] sigo con reglas fijas")
        return None

    def preguntar(self, rol: str, prompt: str, imagenes: list[Path] | None = None, max_tokens=12000, intentos=2) -> dict | None:
        """JSON del modelo, o None (sin LLM o fallo) => quien llama usa reglas."""
        return self._intentar(rol, SISTEMA, prompt, imagenes, max_tokens, extraer_json, intentos)

    def programar(self, prompt: str, imagenes: list[Path] | None = None, max_tokens=12000) -> str | None:
        """Codigo Python del modelo, o None (sin LLM o fallo) => quien llama genera el objeto con TRELLIS."""
        return self._intentar("modelador_codigo", SISTEMA_CODIGO, prompt, imagenes, max_tokens, extraer_codigo)
