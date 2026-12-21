"""Brain swappable by role. Providers defined in config.yaml (llm.providers):

  kind: openai     any server with /chat/completions (LM Studio, OpenAI, Ollama, OpenRouter, vLLM, Gemini)
  kind: anthropic  Claude API (official SDK)
  none             no LLM: ask() returns None and the flow uses rules

Keys are read only from the environment variable `key_env`. An LLM failure never stops the flow.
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

from common import D_LOG, save_json, read_json

SYSTEM = ("You are the technical director of a flow that rebuilds scenes in 3D for Unreal Engine from "
           "images. You ALWAYS answer with a single valid JSON object, with no text around it.")
SYSTEM_CODE = ("You are a 3D modeller expert in the Blender 5 Python API (bpy/bmesh). "
                  "You answer ONLY with a Python code block, without explanations.")


def image_b64(p: Path, max_side=1024) -> tuple[str, str]:
    """Rescaled JPEG: less memory and fewer tokens."""
    from PIL import Image
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        back = Image.new("RGBA", im.size, "white")
        im = Image.alpha_composite(back, im)
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return base64.standard_b64encode(b.getvalue()).decode(), "image/jpeg"


def extract_json(t: str) -> dict:
    """First JSON object of an answer, even if it comes with text, thinking or extra commas. ValueError if there is none."""
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    i = t.find("{")
    if i < 0:
        raise ValueError(f"no JSON in the answer: {t[:160]!r}")
    body = t[i:]
    for attempt in (body, re.sub(r",\s*([}\]])", r"\1", body)):     # tolerate trailing commas
        try:
            return json.JSONDecoder().raw_decode(attempt)[0]
        except ValueError as e:
            err = e
    raise ValueError(f"Invalid JSON: {err}")


def extract_code(t: str) -> str:
    """Python code of an answer, with or without a ``` block."""
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, flags=re.S)
    return (m.group(1) if m else t).strip()


def openai_request(prov: dict, model: str, system: str, prompt: str, images: list[Path], max_tokens: int) -> dict:
    """Builds the HTTP request (without sending it), so it can be tested offline."""
    content: list | str = prompt
    if images:
        content = [{"type": "text", "text": prompt}]
        for p in images:
            d, mt = image_b64(p)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{d}"}})
    cab = {"Content-Type": "application/json"}
    if prov.get("key_env"):
        key = os.environ.get(prov["key_env"])
        if not key:
            raise RuntimeError(f"missing environment variable {prov['key_env']}")
        cab["Authorization"] = f"Bearer {key}"
    body = {"model": model,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
    if "api.openai.com" in prov["base_url"]:
        body["max_completion_tokens"] = max_tokens      # new OpenAI models do not accept max_tokens
    else:
        body.update(max_tokens=max_tokens, temperature=0.2)
    body.update(prov.get("extra") or {})
    return {"url": prov["base_url"].rstrip("/") + "/chat/completions", "headers": cab, "json": body}


def claude_request(prov: dict, model: str, system: str, prompt: str, images: list[Path], max_tokens: int) -> dict:
    """Arguments for anthropic.Anthropic().messages.create(**kwargs)."""
    content = []
    for p in images:
        d, mt = image_b64(p)
        content.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": d}})
    content.append({"type": "text", "text": prompt})
    return {"model": model, "max_tokens": max_tokens, "system": system,
            "output_config": {"effort": prov.get("effort", "medium")},
            "messages": [{"role": "user", "content": content}]}


class LMStudioManager:
    """Loads one model at a time and returns LM Studio to its original state at the end.

    The original state is saved on disk: if the process dies, the next run recovers it.
    """
    STATE_FILE = D_LOG / "lmstudio_state.json"

    def __init__(self, lms: str, log=print, context=16384):
        """`lms` is the path of the LM Studio program; empty = nothing is managed."""
        self.lms, self.log, self.ctx = lms, log, context
        self.active = bool(lms) and Path(lms).exists()
        self.mine: str | None = None                     # model loaded by this run

    def _run(self, *a, timeout=900) -> str:
        """Runs `lms` and returns what it prints. RuntimeError if it fails."""
        r = subprocess.run([self.lms, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"lms {a[0]}: {(r.stderr or r.stdout).strip()[-300:]}")
        return r.stdout

    def loaded(self) -> list[dict]:
        """Models in memory now; empty list if LM Studio does not answer."""
        if not self.active:
            return []
        try:
            return json.loads(self._run("ps", "--json", timeout=60) or "[]")
        except Exception:
            return []

    def _remember(self, listing):
        """Writes to disk what was loaded before touching anything, only once per run."""
        if not self.STATE_FILE.exists():
            save_json(self.STATE_FILE, [{"key": x["modelKey"], "ctx": x.get("contextLength")} for x in listing if not x.get("ttlMs")])

    def free(self):
        """Empties LM Studio to leave the memory to ComfyUI."""
        c = self.loaded()
        self._remember(c)
        if c:
            self.log(f"  memory: unloading {[x['modelKey'] for x in c]} from LM Studio")
            self._run("unload", "--all", timeout=120)

    def ensure(self, model: str):
        """Leaves that model loaded and nothing else."""
        c = self.loaded()
        self._remember(c)
        if [x["modelKey"] for x in c] == [model]:
            return
        if c:
            self._run("unload", "--all", timeout=120)
        self.log(f"  memory: loading {model} in LM Studio")
        self._run("load", model, "-y", "-c", str(self.ctx), "--parallel", "1", "--gpu", "max")
        self.mine = model

    def restore(self, default: str | None = None):
        """Reloads what was there at the start or, if there was nothing, `default`."""
        if not self.active:
            return
        wanted = read_json(self.STATE_FILE, [])
        if not wanted and default:
            wanted = [{"key": default, "ctx": None}]
        for n in range(2):                             # an LM Studio failure does not spoil a finished scene
            try:
                present = {(x["modelKey"], x.get("contextLength")) for x in self.loaded()}
                if not all(any(q["key"] == k and q["ctx"] in (None, c) for k, c in present) for q in wanted):
                    self._run("unload", "--all", timeout=120)
                    for q in wanted:
                        self.log(f"memory: reloading {q['key']} in LM Studio")
                        self._run("load", q["key"], "-y", *(["-c", str(q["ctx"])] if q.get("ctx") else []))
                elif not wanted and self.mine in {k for k, _ in present}:   # nothing was loaded: nothing is left either
                    self._run("unload", self.mine, timeout=120)
                break
            except Exception as e:
                self.log(f"warning: could not restore LM Studio ({str(e)[:150]})")
                if n:
                    return                             # the state stays on disk for the next run
                time.sleep(5)
        self.STATE_FILE.unlink(missing_ok=True)


class Brain:
    """Single point to talk to the LLM. The roles (vision_analyst, reviewer, code_modeler) are assigned to models in config.yaml."""

    def __init__(self, cfg: dict, log=print, before_use=None, lms_exe: str | None = None):
        """`before_use` is called before loading a local model, so that ComfyUI releases memory."""
        self.cfg, self.log = cfg["llm"], log
        self.provider = self.cfg["provider"]
        self.before = before_use                        # e.g. free ComfyUI's VRAM
        self.calls: list[dict] = []
        self.prov = None
        if self.provider != "none":
            if self.provider not in self.cfg["providers"]:
                raise SystemExit(f"Provider '{self.provider}' not defined in config.yaml (llm.providers)")
            self.prov = self.cfg["providers"][self.provider]
        self.lm = LMStudioManager(lms_exe or "", log,
                                 (self.prov or {}).get("context", 16384))

    @property
    def available(self) -> bool:
        """An LLM is configured. With 'none', False."""
        return self.prov is not None

    def _text(self, role_: str, system: str, prompt: str, images: list[Path], max_tokens: int) -> str:
        """One question to the provider. Returns the text as is; raises if it fails."""
        model = self.prov["models"][role_]
        if self.prov.get("manage_memory"):
            if self.before:
                self.before()
            self.lm.ensure(model)
        if self.prov["kind"] == "anthropic":
            import anthropic
            r = anthropic.Anthropic().messages.create(**claude_request(self.prov, model, system, prompt, images, max_tokens))
            if r.stop_reason == "refusal":
                raise RuntimeError("the model refused the request")
            return "".join(b.text for b in r.content if b.type == "text")
        pet = openai_request(self.prov, model, system, prompt, images, max_tokens)
        r = requests.post(**pet, timeout=self.cfg.get("timeout_s", 900))
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        choice = r.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            self.log("  [LLM] warning: answer cut by length")
        return choice["message"].get("content") or ""

    def _attempt(self, role_, system, prompt, images, max_tokens, extract, attempts=2):
        """Asks and extracts the answer, with retries. None if there is no LLM or it does not answer something valid."""
        if not self.available:
            return None
        for n in range(attempts):
            t0 = time.time()
            try:
                res = extract(self._text(role_, system, prompt, images or [], max_tokens))
                self.calls.append({"role": role_, "model": self.prov["models"][role_], "s": round(time.time() - t0, 1), "ok": True})
                return res
            except Exception as e:
                self.calls.append({"role": role_, "s": round(time.time() - t0, 1), "ok": False, "error": str(e)[:200]})
                self.log(f"  [LLM {self.provider}/{role_}] attempt {n + 1}: {type(e).__name__}: {str(e)[:200]}")
        self.log("  [LLM] going on with fixed rules")
        return None

    def ask(self, role_: str, prompt: str, images: list[Path] | None = None, max_tokens=12000, attempts=2) -> dict | None:
        """JSON from the model, or None (no LLM or failure) => the caller uses rules."""
        return self._attempt(role_, SYSTEM, prompt, images, max_tokens, extract_json, attempts)

    def schedule(self, prompt: str, images: list[Path] | None = None, max_tokens=12000) -> str | None:
        """Python code from the model, or None (no LLM or failure) => the caller generates the object with TRELLIS."""
        return self._attempt("code_modeler", SYSTEM_CODE, prompt, images, max_tokens, extract_code)
