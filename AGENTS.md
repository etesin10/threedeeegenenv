# Escenas3D: instructions for agents (Claude Code, Codex, OpenCode, etc.)

Turns **a photo (or a text) of a place** into a **3D scene with separate objects** at real scale, ready for Unreal.
Answer the user in their own language.

## How to run it (do not reimplement the flow: use the script)
For a new scene, **first** create `01_input/<name>/` and copy the photo there as `reference.jpg` (or `.png`), or write `description.txt`.
Without that folder the script ends at once.
```
.venv/Scripts/python.exe -u scripts/scene.py --scene retro_kitchen                 # one scene
.venv/Scripts/python.exe -u scripts/scene.py                                       # everything pending in 01_input
.venv/Scripts/python.exe -u scripts/scene.py --scene X --llm none                  # without LLM
.venv/Scripts/python.exe -u scripts/scene.py --scene X --review-mode pauses        # stops at blockout, objects and review
.venv/Scripts/python.exe -u scripts/scene.py --scene X --resume                    # after a pause or a cut
.venv/Scripts/python.exe -u scripts/scene.py --scene X --from-stage assemble       # redo from a stage
.venv/Scripts/python.exe -m pytest -q                                              # tests (seconds, no GPU)
```
It takes tens of minutes: run it in the background and look at `logs/scene_<name>_<date>.log`.
Exit codes: 0 fine, 1 some scene failed, 2 the scene does not exist, 3 another one is already running.
If it fails because of the environment: `.venv/Scripts/python.exe scripts/check_setup.py` says what is missing. Guides in `docs/` (index in `README.md`).

**If your model runs in LM Studio** (OpenCode with a local model): the flow unloads it while it works. Launch the scene in another window
(`powershell -NoProfile -Command "Start-Process .\Scene.cmd -ArgumentList '--scene X'"`), end your turn and do not check progress until the user asks.

`--blender auto|mcp|headless`: with `auto` (default) the scene is assembled in the user's open Blender if the MCP addon answers on
127.0.0.1:9876 and there is no work of theirs; otherwise headless. Do not do it yourself with MCP tools: the script does it. The MCP is for
touch-ups at the end ("move the fridge"). Look at `blender` in `report.json` to know which way was used.

## Local API (optional)
`Start-API.cmd` opens http://127.0.0.1:8765 (contract at `/docs`, guide in `docs/api.md`). It wraps `scripts/scene.py` from the command line:
`POST /scenes` queues, `GET /scenes/{id}` gives the status and `GET /scenes/{id}/result` lists the files. One job at a time.
If you change the stages, the options of `scene.py` or the fields of `report.json`, check `scripts/api_queue.py`.

## Folders
- `01_input/<name>/`: `reference.png` (it rules) and more optional views, **or** only a `.txt`. Optional: `notes.txt` (style, scale),
  `objects.json` (manual list, replaces the LLM), `objects/<object>.png` (your own photo of an object).
- `output/<name>/`: `scene.blend`, `scene.glb`, `scene.fbx`, `objects/<obj>/SM_<obj>.*`, `layout.json`, `import_into_unreal.py`,
  `render_vs_reference.png`, `render_view2.png`, `report.json`. `work/` keeps the intermediate state.
- `library/`: TRELLIS models and CC0 materials reusable across scenes.
- `01_entrada/`, `salida/`, `library/objetos/`, `library/materiales/`: left by the Spanish version. Do not touch them; `scripts/migrate_legacy.py`
  copies them to the folders above (`docs/migration.md`).

## Stages (`scripts/scene.py`, LangGraph)
prepare → analyze → measure → blockout → objects → materials → assemble → review → (assemble | export)

## How to take control by hand
1. `--review-mode pauses`, look at `output/<name>/blockout_vs_reference.png`.
2. Edit `output/<name>/work/scene.json` (`pos` in meters, `rot` in radians, `size`, `scale`) or `analysis.json`.
3. Continue with `--resume`, or `--from-stage <stage>` to redo only that part.

## AI providers
`config.yaml → llm.providers`. Any OpenAI-compatible server is one more entry (`kind: openai`, `base_url`, `key_env`).
Roles: `vision_analyst`, `code_modeler`, `reviewer`. An LLM failure never stops the flow.

## Rules
- **Do not close processes or programs you did not open yourself** (ComfyUI, LM Studio, Blender, python): they may be the user's. If memory runs out or
  something does not answer, say so and stop; do not fix it by force.
- If the script fails twice with the same error, do not keep trying: show the error to the user.
- Never write keys in files: only environment variables (`key_env`).
- **Do not use paid providers** (openai, claude, openrouter, gemini) unless the user asks.
- Do not put paths of a specific PC in the code or in `config.yaml`: they go in `config.local.yaml`, which git ignores.
- Every module, class and function has its docstring in English (a test watches it).
- Do not delete anything in `output/`, `library/`, `salida/` or `01_entrada/` without asking.
- ComfyUI and LM Studio do not fit in memory at the same time: the flow alternates them. Do not load models while it runs.
- To add an object kind: an entry in `scripts/catalog.yaml` and, if it is hard-surface, a function in `scripts/blender/templates.py`.
