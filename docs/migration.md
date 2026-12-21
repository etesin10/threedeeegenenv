# Moving from the Spanish version

Up to December 2026 the project was written in Spanish (branch `main`): folders, files, options, settings and code.
This version uses English names everywhere. Nothing you made with the Spanish version is lost, moved or deleted.

## What keeps working without doing anything
| Old | What happens |
|---|---|
| `config.local.yaml` with Spanish keys (`comando_arranque`, `proveedor`, `modelos`, `analista_vision`...) and values (`ninguno`, `nunca`, `pausas`) | It is read as before. At start it prints a warning with the new name of each key |
| Command-line options `--escena`, `--revision pausas`, `--continuar`, `--desde objetos`, `--grafo`, `--llm ninguno`, `--puerto`, `--detener`, `--comprobar`, `--carpeta` | They are translated, with a warning |
| Input folders with `referencia.png`, `notas.txt`, `objetos.json` (with Spanish keys) or `objetos/<kind>.png` | They are read |
| Variables `ESCENAS3D_API_PUERTO`, `ESCENA3D_DIR` | They are read (new names: `ESCENAS3D_API_PORT`, `SCENE3D_DIR`) |

What does **not** work by itself: the new version looks for scenes in `01_input/` and writes to `output/`, so it does not see `01_entrada/` or `salida/`.
The library is in `library/objects` and `library/materials`. Copy the old things with the script below.

## Renaming your `config.local.yaml` (recommended)
Change each key the warning lists. The most common ones:

| Old | New |
|---|---|
| `comfyui.comando_arranque` | `comfyui.start_command` |
| `comfyui.carpeta_modelos` | `comfyui.models_folder` |
| `llm.proveedor` / `llm.proveedores` | `llm.provider` / `llm.providers` |
| `llm.modelo_residente` | `llm.resident_model` |
| `modelos: {analista_vision, modelador_codigo, revisor}` | `models: {vision_analyst, code_modeler, reviewer}` |
| `tipo`, `clave_env`, `gestionar_memoria`, `contexto` | `kind`, `key_env`, `manage_memory`, `context` |
| `revision: nunca \| pausas` | `review_mode: never \| pauses` |
| `objetos: {max_objetos, textura, resolucion_forma}` | `objects: {max_objects, texture, shape_resolution}` |
| `render: {motor, muestras}` | `render: {engine, samples}` |
| `blender: {modo, mcp_puerto}` | `blender: {mode, mcp_port}` |

The complete table is `scripts/legacy_names.py`.

## Copying old scenes, inputs and library models
```powershell
.venv\Scripts\python.exe scripts\migrate_legacy.py            # lists what it would copy
.venv\Scripts\python.exe scripts\migrate_legacy.py --apply    # copies it
```
| From | To |
|---|---|
| `01_entrada\<scene>\` | `01_input\<scene>\` (`referencia.png` → `reference.png`, `notas.txt` → `notes.txt`...) |
| `salida\<scene>\` | `output\<scene>\` (`informe.json` → `report.json`, `escena.blend` → `scene.blend`, `objetos\` → `objects\`, `trabajo\` → `work\`...) |
| `library\objetos\<model>\` | `library\objects\<model>\`, with the key recomputed so new scenes reuse it |
| `library\materiales\` | `library\materials\` |

- It **only copies**. The old folders stay as they are; delete them yourself when you no longer want them.
- Folders whose name starts with `_` (archives such as `salida\_pruebas`) are skipped.
- If a target file already exists, it is left alone, so running it twice is safe.
- JSON files get English keys and English values where the value is a pipeline name (kind, route, stage, status). Free text written by the
  LLM (descriptions, the kind names it invented) and the names of the objects of old scenes (`armario_alto_1`...) stay as they were.
- FBX files have their texture paths fixed (`objetos/` → `objects/`, `texturas/` → `textures/`). The `.blend` files are copied as they are:
  if Blender cannot find a texture, use *File > External Data > Find Missing Files* on the `textures` folder, or open the original in `salida\`.
- A library model is reused only if the script can recognise the settings it was made with; the ones it cannot are listed and left only in
  `library\objetos` (they would be generated again when needed).
- `--resume` on a copied scene is possible but not tested; to be safe, redo it with `--from-stage measure`.

## Using the Spanish version
It is still on the `main` branch, unchanged. Both versions can live on the same PC, each with its own folders, but do not run them at the same time:
each one has its own run lock and they would compete for memory.
