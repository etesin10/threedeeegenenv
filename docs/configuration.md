# Configuration

## Where each thing is
| File | What it holds | Pushed to git? |
|---|---|---|
| `config.yaml` | Every setting, with its default value | yes |
| `config.local.yaml` | What belongs to your PC. It overrides the previous one | no |
| `config.local.example.yaml` | Template to create yours | yes |
| `scripts/catalog.yaml` | Object kinds: words, typical sizes and how they are built | yes |
| `01_input/<scene>/objects.json`, `notes.txt` | Settings of a single scene ([details](scenes.md#input-01_inputname)) | no |
| `.opencode/commands/`, `AGENTS.md` | Instructions for agents | yes |
| `.vscode/tasks.json` | VS Code tasks (*Terminal > Run Task*) | yes |

In `config.local.yaml` put only what changes; the rest comes from `config.yaml`. If there is a typo, the program says so when it starts.
A `config.local.yaml` written for the Spanish version (`comando_arranque`, `proveedor`, `ninguno`...) still works: it prints a warning
with the new name of each key. See [migration.md](migration.md).

## `config.yaml` settings
| Setting | Default | What it does |
|---|---|---|
| `comfyui.url` | `http://127.0.0.1:8188` | Where ComfyUI is |
| `comfyui.start_command` | `null` | Command to open it if it is closed |
| `comfyui.models_folder` | `null` | The `models` folder. Empty: ComfyUI is asked |
| `comfyui.reference_timeout_s`, `timeout_3d_s` | 600, 3600 | Maximum wait per image and per 3D model |
| `llm.provider` | `lmstudio` | Default brain |
| `llm.resident_model` | `null` | Model left in LM Studio at the end if there was none |
| `llm.lms_exe` | `auto` | LM Studio's `lms` program |
| `review_mode` | `never` | `pauses` to stop at blockout, objects and review |
| `photo_textures` | `true` | `false`: nothing in the scene is made of the photo's pixels (ground, far mountains, far objects); CC0 materials and 3D relief instead |
| `agent.max_review_rounds` | 2 | Correction rounds |
| `agent.max_object_retries` | 1 | Retries per object |
| `agent.seed` | 42 | Change it to get another version |
| `models.*`, `vision.sam3`, `vision.moge` | | Names of the [models](models.md) |
| `vision.detection_threshold` | 0.5 | Lower finds more objects, and more false ones |
| `vision.ceiling_height_m` | 2.44 | Ceiling height |
| `objects.shape_resolution` | 1024 | TRELLIS.2 detail. With 1536 it takes about three times longer |
| `objects.triangles`, `texture` | 8000 to 25000, 2048 | Size of each model |
| `objects.max_objects` | 25 | Different models generated, at most |
| `reference`, `trellis`, `textures`, `mid_poly` | | Fine settings of FLUX.2, TRELLIS.2 and the mesh |
| `materials.polyhaven`, `resolution`, `total_limit_mb` | `true`, `1k`, 200 | Textures from the internet |
| `render.engine`, `samples`, `resolution` | `CYCLES`, 96, 1024 | Final image. `BLENDER_EEVEE` is faster |
| `blender.exe` | `auto` | The newest Blender there is |
| `blender.mode` | `auto` | `auto`, `mcp` or `headless` ([details](scenes.md#open-blender-mcp-or-headless)) |
| `blender.mcp_host`, `mcp_port` | `127.0.0.1`, 9876 | MCP addon |

## Environment variables
| Variable | What for |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` | Keys of the paid providers. **Only here, never in a file** |
| `ESCENAS3D_API_PORT` | API port (8765) |
| `COMFY_MODELS` | `models` folder for the download |
| `SCENE3D_DIR` | Scene folder for `import_into_unreal.py`, if it is not next to it |

## LLM providers
They are in `llm.providers`. There are three roles: `vision_analyst`, `reviewer` and `code_modeler`. Any OpenAI-compatible server is one more entry:
```yaml
llm:
  provider: my_server
  providers:
    my_server:
      kind: openai
      base_url: http://127.0.0.1:8080/v1
      key_env: null
      models: {vision_analyst: model-with-vision, reviewer: model-with-vision, code_modeler: another-model}
```
Really tested: `lmstudio` and `none`. `ollama`, `openai`, `claude`, `openrouter` and `gemini` are written, but **have never been called**.
With Ollama, memory is not managed automatically: if it does not fit next to ComfyUI, unload the model yourself. If the LLM fails, the scene goes on with rules.

## `Scene.cmd` options
| Option | What it does |
|---|---|
| (none) | Processes everything pending in `01_input` |
| `--scene NAME` | Only that folder |
| `--llm NAME` | Provider, or `none` |
| `--review-mode pauses` | Stops at blockout, objects and review |
| `--no-photo-textures` | Same as `photo_textures: false` for this run |
| `--resume` | Continues after a pause or a cut |
| `--from-stage STAGE` | Redoes from `prepare`, `analyze`, `measure`, `blockout`, `objects`, `materials`, `assemble`, `review` or `export` |
| `--blender auto\|mcp\|headless` | Where it is assembled |
| `--graph` | Redraws `docs/graph.md` |

The Spanish options (`--escena`, `--revision pausas`, `--continuar`, `--desde objetos`...) still work, with a warning.
Exit code of `scripts\scene.py`: 0 fine, 1 some scene failed, 2 the folder does not exist, 3 another one is already running, 130 cut with Ctrl+C.

## The other programs
| Double click | Options |
|---|---|
| `Check.cmd` | |
| `Download-Models.cmd` | `--check`, `--folder PATH`, `--connections N` |
| `Start-API.cmd`, `Stop-API.cmd` | `--port N` |
| `scripts\py.cmd FILE` | Runs a script with the project environment; creates it if missing. `--install-only` only creates it |
