# Installation on a new PC

From zero to a generated scene. Nothing depends on fixed paths: you can clone the project wherever you want.

## 1. Is my PC good enough?

**It is only tested on one**: Windows 11, Ryzen AI Max+ 395 with Radeon 8060S, 128 GB of shared memory (108 GB for the GPU) and ROCm.
The rest of this table is an estimate from the size of the models, not a test.

| | Estimated minimum | Recommended |
|---|---|---|
| GPU memory | 16 GB, with the [low memory](#low-memory) settings and no LLM | 24 GB or more. For the 27B LLM, about 24 GB free |
| RAM | 32 GB | 64 GB |
| Disk | 40 GB free | 100 GB (SSD) if you add LM Studio models |

- **NVIDIA (CUDA)**: it should be the easiest case, because ComfyUI and Blender support it out of the box. Not tested.
- **AMD**: you need ComfyUI with ROCm. On the test PC it is opened with `--disable-dynamic-vram --highvram`, because it has memory to spare.
  **Do not copy those options** on a card with 24 GB or less.
- **Linux and macOS**: the `.cmd` files do not work. The code is Python and takes Linux into account, but nobody has run it there.

## 2. Programs

| Program | Tested version | What for |
|---|---|---|
| [Python](https://www.python.org/downloads/) | 3.12.10 (3.11 or later works) | The flow |
| [Git](https://git-scm.com/downloads) | any | Getting the project |
| [ComfyUI](https://docs.comfy.org/installation/system_requirements) | 0.43.2 | Image and 3D models. Comfy Desktop, or the [portable](https://docs.comfy.org/installation/comfyui_portable_windows) version |
| [Blender](https://www.blender.org/download/) | 5.2.2 | Assembling, rendering and exporting |
| [LM Studio](https://lmstudio.ai) (optional) | — | Local LLM. [Ollama](https://ollama.com) is also supported, but not tested |
| [Blender MCP addon](https://github.com/ahujasid/blender-mcp) (optional) | — | Watching the scene being assembled in your open Blender |
| Unreal Engine (optional) | 5.8 | Final destination |
| [OpenCode](https://opencode.ai/docs/) (optional) | — | Asking for scenes by chatting |

When installing Python tick *Add python.exe to PATH*. ComfyUI needs no extra nodes: the ones used ship with it, so it only has to be up to date.

## 3. Steps

**1. Clone the project** into a folder where you can write:
```powershell
git clone https://github.com/etesin10/threedeeegenenv.git
```

**2. Open ComfyUI** and check that it answers at http://127.0.0.1:8188. If yours uses another port (Comfy Desktop often does), write it down for step 4.

**3. Download the models** (about 24 GB, no account): double-click `Download-Models.cmd`. The first time it also creates the `.venv` environment.
If it is cut, open it again and it resumes where it was. When it ends, **restart ComfyUI** so it sees them.

**4. Set what is different on your PC** (you can skip it if everything is in its usual place). Copy `config.local.example.yaml` as `config.local.yaml`:
```yaml
comfyui:
  url: http://127.0.0.1:8000
blender:
  exe: D:/Programs/Blender/blender.exe
llm:
  provider: none
```
Git does not push that file. What else can go there: [configuration.md](configuration.md).

**5. Choose the brain (LLM)**
| Option | What to do |
|---|---|
| None | `provider: none`. Nothing to install. It recognizes the objects in the catalog |
| LM Studio (recommended) | Download `qwen/qwen3.8-27b` (17.7 GB, sees images), enable the local server (port 1234) and keep `provider: lmstudio` |
| Other | Ollama, OpenAI, Claude… see [configuration.md](configuration.md#llm-providers). The paid ones are not tested |

The `code_modeler` role points to `qwen/qwen3-coder-next` (48.5 GB). If it does not fit, put the same 27B model there: it is only used for unusual objects.

**6. Check**: double-click `Check.cmd`. It has to end with *Ready to generate scenes*; otherwise each `MISSING` line says what to do.

**7. Generate the sample scene**. Copy the `examples\reading_nook` folder into `01_input` and run:
```powershell
.\Scene.cmd --scene reading_nook
```
It is an armchair, a small table, a lamp, plants and a bookshelf. On the test PC, from scratch, it took 86 minutes: the armchair and the pot took 23 each. The second time is much faster, because it reuses the models.
The result is left in `output\reading_nook\`; look at `render_vs_reference.png` first.

**8. Optional**
- **API**: `Start-API.cmd` and http://127.0.0.1:8765/docs. It is shut down with `Stop-API.cmd`. [api.md](api.md)
- **OpenCode**: [opencode.md](opencode.md)
- **Live Blender**: install the addon, press *Connect* in its panel (port 9876) and leave the startup scene open. Without it, everything runs without a window.
- **Unreal**: enable the *Python Editor Script Plugin*.

## Low memory
The flow never loads the LLM and ComfyUI at the same time. If it still does not fit, add to `config.local.yaml` (not tested on small PCs):
```yaml
llm: {provider: none}
objects: {max_objects: 8, texture: 1024}
mid_poly: {remesh_resolution: 512}
render: {engine: BLENDER_EEVEE, samples: 64}
```
Leave ComfyUI with its normal memory management, without `--highvram`.

## Common problems
| Symptom | Fix |
|---|---|
| `ComfyUI does not answer at ...` | Open it first, or set `comfyui.start_command`. If it uses another port, change `comfyui.url` |
| `MISSING ComfyUI nodes` | Update ComfyUI: the SAM 3, MoGe, FLUX.2 and TRELLIS.2 nodes are needed |
| `MISSING Models` after downloading them | They are in another folder: use `Download-Models.cmd --folder PATH\models` with your ComfyUI's one |
| `ComfyUI crashed during the job` | It is usually lack of memory: close other programs and see [low memory](#low-memory) |
| `cannot find Blender` | Put `blender.exe` in `config.local.yaml` |
| LM Studio does not answer | Enable its local server. Meanwhile, `--llm none` |
| The LLM fails to load | Lower `llm.providers.lmstudio.context` or use a smaller model |
| `Another scene is already running` | Only one runs at a time. Wait: at the end it also reloads the LM Studio model |
| Port 8765 is in use | `Start-API.cmd --port 8770` |
| It was cut halfway | `Scene.cmd --scene X --resume` |
| Something else | Look at `logs\scene_<name>_<date>.log` and the other files in `logs\` |
