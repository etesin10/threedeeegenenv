# Escenas3D

From **one photo (or a description)** of a place to a **3D scene with separate objects**, at real scale and ready for Blender and Unreal.
Everything runs on your PC and for free: ComfyUI (SAM 3.1, MoGe-2, FLUX.2 Klein, TRELLIS.2), Blender and, if you want, a local LLM.

| | |
|---|---|
| **In** | A photo of an interior or an exterior, or a text |
| **Out** | `scene.blend`, `.glb`, `.fbx`, every object on its own with its textures, and a script that places everything in Unreal |
| **Time** | 7 to 90 minutes on the test PC, depending on how many new objects have to be generated (4 to 23 minutes each) |

## What you need
- Windows 11 and a GPU with enough memory. Tested only on a Ryzen AI Max+ 395 (Radeon 8060S, 108 GB for the GPU).
- Python 3.12, Git, [ComfyUI](https://docs.comfy.org/installation/system_requirements) and [Blender 5.2](https://www.blender.org/download/).
- About 24 GB of models, downloaded with a double click.
- Optional: [LM Studio](https://lmstudio.ai) (recognizes objects better), Unreal 5 and [OpenCode](https://opencode.ai).

## Installation
Step-by-step guide for a new PC, with recommended memory and common problems: **[docs/installation.md](docs/installation.md)**. In short:

1. `git clone https://github.com/etesin10/threedeeegenenv.git`
2. Open ComfyUI and double-click **`Download-Models.cmd`**.
3. Double-click **`Check.cmd`**: it says what is missing and how to fix it.

## Usage
**With a double click**
1. Create `01_input\my_scene\` and put `reference.png` (or a `description.txt`) inside.
2. Double-click **`Scene.cmd`**.
3. Pick up the result in `output\my_scene\`. `render_vs_reference.png` compares it with your photo.

To try it out there is a ready scene: copy `examples\reading_nook` into `01_input`.

**From the command line**
```powershell
.\Scene.cmd --scene my_scene --llm none
```
`--llm none` works without an LLM; `--review-mode pauses` stops so you can check; `--resume` continues after a pause or a cut.
All options: [docs/configuration.md](docs/configuration.md#scenecmd-options).

**From other programs**: `Start-API.cmd` opens a local API at http://127.0.0.1:8765/docs, and `Stop-API.cmd` shuts it down. [docs/api.md](docs/api.md)

**With an agent**: open this folder in OpenCode and type `/generate_scene` with the path of the photo or the description. A local model is enough, no Claude
or accounts needed. Claude Code or Codex work too: they all read `AGENTS.md`. [docs/opencode.md](docs/opencode.md)

**In Unreal**: *Tools > Execute Python Script* and choose `output\my_scene\import_into_unreal.py`.

**Coming from the Spanish version?** Your old `config.local.yaml` and command-line options still work. To bring old scenes and
library models over, see [docs/migration.md](docs/migration.md).

## Documentation
| Guide | What for |
|---|---|
| [installation.md](docs/installation.md) | Getting it running on another PC |
| [configuration.md](docs/configuration.md) | Where each setting is, environment variables and options |
| [models.md](docs/models.md) | Which models it uses, where they come from, their size and licence |
| [scenes.md](docs/scenes.md) | Detailed usage, measured times and limitations |
| [architecture.md](docs/architecture.md) | How it is built and what each file does |
| [api.md](docs/api.md) | Local API |
| [opencode.md](docs/opencode.md) | Using it only with OpenCode and a local model |
| [migration.md](docs/migration.md) | Moving from the Spanish version (old names, old scenes) |
| [code_review.md](docs/code_review.md) | Latest code review |
| [HANDOFF.md](HANDOFF.md) | Project status and next steps |

## Licence
- **Code**: [MIT](LICENSE). You can use, modify and sell it as long as you keep the copyright notice.
- **Third-party models and assets**: the MIT licence does not cover them; each one has its own licence. MoGe-2 is listed as **non-commercial** on its authors' page: read [docs/models.md](docs/models.md#licences) before
  using the results in anything commercial.
- **Textures and sky**: [Poly Haven](https://polyhaven.com) (CC0).
- **Terrain of real places**: Copernicus DEM GLO-30 (free use with attribution) and OpenStreetMap water outlines
  (© OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright)); credits in each scene's `terrain\SOURCE.md`.
- Flow ideas (matched camera, grey blockout, route per object, instances, pauses) inspired by
  [sensei-environment-workflow](https://github.com/UnrealSensei/sensei-environment-workflow) (MIT); no code or text was copied.
