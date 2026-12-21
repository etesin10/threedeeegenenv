# Architecture

## The stages
`scripts/scene.py` is a LangGraph graph. Each stage leaves its result on disk, so it can be stopped, touched up and resumed.

```mermaid
flowchart LR
    E["Photo or text"] --> P["prepare"]
    P --> A["analyze"]
    A --> M["measure"]
    M --> Q["blockout"]
    Q --> O["objects"]
    O --> T["materials"]
    T --> N["assemble"]
    N --> R{"review"}
    R -->|"something to fix (2 rounds at most)"| N
    R -->|"fine"| X["export"]
    X --> S[".blend, .glb, .fbx and Unreal"]
```

| Stage | Uses | Leaves in `output/<name>/work/` |
|---|---|---|
| prepare | FLUX.2 if there is only text | `reference.png`, `input.json` |
| analyze | LLM, `objects.json` or catalog | `analysis.json` |
| measure | SAM 3.1, MoGe-2 | `masks/`, `points.npz`, `scene.json` |
| blockout | Blender | `blockout.png` |
| objects | Blender, FLUX.2, TRELLIS.2 | `references/`; the models go to `output/<name>/objects/` |
| materials | Poly Haven, FLUX.2 | Textures in `objects/architecture/` |
| assemble | Blender | `control.png`, `ids.png`, `lights.npz` |
| review | LLM or rules | Corrections in `scene.json` |
| export | Blender | The final scene, in `output/<name>/` |

`work/scene.json` is the central piece: position in meters, rotation in radians and size of each object. Everything else is built from it.

**Core decisions**
- Geometry is measured; the LLM never invents it. That is why it works with `--llm none`.
- If something fails there is a plan B: template, TRELLIS.2 and, as a last resort, a box with the object's color.
- The LLM and ComfyUI are never in memory at the same time, and only one scene runs at a time (`logs/running.lock`).
- Generated models are saved in `library/objects` and reused.

## The API
It is a layer outside: it launches `scene.py` from the command line and reads what it leaves on disk. The full flow, with pauses and shutdown, is in [api.md](api.md#flow).

```mermaid
flowchart LR
    C["Your program"] <-->|"HTTP on 127.0.0.1"| A["api.py"]
    A <--> Q[("SQLite queue: api_queue.py")]
    Q -->|"launches and watches: api_processes.py"| P["scene.py"]
    P --> S["output/name"]
    S --> A
```

## Files
| File | What it does |
|---|---|
| `scripts/scene.py` | Command line, graph and stages |
| `scripts/common.py` | Paths, configuration, logging, Blender calls and the run lock |
| `scripts/analysis.py`, `catalog.yaml` | Which objects there are and how each kind is handled |
| `scripts/vision.py`, `geometry.py` | SAM 3.1 and MoGe-2; camera, floor, walls and pose fitting |
| `scripts/layout.py` | Interiors: from masks to objects with sizes |
| `scripts/exterior.py` | Exteriors: terrain, facades, plants and cars |
| `scripts/objects.py` | Clean references, TRELLIS.2, library and models written by the LLM |
| `scripts/materials.py`, `compare.py` | Textures and color; matching the light to the photo |
| `scripts/brain.py` | LLM providers and LM Studio memory |
| `scripts/comfy_client.py`, `workflows.py`, `checks.py` | ComfyUI client, its graphs and quality checks |
| `scripts/mcp_bridge.py` | Runs the scripts in the open Blender |
| `scripts/api.py`, `api_queue.py`, `api_processes.py` | API, queue and clean cut |
| `scripts/download_models.py`, `check_setup.py` | Installation |
| `scripts/unreal_import.py` | Copied into each scene to import it into Unreal |
| `scripts/legacy_names.py`, `migrate_legacy.py` | Names of the Spanish version, and copying its scenes to this layout ([migration.md](migration.md)) |
| `scripts/blender/templates.py`, `nature.py` | Parametric furniture and plants |
| `scripts/blender/build_object.py`, `clean_mesh.py` | Building a template; cleaning what comes out of TRELLIS.2 |
| `scripts/blender/assemble_scene.py`, `exterior_bl.py` | Assembly, lights, render and export |
| `scripts/blender/polish.py`, `tint.py`, `paint.py`, `util.py` | Chrome and glass, color, car paint and utilities |
| `tests/` | Tests without GPU or network: `scripts\py.cmd -m pytest -q` |

## Extending
- **A new piece of furniture**: an entry in `scripts/catalog.yaml` and, if it has straight shapes, a function in `scripts/blender/templates.py`.
- **Another LLM**: an entry in `config.yaml`, without touching code.
- **Another stage**: a function in `scene.py`, in `STAGES` and in `build_graph`; also update `STAGES` in `api_queue.py` (a test watches it).
