# Escenas3D HANDOFF

For whoever carries on with this: a person, Claude Code, Codex, OpenCode or another agent. Working rules in `AGENTS.md`; usage and how it works in `docs/scenes.md`.

## Status
As of 2026-12-21, the flow finishes by itself on interiors and exteriors, with and without an LLM. Repository: https://github.com/etesin10/threedeeegenenv.
The Spanish version is the `main` branch; this English version was made on 2026-12-21 (the names changed, the behaviour did not; see `docs/migration.md`).
The scene names below are the folder names of the test scenes, which were made with the Spanish version.

| Test | Result |
|---|---|
| `exterior_madera` (wooden building), `--llm lmstudio`, from `prepare` | 11.2 min, 144 objects, 8/10 according to the LLM reviewer. The cars were already in the library: the first time, about 20 more min |
| `exterior_sin_llm`, `--llm none`, from `prepare` | 9.6 min, 144 objects, almost identical. By rules, 3.8/10: see below |
| `cocina_retro` (kitchen), `--llm lmstudio` | 9/10. From scratch, 28.4 min; repeated from `measure` with the exterior changes, 7.1 min |
| `cocina_sin_llm`, `--llm none` | 7.6/10 by rules. From scratch, 32.5 min; repeated from `measure`, 11.2 min |
| `ejemplo_texto`, text only and `--llm none` | 31.7 min from scratch. Repeated from `objects`: 3.7 min, 5/10 by rules |
| Headless Unreal 5.8 | The 144 objects of the exterior and the architecture get in, in cm, with sun and sky. The editor fails afterwards, with everything already placed (see below) |
| `cocina_por_api`, sent through the API with LM Studio | 31.2 min, 9/10 |
| `rincon` (sample scene, now `reading_nook`), in a freshly cloned copy without library | 86.3 min, 6/10. Its faults (duplicated pot, floating plant, square table, extra books) were fixed and checked on the render |
| `kitchen_english`, English version, same photo as `cocina_por_api`, through the API | 50.6 min (objects took longer: 4 new TRELLIS models, a vase redone once, and the review regenerated the rooster and the vase), 8/10. Same look as the Spanish one; it found 3 of the 4 chairs. It showed a renamed floor-mask file, fixed and checked by redoing it from `materials` |
| Tests | 148 |

**Not tested:** another PC (NVIDIA, less memory, Linux), Ollama, the paid providers (only tests of the request), pauses in a real scene, exteriors other than
the wooden building, an exterior from text, and viewing the scenes in the Unreal editor with graphics.

**Known defects**
- The rule-based score measures silhouette overlap. In exteriors it comes out low (many small or half-hidden things): look at the render.
- Cars: 3 models for all of them. The ones barely seen may end up rotated. The half-seen one is placed by size.
- The building does not reproduce the small third floor, the intermediate eaves, the balcony or the sign.
- Red and purple flowers are merged into a few models, so part of the color variety is lost.
- Without an LLM, a vase without color of its own is taken for glass even if it is white ceramic.
- The stove and the cabinets are templates: they look like the ones in the photo, but are not identical.
- In the reading nook, the side table comes out lighter than in the image.
- Headless Unreal (`-nullrhi`) ends with a fatal error after importing. It remains to be tested whether it happens in the normal editor.

## Where each thing is
| File | What it contains |
|---|---|
| `scripts/scene.py` | CLI, LangGraph graph and the stages |
| `scripts/analysis.py`, `catalog.yaml` | Object list and vocabulary |
| `scripts/vision.py`, `geometry.py` | SAM 3, MoGe-2, camera, floor, walls, pose fitting |
| `scripts/layout.py` | From masks to boxes with sizes; cabinets, windows, curtains, supports |
| `scripts/api.py`, `scripts/api_queue.py`, `scripts/api_processes.py` | Local API and its queue (`docs/api.md`); it calls `scene.py` without changing it |
| `scripts/exterior.py` | Exteriors: terrain, facades, plants, cars and slabs from the masks |
| `scripts/objects.py` | References, TRELLIS.2, textures from the photo, models written by the LLM |
| `scripts/materials.py`, `compare.py` | Poly Haven, color, contrast, light distribution and correction |
| `scripts/brain.py` | LLM providers and LM Studio memory |
| `scripts/mcp_bridge.py` | Runs those same scripts in the open Blender, through the MCP addon |
| `scripts/blender/` | Templates (`nature.py`: plants and rocks), assembly (`exterior_bl.py`), tint, touch-ups (`polish.py`, `paint.py`) and export |
| `scripts/comfy_client.py`, `workflows.py`, `checks.py` | ComfyUI client, its graphs and quality checks |
| `scripts/download_models.py`, `check_setup.py` | Installation on another PC |
| `scripts/legacy_names.py`, `migrate_legacy.py` | Spanish names still accepted, and copying Spanish-version scenes |
| `tests/` | `.venv\Scripts\python -m pytest -q tests` (seconds, without GPU or network) |

## What is worth knowing
- **No fixed paths.** What belongs to each PC goes in `config.local.yaml`, which git ignores.
- **One run at a time.** There is a lock (`logs/running.lock`). Reloading LM Studio's resident model takes about 2 min and counts as part of the run.
- **The photo rules the color.** The LLM once described a brown rooster as green, and FLUX obeyed it. That is why colors are removed from the text.
- **The brightness of the photo is not the color of the furniture.** The cabinets share a color and the light is solved separately (`compare.solve_lights`).
- `qwen4-35b-a3b` does not load in LM Studio (its vocabulary fails); `qwen/qwen3.8-27b` is used.
- TRELLIS.2 takes longer with solid objects: a sugar bowl, about 10 min; a chair, 5. Lowering the remesh to 512 does not speed it up.
- The prompts sent to the LLM and to FLUX.2 are now in English. The catalog still has Spanish synonyms in `words`, on purpose, so Spanish descriptions keep working.

## Next
1. Try more photos: bedroom, bathroom, other exteriors.
2. Eaves, balconies and set-back floors in the buildings.
3. More templates (sofa, bed, washbasin) to depend less on TRELLIS.2.
4. PBR textures with Comfy Tatami, if it works on ROCm and the download is approved.
5. Glass in Unreal: FBX loses the transparency.
