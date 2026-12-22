# Escenas3D: usage and how it works

## Usage

| I want to… | Command |
|---|---|
| Process everything pending | `Scene.cmd` |
| One scene | `Scene.cmd --scene retro_kitchen` |
| Without any LLM | `Scene.cmd --scene X --llm none` |
| With another provider | `Scene.cmd --scene X --llm openai` (or `claude`, `ollama`, `openrouter`, `gemini`) |
| Stop to check | `--review-mode pauses` (stops at blockout, objects and review; continue with `--resume`) |
| Redo from a stage | `--from-stage objects` |

### Input: `01_input\<name>\`
- `reference.png`: the main view. Other images are treated as extra views and only help the LLM list objects.
- Without images, a `.txt` with the description: FLUX.2 generates the photo and the flow goes on the same.
  Without an LLM, the text also acts as the inventory: name each piece of furniture ("armchair", "small round table", "table lamp") as it appears in
  `scripts/catalog.yaml`; what you do not name only gets in if it is seen very clearly.
- Optional: `notes.txt` (hints), `objects.json` (manual list of objects, it rules over everything else) and
  `objects\<kind>.png` (your own reference for an object).
- Input folders written for the Spanish version (`referencia.png`, `notas.txt`, `objetos.json`) are still read.

### Output: `output\<name>\`
`scene.blend`, `scene.glb`, `scene.fbx`, `render_final.png`, `render_vs_reference.png`, `render_view2.png`, `blockout_vs_reference.png`,
`layout.json` (cm, Unreal axes), `import_into_unreal.py`, `report.json` (decisions and times) and
`objects\<object>\` with `SM_<object>.fbx/.glb` and `textures\`. `work\` keeps the intermediate files.

## How it works

| Stage | What it does | LLM? |
|---|---|---|
| prepare | Gathers the input; with text only it generates the photo | optional |
| analyze | Lists the object kinds. Order: `objects.json`, vision LLM, vocabulary of `scripts/catalog.yaml` | optional |
| measure | SAM 3 cuts out each object and MoGe-2 gives distances in meters. From there come focal length, floor, walls, camera and the box of each object | no |
| blockout | Grey boxes with the camera matched to the photo | no |
| objects | Blender template, texture taken from the photo or TRELLIS.2. Repeated ones are instanced | optional |
| materials | Wood and floor with the pattern of the photo (FLUX.2); the rest, Poly Haven or measured color | no |
| assemble | Assembles the scene and adjusts light and color by comparing with the photo | no |
| review | The LLM compares render and photo and can rotate, regenerate or remove objects (2 rounds at most) | optional |
| export | Final render, `.blend`, `.glb`, `.fbx`, `layout.json` | no |

Geometry **never** depends on the LLM: it is measured. That is why the `none` mode gives a scene of the same kind.
The drawing of the graph is in [graph.md](graph.md).

### Route of each object
- **template**: straight furniture and appliances (cabinet, table, stove, fridge, hood…), made to measure in seconds.
- **flat / fabric**: placemats, pictures and curtains, with the texture read from the photo and the perspective corrected.
- **trellis**: what is organic or has its own shape. FLUX.2 cleans the crop and TRELLIS.2 generates the mesh.
- **code**: the LLM writes a Blender script. The script goes through an allow-list before it runs; if it fails, TRELLIS.2 is used.
- If everything fails, a box with the object's color is left, so the scene is not blocked.

Generated models are saved in `library\objects` and reused if the reference and the settings do not change.

### Exteriors
The flow decides by itself whether the photo is an exterior: the LLM says so or, without it, the sky SAM 3 finds. This changes:

| Part | How it is done |
|---|---|
| Terrain | Mesh with asphalt, lawn, soil and sidewalk where SAM 3 sees them, at their height, with Poly Haven materials in the photo's color |
| Main building | Facades measured with MoGe-2: walls with openings, windows with glass, gates and roof. The cladding comes from the photo with FLUX.2 |
| Far buildings | A simple volume with the photo of its facade |
| Trees, bushes, rocks, signs | Own models (`scripts/blender/nature.py`), in seconds. A few models repeated at different sizes |
| Cars | One TRELLIS.2 model per kind (sedan, SUV, pickup), in silver, and copies painted in each car's color |
| Water, gravel, bare soil | Part of the terrain. Water, gravel and bare soil (not a planted bed) take the photo itself, projected from the camera. With `photo_textures: false`, water is a flat slightly rough surface in the photo's color and gravel/soil use CC0 textures |
| Bridges | Measured from the photo column by column: deck, girder, railing with cables and piers. The width is not seen from the side: 3.6 m is assumed |
| Mountains, far forest | A card at their distance with the photo itself: right from the camera, flat from anywhere else. With `photo_textures: false`, a simple 3D ridge with their crest, in rock or forest color |
| Far loose objects (over 45 m, or behind a bridge) | Photo cards too; with `photo_textures: false`, 3D models like the near ones |
| Sky and sun | Poly Haven CC0 HDRI, with a sun light in the same direction. If the photo's sky is grey and bright, an overcast HDRI and a soft, weak sun |

### Real places: a game level (`location.json`)
If the scene folder has a `location.json`, the scene becomes a level for a game instead of a copy of the photo:

```jsonc
{"lat": 51.17317, "lon": -115.57441,             // the place (for a bridge: its middle)
 "bearing_deg": 52.1, "view_bearing_deg": 14,   // optional: the bridge's direction and where the photo looks, from north
 "landmark": {"lat": 51.229, "lon": -115.563, "x_frac": 0.825},   // optional, best: a peak in the photo and where it is across (0..1)
 "bridge_ends": [[51.17292, -115.57492], [51.17342, -115.57390]], // optional: the bridge's two ends on the map
 "size_m": 12000}                               // optional: side of the terrain square
```

| Part | How it is done |
|---|---|
| Ground | Copernicus DEM GLO-30 for kilometres around (downloaded once to `library\dem`), with the forest canopy taken off. Full detail within 450 m, a coarse grid beyond |
| River | Outline from OpenStreetMap (official API, kept in `library\osm`): the bed is carved 1.5 m into the model, with a water surface `SM_water` and a gravel riverbed |
| Layers | Water, gravel, grass, forest and rock from height, slope and the map, with tileable CC0 Poly Haven textures per layer |
| Forest | Instanced conifers (spruce, fir, pine) where the forest layer is. In Unreal: hierarchical instances, one component per species and km², automatic LODs |
| Bridge | With `bridge_ends`: straight between the map's ends, level across, symmetric arch, abutments on the real ground and embankments. A `bridge.json` next to the photo gives the published dimensions (span, rise, girder depth, haunches...) |
| Photo | Used only for the style. No photo cards, projected ground or facades in the level, the .blend, the GLB/FBX or Unreal |

The output gets `terrain\` (`heightmap.png` 16 bit, `layer_*.png`, `foliage.json`, `terrain.json`, `SOURCE.md` with the credits) and
`objects\terrain`, `objects\water`, `objects\conifer_<species>`. To check the level from other angles:
`blender -b output\<name>\scene.blend -P scripts\blender\views.py -- <absolute output folder> 48` writes `views\contact_sheet.png`.

### Memory
The LLM and ComfyUI do not fit at the same time, so the flow alternates them. At the end it reloads in LM Studio whatever was there.
Do not launch two scenes at once.

## Providers
In `config.yaml`, `llm.providers`. There are three roles: `vision_analyst`, `reviewer` and `code_modeler`.
Any OpenAI-compatible server is added with `base_url`, `key_env` and the models.
Keys go only in environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`…).

Really tested: `lmstudio` and `none`. The others are written and have tests of how the request is built, **without calling them**.

## Measured times (2026-12-18, Spanish version, EVO-X3 Ryzen AI Max+ 395)

Whole runs, without intervention:

| Scene | LLM | Objects | Total |
|---|---|---|---|
| Kitchen, from the photo | LM Studio (`qwen3.8-27b`) | 26 | 28.4 min |
| Kitchen, from the photo | none | 27 | 32.5 min |
| Reading nook, text only | none | 6 | 31.7 min |
| Repeat from `objects` with the models already in the library | none | 27 | 4.3 min |

Per stage, in the kitchen with LM Studio: analyze 73 s, measure 49 s, blockout 4 s, **objects 1401 s**, materials 49 s, assemble 80 s,
review 34 s, export 16 s.

With the TRELLIS.2 models already in the library, from `prepare` or `measure`:

| Scene | LLM | Objects | Total |
|---|---|---|---|
| Exterior, wooden building | LM Studio | 144 | 11.2 min |
| Exterior, wooden building | none | 144 | 9.6 min |
| Kitchen | LM Studio | 26 | 7.1 min |
| Kitchen, with a new vase (3.8 min) | none | 27 | 11.2 min |

The first time, the three cars of the exterior added about 20 more minutes (7.8 the pickup, about 6 each of the other two).

Almost all the time is TRELLIS.2: 3 to 5 min per different model, 8-14 min a sugar bowl and 20 min an armchair (solid objects take longer).
Repeated instances do not count: four chairs cost the same as one.
Separately, reloading `qwen3-coder-next` in LM Studio at the end takes 2 to 8 min. The scene is already done meanwhile.

## Open Blender (MCP) or headless

`blender.mode` in `config.yaml`, or `--blender` on the command line:

| Mode | What it does |
|---|---|
| `auto` (default) | If the Blender MCP addon answers at 127.0.0.1:9876, the scene is assembled in that window. Otherwise, headless |
| `mcp` | Today it behaves like `auto`: if it cannot use the window, it warns and goes on headless |
| `headless` | Always headless; it does not look at the port |

To watch it live: open Blender, leave the startup scene and press Connect in the MCP addon panel. No LLM is needed:
`scripts/mcp_bridge.py` talks directly to the addon and makes it run the same scripts of `scripts/blender/`.

- **Your work is not touched.** The window is only used if it has the startup scene, is empty or holds an unchanged Escenas3D scene.
  With a file of yours, unsaved work or a render running, the run goes on headless.
- During the run do not edit that scene: each step rebuilds it. Blender does not respond while it runs a step.
- If the connection fails in the middle of a step, that step is repeated headless and MCP is not tried again in that run.
- Code written by an LLM (`code` route) always runs headless, so it cannot hang your window.
- `report.json` keeps in `blender` the mode, how many steps went each way and the warnings.
- Tested on 2026-12-18 with Blender 5.2.2: same image both ways. With the window it is slower: the final step took 80 and 176 s,
  against 27 s headless (single measurements, with TRELLIS keeping the GPU busy).

## Unreal
1. Enable the *Python Editor Script Plugin* and open a level.
2. *Tools > Execute Python Script* and choose `output\<name>\import_into_unreal.py`.

It imports each mesh once into `/Game/Scenes/<name>`, places the instances and creates the camera. Repeating it replaces the previous actors.
In exteriors it adds sun and sky, and in interiors the lit lamps; the rest of the lighting is up to you.

With `location.json` the ground comes in as `SM_terrain` and the forest as foliage. For a real Landscape: *Landscape mode > Import from File*
with `terrain\heightmap.png` and the location and scale the script prints, layers from `terrain\layer_*.png`; name it `Landscape_<name>`
and run the script again, and `SM_terrain` is left out.

## Limitations
- A single photo: what is not seen is invented or left empty (behind the camera, the other side of the furniture).
- Interiors: floor and at least one wall must be visible. Exteriors: ground and some sky; tested with a single photo.
- In exteriors, cars are 2 or 3 models repeated in different colors, not each car in the photo. What is behind the building does not exist.
- Sizes come from an estimate: expect a margin of a few centimeters.
- TRELLIS.2 glass comes out opaque. Vases are rebuilt in glass (without LLM, if they have no color of their own they are assumed to be glass); glasses, bottles and car windows stay opaque.
- Clear glass shows in Blender and in the GLB. FBX does not keep that property: in Unreal a glass material has to be assigned.
- Templates imitate the kind of furniture, not every detail of the original.
- Several views are not fused in 3D.
- The LLM's object list changes a bit from one run to another: in one run it left out the outlet. To fix it, write `objects.json`.
- A lamp gives light only if it is seen lit in the photo (the shade is among the lightest parts of the image).
- The landscape in the window is completed by FLUX.2 from the little that is seen: plausible, not exact.

## Options not done
- **Comfy Tatami** for PBR materials: not installed. There is plenty of space, but it needs a big download that requires your permission, and it has not been checked on ROCm.
- Fusing several views.
