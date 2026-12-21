# Code review (2026-12-19, updated for the English version on 2026-12-21)

Review by the author itself (Claude): full read of `scripts/`, analysis with `ruff` (errors and dead code) and new tests for what was fixed.
No second person has done it.

## Fixed
| Severity | Where | What happened | Now |
|---|---|---|---|
| High | Everything | It depended on the Pipeline3D folder and on paths of one specific PC: it did not start on another PC | Self-contained. What belongs to each PC goes in `config.local.yaml` |
| High | `objects.validate_code` | Code written by an LLM could call Blender operators that save or export files | Of `bpy.ops` only `mesh` and `object` are allowed |
| Medium | `vision.segment` | If ComfyUI crashed, it looked as if the photo had no objects | A failing label is told apart from a crashed server |
| Medium | `scene.process` | Ctrl+C left ComfyUI working and LM Studio without its model | It cuts its job, restores the model and saves the point for `--resume` |
| Medium | `api.health` | It said Blender was installed even if it had not been found | It checks that the program exists |
| Medium | `comfy_client` | It read the results from a fixed ComfyUI folder | It downloads them over HTTP |
| Medium | `layout.build` | A plant and its pot, if detected separately, came out as two stacked objects. It showed up when generating the sample scene | They are merged into one |
| Low | `layout._free_box` | A table described as "Round…", with a capital letter, came out square | Case is ignored |
| Medium | `scene.py` | With a 48 GB LLM loaded, Python could fail to start for lack of RAM ("OpenBLAS error"), and ComfyUI kept memory at the end | It uses fewer threads and empties ComfyUI before reloading the LLM |
| Medium | `AGENTS.md`, `.opencode/` | In a test with OpenCode, the local model closed ComfyUI to free memory | Explicit rule in `AGENTS.md`, and `.opencode/opencode.json` blocks `taskkill` and `Stop-Process` |
| Medium | `layout._free_box` | A tall plant with its pot half hidden was left floating | The height is taken from its lowest part |
| Medium | `layout._assign` | The books of a bookshelf also came out as 22 loose objects going through the shelves | The bookshelf already carries its own |
| Low | `brain.LMStudioManager` | If LM Studio was empty at the start, it left its model taking memory | It unloads it at the end |
| Low | `scene.process` | When resuming a scene, the report kept the previous error | It is cleared |
| Low | `scene` | Three FLUX.2 waits ignored `config.yaml` | They use `reference_timeout_s` |
| Low | `exterior_bl._far` | Possible division by zero with a far building without height | Protected |
| Low | `scripts/py.cmd` | It failed if the `py` launcher existed but without Python 3.12 | It tries other Python 3 versions |
| Low | `blender/polish.py`, `tint.py`, `paint.py` | The same code repeated in all three | It is once, in `util.py` |
| Low | Several | Unused imports and variables; a name that shadowed a module | Clean |

## English version (2026-12-21)
Names were changed with a table (`scripts/legacy_names.py`) applied by token, not by text search, checking that no new name clashed
with an existing one or with a Python builtin. Problems found and fixed while doing it:
- `sin` (Spanish "without") had also renamed `np.sin` and `math.sin`. Restored.
- `on` as a catalog value is read by YAML as `true`: it is quoted in `scripts/catalog.yaml`.
- The SQL column `end` is a keyword: the job columns are now `started` and `finished`.
- The Blender code sent through MCP and the fake pipeline in the tests are strings, not code, so the table did not reach them: translated by hand.
- `"encima de <name>"` in the LLM's answer was checked literally; now `on top of <name>` is accepted (and the Spanish form too).

## Checked and without problems
- **Keys**: none in the code or in the git history. They are read only from environment variables.
- **API**: it only listens on 127.0.0.1, rejects requests from other web pages, does not let paths escape the scene folder and requires explicit permission for the
  paid providers.
- **Your data**: a scene is never overwritten when created through the API, and a Blender with unsaved work is not touched.
  `migrate_legacy.py` only copies: it never moves or deletes anything.

## Pending, by decision
| What | Why it stays |
|---|---|
| The LLM reviewer's score is only a guide | It gave 8/10 to a render with the plant floating. Always look at `render_vs_reference.png` |
| Validating the LLM's code is a filter, not a sandbox | It runs in a separate Blender, without a window and with a time limit, but with your permissions. Do not use LLMs you do not trust |
| The API has no key | It is local. Any program on your PC can use it; do not open it to the network |
| `scene.py`, `exterior.py` and `assemble_scene.py` are long | Splitting them now would change a lot of tested code without improving the result |
| Identity maps allow 4095 pieces per scene | The largest one tested has 144 objects |
| Versions not pinned in `requirements.txt` | Only minimums. The installation from scratch worked on 2026-12-19 |
| Docstrings of the tests | The name of each test already says what it checks |

## Tests
`scripts\py.cmd -m pytest -q`: 148 tests in about 20 seconds, without GPU or network.
