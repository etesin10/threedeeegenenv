# Local API

A layer outside the pipeline: it receives the photo or the text, queues it and calls `scripts/scene.py`. It does not change any stage, and
`Scene.cmd` keeps working the same.

## Starting it
Double-click `Start-API.cmd`. Contract and test form: http://127.0.0.1:8765/docs

Another port: `Start-API.cmd --port 8770`, or the `ESCENAS3D_API_PORT` variable. It only listens on 127.0.0.1: other PCs cannot reach it.
It has no key, so any program on this PC can use it.

## Shutting it down
Three ways, all equivalent: **Ctrl+C** in the API window (if Windows asks about the batch job, answer Y), **closing that window**,
or double-clicking **`Stop-API.cmd`** (from a program, `POST /shutdown`). On another port: `Stop-API.cmd --port 8770`.

If a scene is running:
- It is cut entirely: the pipeline, the headless Blender and its job in ComfyUI. ComfyUI and your Blender stay open.
- It stays as `interrupted` and **does not start again by itself**. `POST /scenes/{id}/retry` continues it from its last complete stage.
- A hidden process gives LM Studio back the model it had. It takes 1 to 4 more minutes; its log is `logs/api/cleanup.log`.
- What was queued is kept and continues when the API is opened again.

If the API dies suddenly (Task Manager), Windows cuts the scene too; the rest of the cleanup is done when it is opened again.

## Flow
```mermaid
flowchart TD
    A["Your program"] -->|"POST /scenes: photo or text"| B{"Does it meet the contract?"}
    B -->|"no"| C["413, 422 or 409 with the reason"]
    B -->|"yes"| D["Saves the input in 01_input/name"]
    D --> E[("Queue in logs/api/queue.db")]
    E -->|"202 with the id"| A
    E --> F{"Is another scene running?"}
    F -->|"yes: wait"| F
    F -->|"no"| G["Launches scripts/scene.py"]
    G --> H["prepare, analyze, measure, blockout, objects, materials, assemble, review, export"]
    H -->|"pause (review_mode=pauses)"| P["paused"]
    P -->|"POST /scenes/id/resume"| E
    H -->|"fails"| X["error, with its reason"]
    H -->|"the API shuts down"| K["interrupted"]
    X -->|"POST /scenes/id/retry"| E
    K -->|"POST /scenes/id/retry"| E
    H -->|"ends"| S["done: output/name"]
    A -.->|"GET /scenes/id, every 10 s"| I["Status, stage and times"]
    S --> R["GET /scenes/id/result"]
    R -->|"list and download"| A
```

## Calls
| Call | What it does |
|---|---|
| `POST /scenes` | Sends photos or text. Returns 202 with the `id` |
| `GET /scenes` | Latest jobs |
| `GET /scenes/{id}` | Status, stage, times, score and errors |
| `DELETE /scenes/{id}` | Cancels a job that is still queued. One that already started is not cut |
| `POST /scenes/{id}/resume` | Continues after a pause |
| `POST /scenes/{id}/retry` | Continues an interrupted or failed job |
| `GET /scenes/{id}/log` | Full pipeline log |
| `GET /scenes/{id}/result` | List of files, with size and link |
| `GET /scenes/{id}/result/{path}` | Downloads a file |
| `GET /health` | ComfyUI, LM Studio, Blender, queue and disk |
| `POST /shutdown` | Shuts down the API |

### `POST /scenes` fields (multipart form)
| Field | Value |
|---|---|
| `photos` | 1 to 8 photos of the same place (PNG, JPG or WEBP, up to 30 MB each). The first one rules |
| `text` | Description of the place, **instead of** photos |
| `name` | Optional. It is cleaned up: `Retró Kitchen` becomes `retro_kitchen`. If it already exists, it answers 409: it never overwrites a scene |
| `notes` | Optional. Style or scale, for the LLM |
| `llm` | `lmstudio`, `none` or another one in `config.yaml`. By default, the one in `config.yaml` |
| `allow_paid` | `true` to use openai, claude, openrouter or gemini. Without it, they are rejected |
| `review_mode` | `never` (default) or `pauses` |
| `photo_textures` | `true` (default): water, gravel, soil and far mountains, forest and objects are made of the photo's own pixels; right from the photo's camera, flat from anywhere else. `false`: CC0 materials in the measured colors and simple 3D relief. `report.json` records which one was used |
| `blender` | `auto` (default), `mcp` or `headless` |

### Statuses
`queued` → `running` → `done`, `error` or `paused`. A queued job can end up `cancelled`,
and a running one `interrupted` if the API is shut down.

## Examples
curl, in PowerShell:
```powershell
curl.exe -F "photos=@C:\photos\living_room.jpg" -F "name=living_room" -F "llm=lmstudio" http://127.0.0.1:8765/scenes
curl.exe http://127.0.0.1:8765/scenes/ID
curl.exe -o scene.blend http://127.0.0.1:8765/scenes/ID/result/scene.blend
```

Python:
```python
import time, requests
API = "http://127.0.0.1:8765"

with open("living_room.jpg", "rb") as f:
    r = requests.post(f"{API}/scenes", files={"photos": f}, data={"name": "living_room", "llm": "lmstudio"})
if not r.ok:
    raise SystemExit(r.json()["detail"])
t = r.json()
while t["status"] in ("queued", "running"):
    time.sleep(10)
    t = requests.get(f"{API}/scenes/{t['id']}").json()
    print(t["status"], t["stage"])
if t["status"] != "done":
    raise SystemExit(t["error"] or t["reason"])
for a in requests.get(API + t["links"]["result"]).json()["files"]:
    print(a["path"], a["bytes"])
open("scene.glb", "wb").write(requests.get(f"{API}/scenes/{t['id']}/result/scene.glb").content)
```

## How it behaves
- **One at a time.** Each scene uses almost all the memory. The queue also waits for scenes launched with `Scene.cmd`.
- Between one and the next there are 2 to 4 more minutes: LM Studio reloads its model after the job already shows as `done`.
- `import_into_unreal.py` uses paths of this PC: run it with the files in `output/<name>`, not with the downloaded ones.
- The API does not delete scenes. When cancelling, it only removes from `01_input` the files it put there itself.
- A web page open in the browser cannot send jobs, unless it is served from this PC.

Code: `scripts/api.py` (contract and calls), `scripts/api_queue.py` (queue and execution) and
`scripts/api_processes.py` (cut and cleanup). Tests: `tests/test_api.py`.
