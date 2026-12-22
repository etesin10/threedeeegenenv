"""Local API of Escenas3D:  Start-API.cmd   (or  .venv\\Scripts\\python.exe scripts\\api.py --port 8765)

A layer outside the pipeline: it receives the photo or the text, leaves it in 01_input, queues it and calls scripts/scene.py.
It only listens on 127.0.0.1. Interactive contract at http://127.0.0.1:8765/docs
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import re
import shutil
import socket
import sys
import time
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlsplit

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_queue import STAGES, JobQueue  # noqa: E402
from api_processes import on_window_close  # noqa: E402
from common import RunLock, load_config, slug  # noqa: E402
import legacy_names  # noqa: E402

MAX_PHOTOS, MAX_MB, MAX_PX = 8, 30, 60_000_000
FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)", re.I)   # names Windows does not allow
WITH_FILES = ("done", "paused", "error", "interrupted")   # if it did not finish, whatever there is
LOCAL_HOSTS = ("127.0.0.1", "localhost")


# ------------------------------------------------------------------ contract
class State(str, Enum):
    """State of a job. `paused` is left with /resume; `interrupted` and `error`, with /retry."""
    queued = "queued"
    running = "running"
    paused = "paused"
    done = "done"
    error = "error"
    cancelled = "cancelled"
    interrupted = "interrupted"


class ReviewMode(str, Enum):
    """`pauses` stops the scene at blockout, objects and review until asked to go on."""
    never = "never"
    pauses = "pauses"


class BlenderMode(str, Enum):
    """Where the scene is assembled: the open window with the MCP addon, or Blender without interface."""
    auto = "auto"
    mcp = "mcp"
    headless = "headless"


class Options(BaseModel):
    """How the job runs, already validated."""
    llm: str
    review_mode: ReviewMode = ReviewMode.never
    blender: BlenderMode = BlenderMode.auto
    photo_textures: bool = True


class Job(BaseModel):
    """Job card: the answer of almost every endpoint."""
    id: str
    name: str = Field(description="Folder in 01_input and in output")
    status: State
    options: Options
    position: int | None = Field(None, description="Place in the queue; 1 is next")
    stage: str | None = Field(None, description="Stage running: " + ", ".join(STAGES))
    stages_done: dict[str, float] = Field({}, description="Seconds of each finished stage")
    reason: str | None = Field(None, description="Why it waits, or at which stage it stopped")
    warnings: bool = Field(False, description="Finished, but some object could not be generated")
    score: float | None = Field(None, description="Score of the automatic review, from 0 to 10")
    error: str | None = None
    created: dt.datetime
    started: dt.datetime | None = None
    finished: dt.datetime | None = None
    seconds: float | None = Field(None, description="Time running (or total, if it finished)")
    links: dict[str, str]


class FileInfo(BaseModel):
    """A result file and the address to download it."""
    path: str
    bytes: int
    url: str


class Result(BaseModel):
    """Everything a scene delivers."""
    id: str
    name: str
    status: State
    folder: str = Field(description="Path on this PC, in case you prefer to open it without downloading")
    files: list[FileInfo]


class Health(BaseModel):
    """Which services answer right now on this PC."""
    ok: bool = Field(description="The essentials to start a scene are there")
    comfyui: bool = Field(description="If false nothing happens: the pipeline starts it")
    lmstudio: bool = Field(description="Needed for llm=lmstudio")
    blender: bool = Field(description="Blender is installed")
    blender_open: bool = Field(description="The MCP addon answers: the scene will be assembled in that window")
    busy: bool = Field(description="A scene is running, through the API or outside it")
    queued: int
    disk_free_gb: float


class Message(BaseModel):
    """Body of errors, and of answers that only confirm."""
    detail: str


def _errors(**x) -> dict:
    """Documents the error codes of an endpoint in Swagger: _errors(e404="Does not exist")."""
    return {int(k[1:]): {"model": Message, "description": v} for k, v in x.items()}


# ------------------------------------------------------------------ helpers
def _hour(t: float | None) -> dt.datetime | None:
    """Clock seconds -> date with time zone."""
    return dt.datetime.fromtimestamp(t).astimezone() if t else None


def _answers(host: str, port: int) -> bool:
    """Something is listening on that port."""
    try:
        with socket.create_connection((host, port), .5):
            return True
    except OSError:
        return False


def _http(url: str) -> bool:
    """The address answers fine in under 2 seconds."""
    try:
        return requests.get(url, timeout=2).ok
    except requests.RequestException:
        return False


def read_photo(f: UploadFile) -> tuple[bytes, str]:
    """Content and extension according to what it really is, not its name."""
    b = f.file.read(MAX_MB * 2 ** 20 + 1)
    if len(b) > MAX_MB * 2 ** 20:
        raise HTTPException(413, f"{f.filename}: goes over {MAX_MB} MB")
    try:
        im = Image.open(io.BytesIO(b), formats=list(FORMATS))
        if im.width * im.height > MAX_PX:
            raise HTTPException(413, f"{f.filename}: goes over {MAX_PX // 10 ** 6} megapixels")
        if min(im.size) < 64:
            raise HTTPException(422, f"{f.filename}: is too small")
        im.load()
        return b, FORMATS[im.format]
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422, f"{f.filename}: is not a valid PNG, JPG or WEBP image") from None


def validate_llm(llm: str | None, allow_paid: bool, cfg: dict) -> str:
    """Provider to use. Rejects those that do not exist, paid ones without explicit permission and those missing their key."""
    provs = cfg["llm"]["providers"]
    llm = (llm or cfg["llm"]["provider"]).strip().lower()
    if llm == "none":
        return llm
    if llm not in provs:
        raise HTTPException(422, f"llm '{llm}' does not exist. Options: none, {', '.join(provs)}")
    key = provs[llm].get("key_env")
    if key and not allow_paid:
        raise HTTPException(422, f"'{llm}' is paid. If you want it, send allow_paid=true")
    if key and not os.environ.get(key):
        raise HTTPException(422, f"'{llm}' needs the environment variable {key} before starting the API")
    return llm


def files_of(output: Path) -> dict[str, Path]:
    """What is delivered: the scene root and objects/. The internal state (work/) and Blender backup copies, no."""
    if not output.is_dir():
        return {}
    r = [p for p in output.iterdir() if p.is_file()] + [p for p in (output / "objects").rglob("*") if p.is_file() and "original" not in p.parts]
    return {p.relative_to(output).as_posix(): p for p in sorted(r) if not p.suffix.lower().startswith(".blend1")}


# ------------------------------------------------------------------ service
def create_app(job_queue: JobQueue | None = None, cfg: dict | None = None) -> FastAPI:
    """Builds the FastAPI application. `job_queue` and `cfg` can be passed ready-made, which is what the tests do."""
    job_queue, cfg = job_queue or JobQueue(), cfg or load_config()

    @asynccontextmanager
    async def life(_):
        unique = RunLock(job_queue.dir / "server.lock")       # two servers would run the same queue twice
        if not unique.take():
            raise RuntimeError("another Escenas3D API is already running")
        job_queue.start()
        try:
            yield
        finally:
            job_queue.stop_()
            unique.release()

    app = FastAPI(title="Escenas3D", version="1.0", lifespan=life,
                  description="A photo or a text of a place -> 3D scene with separate objects, for Blender and Unreal. "
                              "Jobs run one at a time and take 7 to 90 minutes: submit, keep the id and poll.")

    @app.middleware("http")
    async def local_only(req: Request, continues):
        """A web page open in the browser cannot send jobs to this PC."""
        o = req.headers.get("origin")
        if o and urlsplit(o).hostname not in LOCAL_HOSTS:
            return JSONResponse({"detail": "origin not allowed"}, 403)
        return await continues(req)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*LOCAL_HOSTS])

    def find(id: str) -> dict:
        """The job with that id, or error 404."""
        t = job_queue.get(id)
        if not t:
            raise HTTPException(404, f"there is no job '{id}'")
        return t

    def card(t: dict) -> Job:
        """Database row + pipeline report -> public answer."""
        i = job_queue.report(t) if t["status"] != "queued" else {}
        u = f"/scenes/{t['id']}"
        links = {"status": u, "log": f"{u}/log"}
        if t["status"] in WITH_FILES:
            links["result"] = f"{u}/result"
        if t["status"] == "paused":
            links["resume"] = f"{u}/resume"
        if t["status"] in ("interrupted", "error"):
            links["retry"] = f"{u}/retry"
        end = t["finished"] or dt.datetime.now().timestamp()
        return Job(id=t["id"], name=t["name"], status=t["status"], options=t["options"], reason=t["reason"], error=t["error"],
                       position=job_queue.position(t) if t["status"] == "queued" else None,
                       stage=job_queue.stage(t) if t["status"] == "running" else None,
                       stages_done=i.get("times_s") or {}, warnings=i.get("status") == "with_warnings",
                       score=i.get("score") if t["status"] == "done" else None,
                       created=_hour(t["created"]), started=_hour(t["started"]), finished=_hour(t["finished"]),
                       seconds=round(end - t["started"], 1) if t["started"] else None, links=links)

    @app.post("/scenes", status_code=202, response_model=Job, tags=["scenes"], summary="Submit a photo or a text",
              responses=_errors(e409="The name is already in use", e413="Photo too big", e422="The contract is not met"))
    def create(
        photos: Annotated[list[UploadFile] | None, File(description=f"From 1 to {MAX_PHOTOS} photos of the same place (PNG, JPG, WEBP). The first one rules")] = None,
        text: Annotated[str | None, Form(max_length=4000, description="Description of the place, instead of photos")] = None,
        name: Annotated[str | None, Form(max_length=60, description="Optional. Turned into lowercase, without accents or spaces")] = None,
        notes: Annotated[str | None, Form(max_length=4000, description="Optional. Style or scale hints for the LLM")] = None,
        llm: Annotated[str | None, Form(description="lmstudio, none or another provider in config.yaml. By default, the one in config.yaml")] = None,
        allow_paid: Annotated[bool, Form(description="Required for paid providers")] = False,
        review_mode: Annotated[ReviewMode, Form(description="pauses: stops at blockout, objects and review until you call /resume")] = ReviewMode.never,
        blender: Annotated[BlenderMode, Form(description="auto: in your open Blender if possible; headless: always without a window")] = BlenderMode.auto,
        photo_textures: Annotated[bool, Form(description="true: water, gravel, soil and far mountains/objects use the photo's own pixels "
                                                          "(closer to the photo from its camera, flat from elsewhere). false: CC0 materials and 3D relief")] = True,
    ):
        """Saves the input, queues it and answers right away with the id. The scene is generated afterwards."""
        photos, text, notes = photos or [], (text or "").strip(), (notes or "").strip()
        if bool(photos) == bool(text):
            raise HTTPException(422, "send photos or text: one of the two, and only one (for hints next to a photo use 'notes')")
        if len(photos) > MAX_PHOTOS:
            raise HTTPException(422, f"at most {MAX_PHOTOS} photos")
        op = Options(llm=validate_llm(llm, allow_paid, cfg), review_mode=review_mode, blender=blender, photo_textures=photo_textures)
        save = {}
        for k, f in enumerate(photos):
            b, ext = read_photo(f)
            save[("reference" if k == 0 else f"view_{k + 1}") + ext] = b
        if text:
            save["description.txt"] = text.encode("utf-8")
        if notes:
            save["notes.txt"] = notes.encode("utf-8")
        if name and not re.search(r"[a-z0-9]", slug(name) if slug(name) != "object" else name, re.I):
            raise HTTPException(422, "the name needs some letter or number")
        base = slug(name) if name else f"scene_{dt.datetime.now():%Y%m%d_%H%M%S}"
        if RESERVED.fullmatch(base):
            raise HTTPException(422, f"Windows does not allow the name '{base}'")
        # creating the folder is what reserves the name: an existing scene is never overwritten
        for n in [base] if name else [base, *(f"{base}_{i}" for i in range(2, 100))]:
            d = job_queue.entry / n
            if (job_queue.output / n).exists():
                continue
            try:
                d.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise HTTPException(409, f"a scene named '{base}' already exists; choose another name")
        try:
            for a, b in save.items():
                (d / a).write_bytes(b)
            t = job_queue.enqueue(d.name, op.model_dump(mode="json"), list(save))
        except Exception:
            shutil.rmtree(d, ignore_errors=True)        # we just created it
            raise
        return card(t)

    @app.get("/scenes", response_model=list[Job], tags=["scenes"], summary="Latest jobs")
    def listing(limit: int = 50):
        """From newest to oldest."""
        return [card(t) for t in job_queue.listing(max(1, min(limit, 500)))]

    @app.get("/scenes/{id}", response_model=Job, tags=["scenes"], summary="Status of a job", responses=_errors(e404="Does not exist"))
    def status(id: str):
        """Status, running stage, times and score. It is what to poll while waiting."""
        return card(find(id))

    @app.delete("/scenes/{id}", response_model=Job, tags=["scenes"], summary="Cancel a job that is still queued",
                responses=_errors(e404="Does not exist", e409="It already started or finished"))
    def cancel(id: str):
        """What is already running is not cancelled here: to cut it, /shutdown."""
        if not job_queue.cancel(find(id)["id"]):
            raise HTTPException(409, f"only queued jobs can be cancelled; this job is '{find(id)['status']}'")
        return card(find(id))

    @app.post("/scenes/{id}/resume", status_code=202, response_model=Job, tags=["scenes"], summary="Resume after a pause (review_mode=pauses)",
              responses=_errors(e404="Does not exist", e409="It is not paused"))
    def resume(id: str):
        """The scene goes back to the queue and continues at the stage after the pause."""
        if not job_queue.resume(find(id)["id"]):
            raise HTTPException(409, f"the job is not paused; it is '{find(id)['status']}'")
        return card(find(id))

    @app.post("/scenes/{id}/retry", status_code=202, response_model=Job, tags=["scenes"],
              summary="Resume an interrupted or failed job, from its last complete stage",
              responses=_errors(e404="Does not exist", e409="It is neither interrupted nor failed"))
    def retry(id: str):
        """Repeats only what was missing; models already generated are reused."""
        if not job_queue.retry(find(id)["id"]):
            raise HTTPException(409, f"only interrupted or failed jobs can be retried; this job is '{find(id)['status']}'")
        return card(find(id))

    @app.get("/scenes/{id}/log", tags=["scenes"], summary="Full pipeline log", response_class=FileResponse,
             responses=_errors(e404="Does not exist, or has not started yet"))
    def run_log(id: str):
        """Everything the pipeline has printed."""
        f = job_queue.run_log(find(id))
        if not f.exists():
            raise HTTPException(404, "it has not started yet")
        return FileResponse(f, media_type="text/plain; charset=utf-8")

    def deliverables(id: str) -> tuple[dict, dict[str, Path]]:
        """(job, downloadable files), or error 409 if there is nothing to deliver yet."""
        t = find(id)
        if t["status"] not in WITH_FILES:
            raise HTTPException(409, f"there is no result yet: the job is '{t['status']}'")
        return t, files_of(job_queue.output / t["name"])

    @app.get("/scenes/{id}/result", response_model=Result, tags=["result"], summary="Scene files",
             responses=_errors(e404="Does not exist", e409="It has not finished yet"))
    def result(id: str):
        """List of files with their size and download address."""
        t, fs = deliverables(id)
        return Result(id=id, name=t["name"], status=t["status"], folder=str(job_queue.output / t["name"]),
                         files=[FileInfo(path=r, bytes=p.stat().st_size, url=f"/scenes/{id}/result/{quote(r)}") for r, p in fs.items()])

    @app.get("/scenes/{id}/result/{path:path}", tags=["result"], summary="Download a file", response_class=FileResponse,
             responses=_errors(e404="Does not exist", e409="It has not finished yet"))
    def download(id: str, path: str):
        """A file from the /result list."""
        p = deliverables(id)[1].get(path)                # only what is in the list: there are no paths to escape
        if not p:
            raise HTTPException(404, f"'{path}' is not in the result")
        return FileResponse(p, filename=p.name)

    @app.get("/health", response_model=Health, tags=["service"], summary="What is available on this PC")
    def health():
        """Available services, whether a scene is running and disk space."""
        bl = cfg["blender"]
        ts = job_queue.listing(500)
        exe = Path(bl["exe"] or "-").is_file()           # empty string = not found
        free = shutil.disk_usage(job_queue.output).free / 2 ** 30
        return Health(ok=exe and free > 5, comfyui=_http(cfg["comfyui"]["url"] + "/system_stats"),
                     lmstudio=_http(cfg["llm"]["providers"]["lmstudio"]["base_url"] + "/models"), blender=exe,
                     blender_open=_answers(bl.get("mcp_host", "127.0.0.1"), int(bl.get("mcp_port", 9876))),
                     busy=any(t["status"] == "running" for t in ts) or not job_queue.free(),
                     queued=sum(t["status"] == "queued" for t in ts), disk_free_gb=round(free, 1))

    @app.post("/shutdown", status_code=202, response_model=Message, tags=["service"], summary="Shut down the API (cuts the running scene)",
              responses=_errors(e501="This server cannot be shut down over HTTP"))
    def shutdown():
        """Closes the API in an orderly way. The running scene is cut entirely; the queue is kept for next time."""
        if not getattr(app.state, "shutdown", None):
            raise HTTPException(501, "this server cannot be shut down over HTTP")
        app.state.shutdown()
        return Message(detail="shutting down; if a scene was running it stays as 'interrupted'")

    app.state.job_queue = job_queue
    return app


def stop(port: int) -> int:
    """Shuts down the API open on that port, after checking it is this one. Returns 0 if it is no longer open."""
    url = f"http://127.0.0.1:{port}"
    if not _answers("127.0.0.1", port):
        print(f"There is no API open on port {port}.")
        return 0
    try:                                                # another program could be on that port
        if requests.get(url + "/openapi.json", timeout=5).json()["info"]["title"] != "Escenas3D":
            raise ValueError
        requests.post(url + "/shutdown", timeout=10).raise_for_status()
    except (requests.RequestException, ValueError, KeyError, TypeError):
        print(f"What is on port {port} is not this API, or does not answer. I leave it alone.")
        return 1
    end = time.time() + 30
    while time.time() < end:
        if not _answers("127.0.0.1", port):
            print("API shut down.")
            return 0
        time.sleep(.3)
    print("The API has not closed in 30 s. Close its window.")
    return 1


def main() -> int:
    """Command line: starts the server, or stops it with --stop."""
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("ESCENAS3D_API_PORT") or os.environ.get("ESCENAS3D_API_PUERTO") or 8765))
    ap.add_argument("--stop", action="store_true", help="shuts down the API open on that port")
    argv, old = legacy_names.upgrade_argv(sys.argv[1:])
    if old:
        print("warning: options from the Spanish version still work, but please use the new ones: " + ", ".join(old), file=sys.stderr)
    a = ap.parse_args(argv)
    if a.stop:
        return stop(a.port)
    if _answers("127.0.0.1", a.port):
        print(f"Port {a.port} is already in use. The API may already be open: look at http://127.0.0.1:{a.port}/docs\n"
              "If it is another program, use  Start-API.cmd --port 8770")
        return 1
    print(f"Escenas3D API at http://127.0.0.1:{a.port}  |  contract and tests: http://127.0.0.1:{a.port}/docs  \n"
          "To shut it down: Ctrl+C, close this window or Stop-API.cmd. A half-done scene is cut and stays as interrupted.")
    app = create_app()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning", timeout_graceful_shutdown=3))
    app.state.shutdown = lambda: setattr(srv, "should_exit", True)
    on_window_close(app.state.job_queue.stop_)
    try:
        srv.run()
    except KeyboardInterrupt:
        pass
    print("API shut down.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
