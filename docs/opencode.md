# Using it only with OpenCode and a local model

Yes: you need neither Claude nor any account. The work is done by `scripts/scene.py`; the agent only prepares the input, launches it and tells you the result.

## Setup (once)
1. Install the project and pass `Check.cmd` ([installation.md](installation.md)).
2. Install OpenCode: desktop app or command line, from https://opencode.ai/docs/.
3. In LM Studio, download a model that can use tools (on the test PC, `qwen/qwen3-coder-next`) and enable the local server.
   Give it plenty of context: 32,000 or more.
4. OpenCode finds LM Studio and Ollama by itself if they are on their usual port. Otherwise, set it in `~/.config/opencode/opencode.json`:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "lmstudio": {"settings": {"baseURL": "http://127.0.0.1:1234/v1"}}
  }
}
```

## Usage
Open OpenCode **in the project folder** and choose your local model. It reads `AGENTS.md` by itself.

```text
/generate_scene C:\photos\my_living_room.jpg
/generate_scene a reading nook with a green armchair, a floor lamp and a big window
/view_scene my_living_room
```
You can also ask in your own words: *"redo the kitchen from the assemble stage"* or *"make chair 2 face the table"*.

## What you should know
- **While a scene is being generated, do not write to the agent.** The flow takes OpenCode's model out of LM Studio to make room. If you ask it something
  meanwhile, LM Studio will try to load it again and memory may run out.
- That is why `/generate_scene` opens the scene in **another window** and ends. You see the progress there; when it says it has finished, use `/view_scene`.
- At the end, the flow reloads the model that was there. It takes a few minutes.
- OpenCode's model and the ones the flow uses are independent: the latter are chosen in `config.yaml`.
- With a model that does not see images, `/view_scene` sums up the report, but does not judge the render: open it yourself.

## What has been tested
On 2026-12-19 (Spanish version of these commands), with OpenCode 2.0.11 and `qwen/qwen3-coder-next` in LM Studio, without Claude: following the
`/generate_scene` instructions, the model launched the scene in its window and the flow went on by itself. It was tested from the command line
(`opencode run`), which does not understand the leading `/`; the command typed inside the app has not been tested. Neither has `/view_scene`.

A local model makes more mistakes than a big one. In an earlier test, without those instructions, it closed ComfyUI to free memory; that is why
`.opencode/opencode.json` now forbids it from closing processes. If something goes wrong, `Scene.cmd` does the same without an agent.

The commands are in `.opencode/commands/`. Without an agent you do the same with `Scene.cmd`.
