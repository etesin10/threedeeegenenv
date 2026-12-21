---
description: Rebuilds a full 3D scene (separate objects, ready for Unreal) from a photo or a text
---
Generate a scene with this project's flow. Do not reimplement anything: only prepare the input and launch the script.

User request: $ARGUMENTS

1. Pick a short lowercase name, without spaces or accents. If `01_input/<name>` or `output/<name>` already exists, use another one.
2. Create `01_input/<name>/`. If the request has the path of an image, copy it there as `reference` with its same extension.
   If it is a description, save it in `description.txt`. If the request is empty, ask what they want and stop.
3. Launch the scene in a separate window, only once, with this exact command from the project folder, and do NOT wait for it to finish:
   `powershell -NoProfile -Command "Start-Process .\Scene.cmd -ArgumentList '--scene <name>'"`
4. End your turn here, without checking anything or using more tools: within seconds the flow unloads your LM Studio model to use the memory.
   Answer, in the user's language, that the scene is running in another window, that it takes 7 to 90 minutes and that when it ends they can type `/view_scene <name>`.

If something fails, show the error and stop. Do not close any program or process.
