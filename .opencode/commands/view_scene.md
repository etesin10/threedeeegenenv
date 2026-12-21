---
description: Sums up how an already generated scene turned out
---
Sum up, in the user's language, the result of the scene: $ARGUMENTS

1. Read only `output/<name>/report.json` (it is long: `status`, `score`, `problems`, `times_s`, `total_s` and `error` are enough).
2. If `status` is `in_progress`, say it has not finished yet and stop. If it is `error` or `interrupted`, read the end of
   `logs/scene_<name>_*.log`, explain the reason and suggest `Scene.cmd --scene <name> --resume`.
3. If it has finished, give the score, the minutes, the problems and these paths: `output/<name>/render_vs_reference.png`, `scene.blend`,
   `scene.glb` and `import_into_unreal.py`. If you can see images, look at the render and comment on it.
