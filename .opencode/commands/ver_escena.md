---
description: Resume como ha quedado una escena ya generada
---
Resume en espanol el resultado de la escena: $ARGUMENTS

1. Lee solo `salida/<nombre>/informe.json` (es largo: basta con `estado`, `puntuacion`, `problemas`, `tiempos_s`, `total_s` y `error`).
2. Si `estado` es `en_curso`, di que aun no ha terminado y para. Si es `error` o `interrumpido`, lee el final de
   `logs/escena_<nombre>_*.log`, explica el motivo y propon `Escena.cmd --escena <nombre> --continuar`.
3. Si ha terminado, di la nota, los minutos, los problemas y estas rutas: `salida/<nombre>/render_vs_referencia.png`, `escena.blend`,
   `escena.glb` e `importar_en_unreal.py`. Si puedes ver imagenes, mira el render y comentalo.
