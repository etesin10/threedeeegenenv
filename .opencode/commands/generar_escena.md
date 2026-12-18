---
description: Reconstruye un escenario 3D completo (objetos separados, listo para Unreal) desde una foto o un texto
---
Genera un escenario con el flujo de este proyecto (lee AGENTS.md).

Peticion del usuario: $ARGUMENTS

1. Si trae una ruta de imagen, copiala a `01_entrada/<nombre_corto>/referencia.png`. Si es una descripcion, guardala en
   `01_entrada/<nombre_corto>/descripcion.txt`. Si esta vacia, procesa lo pendiente.
2. Ejecuta en segundo plano `.venv\Scripts\python.exe -u scripts\escena.py --escena <nombre_corto> --revision nunca`.
   Tarda entre 20 y 90 minutos. Sigue el avance en `logs/escena_<nombre_corto>_*.log`.
3. Al terminar lee `salida/<nombre_corto>/informe.json` y mira `render_vs_referencia.png`. Resume en espanol: estado,
   puntuacion, tiempos por etapa, objetos fallidos y rutas.
