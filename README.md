# Escenas3D

De **una foto (o una descripción)** de un escenario a una **escena 3D con objetos separados**, a escala real y lista para Unreal.
Todo en local y gratis: ComfyUI (SAM 3, MoGe-2, FLUX.2 Klein, TRELLIS.2), Blender 5.2 (sin interfaz, o en tu ventana abierta si tienes el addon MCP) y, si quieres, un LLM de LM Studio.

## Uso rápido
1. Crea `01_entrada\mi_escena\` y deja dentro `referencia.png` (o un `descripcion.txt`).
2. Doble clic en **`Escena.cmd`**.
3. Recoge el resultado en `salida\mi_escena\`: `escena.blend`, `escena.glb`, `escena.fbx`, cada objeto por separado en `objetos\`,
   y `render_vs_referencia.png` para comparar.

Opciones: `Escena.cmd --escena mi_escena --llm ninguno --revision pausas`.

- **Cerebro intercambiable**: `--llm lmstudio | ninguno | openai | claude | ollama | openrouter | gemini`, o cualquier servidor compatible
  con OpenAI que añadas en `config.yaml`. Las claves van solo en variables de entorno.
- **Con o sin agente**: funciona solo, o lo lleva Claude Code, Codex u OpenCode (`/generar_escena`) siguiendo `AGENTS.md`.
- **Desde otros programas**: `Iniciar-API.cmd` abre una API local con cola y descargas. Guía: [docs/api.md](docs/api.md).
- **Unreal**: en el editor, *Tools > Execute Python Script* y elige `salida\mi_escena\importar_en_unreal.py`.

Cómo funciona, tiempos y limitaciones: [docs/escenas.md](docs/escenas.md). Estado del proyecto: [HANDOFF.md](HANDOFF.md).

## Requisitos
- `..\Pipeline3D` (se reutilizan sus módulos sin modificarlos; ruta en `config.yaml`).
- Modelos de ComfyUI: los de Pipeline3D más `checkpoints/sam3.1_multiplex_fp16.safetensors` y
  `geometry_estimation/moge_2_vitl_normal_fp16.safetensors` (Comfy-Org/MoGe en Hugging Face, MIT, 662 MB).
- El entorno `.venv` se crea solo la primera vez.

## Créditos
Ideas de flujo (cámara igualada, maqueta gris, ruta por objeto, instancias, pausas) inspiradas en
[sensei-environment-workflow](https://github.com/UnrealSensei/sensei-environment-workflow) (MIT); no se copió código ni texto.
Texturas de [Poly Haven](https://polyhaven.com) (CC0).
