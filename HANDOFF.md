# HANDOFF de Escenas3D

Para quien siga con esto: persona, Claude Code, Codex, OpenCode u otro agente. Reglas de trabajo en `AGENTS.md`; uso y arquitectura en `docs/escenas.md`.

## Estado
<!-- ESTADO -->

## Dónde está cada cosa
| Archivo | Qué contiene |
|---|---|
| `scripts/escena.py` | CLI, grafo de LangGraph y las etapas |
| `scripts/analisis.py`, `catalogo.yaml` | Lista de objetos y vocabulario |
| `scripts/vision.py`, `geometria.py` | SAM 3, MoGe-2, cámara, suelo, paredes, ajuste de pose |
| `scripts/disposicion.py` | De máscaras a cajas con medidas; armarios, ventanas, cortinas, apoyos |
| `scripts/objetos.py` | Referencias, TRELLIS.2, texturas de la foto, modelos escritos por el LLM |
| `scripts/materiales.py`, `comparar.py` | Poly Haven, color, contraste, reparto de luz y corrección |
| `scripts/cerebro.py` | Proveedores de LLM y memoria de LM Studio |
| `scripts/puente_mcp.py` | Ejecuta esos mismos scripts en el Blender abierto, por el addon MCP |
| `scripts/blender/` | Plantillas, montaje, tinte y exportación |
| `tests/` | `.venv\Scripts\python -m pytest -q tests` (segundos, sin GPU ni red) |

## Lo que conviene saber
- **Pipeline3D es de solo lectura.** Se importan sus módulos; no lo modifiques desde aquí.
- **Una corrida a la vez.** Hay un cerrojo. Recargar el modelo residente de LM Studio tarda cerca de 2 min y cuenta como parte de la corrida.
- **El color lo manda la foto.** El LLM llegó a describir un gallo marrón como verde, y FLUX le hizo caso. Por eso se quitan los colores del texto.
- **El brillo de la foto no es el color del mueble.** Los armarios comparten color y la luz se resuelve aparte (`comparar.resolver_luces`).
- `qwen4-35b-a3b` no carga en LM Studio (falla su vocabulario); se usa `qwen/qwen3.8-27b`.
- TRELLIS.2 tarda más con objetos macizos: un azucarero, unos 10 min; una silla, 5. Bajar el remallado a 512 no lo acelera.

## Siguiente
1. Probar más fotos: dormitorio, baño, exterior.
2. Vidrio de verdad para jarrones y vasos.
3. Más plantillas (sofá, cama, lavabo) para depender menos de TRELLIS.2.
4. Texturas PBR con Comfy Tatami, si funciona en ROCm y se aprueba la descarga.
5. Luces equivalentes en el importador de Unreal.
