# HANDOFF de Escenas3D

Para quien siga con esto: persona, Claude Code, Codex, OpenCode u otro agente. Reglas de trabajo en `AGENTS.md`; uso y arquitectura en `docs/escenas.md`.

## Estado
Al 2026-12-18, el flujo termina solo, con y sin LLM. Commits locales, sin remoto.

| Prueba completa | Resultado |
|---|---|
| `cocina_retro`, `--llm lmstudio`, desde cero | 28,4 min, 26 objetos, 9/10 según el revisor LLM |
| `cocina_sin_llm`, `--llm ninguno`, desde cero | 32,5 min, 27 objetos, 7,5/10 por reglas. Repetida luego desde `objetos` con los últimos arreglos: 4,3 min |
| `ejemplo_texto`, solo texto y `--llm ninguno` | 31,7 min desde cero. Repetida desde `analizar` con los últimos arreglos: 4,3 min, 5/10 por reglas |
| Blender por MCP | Las tres últimas corridas, todos los pasos en la ventana abierta. Si Blender se cierra a medias, sigue sin interfaz |
| Unreal 5.8 sin interfaz | Entran los 26 objetos y la arquitectura, en cm. El editor falla después, ya con todo colocado (ver abajo) |
| Tests | 83 |

**Sin probar:** los proveedores de pago (solo tests de la petición), las pausas y la ruta `codigo` en una escena real, fotos que no sean
la cocina y el rincón, y ver la escena en el editor de Unreal con gráficos.

**Defectos conocidos**
- Sin LLM, el metal de las sillas sale algo cobrizo; con LM Studio sale cromado.
- La estufa y los armarios son plantillas: se parecen a los de la foto, pero no son idénticos.
- En el rincón, la mesa auxiliar sale más clara que en la imagen.
- Unreal sin interfaz (`-nullrhi`) termina con un error fatal después de importar. Falta probar si ocurre en el editor normal.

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
