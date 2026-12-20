# HANDOFF de Escenas3D

Para quien siga con esto: persona, Claude Code, Codex, OpenCode u otro agente. Reglas de trabajo en `AGENTS.md`; uso y arquitectura en `docs/escenas.md`.

## Estado
Al 2026-12-19, el flujo termina solo en interiores y exteriores, con y sin LLM. Repositorio: https://github.com/etesin10/threedeeegenenv (rama `main`).
Ya no depende de Pipeline3D: lo que se usaba de allí está copiado y adaptado aquí.

| Prueba | Resultado |
|---|---|
| `exterior_madera`, `--llm lmstudio`, desde `preparar` | 11,2 min, 144 objetos, 8/10 según el revisor LLM. Los coches ya estaban en la biblioteca: la primera vez, unos 20 min más |
| `exterior_sin_llm`, `--llm ninguno`, desde `preparar` | 9,6 min, 144 objetos, casi idéntica. Por reglas, 3,8/10: ver abajo |
| `cocina_retro`, `--llm lmstudio` | 9/10. Desde cero, 28,4 min; repetida desde `medir` con los cambios de exteriores, 7,1 min |
| `cocina_sin_llm`, `--llm ninguno` | 7,6/10 por reglas. Desde cero, 32,5 min; repetida desde `medir`, 11,2 min |
| `ejemplo_texto`, solo texto y `--llm ninguno` | 31,7 min desde cero. Repetida desde `objetos`: 3,7 min, 5/10 por reglas |
| Unreal 5.8 sin interfaz | Entran los 144 objetos del exterior y la arquitectura, en cm, con sol y cielo. El editor falla después, ya con todo colocado (ver abajo) |
| `cocina_por_api`, enviada por la API con LM Studio | 31,2 min, 9/10 |
| `rincon` (escena de ejemplo), en una copia recién clonada y sin biblioteca | 86,3 min, 6/10. Sus fallos (maceta duplicada, planta flotando, mesa cuadrada, libros de más) se corrigieron y se comprobaron en el render |
| Tests | 148 |

**Sin probar:** otro equipo (NVIDIA, menos memoria, Linux), Ollama, los proveedores de pago (solo tests de la petición), las pausas en una escena real, más exteriores que
el del edificio de madera, un exterior a partir de texto, y ver las escenas en el editor de Unreal con gráficos.

**Defectos conocidos**
- La nota por reglas mide el solape de siluetas. En exteriores sale baja (muchas cosas pequeñas o medio tapadas): mira el render.
- Coches: 3 modelos para todos. Los que se ven poco pueden quedar girados. El que se ve a medias se coloca por tamaño.
- El edificio no reproduce el tercer piso pequeño, los aleros intermedios, el balcón ni el rótulo.
- Las flores rojas y las moradas se juntan en pocos modelos, así que se pierde parte de la variedad de color.
- Sin LLM, un jarrón sin color propio se toma por vidrio aunque sea de cerámica blanca.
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
| `scripts/api.py`, `scripts/api_cola.py`, `scripts/api_procesos.py` | API local y su cola (`docs/api.md`); llama a `escena.py` sin modificarlo |
| `scripts/exterior.py` | Exteriores: terreno, fachadas, plantas, coches y losas a partir de las máscaras |
| `scripts/objetos.py` | Referencias, TRELLIS.2, texturas de la foto, modelos escritos por el LLM |
| `scripts/materiales.py`, `comparar.py` | Poly Haven, color, contraste, reparto de luz y corrección |
| `scripts/cerebro.py` | Proveedores de LLM y memoria de LM Studio |
| `scripts/puente_mcp.py` | Ejecuta esos mismos scripts en el Blender abierto, por el addon MCP |
| `scripts/blender/` | Plantillas (`naturaleza.py`: plantas y rocas), montaje (`exterior_bl.py`), tinte, retoques (`pulir.py`, `pintar.py`) y exportación |
| `scripts/comfy_client.py`, `workflows.py`, `checks.py` | Cliente de ComfyUI, sus grafos y controles de calidad |
| `scripts/descargar_modelos.py`, `comprobar_equipo.py` | Instalación en otro equipo |
| `tests/` | `.venv\Scripts\python -m pytest -q tests` (segundos, sin GPU ni red) |

## Lo que conviene saber
- **Nada de rutas fijas.** Lo propio de cada equipo va en `config.local.yaml`, que git ignora.
- **Una corrida a la vez.** Hay un cerrojo. Recargar el modelo residente de LM Studio tarda cerca de 2 min y cuenta como parte de la corrida.
- **El color lo manda la foto.** El LLM llegó a describir un gallo marrón como verde, y FLUX le hizo caso. Por eso se quitan los colores del texto.
- **El brillo de la foto no es el color del mueble.** Los armarios comparten color y la luz se resuelve aparte (`comparar.resolver_luces`).
- `qwen4-35b-a3b` no carga en LM Studio (falla su vocabulario); se usa `qwen/qwen3.8-27b`.
- TRELLIS.2 tarda más con objetos macizos: un azucarero, unos 10 min; una silla, 5. Bajar el remallado a 512 no lo acelera.

## Siguiente
1. Probar más fotos: dormitorio, baño, otros exteriores.
2. Aleros, balcones y pisos retranqueados en los edificios.
3. Más plantillas (sofá, cama, lavabo) para depender menos de TRELLIS.2.
4. Texturas PBR con Comfy Tatami, si funciona en ROCm y se aprueba la descarga.
5. Vidrio en Unreal: el FBX pierde la transparencia.
