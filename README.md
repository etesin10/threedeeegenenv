# Escenas3D

De **una foto (o una descripción)** de un lugar a una **escena 3D con objetos separados**, a escala real y lista para Blender y Unreal.
Todo se hace en tu PC y gratis: ComfyUI (SAM 3.1, MoGe-2, FLUX.2 Klein, TRELLIS.2), Blender y, si quieres, un LLM local.

| | |
|---|---|
| **Entra** | Una foto de un interior o un exterior, o un texto |
| **Sale** | `escena.blend`, `.glb`, `.fbx`, cada objeto aparte con sus texturas, y un script que coloca todo en Unreal |
| **Tarda** | De 7 a 90 minutos en el equipo de pruebas, según los objetos nuevos que haya que generar (de 4 a 23 minutos cada uno) |

## Qué necesitas
- Windows 11 y una GPU con memoria suficiente. Probado solo en un Ryzen AI Max+ 395 (Radeon 8060S, 108 GB para la GPU).
- Python 3.12, Git, [ComfyUI](https://docs.comfy.org/installation/system_requirements) y [Blender 5.2](https://www.blender.org/download/).
- Unos 24 GB de modelos, que se descargan con un doble clic.
- Opcional: [LM Studio](https://lmstudio.ai) (reconoce mejor los objetos), Unreal 5 y [OpenCode](https://opencode.ai).

## Instalación
Guía paso a paso para un equipo nuevo, con memoria recomendada y problemas frecuentes: **[docs/instalacion.md](docs/instalacion.md)**. En corto:

1. `git clone https://github.com/etesin10/threedeeegenenv.git`
2. Abre ComfyUI y haz doble clic en **`Descargar-Modelos.cmd`**.
3. Doble clic en **`Comprobar.cmd`**: dice qué falta y cómo arreglarlo.

## Uso
**Con doble clic**
1. Crea `01_entrada\mi_escena\` y deja dentro `referencia.png` (o un `descripcion.txt`).
2. Doble clic en **`Escena.cmd`**.
3. Recoge el resultado en `salida\mi_escena\`. `render_vs_referencia.png` lo compara con tu foto.

Para estrenarlo hay una escena lista: copia `ejemplos\rincon` dentro de `01_entrada`.

**Por línea de comandos**
```powershell
.\Escena.cmd --escena mi_escena --llm ninguno
```
`--llm ninguno` funciona sin LLM; `--revision pausas` para a que revises; `--continuar` sigue tras una pausa o un corte.
Todas las opciones: [docs/configuracion.md](docs/configuracion.md#opciones-de-escenacmd).

**Desde otros programas**: `Iniciar-API.cmd` abre una API local en http://127.0.0.1:8765/docs, y `Detener-API.cmd` la apaga. [docs/api.md](docs/api.md)

**Con un agente**: abre esta carpeta en OpenCode y escribe `/generar_escena` con la ruta de la foto o la descripción. Vale un modelo local, sin Claude
ni cuentas. También sirve Claude Code o Codex: todos leen `AGENTS.md`. [docs/opencode.md](docs/opencode.md)

**En Unreal**: *Tools > Execute Python Script* y elige `salida\mi_escena\importar_en_unreal.py`.

## Documentación
| Guía | Para qué |
|---|---|
| [instalacion.md](docs/instalacion.md) | Ponerlo en marcha en otro equipo |
| [configuracion.md](docs/configuracion.md) | Dónde está cada ajuste, variables de entorno y opciones |
| [modelos.md](docs/modelos.md) | Qué modelos usa, de dónde salen, cuánto ocupan y su licencia |
| [escenas.md](docs/escenas.md) | Uso detallado, tiempos medidos y limitaciones |
| [arquitectura.md](docs/arquitectura.md) | Cómo está hecho y qué hace cada archivo |
| [api.md](docs/api.md) | API local |
| [opencode.md](docs/opencode.md) | Usarlo solo con OpenCode y un modelo local |
| [code_review.md](docs/code_review.md) | Última revisión del código |
| [HANDOFF.md](HANDOFF.md) | Estado del proyecto y siguientes pasos |

## Licencia
- **Código**: [MIT](LICENSE). Puedes usarlo, modificarlo y venderlo si conservas el aviso de autoría.
- **Modelos y recursos de terceros**: la MIT no los cubre; cada uno tiene su licencia. MoGe-2 figura como **no comercial** en la página de sus autores: lee [docs/modelos.md](docs/modelos.md#licencias) antes de
  usar los resultados en algo comercial.
- **Texturas y cielo**: [Poly Haven](https://polyhaven.com) (CC0).
- **Terreno de lugares reales**: Copernicus DEM GLO-30 (uso libre con atribución) y contornos de agua de OpenStreetMap
  (© colaboradores de OpenStreetMap, [ODbL](https://www.openstreetmap.org/copyright)); créditos en `terreno\SOURCE.md` de cada escena.
- Ideas de flujo (cámara igualada, maqueta gris, ruta por objeto, instancias, pausas) inspiradas en
  [sensei-environment-workflow](https://github.com/UnrealSensei/sensei-environment-workflow) (MIT); no se copió código ni texto.
