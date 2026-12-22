# Configuración

## Dónde está cada cosa
| Archivo | Qué guarda | ¿Se sube a git? |
|---|---|---|
| `config.yaml` | Todos los ajustes, con sus valores por defecto | sí |
| `config.local.yaml` | Lo propio de tu equipo. Manda sobre el anterior | no |
| `config.local.ejemplo.yaml` | Plantilla para crear el tuyo | sí |
| `scripts/catalogo.yaml` | Tipos de objeto: palabras, medidas típicas y cómo se construyen | sí |
| `01_entrada/<escena>/objetos.json`, `notas.txt` | Ajustes de una sola escena ([detalle](escenas.md#entrada-01_entradanombre)) | no |
| `.opencode/commands/`, `AGENTS.md` | Instrucciones para agentes | sí |
| `.vscode/tasks.json` | Tareas de VS Code (*Terminal > Ejecutar tarea*) | sí |

En `config.local.yaml` pon solo lo que cambie; lo demás sale de `config.yaml`. Si hay un error de escritura, el programa lo dice al arrancar.

## Ajustes de `config.yaml`
| Ajuste | Por defecto | Qué hace |
|---|---|---|
| `comfyui.url` | `http://127.0.0.1:8188` | Dónde está ComfyUI |
| `comfyui.comando_arranque` | `null` | Orden para abrirlo si está cerrado |
| `comfyui.carpeta_modelos` | `null` | Carpeta `models`. Vacía, se le pregunta a ComfyUI |
| `comfyui.timeout_referencia_s`, `timeout_3d_s` | 600, 3600 | Espera máxima por imagen y por modelo 3D |
| `llm.proveedor` | `lmstudio` | Cerebro por defecto |
| `llm.modelo_residente` | `null` | Modelo que se deja en LM Studio al acabar si no había ninguno |
| `llm.lms_exe` | `auto` | Programa `lms` de LM Studio |
| `revision` | `nunca` | `pausas` para parar en maqueta, objetos y revisar |
| `texturas_foto` | `true` | `false`: nada de la escena sale de los píxeles de la foto (suelo, montañas y objetos lejanos); en su lugar, materiales CC0 y relieve 3D |
| `agente.max_rondas_revision` | 2 | Rondas de corrección |
| `agente.max_reintentos_objeto` | 1 | Reintentos por objeto |
| `agente.semilla` | 42 | Cámbiala para obtener otra versión |
| `modelos.*`, `vision.sam3`, `vision.moge` | | Nombres de los [modelos](modelos.md) |
| `vision.umbral_deteccion` | 0.5 | Más bajo encuentra más objetos, y más falsos |
| `vision.altura_techo_m` | 2.44 | Altura del techo |
| `objetos.resolucion_forma` | 1024 | Detalle de TRELLIS.2. Con 1536 tarda unas tres veces más |
| `objetos.triangulos`, `textura` | 8000 a 25000, 2048 | Tamaño de cada modelo |
| `objetos.max_objetos` | 25 | Modelos distintos que se generan, como mucho |
| `referencia`, `trellis`, `texturas`, `mid_poly` | | Ajustes finos de FLUX.2, TRELLIS.2 y la malla |
| `materiales.polyhaven`, `resolucion`, `limite_total_mb` | `true`, `1k`, 200 | Texturas de internet |
| `render.motor`, `muestras`, `resolucion` | `CYCLES`, 96, 1024 | Imagen final. `BLENDER_EEVEE` es más rápido |
| `blender.exe` | `auto` | El Blender más nuevo que haya |
| `blender.modo` | `auto` | `auto`, `mcp` o `headless` ([detalle](escenas.md#blender-abierto-mcp-o-sin-interfaz)) |
| `blender.mcp_host`, `mcp_puerto` | `127.0.0.1`, 9876 | Addon MCP |

## Variables de entorno
| Variable | Para qué |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` | Claves de los proveedores de pago. **Solo aquí, nunca en un archivo** |
| `ESCENAS3D_API_PUERTO` | Puerto de la API (8765) |
| `COMFY_MODELS` | Carpeta `models` para la descarga |
| `ESCENA3D_DIR` | Carpeta de la escena para `importar_en_unreal.py`, si no está junto a él |

## Proveedores de LLM
Están en `llm.proveedores`. Hay tres papeles: `analista_vision`, `revisor` y `modelador_codigo`. Cualquier servidor compatible con OpenAI es una entrada más:
```yaml
llm:
  proveedor: mi_servidor
  proveedores:
    mi_servidor:
      tipo: openai
      base_url: http://127.0.0.1:8080/v1
      clave_env: null
      modelos: {analista_vision: modelo-con-vision, revisor: modelo-con-vision, modelador_codigo: otro-modelo}
```
Probados de verdad: `lmstudio` y `ninguno`. `ollama`, `openai`, `claude`, `openrouter` y `gemini` están escritos, pero **nunca se han llamado**.
Con Ollama, la memoria no se gestiona sola: si no cabe junto a ComfyUI, descarga el modelo tú. Si el LLM falla, la escena sigue con reglas.

## Opciones de `Escena.cmd`
| Opción | Qué hace |
|---|---|
| (ninguna) | Procesa todo lo pendiente de `01_entrada` |
| `--escena NOMBRE` | Solo esa carpeta |
| `--llm NOMBRE` | Proveedor, o `ninguno` |
| `--revision pausas` | Para en maqueta, objetos y revisar |
| `--sin-texturas-foto` | Igual que `texturas_foto: false` para esta corrida |
| `--continuar` | Sigue tras una pausa o un corte |
| `--desde ETAPA` | Rehace desde `preparar`, `analizar`, `medir`, `maqueta`, `objetos`, `materiales`, `ensamblar`, `revisar` o `exportar` |
| `--blender auto\|mcp\|headless` | Dónde se monta |
| `--grafo` | Redibuja `docs/grafo.md` |

Salida de `scripts\escena.py`: 0 bien, 1 alguna escena falló, 2 no existe la carpeta, 3 ya hay otra en marcha, 130 cortada con Ctrl+C.

## Los demás programas
| Doble clic | Opciones |
|---|---|
| `Comprobar.cmd` | |
| `Descargar-Modelos.cmd` | `--comprobar`, `--carpeta RUTA`, `--conexiones N` |
| `Iniciar-API.cmd`, `Detener-API.cmd` | `--puerto N` |
| `scripts\py.cmd ARCHIVO` | Ejecuta un script con el entorno del proyecto; lo crea si no existe. `--solo-instalar` solo lo crea |
