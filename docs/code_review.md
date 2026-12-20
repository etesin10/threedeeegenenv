# Revisión del código (2026-12-19)

Revisión del propio autor (Claude): lectura completa de `scripts/`, análisis con `ruff` (errores y código muerto) y pruebas nuevas para lo corregido.
No la ha hecho una segunda persona.

## Corregido
| Gravedad | Dónde | Qué pasaba | Ahora |
|---|---|---|---|
| Alta | Todo | Dependía de la carpeta Pipeline3D y de rutas de un PC concreto: en otro equipo no arrancaba | Autónomo. Lo propio de cada equipo va en `config.local.yaml` |
| Alta | `objetos.validar_codigo` | El código que escribe un LLM podía llamar a operadores de Blender que guardan o exportan archivos | De `bpy.ops` solo se admiten `mesh` y `object` |
| Media | `vision.segmentar` | Si ComfyUI se caía, parecía que la foto no tenía ningún objeto | Se distingue una etiqueta que falla de un servidor caído |
| Media | `escena.procesar` | Ctrl+C dejaba ComfyUI trabajando y LM Studio sin su modelo | Corta su trabajo, restaura el modelo y guarda el punto para `--continuar` |
| Media | `api.salud` | Decía que Blender estaba instalado aunque no se hubiera encontrado | Comprueba que el programa existe |
| Media | `comfy_client` | Leía los resultados de una carpeta fija de ComfyUI | Los descarga por HTTP |
| Media | `disposicion.construir` | Una planta y su maceta, si se detectaban aparte, salían como dos objetos apilados. Apareció al generar la escena de ejemplo | Se unen en uno |
| Baja | `disposicion._libre` | Una mesa descrita como "Round…", con mayúscula, salía cuadrada | No distingue mayúsculas |
| Media | `escena.py` | Con un LLM de 48 GB cargado, Python podía no arrancar por falta de RAM ("OpenBLAS error"), y ComfyUI conservaba memoria al acabar | Usa menos hilos y vacía ComfyUI antes de recargar el LLM |
| Media | `AGENTS.md`, `.opencode/` | En una prueba con OpenCode, el modelo local cerró ComfyUI para liberar memoria | Regla expresa en `AGENTS.md`, y `.opencode/opencode.json` bloquea `taskkill` y `Stop-Process` |
| Media | `disposicion._libre` | Una planta alta con la maceta medio tapada quedaba flotando | La altura se toma de su parte más baja |
| Media | `disposicion._repartir` | Los libros de una estantería salían también como 22 objetos sueltos que atravesaban las baldas | La estantería ya trae los suyos |
| Baja | `cerebro.GestorLMStudio` | Si LM Studio estaba vacío al empezar, dejaba su modelo ocupando memoria | Lo descarga al acabar |
| Baja | `escena.procesar` | Al retomar una escena, el informe conservaba el error anterior | Se borra |
| Baja | `escena` | Tres esperas de FLUX.2 no hacían caso a `config.yaml` | Usan `timeout_referencia_s` |
| Baja | `exterior_bl._fondo` | División entre cero posible con un edificio lejano sin altura | Protegida |
| Baja | `scripts/py.cmd` | Fallaba si el lanzador `py` existía, pero sin Python 3.12 | Prueba otros Python 3 |
| Baja | `blender/pulir.py`, `tenir.py`, `pintar.py` | El mismo código repetido en los tres | Está una vez, en `util.py` |
| Baja | Varios | Importaciones y variables sin usar; un nombre que tapaba a un módulo | Limpio |

## Comprobado y sin problemas
- **Claves**: ninguna en el código ni en el historial de git. Se leen solo de variables de entorno.
- **API**: solo escucha en 127.0.0.1, rechaza peticiones de páginas web ajenas, no deja salir de la carpeta de la escena y exige permiso expreso para los
  proveedores de pago.
- **Datos tuyos**: nunca se sobrescribe una escena al crearla por la API, y no se toca un Blender con trabajo sin guardar.

## Pendiente, por decisión
| Qué | Por qué se queda |
|---|---|
| La nota del revisor LLM es orientativa | Dio 8/10 a un render con la planta flotando. Mira siempre `render_vs_referencia.png` |
| La validación del código del LLM es un filtro, no una caja de seguridad | Corre en un Blender aparte, sin ventana y con límite de tiempo, pero con tus permisos. No uses LLM de los que no te fíes |
| La API no tiene clave | Es local. Cualquier programa de tu PC puede usarla; no la abras a la red |
| `escena.py`, `exterior.py` y `montar_escena.py` son largos | Partirlos ahora cambiaría mucho código ya probado sin mejorar el resultado |
| Los mapas de identidad admiten 4095 piezas por escena | La mayor probada tiene 144 objetos |
| Versiones sin fijar en `requirements.txt` | Solo mínimas. La instalación desde cero funcionó el 2026-12-19 |
| Docstrings de las pruebas | El nombre de cada prueba ya dice qué comprueba |

## Pruebas
`scripts\py.cmd -m pytest -q`: 148 pruebas en unos 20 segundos, sin GPU ni red.
