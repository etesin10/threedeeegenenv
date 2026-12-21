# Arquitectura

## Las etapas
`scripts/escena.py` es un grafo de LangGraph. Cada etapa deja su resultado en disco, así que se puede parar, retocar y seguir.

```mermaid
flowchart LR
    E["Foto o texto"] --> P["preparar"]
    P --> A["analizar"]
    A --> M["medir"]
    M --> Q["maqueta"]
    Q --> O["objetos"]
    O --> T["materiales"]
    T --> N["ensamblar"]
    N --> R{"revisar"}
    R -->|"hay algo que corregir (2 rondas como mucho)"| N
    R -->|"bien"| X["exportar"]
    X --> S[".blend, .glb, .fbx y Unreal"]
```

| Etapa | Usa | Deja en `salida/<nombre>/trabajo/` |
|---|---|---|
| preparar | FLUX.2 si solo hay texto | `referencia.png`, `entrada.json` |
| analizar | LLM, `objetos.json` o catálogo | `analisis.json` |
| medir | SAM 3.1, MoGe-2 | `mascaras/`, `puntos.npz`, `escena.json` |
| maqueta | Blender | `maqueta.png` |
| objetos | Blender, FLUX.2, TRELLIS.2 | `referencias/`; los modelos van a `salida/<nombre>/objetos/` |
| materiales | Poly Haven, FLUX.2 | Texturas en `objetos/arquitectura/` |
| ensamblar | Blender | `control.png`, `ids.png`, `luces.npz` |
| revisar | LLM o reglas | Correcciones en `escena.json` |
| exportar | Blender | La escena final, en `salida/<nombre>/` |

`trabajo/escena.json` es la pieza central: posición en metros, giro en radianes y medidas de cada objeto. Todo lo demás se construye a partir de él.

**Decisiones de fondo**
- La geometría se mide; nunca la inventa el LLM. Por eso funciona con `--llm ninguno`.
- Si algo falla hay plan B: plantilla, TRELLIS.2 y, en último caso, una caja con el color del objeto.
- El LLM y ComfyUI no están a la vez en memoria, y solo corre una escena a la vez (`logs/en_marcha.lock`).
- Los modelos generados se guardan en `library/objetos` y se reutilizan.

## La API
Es una capa por fuera: lanza `escena.py` por línea de comandos y lee lo que deja en disco. El flujo completo, con pausas y apagado, está en [api.md](api.md#flujo).

```mermaid
flowchart LR
    C["Tu programa"] <-->|"HTTP en 127.0.0.1"| A["api.py"]
    A <--> Q[("Cola SQLite: api_cola.py")]
    Q -->|"lanza y vigila: api_procesos.py"| P["escena.py"]
    P --> S["salida/nombre"]
    S --> A
```

## Archivos
| Archivo | Qué hace |
|---|---|
| `scripts/escena.py` | Línea de comandos, grafo y etapas |
| `scripts/comun.py` | Rutas, configuración, registro, llamada a Blender y cerrojo |
| `scripts/analisis.py`, `catalogo.yaml` | Qué objetos hay y cómo se trata cada tipo |
| `scripts/vision.py`, `geometria.py` | SAM 3.1 y MoGe-2; cámara, suelo, paredes y ajuste de pose |
| `scripts/disposicion.py` | Interiores: de máscaras a objetos con medidas |
| `scripts/exterior.py` | Exteriores: terreno, fachadas, plantas y coches |
| `scripts/objetos.py` | Referencias limpias, TRELLIS.2, biblioteca y modelos escritos por el LLM |
| `scripts/materiales.py`, `comparar.py` | Texturas y color; igualar la luz con la foto |
| `scripts/cerebro.py` | Proveedores de LLM y memoria de LM Studio |
| `scripts/comfy_client.py`, `workflows.py`, `checks.py` | Cliente de ComfyUI, sus grafos y controles de calidad |
| `scripts/puente_mcp.py` | Ejecuta los scripts en el Blender abierto |
| `scripts/api.py`, `api_cola.py`, `api_procesos.py` | API, cola y corte limpio |
| `scripts/descargar_modelos.py`, `comprobar_equipo.py` | Instalación |
| `scripts/unreal_importar.py` | Se copia a cada escena para importarla en Unreal |
| `scripts/blender/plantillas.py`, `naturaleza.py` | Muebles y plantas paramétricos |
| `scripts/blender/construir_objeto.py`, `limpiar_malla.py` | Construir una plantilla; limpiar lo que sale de TRELLIS.2 |
| `scripts/blender/montar_escena.py`, `exterior_bl.py` | Montaje, luces, render y exportación |
| `scripts/blender/pulir.py`, `tenir.py`, `pintar.py`, `util.py` | Cromo y vidrio, color, pintura de coches y utilidades |
| `tests/` | Pruebas sin GPU ni red: `scripts\py.cmd -m pytest -q` |

## Ampliar
- **Un mueble nuevo**: entrada en `scripts/catalogo.yaml` y, si es de formas rectas, una función en `scripts/blender/plantillas.py`.
- **Otro LLM**: una entrada en `config.yaml`, sin tocar código.
- **Otra etapa**: función en `escena.py`, en `ETAPAS` y en `construir_grafo`; actualiza también `ETAPAS` en `api_cola.py` (hay una prueba que lo vigila).
