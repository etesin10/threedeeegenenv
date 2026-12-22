# API local

Una capa por fuera del pipeline: recibe la foto o el texto, encola y llama a `scripts/escena.py`. No cambia ninguna etapa, y
`Escena.cmd` sigue funcionando igual.

## Arrancar
Doble clic en `Iniciar-API.cmd`. Contrato y formulario de prueba: http://127.0.0.1:8765/docs

Otro puerto: `Iniciar-API.cmd --puerto 8770`, o la variable `ESCENAS3D_API_PUERTO`. Solo escucha en 127.0.0.1: no se llega desde otros equipos.
No tiene clave, así que cualquier programa de este PC puede usarla.

## Apagar
Tres formas, todas equivalentes: **Ctrl+C** en la ventana de la API (si Windows pregunta por el archivo por lotes, responde S), **cerrar esa ventana**,
o doble clic en **`Detener-API.cmd`** (desde un programa, `POST /apagar`). En otro puerto: `Detener-API.cmd --puerto 8770`.

Si hay una escena en marcha:
- Se corta entera: el pipeline, el Blender sin interfaz y su trabajo en ComfyUI. ComfyUI y tu Blender siguen abiertos.
- Queda como `interrumpido` y **no vuelve a empezar sola**. `POST /escenas/{id}/reintentar` la sigue desde su última etapa completa.
- Un proceso oculto devuelve a LM Studio el modelo que tenía. Tarda de 1 a 4 minutos más; su registro es `logs/api/limpieza.log`.
- Lo que estaba en cola se conserva y continúa al abrir la API de nuevo.

Si la API muere de golpe (Administrador de tareas), Windows corta también la escena; el resto de la limpieza se hace al volver a abrirla.

## Flujo
```mermaid
flowchart TD
    A["Tu programa"] -->|"POST /escenas: foto o texto"| B{"¿Cumple el contrato?"}
    B -->|"no"| C["413, 422 o 409 con el motivo"]
    B -->|"sí"| D["Guarda la entrada en 01_entrada/nombre"]
    D --> E[("Cola en logs/api/cola.db")]
    E -->|"202 con el id"| A
    E --> F{"¿Hay otra escena en marcha?"}
    F -->|"sí: espera"| F
    F -->|"no"| G["Lanza scripts/escena.py"]
    G --> H["preparar, analizar, medir, maqueta, objetos, materiales, ensamblar, revisar, exportar"]
    H -->|"pausa (revision=pausas)"| P["pausado"]
    P -->|"POST /escenas/id/continuar"| E
    H -->|"falla"| X["error, con su motivo"]
    H -->|"se apaga la API"| K["interrumpido"]
    X -->|"POST /escenas/id/reintentar"| E
    K -->|"POST /escenas/id/reintentar"| E
    H -->|"acaba"| S["terminado: salida/nombre"]
    A -.->|"GET /escenas/id, cada 10 s"| I["Estado, etapa y tiempos"]
    S --> R["GET /escenas/id/resultado"]
    R -->|"lista y descarga"| A
```

## Llamadas
| Llamada | Qué hace |
|---|---|
| `POST /escenas` | Envía fotos o texto. Devuelve 202 con el `id` |
| `GET /escenas` | Últimos trabajos |
| `GET /escenas/{id}` | Estado, etapa, tiempos, nota y errores |
| `DELETE /escenas/{id}` | Cancela un trabajo que sigue en cola. Uno ya empezado no se corta |
| `POST /escenas/{id}/continuar` | Sigue tras una pausa |
| `POST /escenas/{id}/reintentar` | Sigue un trabajo interrumpido o con error |
| `GET /escenas/{id}/registro` | Registro completo del pipeline |
| `GET /escenas/{id}/resultado` | Lista de archivos, con tamaño y enlace |
| `GET /escenas/{id}/resultado/{ruta}` | Descarga un archivo |
| `GET /salud` | ComfyUI, LM Studio, Blender, cola y disco |
| `POST /apagar` | Apaga la API |

### Campos de `POST /escenas` (formulario multipart)
| Campo | Valor |
|---|---|
| `fotos` | De 1 a 8 fotos del mismo lugar (PNG, JPG o WEBP, hasta 30 MB cada una). Manda la primera |
| `texto` | Descripción del lugar, **en vez de** fotos |
| `nombre` | Opcional. Se limpia: `Cocina Retró` pasa a `cocina_retro`. Si ya existe, responde 409: nunca pisa una escena |
| `notas` | Opcional. Estilo o escala, para el LLM |
| `llm` | `lmstudio`, `ninguno` u otro de `config.yaml`. Por defecto, el de `config.yaml` |
| `permitir_pago` | `true` para usar openai, claude, openrouter o gemini. Sin él, se rechazan |
| `revision` | `nunca` (por defecto) o `pausas` |
| `blender` | `auto` (por defecto), `mcp` o `headless` |
| `texturas_foto` | `true` (por defecto): el agua, la grava, la tierra y las montañas, bosques y objetos lejanos salen de los píxeles de la propia foto; fieles desde su cámara, planos desde otros ángulos. `false`: materiales CC0 con los colores medidos y relieve 3D sencillo. `informe.json` guarda cuál se usó |

### Estados
`en_cola` → `ejecutando` → `terminado`, `error` o `pausado`. Un trabajo en cola puede acabar en `cancelado`,
y uno en marcha, en `interrumpido` si se apaga la API.

## Ejemplos
curl, en PowerShell:
```powershell
curl.exe -F "fotos=@C:\fotos\sala.jpg" -F "nombre=sala" -F "llm=lmstudio" http://127.0.0.1:8765/escenas
curl.exe http://127.0.0.1:8765/escenas/ID
curl.exe -o escena.blend http://127.0.0.1:8765/escenas/ID/resultado/escena.blend
```

Python:
```python
import time, requests
API = "http://127.0.0.1:8765"

with open("sala.jpg", "rb") as f:
    r = requests.post(f"{API}/escenas", files={"fotos": f}, data={"nombre": "sala", "llm": "lmstudio"})
if not r.ok:
    raise SystemExit(r.json()["detail"])
t = r.json()
while t["estado"] in ("en_cola", "ejecutando"):
    time.sleep(10)
    t = requests.get(f"{API}/escenas/{t['id']}").json()
    print(t["estado"], t["etapa"])
if t["estado"] != "terminado":
    raise SystemExit(t["error"] or t["motivo"])
for a in requests.get(API + t["enlaces"]["resultado"]).json()["archivos"]:
    print(a["ruta"], a["bytes"])
open("escena.glb", "wb").write(requests.get(f"{API}/escenas/{t['id']}/resultado/escena.glb").content)
```

## Cómo se comporta
- **De uno en uno.** Cada escena usa casi toda la memoria. La cola también espera a las escenas lanzadas con `Escena.cmd`.
- Entre una y otra pasan de 2 a 4 minutos más: LM Studio recarga su modelo después de que el trabajo ya figure como `terminado`.
- `importar_en_unreal.py` usa rutas de este PC: ejecútalo con los archivos en `salida/<nombre>`, no con los descargados.
- La API no borra escenas. Al cancelar, solo retira de `01_entrada` los archivos que ella misma puso.
- Una página web abierta en el navegador no puede enviar trabajos, salvo que se sirva desde este PC.

Código: `scripts/api.py` (contrato y llamadas) y `scripts/api_cola.py` (cola y ejecución) y
`scripts/api_procesos.py` (corte y limpieza). Pruebas: `tests/test_api.py`.
