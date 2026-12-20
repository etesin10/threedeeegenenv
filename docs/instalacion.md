# Instalación en un equipo nuevo

De cero a una escena generada. Nada depende de rutas fijas: puedes clonar el proyecto donde quieras.

## 1. ¿Sirve mi equipo?

**Solo está probado en uno**: Windows 11, Ryzen AI Max+ 395 con Radeon 8060S, 128 GB de memoria compartida (108 GB para la GPU) y ROCm.
Lo demás de esta tabla es una estimación por el tamaño de los modelos, no una prueba.

| | Mínimo estimado | Recomendado |
|---|---|---|
| Memoria de la GPU | 16 GB, con los ajustes de [poca memoria](#poca-memoria) y sin LLM | 24 GB o más. Para el LLM de 27B, unos 24 GB libres |
| Memoria RAM | 32 GB | 64 GB |
| Disco | 40 GB libres | 100 GB (SSD) si añades modelos de LM Studio |

- **NVIDIA (CUDA)**: debería ser el caso más fácil, porque ComfyUI y Blender la admiten de serie. Sin probar.
- **AMD**: hace falta ComfyUI con ROCm. En el equipo de pruebas se abre con `--disable-dynamic-vram --highvram`, porque tiene memoria de sobra.
  **No copies esas opciones** en una gráfica de 24 GB o menos.
- **Linux y macOS**: los `.cmd` no valen. El código está en Python y contempla Linux, pero nadie lo ha ejecutado ahí.

## 2. Programas

| Programa | Versión probada | Para qué |
|---|---|---|
| [Python](https://www.python.org/downloads/) | 3.12.10 (vale 3.11 o posterior) | El flujo |
| [Git](https://git-scm.com/downloads) | cualquiera | Descargar el proyecto |
| [ComfyUI](https://docs.comfy.org/installation/system_requirements) | 0.43.2 | Modelos de imagen y 3D. Comfy Desktop, o la versión [portable](https://docs.comfy.org/installation/comfyui_portable_windows) |
| [Blender](https://www.blender.org/download/) | 5.2.2 | Montar, renderizar y exportar |
| [LM Studio](https://lmstudio.ai) (opcional) | — | LLM local. [Ollama](https://ollama.com) también está previsto, pero sin probar |
| [Addon Blender MCP](https://github.com/ahujasid/blender-mcp) (opcional) | — | Ver cómo se monta la escena en tu Blender abierto |
| Unreal Engine (opcional) | 5.8 | Destino final |
| [OpenCode](https://opencode.ai/docs/) (opcional) | — | Pedir escenas hablando |

Al instalar Python marca *Add python.exe to PATH*. ComfyUI no necesita nodos extra: los que se usan vienen con él, así que basta con que esté actualizado.

## 3. Pasos

**1. Clona el proyecto** en una carpeta donde puedas escribir:
```powershell
git clone https://github.com/etesin10/threedeeegenenv.git
```

**2. Abre ComfyUI** y comprueba que responde en http://127.0.0.1:8188. Si el tuyo usa otro puerto (Comfy Desktop suele hacerlo), apúntalo en el paso 4.

**3. Descarga los modelos** (unos 24 GB, sin cuenta): doble clic en `Descargar-Modelos.cmd`. La primera vez crea además el entorno `.venv`.
Si se corta, vuelve a abrirlo y sigue donde iba. Al acabar, **reinicia ComfyUI** para que los vea.

**4. Ajusta lo que sea distinto en tu equipo** (puedes saltártelo si todo está en su sitio habitual). Copia `config.local.ejemplo.yaml` como `config.local.yaml`:
```yaml
comfyui:
  url: http://127.0.0.1:8000
blender:
  exe: D:/Programas/Blender/blender.exe
llm:
  proveedor: ninguno
```
Git no sube ese archivo. Qué más se puede poner: [configuracion.md](configuracion.md).

**5. Elige el cerebro (LLM)**
| Opción | Qué hacer |
|---|---|
| Ninguno | `proveedor: ninguno`. Nada que instalar. Reconoce los objetos del catálogo |
| LM Studio (recomendado) | Descarga `qwen/qwen3.8-27b` (17,7 GB, ve imágenes), activa el servidor local (puerto 1234) y deja `proveedor: lmstudio` |
| Otro | Ollama, OpenAI, Claude… ver [configuracion.md](configuracion.md#proveedores-de-llm). Los de pago no están probados |

El papel `modelador_codigo` apunta a `qwen/qwen3-coder-next` (48,5 GB). Si no te cabe, pon ahí el mismo modelo de 27B: solo se usa con objetos raros.

**6. Comprueba**: doble clic en `Comprobar.cmd`. Tiene que acabar en *Listo para generar escenas*; si no, cada línea `FALTA` dice qué hacer.

**7. Genera la escena de ejemplo**. Copia la carpeta `ejemplos\rincon` dentro de `01_entrada` y ejecuta:
```powershell
.\Escena.cmd --escena rincon
```
Son un sillón, una mesita, una lámpara, plantas y una estantería. En el equipo de pruebas, desde cero, tardó 86 minutos: el sillón y la maceta llevaron 23 cada uno. La segunda vez es mucho más rápida, porque reutiliza los modelos.
El resultado queda en `salida\rincon\`; mira primero `render_vs_referencia.png`.

**8. Opcional**
- **API**: `Iniciar-API.cmd` y http://127.0.0.1:8765/docs. Se apaga con `Detener-API.cmd`. [api.md](api.md)
- **OpenCode**: [opencode.md](opencode.md)
- **Blender en directo**: instala el addon, pulsa *Connect* en su panel (puerto 9876) y deja la escena de arranque abierta. Sin él, todo va sin ventana.
- **Unreal**: activa el plugin *Python Editor Script Plugin*.

## Poca memoria
El flujo nunca carga a la vez el LLM y ComfyUI. Si aun así no cabe, añade a `config.local.yaml` (sin probar en equipos pequeños):
```yaml
llm: {proveedor: ninguno}
objetos: {max_objetos: 8, textura: 1024}
mid_poly: {remesh_resolucion: 512}
render: {motor: BLENDER_EEVEE, muestras: 64}
```
Deja ComfyUI con su gestión de memoria normal, sin `--highvram`.

## Problemas frecuentes
| Síntoma | Solución |
|---|---|
| `ComfyUI no responde en ...` | Ábrelo antes, o pon `comfyui.comando_arranque`. Si usa otro puerto, cambia `comfyui.url` |
| `FALTA Nodos de ComfyUI` | Actualiza ComfyUI: hacen falta los nodos de SAM 3, MoGe, FLUX.2 y TRELLIS.2 |
| `FALTA Modelos` tras descargarlos | Están en otra carpeta: usa `Descargar-Modelos.cmd --carpeta RUTA\models` con la de tu ComfyUI |
| `ComfyUI se cayó durante el trabajo` | Suele ser falta de memoria: cierra otros programas y mira [poca memoria](#poca-memoria) |
| `no encuentro Blender` | Pon `blender.exe` en `config.local.yaml` |
| LM Studio no responde | Activa su servidor local. Mientras tanto, `--llm ninguno` |
| El LLM falla al cargar | Baja `llm.proveedores.lmstudio.contexto` o usa un modelo más pequeño |
| `Ya hay otra escena en marcha` | Solo se hace una a la vez. Espera: al final también recarga el modelo de LM Studio |
| El puerto 8765 está en uso | `Iniciar-API.cmd --puerto 8770` |
| Se cortó a medias | `Escena.cmd --escena X --continuar` |
| Otra cosa | Mira `logs\escena_<nombre>_<fecha>.log` y los demás archivos de `logs\` |
