# Usarlo solo con OpenCode y un modelo local

Sí: no hace falta Claude ni ninguna cuenta. El trabajo lo hace `scripts/escena.py`; el agente solo prepara la entrada, lo lanza y te cuenta el resultado.

## Preparación (una vez)
1. Instala el proyecto y pasa `Comprobar.cmd` ([instalacion.md](instalacion.md)).
2. Instala OpenCode: aplicación de escritorio o línea de comandos, desde https://opencode.ai/docs/.
3. En LM Studio, descarga un modelo que sepa usar herramientas (en el equipo de pruebas, `qwen/qwen3-coder-next`) y activa el servidor local.
   Dale contexto de sobra: 32.000 o más.
4. OpenCode encuentra LM Studio y Ollama por sí solo si están en su puerto habitual. Si no, ponlo en `~/.config/opencode/opencode.json`:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "lmstudio": {"settings": {"baseURL": "http://127.0.0.1:1234/v1"}}
  }
}
```

## Uso
Abre OpenCode **en la carpeta del proyecto** y elige tu modelo local. Lee `AGENTS.md` solo.

```text
/generar_escena C:\fotos\mi_sala.jpg
/generar_escena un rincón de lectura con un sillón verde, una lámpara de pie y una ventana grande
/ver_escena mi_sala
```
También puedes pedirlo con tus palabras: *"rehaz la cocina desde la etapa ensamblar"* o *"pon la silla 2 mirando a la mesa"*.

## Lo que debes saber
- **Mientras se genera una escena, no le escribas al agente.** El flujo saca de LM Studio el modelo de OpenCode para hacer sitio. Si le preguntas en ese
  rato, LM Studio intentará cargarlo otra vez y puede faltar memoria.
- Por eso `/generar_escena` abre la escena en **otra ventana** y termina. Allí ves el avance; cuando ponga que ha acabado, usa `/ver_escena`.
- Al terminar, el flujo vuelve a cargar el modelo que había. Tarda unos minutos.
- El modelo de OpenCode y los que usa el flujo son independientes: los segundos se eligen en `config.yaml`.
- Con un modelo que no ve imágenes, `/ver_escena` resume el informe, pero no juzga el render: ábrelo tú.

## Qué se ha probado
El 2026-12-19, con OpenCode 2.0.11 y `qwen/qwen3-coder-next` en LM Studio, sin Claude: con las instrucciones de `/generar_escena`, el modelo lanzó la
escena en su ventana y el flujo siguió solo. Se probó por línea de comandos (`opencode run`), que no entiende la barra `/`; el comando escrito
dentro de la aplicación no se ha probado. `/ver_escena` tampoco.

Un modelo local se equivoca más que uno grande. En una prueba anterior, sin esas instrucciones, cerró ComfyUI para liberar memoria; por eso
`.opencode/opencode.json` le prohíbe ahora cerrar procesos. Si algo se tuerce, `Escena.cmd` hace lo mismo sin agente.

Los comandos están en `.opencode/commands/`. Sin agente haces lo mismo con `Escena.cmd`.
