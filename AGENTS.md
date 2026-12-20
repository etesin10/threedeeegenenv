# Escenas3D: instrucciones para agentes (Claude Code, Codex, OpenCode, etc.)

Convierte **una foto (o un texto) de un escenario** en una **escena 3D con objetos separados** a escala real, lista para Unreal.
Responde al usuario en español.

## Cómo ejecutarlo (no reimplementes el flujo: usa el script)
Para una escena nueva, **primero** crea `01_entrada/<nombre>/` y copia ahí la foto como `referencia.jpg` (o `.png`), o escribe `descripcion.txt`.
Sin esa carpeta el script termina al momento. Tras lanzarlo, comprueba que existe `logs/escena_<nombre>_*.log` antes de decir que está en marcha.
```
.venv/Scripts/python.exe -u scripts/escena.py --escena cocina_retro                  # una escena
.venv/Scripts/python.exe -u scripts/escena.py                                        # todo lo pendiente en 01_entrada
.venv/Scripts/python.exe -u scripts/escena.py --escena X --llm ninguno               # sin LLM
.venv/Scripts/python.exe -u scripts/escena.py --escena X --revision pausas           # para en maqueta, objetos y revisar
.venv/Scripts/python.exe -u scripts/escena.py --escena X --continuar                 # tras una pausa o un corte
.venv/Scripts/python.exe -u scripts/escena.py --escena X --desde ensamblar           # rehacer desde una etapa
.venv/Scripts/python.exe -m pytest -q                                                # tests (segundos, sin GPU)
```
Tarda decenas de minutos: ejecútalo en segundo plano y mira `logs/escena_<nombre>_<fecha>.log`.
Códigos de salida: 0 bien, 1 alguna escena falló, 2 no existe la escena, 3 ya hay otra en marcha.
Si falla por el entorno: `.venv/Scripts/python.exe scripts/comprobar_equipo.py` dice qué falta. Guías en `docs/` (índice en `README.md`).

**Si tu modelo corre en LM Studio** (OpenCode con modelo local): el flujo lo descarga mientras trabaja. Lanza la escena en otra ventana
(`powershell -NoProfile -Command "Start-Process .\Escena.cmd -ArgumentList '--escena X'"`), termina tu turno y no consultes el avance hasta que el usuario lo pida.

`--blender auto|mcp|headless`: con `auto` (por defecto) la escena se arma en el Blender abierto del usuario si el addon MCP responde en
127.0.0.1:9876 y no hay trabajo suyo; si no, sin interfaz. No lo hagas tú con herramientas MCP: lo hace el script. El MCP queda para
retoques al terminar ("mueve la nevera"). Mira `blender` en `informe.json` para saber qué camino se usó.

## API local (opcional)
`Iniciar-API.cmd` abre http://127.0.0.1:8765 (contrato en `/docs`, guía en `docs/api.md`). Envuelve `scripts/escena.py` por línea de comandos:
`POST /escenas` encola, `GET /escenas/{id}` da el estado y `GET /escenas/{id}/resultado` lista los archivos. Un trabajo a la vez.
Si cambias las etapas, las opciones de `escena.py` o los campos de `informe.json`, revisa `scripts/api_cola.py`.

## Carpetas
- `01_entrada/<nombre>/`: `referencia.png` (manda) y más vistas opcionales, **o** solo un `.txt`. Opcional: `notas.txt` (estilo, escala),
  `objetos.json` (lista a mano, sustituye al LLM), `objetos/<objeto>.png` (foto propia de un objeto).
- `salida/<nombre>/`: `escena.blend`, `escena.glb`, `escena.fbx`, `objetos/<obj>/SM_<obj>.*`, `layout.json`, `importar_en_unreal.py`,
  `render_vs_referencia.png`, `render_vista2.png`, `informe.json`. `trabajo/` guarda el estado intermedio.
- `library/`: modelos TRELLIS y materiales CC0 reutilizables entre escenas.

## Etapas (`scripts/escena.py`, LangGraph)
preparar → analizar → medir → maqueta → objetos → materiales → ensamblar → revisar → (ensamblar | exportar)

## Cómo tomar el control a mano
1. `--revision pausas`, mira `salida/<nombre>/maqueta_vs_referencia.png`.
2. Edita `salida/<nombre>/trabajo/escena.json` (`pos` en metros, `giro` en radianes, `medidas`, `escala`) o `analisis.json`.
3. Sigue con `--continuar`, o `--desde <etapa>` para rehacer solo esa parte.

## Proveedores de IA
`config.yaml → llm.proveedores`. Cualquier servidor compatible con OpenAI es una entrada más (`tipo: openai`, `base_url`, `clave_env`).
Roles: `analista_vision`, `modelador_codigo`, `revisor`. Un fallo del LLM nunca detiene el flujo.

## Reglas
- **No cierres procesos ni programas que no hayas abierto tú** (ComfyUI, LM Studio, Blender, python): pueden ser del usuario. Si falta memoria o
  algo no responde, dilo y para; no lo arregles a la fuerza.
- Si el script falla dos veces con el mismo error, no sigas probando: enseña el error al usuario.
- Nunca escribas claves en archivos: solo variables de entorno (`clave_env`).
- **No uses proveedores de pago** (openai, claude, openrouter, gemini) salvo que el usuario lo pida.
- No pongas rutas de un equipo concreto en el código ni en `config.yaml`: van en `config.local.yaml`, que git ignora.
- Todo módulo, clase y función lleva su docstring en español (lo vigila una prueba).
- No borres nada de `salida/` ni de `library/` sin preguntar.
- ComfyUI y LM Studio no caben a la vez en memoria: el flujo los alterna. No cargues modelos mientras corre.
- Para añadir un tipo de objeto: una entrada en `scripts/catalogo.yaml` y, si es de superficie dura, una función en `scripts/blender/plantillas.py`.
