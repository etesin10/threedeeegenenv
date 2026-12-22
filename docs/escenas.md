# Escenas3D: uso y arquitectura

## Uso

| Quiero… | Comando |
|---|---|
| Procesar todo lo pendiente | `Escena.cmd` |
| Una escena | `Escena.cmd --escena cocina_retro` |
| Sin ningún LLM | `Escena.cmd --escena X --llm ninguno` |
| Con otro proveedor | `Escena.cmd --escena X --llm openai` (o `claude`, `ollama`, `openrouter`, `gemini`) |
| Parar a revisar | `--revision pausas` (para en maqueta, objetos y revisión; sigue con `--continuar`) |
| Rehacer desde una etapa | `--desde objetos` |

### Entrada: `01_entrada\<nombre>\`
- `referencia.png`: la vista principal. Las demás imágenes se tratan como vistas extra y solo ayudan al LLM a listar objetos.
- Sin imágenes, un `.txt` con la descripción: FLUX.2 genera la foto y el flujo sigue igual.
  Sin LLM, el texto hace además de inventario: nombra cada mueble ("sillón", "mesita redonda", "lámpara de mesa") y búscalo en
  `scripts/catalogo.yaml`; lo que no nombras solo entra si se ve muy claro.
- Opcional: `notas.txt` (indicaciones), `objetos.json` (lista de objetos a mano, manda sobre todo lo demás) y
  `objetos\<tipo>.png` (referencia propia de un objeto).

### Salida: `salida\<nombre>\`
`escena.blend`, `escena.glb`, `escena.fbx`, `render_final.png`, `render_vs_referencia.png`, `render_vista2.png`, `maqueta_vs_referencia.png`,
`layout.json` (cm, ejes de Unreal), `importar_en_unreal.py`, `informe.json` (decisiones y tiempos) y
`objetos\<objeto>\` con `SM_<objeto>.fbx/.glb` y `texturas\`. `trabajo\` guarda los intermedios.

## Cómo funciona

| Etapa | Qué hace | ¿LLM? |
|---|---|---|
| preparar | Reúne la entrada; con solo texto genera la foto | opcional |
| analizar | Lista los tipos de objeto. Orden: `objetos.json`, LLM de visión, vocabulario de `scripts/catalogo.yaml` | opcional |
| medir | SAM 3 recorta cada objeto y MoGe-2 da distancias en metros. De ahí salen focal, suelo, paredes, cámara y la caja de cada objeto | no |
| maqueta | Cajas grises con la cámara igualada a la foto | no |
| objetos | Plantilla de Blender, textura sacada de la foto o TRELLIS.2. Los repetidos se instancian | opcional |
| materiales | Madera y suelo con el dibujo de la foto (FLUX.2); el resto, Poly Haven o color medido | no |
| ensamblar | Monta la escena y ajusta luz y color comparando con la foto | no |
| revisar | El LLM compara render y foto y puede girar, regenerar o quitar objetos (2 rondas como máximo) | opcional |
| exportar | Render final, `.blend`, `.glb`, `.fbx`, `layout.json` | no |

La geometría **nunca** depende del LLM: se mide. Por eso el modo `ninguno` da una escena del mismo tipo.
El dibujo del grafo está en [grafo.md](grafo.md).

### Ruta de cada objeto
- **plantilla**: muebles rectos y electrodomésticos (armario, mesa, cocina, nevera, campana…), a medida y en segundos.
- **plano / tela**: manteles, cuadros y cortinas, con la textura leída de la foto y la perspectiva corregida.
- **trellis**: lo orgánico o con forma propia. FLUX.2 limpia el recorte y TRELLIS.2 genera la malla.
- **codigo**: el LLM escribe un script de Blender. El script pasa una lista blanca antes de ejecutarse; si falla, se usa TRELLIS.2.
- Si falla todo, queda una caja con el color del objeto, para no bloquear la escena.

Los modelos generados se guardan en `library\objetos` y se reutilizan si la referencia y los ajustes no cambian.

### Exteriores
El flujo decide solo si la foto es un exterior: lo dice el LLM o, sin él, el cielo que encuentra SAM 3. Cambia lo siguiente:

| Parte | Cómo se hace |
|---|---|
| Terreno | Malla con asfalto, césped, tierra y acera donde los ve SAM 3, a su altura, con materiales de Poly Haven al color de la foto |
| Edificio principal | Fachadas medidas con MoGe-2: muros con huecos, ventanas con vidrio, portones y tejado. El revestimiento sale de la foto con FLUX.2 |
| Edificios lejanos | Un volumen sencillo con la foto de su fachada |
| Árboles, arbustos, rocas, señales | Modelos propios (`scripts/blender/naturaleza.py`), en segundos. Pocos modelos repetidos a distinto tamaño |
| Coches | Un modelo de TRELLIS.2 por tipo (turismo, SUV, pickup), en plata, y copias pintadas del color de cada coche |
| Agua, grava, tierra desnuda | Parte del terreno. El agua, la grava y la tierra desnuda (no un parterre) llevan la propia foto, proyectada desde la cámara. Con `texturas_foto: false`, el agua es una superficie lisa algo rugosa del color de la foto y la grava y la tierra usan texturas CC0 |
| Puentes | Medidos en la foto columna a columna: tablero, viga, barandilla con cables y pilas. De lado no se ve el ancho: se suponen 3,6 m |
| Montañas, bosque lejano | Una ficha a su distancia con la propia foto: fiel desde la cámara, plana desde cualquier otro sitio. Con `texturas_foto: false`, un relieve 3D sencillo con su cresta, en color de roca o de bosque |
| Objetos sueltos lejanos (a más de 45 m, o detrás de un puente) | También fichas con la foto; con `texturas_foto: false`, modelos 3D como los cercanos |
| Cielo y sol | HDRI CC0 de Poly Haven, con una luz de sol en la misma dirección. Si el cielo de la foto es gris y luminoso, un HDRI nublado y un sol suave y débil |

### Lugares reales: un nivel de juego (`ubicacion.json`)
Si la carpeta de la escena trae un `ubicacion.json`, la escena pasa a ser un nivel para un juego en vez de una copia de la foto:

```jsonc
{"lat": 51.17317, "lon": -115.57441,             // el lugar (para un puente: su centro)
 "rumbo_deg": 52.1, "rumbo_vista_deg": 14,       // opcional: dirección del puente y hacia dónde mira la foto, desde el norte
 "hito": {"lat": 51.229, "lon": -115.563, "x_frac": 0.825},   // opcional, lo mejor: una cumbre de la foto y dónde está a lo ancho (0..1)
 "extremos_puente": [[51.17292, -115.57492], [51.17342, -115.57390]], // opcional: los dos extremos del puente en el mapa
 "lado_m": 12000}                                // opcional: lado del cuadrado de terreno
```

| Parte | Cómo se hace |
|---|---|
| Suelo | Copernicus DEM GLO-30 de kilómetros alrededor (se baja una vez a `library\dem`), quitando la altura de las copas del bosque. Todo el detalle en 450 m, una rejilla gruesa más allá |
| Río | Contorno de OpenStreetMap (API oficial, guardado en `library\osm`): el cauce se excava 1,5 m en el modelo, con una superficie de agua `SM_agua` y un lecho de grava |
| Capas | Agua, grava, hierba, bosque y roca según altura, pendiente y el mapa, con texturas CC0 de Poly Haven repetibles por capa |
| Bosque | Coníferas instanciadas (pícea, abeto, pino) donde está la capa de bosque. En Unreal: instancias jerárquicas, un componente por especie y km², LOD automáticos |
| Puente | Con `extremos_puente`: recto entre los extremos del mapa, nivelado de lado a lado, arco simétrico, estribos sobre el suelo real y terraplenes. Un `puente.json` junto a la foto da las medidas publicadas (luz, flecha, canto de la viga, cartelas...) |
| Foto | Solo da el estilo. Ni fichas con la foto, ni suelo proyectado, ni fachadas en el nivel, el .blend, el GLB/FBX o Unreal |

La salida trae `terreno\` (`heightmap.png` de 16 bit, `capa_*.png`, `follaje.json`, `terreno.json`, `SOURCE.md` con los créditos) y
`objetos\terreno`, `objetos\agua`, `objetos\conifera_<especie>`. Para revisar el nivel desde otros ángulos:
`blender -b salida\<nombre>\escena.blend -P scripts\blender\vistas.py -- <carpeta de salida absoluta> 48` escribe `vistas\hoja_contactos.png`.

### Memoria
El LLM y ComfyUI no caben a la vez, así que el flujo los alterna. Al terminar vuelve a cargar en LM Studio lo que había.
No lances dos escenas a la vez.

## Proveedores
En `config.yaml`, `llm.proveedores`. Hay tres papeles: `analista_vision`, `revisor` y `modelador_codigo`.
Cualquier servidor compatible con OpenAI se añade con `base_url`, `clave_env` y los modelos.
Las claves van solo en variables de entorno (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`…).

Probado de verdad: `lmstudio` y `ninguno`. Los demás están escritos y con tests de cómo se construye la petición, **sin llamarlos**.

## Tiempos medidos (2026-12-18, EVO-X3 Ryzen AI Max+ 395)

Corridas enteras, sin intervención:

| Escena | LLM | Objetos | Total |
|---|---|---|---|
| Cocina, de la foto | LM Studio (`qwen3.8-27b`) | 26 | 28,4 min |
| Cocina, de la foto | ninguno | 27 | 32,5 min |
| Rincón de lectura, solo texto | ninguno | 6 | 31,7 min |
| Repetir desde `objetos` con los modelos ya en la biblioteca | ninguno | 27 | 4,3 min |

Por etapa, en la cocina con LM Studio: analizar 73 s, medir 49 s, maqueta 4 s, **objetos 1401 s**, materiales 49 s, ensamblar 80 s,
revisar 34 s, exportar 16 s.

Con los modelos de TRELLIS.2 ya en la biblioteca, desde `preparar` o `medir`:

| Escena | LLM | Objetos | Total |
|---|---|---|---|
| Exterior, edificio de madera | LM Studio | 144 | 11,2 min |
| Exterior, edificio de madera | ninguno | 144 | 9,6 min |
| Cocina | LM Studio | 26 | 7,1 min |
| Cocina, con un jarrón nuevo (3,8 min) | ninguno | 27 | 11,2 min |

La primera vez, los tres coches del exterior sumaron unos 20 min más (7,8 la pickup, unos 6 cada uno de los otros dos).

Casi todo el tiempo es TRELLIS.2: de 3 a 5 min por modelo distinto, 8-14 min un azucarero y 20 min un sillón (los objetos macizos tardan más).
Las instancias repetidas no cuentan: cuatro sillas cuestan lo mismo que una.
Aparte, volver a cargar `qwen3-coder-next` en LM Studio al terminar tarda entre 2 y 8 min. La escena ya está lista mientras tanto.

## Blender abierto (MCP) o sin interfaz

`blender.modo` en `config.yaml`, o `--blender` en la línea de comandos:

| Modo | Qué hace |
|---|---|
| `auto` (por defecto) | Si el addon MCP de Blender responde en 127.0.0.1:9876, la escena se arma en esa ventana. Si no, sin interfaz |
| `mcp` | Hoy se comporta igual que `auto`: si no puede usar la ventana, avisa y sigue sin interfaz |
| `headless` | Siempre sin interfaz; no mira el puerto |

Para verlo en directo: abre Blender, deja la escena de arranque y pulsa Connect en el panel del addon MCP. No hace falta ningún LLM:
`scripts/puente_mcp.py` habla directamente con el addon y le hace ejecutar los mismos scripts de `scripts/blender/`.

- **Tu trabajo no se toca.** Solo se usa la ventana si tiene la escena de arranque, está vacía o contiene una escena de Escenas3D sin
  cambios. Con un archivo tuyo, trabajo sin guardar o un render en marcha, la corrida sigue sin interfaz.
- Durante la corrida no edites esa escena: cada paso la vuelve a construir. Blender no responde mientras ejecuta un paso.
- Si la conexión falla a mitad de un paso, ese paso se repite sin interfaz y no se vuelve a intentar por MCP en esa corrida.
- El código que escribe un LLM (ruta `codigo`) se ejecuta siempre sin interfaz, para que no pueda colgar tu ventana.
- `informe.json` guarda en `blender` el modo, cuántos pasos fueron por cada camino y los avisos.
- Probado el 2026-12-18 con Blender 5.2.2: misma imagen por los dos caminos. Con la ventana es más lento: el paso final tardó 80 y 176 s,
  frente a 27 s sin interfaz (medidas sueltas, con TRELLIS ocupando la GPU).

## Unreal
1. Activa el plugin *Python Editor Script Plugin* y abre un nivel.
2. *Tools > Execute Python Script* y elige `salida\<nombre>\importar_en_unreal.py`.

Importa cada malla una vez en `/Game/Escenas/<nombre>`, coloca las instancias y crea la cámara. Repetirlo sustituye los actores anteriores.
En los exteriores añade sol y cielo, y en los interiores las lámparas encendidas; el resto de la luz la pones tú.

Con `ubicacion.json` el suelo entra como `SM_terreno` y el bosque como follaje. Para un Landscape de verdad: *Landscape mode > Import from File*
con `terreno\heightmap.png` y la posición y escala que imprime el script, capas de `terreno\capa_*.png`; llámalo `Landscape_<nombre>`
y vuelve a ejecutar el script, y `SM_terreno` se queda fuera.

## Limitaciones
- Una sola foto: lo que no se ve se inventa o queda vacío (detrás de la cámara, el otro lado de los muebles).
- Interiores: hace falta ver suelo y al menos una pared. Exteriores: suelo y algo de cielo; probado con una sola foto.
- En exteriores, los coches son 2 o 3 modelos repetidos con distinto color, no cada coche de la foto. Lo que está tras el edificio no existe.
- Los tamaños salen de una estimación: cuenta con un margen de algunos centímetros.
- El vidrio de TRELLIS.2 sale opaco. Los jarrones se rehacen en vidrio (sin LLM, si no tienen color propio se supone que son de vidrio); vasos, botellas y lunas de los coches siguen opacos.
- El vidrio transparente se ve en Blender y en el GLB. El FBX no guarda esa propiedad: en Unreal hay que asignar un material de vidrio.
- Las plantillas imitan el tipo de mueble, no cada detalle del original.
- Varias vistas no se fusionan en 3D.
- La lista de objetos del LLM cambia un poco de una vez a otra: en la última corrida se dejó el enchufe. Para fijarla, escribe `objetos.json`.
- Una lámpara da luz solo si en la foto se ve encendida (la pantalla es de lo más claro de la imagen).
- El paisaje de la ventana lo completa FLUX.2 a partir de lo poco que se ve: es verosímil, no exacto.

## Opciones sin hacer
- **Comfy Tatami** para materiales PBR: no se instaló. Espacio hay de sobra, pero exige una descarga grande que necesita tu permiso, y no se ha comprobado si funciona en ROCm.
- Fusionar varias vistas.
