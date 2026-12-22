# Modelos

## De ComfyUI (imprescindibles)
Se descargan con `Descargar-Modelos.cmd`. Para ver solo qué falta: `Descargar-Modelos.cmd --comprobar`. Total: 23,8 GB.

Van dentro de la carpeta `models` de tu ComfyUI. El nombre se puede cambiar en `config.yaml`, apartados `modelos` y `vision`.

| Archivo | Tamaño | Etapa | Para qué | Origen |
|---|---|---|---|---|
| `checkpoints/sam3.1_multiplex_fp16.safetensors` | 1,75 GB | medir | Recortar cada objeto a partir de su nombre | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) |
| `geometry_estimation/moge_2_vitl_normal_fp16.safetensors` | 0,66 GB | medir | Distancias en metros a partir de una foto | [Comfy-Org/MoGe](https://huggingface.co/Comfy-Org/MoGe) |
| `diffusion_models/flux-2-klein-4b-fp8.safetensors` | 4,07 GB | preparar, objetos, materiales | Foto desde un texto, limpiar recortes, texturas | [black-forest-labs/FLUX.2-klein-4b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) |
| `text_encoders/qwen_3_4b.safetensors` | 8,04 GB | ídem | Texto para FLUX.2 | [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) |
| `vae/flux2-vae.safetensors` | 0,34 GB | ídem | Imagen de FLUX.2 | [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) |
| `background_removal/birefnet.safetensors` | 0,44 GB | objetos | Quitar el fondo | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) |
| `diffusion_models/trellis_2_int8_convrot.safetensors` | 5,25 GB | objetos | Imagen a malla 3D con textura | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| `vae/trellis_2_shape_vae_bf16.safetensors` | 1,10 GB | objetos | Forma de TRELLIS.2 | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| `vae/trellis_2_texture_vae_bf16.safetensors` | 0,95 GB | objetos | Textura de TRELLIS.2 | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| `clip_vision/dino_v3_L_naf_fp32.safetensors` | 1,22 GB | objetos | Entender la imagen para TRELLIS.2 | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) |

La descarga comprueba el SHA-256 de cada archivo y avisa si el original ha cambiado.

## LLM (opcionales)
Se descargan desde LM Studio. El flujo los carga y los descarga solo, y al acabar deja el que hubiera.

| Modelo | Tamaño | Papel |
|---|---|---|
| `qwen/qwen3.8-27b` | 17,7 GB | `analista_vision` (qué hay en la foto) y `revisor` (compara el resultado) |
| `qwen/qwen3-coder-next` | 48,5 GB | `modelador_codigo` (escribe el modelo de algún objeto raro) |
| `google/gemma-4-e4b` | 6,3 GB | Alternativa pequeña para los tres papeles. **Sin probar en este proyecto** |

Para cambiarlos: `llm.proveedores.lmstudio.modelos` en `config.local.yaml`. El analista y el revisor necesitan un modelo que vea imágenes.

## Texturas
Materiales y cielo de [Poly Haven](https://polyhaven.com) (CC0). Se bajan solos cuando hacen falta y se guardan en `library\materiales`, con un
tope de 200 MB (`materiales.limite_total_mb`). Con `materiales.polyhaven: false` no se usa la red y quedan colores lisos.

## Licencias
Es lo que dice cada página en diciembre de 2026. No es asesoramiento legal: si vas a vender algo, lee las originales.

| Modelo | Licencia | Ojo con |
|---|---|---|
| FLUX.2 Klein 4B, con su codificador y su VAE | Apache 2.0 | |
| TRELLIS.2, BiRefNet | MIT | |
| SAM 3.1 | SAM License (de Meta) | Tiene condiciones propias |
| **MoGe-2** | **Se contradice**: MIT en la copia de Comfy-Org, **CC BY-NC-SA 4.0 (no comercial)** en la [de sus autores](https://huggingface.co/Ruicheng/moge-2-vitl-normal) | Aclara la licencia con los autores antes de un uso comercial |
| DINOv3 (dentro de Pixal3D) | MIT en la copia; el original de Meta tiene licencia propia | Revisa la original |
| LLM | La de cada modelo, en su página de LM Studio | |

| Datos | Licencia | Ojo con |
|---|---|---|
| Copernicus DEM GLO-30 (terreno) | Uso libre con atribución | Conserva el crédito: "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA" |
| OpenStreetMap (contornos de ríos, extremos del puente) | [ODbL 1.0](https://www.openstreetmap.org/copyright) | Crédito "(c) colaboradores de OpenStreetMap". Lo que se hace con ellos (la máscara del río, el suelo excavado) es una base de datos derivada: si la publicas, sigue bajo ODbL. Las descargas en bruto se quedan en `library\osm`, fuera del repositorio |

Cada escena con terreno real escribe los dos créditos en `salida\<nombre>\terreno\SOURCE.md`; consérvalos con lo que publiques.
