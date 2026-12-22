# Models

## From ComfyUI (essential)
They are downloaded with `Download-Models.cmd`. To only see what is missing: `Download-Models.cmd --check`. Total: 23.8 GB.

They go inside your ComfyUI's `models` folder. The name can be changed in `config.yaml`, sections `models` and `vision`.

| File | Size | Stage | What for | Origin |
|---|---|---|---|---|
| `checkpoints/sam3.1_multiplex_fp16.safetensors` | 1.75 GB | measure | Cutting out each object from its name | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) |
| `geometry_estimation/moge_2_vitl_normal_fp16.safetensors` | 0.66 GB | measure | Distances in meters from a photo | [Comfy-Org/MoGe](https://huggingface.co/Comfy-Org/MoGe) |
| `diffusion_models/flux-2-klein-4b-fp8.safetensors` | 4.07 GB | prepare, objects, materials | Photo from a text, cleaning crops, textures | [black-forest-labs/FLUX.2-klein-4b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) |
| `text_encoders/qwen_3_4b.safetensors` | 8.04 GB | same | Text for FLUX.2 | [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) |
| `vae/flux2-vae.safetensors` | 0.34 GB | same | FLUX.2 image | [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) |
| `background_removal/birefnet.safetensors` | 0.44 GB | objects | Removing the background | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) |
| `diffusion_models/trellis_2_int8_convrot.safetensors` | 5.25 GB | objects | Image to textured 3D mesh | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| `vae/trellis_2_shape_vae_bf16.safetensors` | 1.10 GB | objects | TRELLIS.2 shape | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| `vae/trellis_2_texture_vae_bf16.safetensors` | 0.95 GB | objects | TRELLIS.2 texture | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| `clip_vision/dino_v3_L_naf_fp32.safetensors` | 1.22 GB | objects | Understanding the image for TRELLIS.2 | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) |

The download checks the SHA-256 of each file and warns if the original has changed.

## LLM (optional)
They are downloaded from LM Studio. The flow loads and unloads them by itself, and at the end leaves whatever was there.

| Model | Size | Role |
|---|---|---|
| `qwen/qwen3.8-27b` | 17.7 GB | `vision_analyst` (what is in the photo) and `reviewer` (compares the result) |
| `qwen/qwen3-coder-next` | 48.5 GB | `code_modeler` (writes the model of some unusual object) |
| `google/gemma-4-e4b` | 6.3 GB | Small alternative for the three roles. **Not tested in this project** |

To change them: `llm.providers.lmstudio.models` in `config.local.yaml`. The analyst and the reviewer need a model that sees images.

## Textures
Materials and sky from [Poly Haven](https://polyhaven.com) (CC0). They are downloaded when needed and saved in `library\materials`, with a
cap of 200 MB (`materials.total_limit_mb`). With `materials.polyhaven: false` the network is not used and plain colors are left.

## Licences
This is what each page says in December 2026. It is not legal advice: if you are going to sell something, read the originals.

| Model | Licence | Watch out for |
|---|---|---|
| FLUX.2 Klein 4B, with its encoder and VAE | Apache 2.0 | |
| TRELLIS.2, BiRefNet | MIT | |
| SAM 3.1 | SAM License (Meta's) | It has its own conditions |
| **MoGe-2** | **Contradictory**: MIT on the Comfy-Org copy, **CC BY-NC-SA 4.0 (non-commercial)** on [its authors' one](https://huggingface.co/Ruicheng/moge-2-vitl-normal) | Clear the licence with the authors before any commercial use |
| DINOv3 (inside Pixal3D) | MIT on the copy; Meta's original has its own licence | Check the original |
| LLM | Each model's own, on its LM Studio page | |

| Data | Licence | Watch out for |
|---|---|---|
| Copernicus DEM GLO-30 (terrain) | Free use with attribution | Keep the credit: "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA" |
| OpenStreetMap (river outlines, bridge ends) | [ODbL 1.0](https://www.openstreetmap.org/copyright) | Credit "(c) OpenStreetMap contributors". What is made from it (the river mask, the carved ground) is a derived database: if you publish it, it stays under ODbL. The raw downloads stay in `library\osm`, outside the repository |

Each scene with real terrain writes both credits to `output\<name>\terrain\SOURCE.md`; keep them with anything you publish.
