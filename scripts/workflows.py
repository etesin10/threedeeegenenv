"""Workflows de ComfyUI en formato API, construidos en codigo.

Cada funcion devuelve un dict listo para POST /prompt. Los nombres de modelos
salen de config.yaml para poder cambiarlos sin tocar codigo.
"""
from __future__ import annotations


class G:
    """Pequeno constructor de grafos API: g.add('KSampler', seed=1, ...) -> id."""

    def __init__(self):
        """Grafo vacio."""
        self.nodes: dict[str, dict] = {}
        self._n = 0

    def add(self, cls: str, **inputs) -> str:
        """Anade un nodo y devuelve su identificador."""
        self._n += 1
        nid = str(self._n)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    @staticmethod
    def o(nid: str, idx: int = 0):
        """Referencia a la salida `idx` de un nodo, para conectarla a otro."""
        return [nid, idx]


# ---------------------------------------------------------------- imagenes

def flux_reference(cfg: dict, prompt: str, seed: int, prefix: str,
                   input_image: str | None = None) -> dict:
    """FLUX.2 Klein: texto->imagen, o imagen->imagen pulida (ReferenceLatent)."""
    m = cfg["modelos"]
    size = cfg["referencia"]["resolucion"]
    steps = cfg["referencia"]["pasos"]
    g = G()
    unet = g.add("UNETLoader", unet_name=m["flux_unet"], weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name=m["flux_text_encoder"], type="flux2", device="default")
    vae = g.add("VAELoader", vae_name=m["flux_vae"])
    cond = g.add("CLIPTextEncode", text=prompt, clip=G.o(clip))
    if input_image:
        img = g.add("LoadImage", image=input_image)
        lat = g.add("VAEEncode", pixels=G.o(img), vae=G.o(vae))
        cond = g.add("ReferenceLatent", conditioning=G.o(cond), latent=G.o(lat))
    guider = g.add("BasicGuider", model=G.o(unet), conditioning=G.o(cond))
    noise = g.add("RandomNoise", noise_seed=seed)
    sampler = g.add("KSamplerSelect", sampler_name="euler")
    sigmas = g.add("Flux2Scheduler", steps=steps, width=size, height=size)
    empty = g.add("EmptyFlux2LatentImage", width=size, height=size, batch_size=1)
    out = g.add("SamplerCustomAdvanced", noise=G.o(noise), guider=G.o(guider),
                sampler=G.o(sampler), sigmas=G.o(sigmas), latent_image=G.o(empty))
    dec = g.add("VAEDecode", samples=G.o(out), vae=G.o(vae))
    g.add("SaveImage", images=G.o(dec), filename_prefix=prefix)
    return g.nodes


# ---------------------------------------------------------------- TRELLIS.2
def _bg_removed(g: G, cfg: dict, image_name: str) -> str:
    """Nodos que quitan el fondo de la imagen y la centran en un cuadrado negro."""
    img = g.add("LoadImage", image=image_name)
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name=cfg["modelos"]["birefnet"])
    mask = g.add("RemoveBackground", bg_removal_model=G.o(bgm), image=G.o(img))
    return g.add("ImageCropToMask", images=G.o(img), masks=G.o(mask), width=1024, height=1024,
                 pad_factor=1.1, grow_mask=0, background="#000000")


def _mesh_post(g: G, cfg: dict, raw_mesh_node: str) -> tuple[str, str]:
    """Remesh + decimate a mid-poly + normales + UVs. Devuelve los nodos (malla densa, malla mid-poly con UVs)."""
    mp = cfg["mid_poly"]
    info = g.add("GetMeshInfo", mesh=G.o(raw_mesh_node))
    # Las entradas "dynamic combo" van planas con punto: sign_mode + sign_mode.fill ...
    # Ajustes "hard-surface" (comparados en la malla del tambor): QEF recupera aristas vivas,
    # solo 2 pasadas de suavizado (20 lo volvia plastilina) y se re-proyecta a la superficie original.
    remesh = g.add("RemeshMesh", mesh=G.o(info), resolution=mp["remesh_resolucion"],
                   **{"sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": True},
                   band=1.0, project_back=mp.get("reproyectar", 0.5), fix_poles=False,
                   smooth_iters=mp.get("suavizado_iter", 2),
                   drop_small_components=0.01, precluster_max_verts=20000000)
    # Decimado QEM con peso en aristas/pliegues: conserva bordes rectos y cantos al bajar a mid-poly
    dec = g.add("DecimateMesh", mesh=G.o(remesh), target_face_count=mp["triangulos_objetivo"],
                **{"placement_mode": "qem", "placement_mode.line_quadric_weight": 1.0,
                   "placement_mode.feature_edge_quadric_weight": 10.0,
                   "placement_mode.feature_edge_min_dihedral_deg": 30.0,
                   "placement_mode.clamp_v_to_edge": True})
    smooth = g.add("MeshSmoothNormals", mesh=G.o(dec), crease_angle=mp["angulo_suavizado"])
    uv = g.add("UnwrapMesh", mesh=G.o(smooth), segmenter="pec",
               resolution=cfg["texturas"]["resolucion"], padding=2, weld_distance=0.0002)
    return remesh, uv


def trellis_textured(cfg: dict, image_name: str, seed: int, prefix: str) -> dict:
    """Imagen -> malla TRELLIS.2 texturizada PBR, ya en mid-poly con UVs. Sigue la plantilla
    oficial '3d_pixal3d_trellis2_image_to_model' en su rama TRELLIS.2."""
    m = cfg["modelos"]
    tex = cfg["texturas"]["resolucion"]
    g = G()
    image = _bg_removed(g, cfg, image_name)
    cv = g.add("CLIPVisionLoader", clip_name=m["trellis_clip_vision"])
    cond = g.add("Trellis2Conditioning", clip_vision_model=G.o(cv), image=G.o(image))
    unet = g.add("UNETLoader", unet_name=m["trellis_unet"], weight_dtype="default")
    shape_vae = g.add("VAELoader", vae_name=m["trellis_shape_vae"])
    tex_vae = g.add("VAELoader", vae_name=m["trellis_texture_vae"])
    # 1) estructura
    cfo1 = g.add("CFGOverride", model=G.o(unet), cfg=1.0, start_percent=0.667, end_percent=1.0)
    rs1 = g.add("RescaleCFG", model=G.o(cfo1), multiplier=0.7)
    ms = g.add("ModelSamplingSD3", model=G.o(rs1), shift=5.0)
    empty = g.add("EmptyTrellis2LatentStructure", batch_size=1)
    k1 = g.add("KSampler", model=G.o(ms), seed=seed, steps=12, cfg=7.5, sampler_name="euler",
               scheduler="normal", positive=G.o(cond, 0), negative=G.o(cond, 1),
               latent_image=G.o(empty), denoise=1.0)
    vox = g.add("VaeDecodeStructureTrellis2", samples=G.o(k1), vae=G.o(shape_vae), resolution="32")
    # 2) forma + upsample
    cfo2 = g.add("CFGOverride", model=G.o(unet), cfg=1.0, start_percent=0.769, end_percent=1.0)
    rs2 = g.add("RescaleCFG", model=G.o(cfo2), multiplier=0.5)
    st = g.add("Trellis2ShapeStage", positive=G.o(cond, 0), negative=G.o(cond, 1), voxel=G.o(vox))
    k2 = g.add("KSampler", model=G.o(rs2), seed=seed + 1, steps=20, cfg=7.5, sampler_name="euler",
               scheduler="normal", positive=G.o(st, 0), negative=G.o(st, 1),
               latent_image=G.o(st, 2), denoise=1.0)
    up = g.add("Trellis2UpsampleStage", positive=G.o(st, 0), negative=G.o(st, 1),
               shape_latent=G.o(k2), vae=G.o(shape_vae),
               target_resolution=cfg["trellis"]["resolucion_forma"])
    k3 = g.add("KSampler", model=G.o(rs2), seed=seed + 2, steps=12, cfg=7.5, sampler_name="euler",
               scheduler="simple", positive=G.o(up, 0), negative=G.o(up, 1),
               latent_image=G.o(up, 2), denoise=1.0)
    shape = g.add("VaeDecodeShapeTrellis", samples=G.o(k3), vae=G.o(shape_vae))
    # 3) textura
    ts = g.add("Trellis2TextureStage", positive=G.o(up, 0), negative=G.o(up, 1), shape_latent=G.o(k3))
    k4 = g.add("KSampler", model=G.o(unet), seed=seed + 3, steps=12, cfg=1.0, sampler_name="euler",
               scheduler="normal", positive=G.o(ts, 0), negative=G.o(ts, 1),
               latent_image=G.o(ts, 2), denoise=1.0)
    voxcol = g.add("VaeDecodeTextureTrellis", samples=G.o(k4), vae=G.o(tex_vae),
                   shape_subdivides=G.o(shape, 1))
    # 4) mid-poly + bake
    high, low = _mesh_post(g, cfg, shape)
    bake = g.add("BakeTextureFromVoxel", mesh=G.o(low), voxel_colors=G.o(voxcol),
                 texture_size=tex, reference_mesh=G.o(shape, 0))
    nrm = g.add("BakeNormalMapFromMesh", low_poly=G.o(low), high_poly=G.o(high),
                resolution=tex, cage_distance=0.05, ignore_backfaces=True)
    ao = g.add("BakeAmbientOcclusion", low_poly=G.o(low), high_poly=G.o(high), resolution=1024,
               samples=64, max_distance=0.71, strength=1.0, bias=0.01)
    final = g.add("ApplyTextureToMesh", mesh=G.o(low), base_color=G.o(bake, 0),
                  metallic=G.o(bake, 1), roughness=G.o(bake, 2), occlusion=G.o(ao),
                  normal_map=G.o(nrm))
    g.add("SaveGLB", mesh=G.o(final), filename_prefix=prefix)
    g.add("SaveImage", images=G.o(image), filename_prefix=prefix + "_entrada3d")
    return g.nodes
