"""ComfyUI workflows in API format, built in code.

Each function returns a dict ready for POST /prompt. Model names
come from config.yaml so they can be changed without touching code.
"""
from __future__ import annotations


class G:
    """Small API graph builder: g.add('KSampler', seed=1, ...) -> id."""

    def __init__(self):
        """Empty graph."""
        self.nodes: dict[str, dict] = {}
        self._n = 0

    def add(self, cls: str, **inputs) -> str:
        """Adds a node and returns its identifier."""
        self._n += 1
        nid = str(self._n)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    @staticmethod
    def o(nid: str, idx: int = 0):
        """Reference to output `idx` of a node, to connect it to another."""
        return [nid, idx]


# ---------------------------------------------------------------- images

def flux_reference(cfg: dict, prompt: str, seed: int, prefix: str,
                   input_image: str | None = None) -> dict:
    """FLUX.2 Klein: text->image, or image->polished image (ReferenceLatent)."""
    m = cfg["models"]
    size = cfg["reference"]["resolution"]
    steps = cfg["reference"]["steps"]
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
    """Nodes that remove the image background and center it on a black square."""
    img = g.add("LoadImage", image=image_name)
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name=cfg["models"]["birefnet"])
    mask = g.add("RemoveBackground", bg_removal_model=G.o(bgm), image=G.o(img))
    return g.add("ImageCropToMask", images=G.o(img), masks=G.o(mask), width=1024, height=1024,
                 pad_factor=1.1, grow_mask=0, background="#000000")


def _mesh_post(g: G, cfg: dict, raw_mesh_node: str) -> tuple[str, str]:
    """Remesh + decimate to mid-poly + normals + UVs. Returns the nodes (dense mesh, mid-poly mesh with UVs)."""
    mp = cfg["mid_poly"]
    info = g.add("GetMeshInfo", mesh=G.o(raw_mesh_node))
    # "dynamic combo" inputs go flat with a dot: sign_mode + sign_mode.fill ...
    # "Hard-surface" settings (compared on the drum mesh): QEF recovers sharp edges,
    # only 2 smoothing passes (20 made it modelling clay) and it is re-projected to the original surface.
    remesh = g.add("RemeshMesh", mesh=G.o(info), resolution=mp["remesh_resolution"],
                   **{"sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": True},
                   band=1.0, project_back=mp.get("reproject", 0.5), fix_poles=False,
                   smooth_iters=mp.get("smoothing_iter", 2),
                   drop_small_components=0.01, precluster_max_verts=20000000)
    # QEM decimation weighted on edges/creases: keeps straight borders and edges when going down to mid-poly
    dec = g.add("DecimateMesh", mesh=G.o(remesh), target_face_count=mp["target_triangles"],
                **{"placement_mode": "qem", "placement_mode.line_quadric_weight": 1.0,
                   "placement_mode.feature_edge_quadric_weight": 10.0,
                   "placement_mode.feature_edge_min_dihedral_deg": 30.0,
                   "placement_mode.clamp_v_to_edge": True})
    smooth = g.add("MeshSmoothNormals", mesh=G.o(dec), crease_angle=mp["smoothing_angle"])
    uv = g.add("UnwrapMesh", mesh=G.o(smooth), segmenter="pec",
               resolution=cfg["textures"]["resolution"], padding=2, weld_distance=0.0002)
    return remesh, uv


def trellis_textured(cfg: dict, image_name: str, seed: int, prefix: str) -> dict:
    """Image -> PBR-textured TRELLIS.2 mesh, already mid-poly with UVs. Follows the official
    '3d_pixal3d_trellis2_image_to_model' template in its TRELLIS.2 branch."""
    m = cfg["models"]
    tex = cfg["textures"]["resolution"]
    g = G()
    image = _bg_removed(g, cfg, image_name)
    cv = g.add("CLIPVisionLoader", clip_name=m["trellis_clip_vision"])
    cond = g.add("Trellis2Conditioning", clip_vision_model=G.o(cv), image=G.o(image))
    unet = g.add("UNETLoader", unet_name=m["trellis_unet"], weight_dtype="default")
    shape_vae = g.add("VAELoader", vae_name=m["trellis_shape_vae"])
    tex_vae = g.add("VAELoader", vae_name=m["trellis_texture_vae"])
    # 1) structure
    cfo1 = g.add("CFGOverride", model=G.o(unet), cfg=1.0, start_percent=0.667, end_percent=1.0)
    rs1 = g.add("RescaleCFG", model=G.o(cfo1), multiplier=0.7)
    ms = g.add("ModelSamplingSD3", model=G.o(rs1), shift=5.0)
    empty = g.add("EmptyTrellis2LatentStructure", batch_size=1)
    k1 = g.add("KSampler", model=G.o(ms), seed=seed, steps=12, cfg=7.5, sampler_name="euler",
               scheduler="normal", positive=G.o(cond, 0), negative=G.o(cond, 1),
               latent_image=G.o(empty), denoise=1.0)
    vox = g.add("VaeDecodeStructureTrellis2", samples=G.o(k1), vae=G.o(shape_vae), resolution="32")
    # 2) shape + upsample
    cfo2 = g.add("CFGOverride", model=G.o(unet), cfg=1.0, start_percent=0.769, end_percent=1.0)
    rs2 = g.add("RescaleCFG", model=G.o(cfo2), multiplier=0.5)
    st = g.add("Trellis2ShapeStage", positive=G.o(cond, 0), negative=G.o(cond, 1), voxel=G.o(vox))
    k2 = g.add("KSampler", model=G.o(rs2), seed=seed + 1, steps=20, cfg=7.5, sampler_name="euler",
               scheduler="normal", positive=G.o(st, 0), negative=G.o(st, 1),
               latent_image=G.o(st, 2), denoise=1.0)
    up = g.add("Trellis2UpsampleStage", positive=G.o(st, 0), negative=G.o(st, 1),
               shape_latent=G.o(k2), vae=G.o(shape_vae),
               target_resolution=cfg["trellis"]["shape_resolution"])
    k3 = g.add("KSampler", model=G.o(rs2), seed=seed + 2, steps=12, cfg=7.5, sampler_name="euler",
               scheduler="simple", positive=G.o(up, 0), negative=G.o(up, 1),
               latent_image=G.o(up, 2), denoise=1.0)
    shape = g.add("VaeDecodeShapeTrellis", samples=G.o(k3), vae=G.o(shape_vae))
    # 3) texture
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
    g.add("SaveImage", images=G.o(image), filename_prefix=prefix + "_input3d")
    return g.nodes
