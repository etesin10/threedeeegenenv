"""Assembles the scene in Blender:  blender -b -P assemble_scene.py -- scene.json mode output_dir

mode: boxes    grey blockout (room + one box per object) and control render
      render   full scene, quick render + mask per object (ids.png) to compare with the photo
      final    full scene, final render, .blend, .glb and .fbx
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import templates as pl  # noqa: E402
import util  # noqa: E402

arg = sys.argv[sys.argv.index("--") + 1:]
E = json.loads(Path(arg[0]).read_text(encoding="utf-8"))
MODE, DST = arg[1], Path(arg[2])
DST.mkdir(parents=True, exist_ok=True)
S = util.clear_scene()
GRAY = {"color": [.62, .62, .62], "rough": .8}
MATS = E.get("arch_materials") or {}
BOXES = MODE == "boxes"


def collection_(n):
    """New collection inside the scene."""
    c = bpy.data.collections.new(n)
    S.collection.children.link(c)
    return c


def move_to(o, col):
    """Leaves the object only in that collection."""
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)
    return o


C_ARCH, C_OBJ, C_LIGHT = collection_("Architecture"), collection_("Objects"), collection_("Lights")


def arch(o, name, opening):
    """Finishes a piece of architecture: real-scale UV, material of the given slot, name and collection."""
    spec = GRAY if BOXES else (MATS.get(opening) or GRAY)
    if not o.get("uv_list"):
        util.uv_cubic(o, spec.get("scale_m", 1.0), spec.get("rotate", False))
    o.data.materials.clear()
    new_ = f"M_arq_{opening}" not in bpy.data.materials
    m = pl._mat(f"M_arq_{opening}")
    if new_:
        util.material(m.name, spec)
    o.data.materials.append(m)
    o.name = o.data.name = f"SM_arq_{name}"
    return move_to(o, C_ARCH)


# ------------------------------------------------------------------ room
L, CEILING, G = E["limits"], E["ceiling"], .12
x0, x1, y0, y1 = L["x0"], L["x1"], L["y0"], L["y1"]
EXT = E.get("exterior")


def wall_local(k):
    """Matrix: local (x along, y into the room = -Y, z) -> world, with origin on the wall face."""
    if k == "back":
        return Matrix.Translation((0, y1, 0))
    if k == "left":                                # local x -> +y world; local -y -> +x world
        return Matrix.Translation((x0, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z")
    return Matrix.Translation((x1, 0, 0)) @ Matrix.Rotation(-math.pi / 2, 4, "Z") @ Matrix.Diagonal((-1, 1, 1, 1))


def put(o, M):
    """Applies the matrix to the vertices and flips the faces if the matrix mirrors."""
    o.data.transform(M)
    if M.determinant() < 0:
        o.data.flip_normals()
    return o


def room_():
    """Floor, ceiling, walls with their openings, windows with their view, baseboards and soffit above the cabinets."""
    arch(pl.box(x0 - G, x1 + G, y0 - G, y1 + G, -.1, 0, "a", 0), "floor", "floor")
    arch(pl.box(x0 - G, x1 + G, y0 - G, y1 + G, CEILING, CEILING + .1, "a", 0), "ceiling", "ceiling")

    def wall(name, k):
        """Wall in (along, z) coordinates, split around its windows."""
        length = (x0, x1) if k in ("back", "front") else (y0 - G, y1 + G)

        def stretch(a, b, z0, z1, i):
            if b - a < .002 or z1 - z0 < .002:
                return
            c = {"back": (a, b, y1, y1 + G), "front": (a, b, y0 - G, y0), "left": (x0 - G, x0, a, b), "right": (x1, x1 + G, a, b)}[k]
            arch(pl.box(*c, z0, z1, "a", 0), f"wall_{name}_{i}", "wall")
        a, n = length[0], 0
        for v in sorted((v for v in E["windows"] if v["wall"] == k), key=lambda v: v["a"]):
            stretch(a, v["a"], 0, CEILING, n)
            stretch(v["a"], v["b"], 0, v["z0"], n + 1)
            stretch(v["a"], v["b"], v["z1"], CEILING, n + 2)
            a, n = v["b"], n + 3
        stretch(a, length[1], 0, CEILING, n)

    for k in ("back", "front", "left", "right"):
        wall(k, k)

    for i, v in enumerate(E["windows"]):
        M, a, b, z0, z1 = wall_local(v["wall"]), v["a"], v["b"], v["z0"], v["z1"]
        f, e = .055, .02                                    # frame
        pieces = [pl.box(a - f, a + .015, -e, G, z0 - .02, z1 + f, "a"), pl.box(b - .015, b + f, -e, G, z0 - .02, z1 + f, "a"),
                  pl.box(a, b, -e, G, z1 - .015, z1 + f, "a"), pl.box(a, b, 0, G, z0 - .01, z0 + .02, "a"),
                  pl.box(a - f - .03, b + f + .03, -.045, .02, z0 - .025, z0, "a"), pl.box(a - f, b + f, -e * .8, .0, z0 - .09, z0 - .025, "a")]
        for j, o in enumerate(pieces):
            arch(put(o, M), f"window{i}_marco{j}", "window_frame")
        zm, h = (z0 + z1) / 2, .04
        for j, (za, zb, y) in enumerate(((z0 + .02, zm + h / 2, .035), (zm - h / 2, z1 - .015, .065))):
            A, B = a + .015, b - .015
            for q, c in enumerate(((A, A + h, za, zb), (B - h, B, za, zb), (A, B, za, za + h), (A, B, zb - h, zb))):
                arch(put(pl.box(c[0], c[1], y, y + .025, c[2], c[3], "a"), M), f"window{i}_leaf{j}{q}", "window_leaf")
            if not BOXES:
                o = arch(put(pl.box(A + h, B - h, y + .010, y + .014, za + h, zb - h, "a", 0), M), f"window{i}_glass{j}", "glass")
                o.visible_shadow = False
        if not BOXES and MATS.get(f"exterior{i}"):          # exterior background: emitting plane with what is seen through the window
            ma, mz = (b - a) * .9, (z1 - z0) * .6
            o = pl.box(a - ma, b + ma, G + .55, G + .56, z0 - mz, z1 + mz, "a", 0)
            uv = (o.data.uv_layers.get("UVMap") or o.data.uv_layers.new(name="UVMap")).data
            for p in o.data.polygons:
                for li in p.loop_indices:
                    co = o.data.vertices[o.data.loops[li].vertex_index].co
                    uv[li].uv = ((co.x - a + ma) / (b - a + 2 * ma), (co.z - z0 + mz) / (z1 - z0 + 2 * mz))
            o["uv_list"] = 1
            o = arch(put(o, M), f"exterior{i}", f"exterior{i}")
            o.visible_shadow = False

    # baseboard where there is no furniture
    for k in ("back", "left", "right", "front"):
        j = 0 if k in ("back", "front") else 1
        if k == "front":
            continue
        ini, end = (x0, x1) if j == 0 else (y0, y1)
        occ = sorted((o["pos"][j] - o["size"][0] / 2, o["pos"][j] + o["size"][0] / 2) for o in E["objects"]
                      if o.get("wall") == k and o["support"] == "floor")
        if k == "left":                                # back of the furniture on the back wall
            depth_ = max([o["size"][1] for o in E["objects"] if o.get("wall") == "back" and o["support"] == "floor"
                        and o["pos"][0] - o["size"][0] / 2 < x0 + .15] + [0])
            end -= depth_
        a = ini
        for n, (p, q) in enumerate(occ + [(end, end)]):
            if p - a > .02:
                arch(put(pl.box(a, min(p, end), -.014, 0, 0, .085, "a", .003), wall_local(k)), f"baseboard_{k}_{n}", "baseboard")
            a = max(a, q)

    # soffit above the tall cabinets
    for n, o in enumerate(o for o in E["objects"] if o["kind"] == "tall_cabinet"):
        zt = o["pos"][2] + o["size"][2]
        if .03 < CEILING - zt < .7:
            c = pl.box(-o["size"][0] / 2, o["size"][0] / 2, -o["size"][1] / 2 + .02, o["size"][1] / 2, zt, CEILING, "a", 0)
            arch(put(c, Matrix.Translation((o["pos"][0], o["pos"][1], 0)) @ Matrix.Rotation(o["rot"], 4, "Z")), f"soffit_{n}", "wall")


if EXT:
    import exterior_bl
    if not E["exterior"].get("game"):                 # in a game level the real ground replaces the photo's
        exterior_bl.terrain(E, arch, MATS, BOXES)
    exterior_bl.buildings(E, arch, put, MATS, BOXES)
    exterior_bl.terrain_dem(E, arch, MATS, BOXES)
    if not BOXES:
        exterior_bl.forest(E, MATS, collection_("Forest"))
    exterior_bl.bridges(E, arch)
    exterior_bl.backdrops(E, arch, BOXES)
else:
    room_()

# ------------------------------------------------------------------ objects
sources = {}


def source(asset, route):
    """Imports the GLB once; instances share the mesh."""
    if asset not in sources:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=route)
        new_ones = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in new_ones if o.type == "MESH"]
        for o in meshes:
            o.matrix_world = o.matrix_world.copy()
            o.data.transform(o.matrix_world)
            o.parent = None
            o.matrix_world = Matrix()
        m = util.join(meshes, f"SM_{asset}") if len(meshes) > 1 else meshes[0]
        me = m.data
        me.name = f"SM_{asset}"
        for o in new_ones:
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except ReferenceError:
                pass
        me.use_fake_user = True
        zs = [v.co for v in me.vertices]
        dims = [max(c[i] for c in zs) - min(c[i] for c in zs) for i in range(3)]
        sources[asset] = (me, dims)
    return sources[asset]


for o in E["objects"]:
    w, d, h = o["size"]
    if BOXES or not o.get("glb"):
        if not BOXES and o.get("skip"):
            continue
        ob = pl.box(-w / 2, w / 2, -d / 2, d / 2, 0, max(h, .004), "box", .002)
        ob.data.materials.clear()
        m = pl._mat("M_box")
        util.material("M_box", {"color": [.78, .78, .78], "rough": .8})
        ob.data.materials.append(m)
        esc = (1, 1, 1)
    else:
        me, dims = source(o["asset"], o["glb"])
        ob = bpy.data.objects.new(o["instance"], me)
        S.collection.objects.link(ob)
        esc = [o.get("scale", 1.0)] * 3
    ob.name = o["instance"]
    ob.location, ob.rotation_euler, ob.scale = o["pos"], (0, 0, o["rot"]), o.get("scale3") or esc
    ob["kind"], ob["asset"] = o["kind"], o["asset"]
    move_to(ob, C_OBJ)

# ------------------------------------------------------------------ camera matched to the photo
cam = bpy.data.objects.new("cam_reference", bpy.data.cameras.new("cam_reference"))
S.collection.objects.link(cam)
cam.matrix_world = Matrix(E["camera"])
W, H = E["W"], E["H"]
cam.data.sensor_fit = "HORIZONTAL" if W >= H else "VERTICAL"
cam.data.sensor_width = cam.data.sensor_height = 36.0
cam.data.lens = E["f"] / max(W, H) * 36.0
cam.data.clip_start, cam.data.clip_end = .02, (20000 if (E.get("exterior") or {}).get("dem") else 2000) if EXT else 100
S.camera = cam

# ------------------------------------------------------------------ lights
light = E.get("light") or {}
col = light.get("interior_color", [1, .93, .82])


def area(name, pos, rot, dims, watts, color):
    """Rectangular light that illuminates without being seen by the camera, in reflections or through the glass."""
    l = bpy.data.lights.new(name, "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", dims[0], dims[1], watts, color
    o = bpy.data.objects.new(name, l)
    o.location, o.rotation_euler = pos, rot
    C_LIGHT.objects.link(o)
    o.visible_camera = False
    o.visible_glossy = False
    o.visible_transmission = False                      # otherwise it shows as a white panel through the glass
    return o


if EXT:
    WORLD_STRENGTH = exterior_bl.sky(S, EXT, light, C_LIGHT)
else:
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.75, .85, 1, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .4 * light.get("interior", 1.0)
    S.world = w
    k = light.get("interior", 1.0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    area("fill_ceiling", (cx, cy, CEILING - .03), (0, 0, 0), ((x1 - x0) * .6, (y1 - y0) * .6), 38 * k * max(1, (x1 - x0) * (y1 - y0) / 16), col)
    t = Vector(E["camera"][i][3] for i in range(3))
    fw = -Vector(E["camera"][i][2] for i in range(3))
    r = area("fill_camera", t - fw * .15 + Vector((0, 0, .55)), fw.to_track_quat("-Z", "Y").to_euler(), (1.2, .8), 9 * light.get("camera", 1.0), col)
    side = E["windows"][0]["wall"] if E["windows"] else "left"   # soft bounce from the side opposite the window
    px_, hx = (x0 + .1, 1) if side == "right" else (x1 - .1, -1)
    area("fill_side", (px_, cy, 1.5), Vector((hx, .25, -.05)).to_track_quat("-Z", "Z").to_euler(), ((y1 - y0) * .5, 1.6), 14 * light.get("lateral", 1.0), col)
    for i, v in enumerate(E["windows"]):
        M = wall_local(v["wall"])
        c = M @ Vector(((v["a"] + v["b"]) / 2, G + .30, (v["z0"] + v["z1"]) / 2))
        toward = (M.to_3x3() @ Vector((0, -1, 0))).normalized()
        area(f"window{i}", c, toward.to_track_quat("-Z", "Z").to_euler(), (v["b"] - v["a"], v["z1"] - v["z0"]), 75 * light.get("window", 1.0),
             light.get("window_color", [1, .90, .74]))
        if i == 0:
            sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
            side = M.to_3x3() @ Vector((.35, 0, 0))
            sun.rotation_euler = (toward + side + Vector((0, 0, -.55))).to_track_quat("-Z", "Y").to_euler()
            sun.data.energy, sun.data.angle, sun.data.color = 3.2 * light.get("sun", 1.0), .03, light.get("window_color", [1, .86, .66])
            C_LIGHT.objects.link(sun)
    WORLD_STRENGTH = w.node_tree.nodes["Background"].inputs[1]
for o in E["objects"]:                                  # lit lamps: point light at the height of the shade
    if o.get("light") and not BOXES:
        l = bpy.data.lights.new(f"lamp_{o['instance']}", "POINT")
        l.energy, l.color, l.shadow_soft_size = o["light"]["watts"] * light.get("lamp", 1.0), o["light"]["color"], .06
        ob = bpy.data.objects.new(l.name, l)
        ob.location = Vector(o["pos"]) + Vector((0, 0, o["size"][2] * o["light"]["z"]))
        C_LIGHT.objects.link(ob)
        S.objects[o["instance"]].visible_shadow = False    # the light goes through the shade
S.view_settings.view_transform = "AgX"
S.view_settings.look = "AgX - High Contrast" if EXT else "AgX - Medium High Contrast"
S.view_settings.exposure = light.get("exposure", 0.0)

# ------------------------------------------------------------------ output
R = E["render"]
esc = R["resolution"] / max(W, H)
res = (round(W * esc), round(H * esc))
if BOXES:
    util.engine(S, "CYCLES", R["control_samples"], res)
    S.render.filepath = str(DST / "blockout.png")
    bpy.ops.render.render(write_still=True)
    util.show_by_camera()
elif MODE == "lights":
    # one linear image per light group, to solve how much each one contributes
    import numpy as np
    util.engine(S, R["engine"], R["control_samples"], (round(res[0] * .3), round(res[1] * .3)))
    S.render.image_settings.file_format = "OPEN_EXR"
    S.view_settings.exposure = 0
    for m in bpy.data.materials:                        # the exterior emits: it is none of the groups
        b = m.node_tree and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b:
            b.inputs["Emission Strength"].default_value = 0
    world_ = WORLD_STRENGTH
    strength, layers = world_.default_value, {}
    groups = [("sky", ("-",)), ("sun", ("sun",))] if EXT else \
        [("interior", ("fill_ceiling",)), ("camera", ("fill_camera",)), ("lateral", ("fill_side",)), ("window", ("window",)), ("sun", ("sun",))]
    if any(o.name.startswith("lamp") for o in C_LIGHT.objects):
        groups.append(("lamp", ("lamp",)))
    for g, prefixes in groups:
        for o in C_LIGHT.objects:
            o.hide_render = not o.name.startswith(prefixes)
        world_.default_value = strength if g in ("interior", "sky") else 0
        S.render.filepath = str(DST / f"light_{g}.exr")
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(S.render.filepath)
        px = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(px)
        layers[g] = px.reshape(im.size[1], im.size[0], -1)[::-1, :, :3]
    np.savez_compressed(DST / "lights.npz", **layers)
elif MODE == "render":
    r2 = (round(res[0] * .6), round(res[1] * .6))
    util.engine(S, R["engine"], R["control_samples"], r2)
    S.render.filepath = str(DST / "control.png")
    bpy.ops.render.render(write_still=True)
    # identity map: flat color per object
    ids, previous = {}, {}
    for o in S.objects:                                 # the instanced forest stays out of the identity map
        if o.name.startswith(("forest", "conifer")):
            o.hide_render = True
    objs = [o for o in S.objects if o.type == "MESH" and not o.name.startswith(("forest", "conifer"))]
    for i, o in enumerate(objs):
        o.pass_index = i + 1
        group = o.name if o.name in C_OBJ.objects else o.data.materials[0].name
        ids[str(i + 1)] = group
    for ob in objs:                                     # mesh copy per object: instances share data
        ob.data = ob.data.copy()
        m = bpy.data.materials.new("id")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        em, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        i = ob.pass_index
        em.inputs[0].default_value = ((i % 16) / 15, (i // 16 % 16) / 15, (i // 256) / 15, 1)
        nt.links.new(em.outputs[0], out.inputs[0])
        ob.data.materials.clear()
        ob.data.materials.append(m)
        for p in ob.data.polygons:
            p.material_index = 0
        if "glass" in ob.name:
            ob.hide_render = True
    for o in C_LIGHT.objects:
        o.hide_render = True
    S.cycles.samples, S.cycles.use_denoising, S.cycles.pixel_filter_type, S.cycles.filter_width = 1, False, "BOX", .01
    S.render.engine = "CYCLES"
    S.view_settings.view_transform, S.view_settings.look, S.view_settings.exposure = "Raw", "None", 0
    S.render.filepath = str(DST / "ids.png")
    bpy.ops.render.render(write_still=True)
    (DST / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
else:
    util.engine(S, R["engine"], R["samples"], tuple(round(x * 1.8) // 2 * 2 for x in res) if EXT else res)   # many small things far away
    S.render.filepath = str(DST / "render_final.png")
    name = E["name"]
    bpy.ops.wm.save_as_mainfile(filepath=str(DST / "scene.blend"), compress=True)
    bpy.ops.render.render(write_still=True)
    # second view, from an angle the photo does not show
    c2 = bpy.data.objects.new("cam_view2", cam.data.copy())
    S.collection.objects.link(c2)
    center = Vector((E.get("center") or [cx, cy, .9]))
    p = Vector((x1 - .35, y0 + .9, 1.75))
    c2.location, c2.data.lens = p, 22
    if EXT:                                             # bird's eye, from one side
        p = Vector((center.x + 16, E["camera"][1][3] - 5, E["camera"][2][3] + 11))
        c2.location, c2.data.lens, center = p, 24, center + Vector((-2, 6, 0))
    c2.rotation_euler = (center - p).to_track_quat("-Z", "Y").to_euler()
    S.camera = c2
    S.cycles.samples = R["control_samples"] * 2
    S.render.filepath = str(DST / "render_view2.png")
    bpy.ops.render.render(write_still=True)
    S.camera = cam
    util.export([o for o in S.objects if o.type == "MESH" and not o.name.startswith(("forest", "conifer"))], DST / "scene.glb", DST / "scene.fbx")
    if "conifer_variants" in bpy.data.collections:   # the trees of the foliage, one asset per species, for Unreal
        bpy.data.collections["conifer_variants"].hide_viewport = False
        for o in bpy.data.collections["conifer_variants"].objects:
            o.hide_viewport = False
            (DST / "objects" / o.name).mkdir(parents=True, exist_ok=True)
            util.export([o], DST / f"objects/{o.name}/SM_{o.name}.glb", DST / f"objects/{o.name}/SM_{o.name}.fbx")
    # the room as a single asset with origin at (0,0,0), to place it in Unreal together with the objects
    copies = []
    wat = [o for o in C_ARCH.objects if o.name.startswith("SM_arq_water_surface")]
    if wat:                                          # the water stays even when a Landscape replaces the ground
        (DST / "objects" / "water").mkdir(parents=True, exist_ok=True)
        k = wat[0].copy()
        k.data = wat[0].data.copy()
        S.collection.objects.link(k)
        k.name = k.data.name = "SM_water"
        util.export([k], DST / "objects/water/SM_water.glb", DST / "objects/water/SM_water.fbx")
        bpy.data.meshes.remove(k.data)
    terr = [o for o in C_ARCH.objects if o.name.startswith("SM_arq_terrain_")]
    if terr:                                         # kilometres of ground: an asset of its own (in Unreal, or a Landscape instead)
        copies = []
        for o in terr:
            k = o.copy()
            k.data = o.data.copy()
            S.collection.objects.link(k)
            copies.append(k)
        t = util.join(copies, "SM_terrain")
        (DST / "objects" / "terrain").mkdir(parents=True, exist_ok=True)
        util.export([t], DST / "objects/terrain/SM_terrain.glb", DST / "objects/terrain/SM_terrain.fbx")
        bpy.data.meshes.remove(t.data)
    copies = []
    for o in list(C_ARCH.objects):
        if o.name.startswith(("SM_arq_terrain_", "SM_arq_water_surface")):
            continue
        k = o.copy()
        k.data = o.data.copy()
        S.collection.objects.link(k)
        copies.append(k)
    room = util.join(copies, "SM_architecture")
    (DST / "objects" / "architecture").mkdir(parents=True, exist_ok=True)
    util.export([room], DST / "objects/architecture/SM_architecture.glb", DST / "objects/architecture/SM_architecture.fbx")
    bpy.data.meshes.remove(room.data)                    # the saved scene keeps the loose pieces
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(DST / "scene.blend"), compress=True)
    util.show_by_camera()
print("ASSEMBLED", MODE)
