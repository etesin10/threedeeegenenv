"""Scene geometry from the MoGe point map: floor, room axes, walls,
camera and 3D box of each object. All in meters. No LLM.

Room frame: Z up, floor at z=0, +Y toward the back, +X to the right, origin under the camera.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def load_mask(route) -> np.ndarray:
    """PNG mask -> boolean array."""
    return np.asarray(Image.open(route).convert("L")) > 127


def erode(m: np.ndarray, px: int) -> np.ndarray:
    """Shrinks the mask by `px` pixels to avoid the edges, unless it almost disappears that way."""
    e = ndimage.binary_erosion(m, iterations=px) if px else m
    return e if e.sum() > max(30, m.sum() * 0.2) else m


def ransac_plane(P: np.ndarray, tol=0.015, n=400, seed=0) -> tuple[np.ndarray, float, float]:
    """Plane n·p = d with the most inliers. Returns (normal, d, inlier_fraction)."""
    rng = np.random.default_rng(seed)
    Q = P[rng.choice(len(P), min(len(P), 6000), replace=False)]
    best, inl = None, -1
    for _ in range(n):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        nn = np.cross(b - a, c - a)
        l = np.linalg.norm(nn)
        if l < 1e-9:
            continue
        nn /= l
        k = (np.abs(Q @ nn - nn @ a) < tol * max(1, np.median(np.linalg.norm(Q, axis=1)) / 3)).sum()
        if k > inl:
            best, inl = (nn, nn @ a), k
    nn, d = best
    for _ in range(3):
        I = Q[np.abs(Q @ nn - d) < tol * 1.5]
        c = I.mean(0)
        nn2 = np.linalg.svd(I - c, full_matrices=False)[2][2]
        nn = nn2 if nn2 @ nn > 0 else -nn2
        d = float(nn @ c)
    return nn, float(d), float((np.abs(Q @ nn - d) < tol * 1.5).mean())


def normals(P: np.ndarray, step=3) -> np.ndarray:
    """Direction the surface faces at each pixel."""
    dx = np.roll(P, -step, 1) - np.roll(P, step, 1)
    dy = np.roll(P, -step, 0) - np.roll(P, step, 0)
    n = np.cross(dy, dx)
    with np.errstate(all="ignore"):
        return n / np.linalg.norm(n, axis=2, keepdims=True)


def room_frame(P: np.ndarray, floor: np.ndarray | None, walls: np.ndarray | None) -> dict:
    """R (3x3) and t such that p_room = R @ p_cam + t."""
    ok = np.isfinite(P).all(2)
    N = normals(P)
    if floor is not None and (floor & ok).sum() > 300:
        up, d, quality = ransac_plane(P[erode(floor, 3) & ok])
    else:                                   # no visible floor: the most horizontal surfaces
        horiz = ok & (np.abs(N[..., 1]) > 0.75)
        up, d, quality = ransac_plane(P[horiz] if horiz.sum() > 300 else P[ok])
    if up[1] > 0:                       # OpenCV's Y points down
        up, d = -up, -d
    # Manhattan axes: rotation (mod 90) most voted by the horizontal normals
    M = ok if walls is None or (walls & ok).sum() < 2000 else walls & ok
    n = N[M]
    n = n[np.isfinite(n).all(1)]
    n = n[np.abs(n @ up) < 0.2]
    ad = np.array([0, 0, 1.0]) - up * up[2]
    ad /= np.linalg.norm(ad)
    of = np.cross(ad, up)
    ang = np.degrees(np.arctan2(n @ of, n @ ad)) % 90
    h, _ = np.histogram(ang, 180, (0, 90))
    h = ndimage.gaussian_filter1d(h.astype(float), 3, mode="wrap")
    rot = (np.argmax(h) + 0.5) / 2 if len(ang) else 0.0
    if len(ang):
        dif = (ang - rot + 45) % 90 - 45
        rot += float(np.median(dif[np.abs(dif) < 6])) if (np.abs(dif) < 6).any() else 0
    if rot > 45:
        rot -= 90
    a = np.radians(rot)
    axisY = ad * np.cos(a) + of * np.sin(a)
    axisX = np.cross(axisY, up)
    R = np.stack([axisX, axisY, up])
    t = np.array([0, 0, -d])
    return {"R": R, "t": t, "floor_quality": quality, "camera_rot": rot, "camera": t.copy()}


def to_room(P: np.ndarray, frame: dict) -> np.ndarray:
    """Points in the camera frame -> room frame."""
    return P @ np.asarray(frame["R"]).T + np.asarray(frame["t"])


def find_walls(Q: np.ndarray, N: np.ndarray, mask: np.ndarray, min_frac=0.04) -> dict:
    """Wall planes aligned with the axes. Keys: left/right (x) and back (y)."""
    ok = np.isfinite(Q).all(2) & mask & np.isfinite(N).all(2)
    res = {}
    for name, axis, sign in (("left", 0, 1), ("right", 0, -1), ("back", 1, -1)):
        sel = ok & (N[..., axis] * sign > 0.85)
        if sel.sum() < max(400, min_frac * ok.sum()):
            continue
        v = Q[..., axis][sel]
        h, b = np.histogram(v, np.arange(v.min() - .05, v.max() + .1, 0.04))
        h = ndimage.gaussian_filter1d(h.astype(float), 1)
        strong_ = np.where(h > 0.35 * h.max())[0]
        i = strong_.max() if sign < 0 else strong_.min()     # the farthest one with enough support
        c = b[i] + .02
        res[name] = float(np.median(v[np.abs(v - c) < 0.08]))
    return res


def object_box(Q: np.ndarray, m: np.ndarray, px=3) -> dict | None:
    """Axis-aligned box (robust percentiles) of the visible part."""
    p = Q[erode(m, px)]
    p = p[np.isfinite(p).all(1)]
    if len(p) < 20:
        return None
    # remove "flying points" from the edge: those with coherent depth stay
    lo, hi = np.percentile(p, [2, 98], axis=0)
    return {"min": lo.tolist(), "max": hi.tolist(), "center": np.median(p, 0).tolist(), "n": len(p)}


def project(p: np.ndarray, frame: dict, f: float, W: int, H: int) -> np.ndarray:
    """Room points -> (u, v, z)."""
    c = (p - np.asarray(frame["t"])) @ np.asarray(frame["R"])
    z = np.maximum(c[:, 2], 1e-4)
    return np.stack([c[:, 0] / z * f + W / 2, c[:, 1] / z * f + H / 2, c[:, 2]], 1)


def blender_camera_matrix(frame: dict) -> list:
    """matrix_world (4x4) of the Blender camera (looks at -Z, Y up)."""
    Rt = np.asarray(frame["R"])                     # cam(OpenCV)->room
    M = np.eye(4)
    M[:3, :3] = Rt @ np.diag([1, -1, -1])
    M[:3, 3] = np.asarray(frame["t"])
    return M.tolist()


# ------------------------------------------------------------------ silhouette + depth fit
def mesh_points(route, n=6000, seed=0) -> np.ndarray:
    """`n` points spread over the surface of a GLB, with Z up."""
    import trimesh
    m = trimesh.load(route, force="mesh")
    p, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    p = np.asarray(p)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)      # glTF (Y up) -> Z up


def fit_pose(pts: np.ndarray, mask: np.ndarray, depth_: np.ndarray, frame: dict, f: float,
                 pos0, scale: float, rots, radius_=0.25, z_fixed=True, scales=(0.94, 1.0, 1.06), res=160, tol=.08) -> dict:
    """Finds (x, y, rot, scale) of a resting object so that its silhouette and depth match the photo.

    pts: mesh cloud with the base at z=0, centered. Where the photo has something IN FRONT of the object there is no penalty.
    Returns the best pose and its score (0..1).
    """
    H, W = mask.shape
    k = res / max(H, W)
    h, w = int(round(H * k)), int(round(W * k))

    def red(a, order=0):
        iy = np.minimum(((np.arange(h) + .5) / k).astype(int), H - 1)
        ix = np.minimum(((np.arange(w) + .5) / k).astype(int), W - 1)
        return a[iy][:, ix]
    M, D = red(mask), red(depth_)
    area = max(M.sum(), 1)

    def evaluate(x, y, g, s):
        c, sn = np.cos(g), np.sin(g)
        q = pts * s
        q = np.stack([q[:, 0] * c - q[:, 1] * sn + x, q[:, 0] * sn + q[:, 1] * c + y, q[:, 2] + pos0[2]], 1)
        uvz = project(q, frame, f, W, H)
        u, v = (uvz[:, 0] * k).astype(int), (uvz[:, 1] * k).astype(int)
        v_ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (uvz[:, 2] > 0.1)
        if v_ok.sum() < 20:
            return -1.0
        Z = np.full((h, w), np.inf)
        np.minimum.at(Z, (v[v_ok], u[v_ok]), uvz[v_ok, 2])
        # close gaps in the sampling
        S = ndimage.binary_closing(np.isfinite(Z), iterations=1)
        overlap_px = (S & M).sum()
        union = ((S & ~((D < Z - .6 * tol) & ~M)) | M).sum()      # covered by something closer: it does not count
        iou = overlap_px / max(union, 1)
        com = M & np.isfinite(Z) & np.isfinite(D)
        err = np.abs(Z[com] - D[com]) if com.any() else np.array([1.0])
        return float(iou + 0.45 * np.mean(np.exp(-err / tol)) * min(1, com.sum() / (0.4 * area)))

    best = (-9, pos0[0], pos0[1], rots[0], scale)
    for g in rots:
        for dx in np.linspace(-radius_, radius_, 5):
            for dy in np.linspace(-radius_, radius_, 5):
                p = evaluate(pos0[0] + dx, pos0[1] + dy, g, scale)
                if p > best[0]:
                    best = (p, pos0[0] + dx, pos0[1] + dy, g, scale)
    step, pg = radius_ / 4, (rots[1] - rots[0]) / 2 if len(rots) > 1 else np.radians(4)
    for _ in range(6):
        base = best
        for dx in (-step, 0, step):
            for dy in (-step, 0, step):
                for dg in (-pg, 0, pg):
                    for es in scales:
                        c = (base[1] + dx, base[2] + dy, base[3] + dg, scale * es)
                        p = evaluate(*c)
                        if p > best[0]:
                            best = (p, *c)
        step, pg = step * 0.6, pg * 0.6
    return {"score": round(best[0] / 1.45, 3), "x": best[1], "y": best[2],
            "rot": float((best[3] + np.pi) % (2 * np.pi) - np.pi), "scale": best[4]}


# ------------------------------------------------------------------ textures rectified from the photo
def rectify(img: np.ndarray, corners3d: np.ndarray, frame: dict, f: float, size: tuple[int, int],
               mask: np.ndarray | None = None) -> np.ndarray:
    """Texture of a flat 3D rectangle (corners: top-left, top-right, bottom-right, bottom-left) read from the photo."""
    H, W = img.shape[:2]
    w, h = size
    a, b, c, d = np.asarray(corners3d, float)
    s, t = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
    s, t = s[..., None], t[..., None]
    p = (1 - t) * ((1 - s) * a + s * b) + t * ((1 - s) * d + s * c)
    uv = project(p.reshape(-1, 3), frame, f, W, H)
    co = [uv[:, 1] - .5, uv[:, 0] - .5]
    can = [ndimage.map_coordinates(img[..., i].astype(float), co, order=1, mode="nearest") for i in range(3)]
    out = np.stack(can, 1).reshape(h, w, 3)
    if mask is not None:
        al = ndimage.map_coordinates(mask.astype(float) * 255, co, order=1, mode="constant").reshape(h, w, 1)
        out = np.concatenate([out, al], 2)
    return np.clip(out, 0, 255).astype(np.uint8)
