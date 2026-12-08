"""Vendored from AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT licence), python/avsim/realdata/perception.py.

Clustering, L-shape boxes, BEV IoU and the detection pipeline. Day 22 lab changes:
TODO 3 (``dbscan``), TODO 4 (``fit_lshape``), TODO 5 (``iou_bev``), TODO 6
(``evaluate_detections``); added ``fit_aabb``, the ``box``/``ground_method`` options
and an optional Patchwork++ ground step in ``run_pipeline``."""
from __future__ import annotations

import math
import time

import numpy as np

from .ground import plane_z, ransac_ground
from .hungarian import hungarian
from .nn import Grid2D

__all__ = ["cluster_grid", "dbscan", "fit_lshape", "fit_aabb", "bev_corners", "iou_bev", "points_in_box", "run_pipeline",
           "evaluate_detections", "visible_labels", "PIPELINE_DEFAULTS"]

PIPELINE_DEFAULTS = {
    "max_range": 50.0, "ego_len": 5.0, "ego_wid": 2.4,
    "ground": {"iters": 300, "dist": 0.15, "seed": 1, "max_range": 30},  # av-sim uses 100; see README (RANSAC iterations)
    "h_min": 0.25, "h_max": 3.5,
    "cluster": "grid", "grid": {"cell": 0.3, "reach": 1, "min_pts": 8}, "dbscan": {"eps": 0.5, "min_pts": 4, "min_cluster": 8},
    "lshape": {"criterion": "closeness"}, "box_fit": "lshape", "ground_method": "ransac",
    "box": {"min_len": 0.3, "max_len": 12.0, "max_wid": 3.2, "min_hgt": 0.8, "max_hgt": 3.8, "max_area": 36.0},
}


def _finalize(label, min_pts):
    """Renumber clusters by first appearance and drop small ones (in place)."""
    lab = label
    valid = lab >= 0
    if not valid.any():
        return {"label": lab, "members": [], "n": 0}
    ids, first, counts = np.unique(lab[valid], return_index=True, return_counts=True)
    pos = np.nonzero(valid)[0]
    order = np.argsort(pos[first], kind="stable")
    remap = {}
    k = 0
    for oi in order:
        if counts[oi] >= min_pts:
            remap[int(ids[oi])] = k
            k += 1
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    for a, b in remap.items():
        lut[a] = b
    new = np.where(valid, lut[np.where(valid, lab, 0)], -1)
    members = [np.nonzero(new == c)[0].astype(np.int32) for c in range(k)]
    return {"label": new.astype(np.int32), "members": members, "n": k}


def cluster_grid(xyz, mask, cell=0.3, reach=1, min_pts=5):
    """Connected components of occupied BEV cells (8-neighbourhood dilated by ``reach``)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    n = len(p)
    m = np.asarray(mask, bool)
    inv = 1.0 / cell
    ix = np.floor(p[:, 0] * inv).astype(np.int64)
    iy = np.floor(p[:, 1] * inv).astype(np.int64)
    key = (ix + 32768) * 65536 + (iy + 32768)
    sel = np.nonzero(m)[0]
    label = np.full(n, -1, np.int64)
    if not len(sel):
        return _finalize(label, min_pts)
    ukeys, inv_idx = np.unique(key[sel], return_inverse=True)
    ncell = len(ukeys)
    cx = ukeys // 65536 - 32768
    cy = ukeys % 65536 - 32768
    parent = np.arange(ncell)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if not dx and not dy:
                continue
            nk = (cx + dx + 32768) * 65536 + (cy + dy + 32768)
            pos = np.minimum(np.searchsorted(ukeys, nk), ncell - 1)
            hit = np.nonzero(ukeys[pos] == nk)[0]
            for c, o in zip(hit, pos[hit]):
                ra, rb = find(c), find(o)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    roots = np.array([find(c) for c in range(ncell)])
    label[sel] = roots[inv_idx]
    return _finalize(label, min_pts)


def dbscan(xyz, mask, eps=0.5, min_pts=4, min_cluster=5):
    """TODO 3. DBSCAN in bird's-eye view (x, y only) over the points where ``mask`` is True.

    A point is a *core* point if it has at least ``min_pts`` neighbours within ``eps``
    (the point itself counts). Visit masked points in index order; each unvisited core
    point starts a new cluster that grows (breadth-first) through the neighbours of core
    points; non-core neighbours become border points of that cluster; the rest is noise
    (-1). Build ``label`` (one int per INPUT point, -1 for unmasked/noise) and finish with
    ``return _finalize(label, min_cluster)``, which renumbers clusters and drops those with
    fewer than ``min_cluster`` points. Neighbour search: ``Grid2D(xs, ys, cell=eps)`` and
    ``radius_padded(eps)`` (see nn.py), or ``scipy.spatial.cKDTree.query_ball_point``.
    """
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    n = len(p)
    label = np.full(n, -1, np.int64)
    sel = np.nonzero(np.asarray(mask, bool))[0]
    if not len(sel):
        return _finalize(label, min_cluster)
    xs, ys = p[sel, 0], p[sel, 1]
    idx, ok = Grid2D(xs, ys, cell=eps).radius_padded(eps)
    nbrs = [idx[i][ok[i]] for i in range(len(sel))]
    core = np.array([len(v) >= min_pts for v in nbrs])
    lab = np.full(len(sel), -1, np.int64)
    visited = np.zeros(len(sel), bool)
    cid = 0
    for i in range(len(sel)):
        if visited[i] or not core[i]:
            continue
        visited[i] = True
        lab[i] = cid
        queue = [i]
        qi = 0
        while qi < len(queue):
            q = queue[qi]
            qi += 1
            for j in nbrs[q]:
                if lab[j] < 0:
                    lab[j] = cid
                if not visited[j]:
                    visited[j] = True
                    if core[j]:
                        queue.append(int(j))
        cid += 1
    label[sel] = lab
    return _finalize(label, min_cluster)


def fit_lshape(xs, ys, step=math.pi / 180, criterion="closeness", d0=0.01):
    """TODO 4. Search-based L-shape rectangle fit (Zhang et al. 2017, closeness criterion).

    For each heading ``theta = k * step`` in [0, pi/2) (``n = round((pi/2) / step)`` values):
    project the points on ``e1 = (cos, sin)`` and ``e2 = (-sin, cos)`` -> c1, c2;
    closeness: ``d1 = min(max(c1) - c1, c1 - min(c1))``, same for d2,
    ``score = sum(1 / max(min(d1, d2), d0))``. Take the FIRST theta with the highest score;
    the rectangle spans [min, max] of c1 and c2 at that theta. Centre = the middle of both
    ranges rotated back to x, y. ``len`` is the longer side; if the e2 extent is longer,
    swap and add pi/2 to yaw; finally keep yaw in (-pi/2, pi/2] (subtract pi if larger).
    ``criterion="area"`` (smallest area) is a bonus; the tests only use "closeness".

    Returns:
        ``{x, y, len, wid, yaw, score}`` (floats).
    """
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    n = int(round((math.pi / 2) / step))
    best = None
    for k in range(n):
        th = k * step
        c, s = math.cos(th), math.sin(th)
        c1 = xs * c + ys * s
        c2 = -xs * s + ys * c
        a1, b1, a2, b2 = c1.max(), c1.min(), c2.max(), c2.min()
        if criterion == "closeness":
            d1 = np.minimum(a1 - c1, c1 - b1)
            d2 = np.minimum(a2 - c2, c2 - b2)
            score = float(np.sum(1.0 / np.maximum(np.minimum(d1, d2), d0)))
        elif criterion == "area":
            score = -float((a1 - b1) * (a2 - b2))
        elif criterion == "variance":
            e1 = np.minimum(a1 - c1, c1 - b1)
            e2 = np.minimum(a2 - c2, c2 - b2)
            d = np.minimum(e1, e2)
            score = -float(np.var(d))
        else:
            raise ValueError(f"unknown L-shape criterion: {criterion}")
        if best is None or score > best[0]:
            best = (score, th, a1, b1, a2, b2)
    score, th, a1, b1, a2, b2 = best
    c, s = math.cos(th), math.sin(th)
    m1, m2 = (a1 + b1) / 2, (a2 + b2) / 2
    x, y = m1 * c - m2 * s, m1 * s + m2 * c
    e1, e2 = float(a1 - b1), float(a2 - b2)
    yaw = th
    if e2 > e1:
        e1, e2 = e2, e1
        yaw += math.pi / 2
    if yaw > math.pi / 2:
        yaw -= math.pi
    return {"x": float(x), "y": float(y), "len": e1, "wid": e2, "yaw": float(yaw), "score": float(score)}


def fit_aabb(xs, ys):
    """Provided baseline: axis-aligned box (yaw 0) around the points, for the L-shape comparison."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    ex, ey = float(xs.max() - xs.min()), float(ys.max() - ys.min())
    x, y = float(xs.min() + xs.max()) / 2, float(ys.min() + ys.max()) / 2
    if ey > ex:
        return {"x": x, "y": y, "len": ey, "wid": ex, "yaw": math.pi / 2, "score": 0.0}
    return {"x": x, "y": y, "len": ex, "wid": ey, "yaw": 0.0, "score": 0.0}


def _js_round(x):
    return math.floor(x + 0.5)


def bev_corners(b):
    """Counter-clockwise BEV corners of a box dict."""
    c, s, hl, hw = math.cos(b["yaw"]), math.sin(b["yaw"]), b["len"] / 2, b["wid"] / 2
    return [(b["x"] + c * u - s * v, b["y"] + s * u + c * v) for u, v in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _clip(subject, clip):
    """TODO 5a. Sutherland-Hodgman: clip polygon ``subject`` by the CONVEX polygon ``clip``.

    Both are lists of (x, y) in counter-clockwise order. For each clip edge a -> b keep the
    part of the current polygon on the LEFT of the edge (cross product >= 0), adding the
    intersection point whenever a polygon edge crosses the clip edge. Returns the list of
    vertices of the intersection (may be empty).
    """
    out = list(subject)
    nc = len(clip)
    for i in range(nc):
        if not out:
            break
        a, b = clip[i], clip[(i + 1) % nc]
        ex, ey = b[0] - a[0], b[1] - a[1]

        def side(pt):
            return ex * (pt[1] - a[1]) - ey * (pt[0] - a[0])

        inp, out = out, []
        for j in range(len(inp)):
            cur, prv = inp[j], inp[j - 1]
            sc, sp = side(cur), side(prv)
            if sc >= 0:
                if sp < 0:
                    t = sp / (sp - sc)
                    out.append((prv[0] + t * (cur[0] - prv[0]), prv[1] + t * (cur[1] - prv[1])))
                out.append(cur)
            elif sp >= 0:
                t = sp / (sp - sc)
                out.append((prv[0] + t * (cur[0] - prv[0]), prv[1] + t * (cur[1] - prv[1])))
    return out


def iou_bev(a, b) -> float:
    """TODO 5b. BEV IoU of two rotated rectangles (dicts with x, y, len, wid, yaw).

    intersection polygon = ``_clip(bev_corners(a), bev_corners(b))``; its area by the
    shoelace formula (0 if fewer than 3 vertices); ``IoU = inter / (area_a + area_b - inter)``.
    Optional speed-up: return 0 early when the centres are far apart.
    """
    if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > (math.hypot(a["len"], a["wid"]) + math.hypot(b["len"], b["wid"])) / 2:
        return 0.0
    poly = _clip(bev_corners(a), bev_corners(b))
    if len(poly) < 3:
        return 0.0
    inter = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        inter += x1 * y2 - x2 * y1
    inter = abs(inter) / 2
    union = a["len"] * a["wid"] + b["len"] * b["wid"] - inter
    return inter / union if union > 0 else 0.0


def points_in_box(xyz, b, margin=0.0):
    """Boolean mask of points inside a 3D box (z = centre)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    dx, dy, dz = p[:, 0] - b["x"], p[:, 1] - b["y"], p[:, 2] - b["z"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= b["len"] / 2 + margin) & (np.abs(v) <= b["wid"] / 2 + margin) & (np.abs(dz) <= b["hgt"] / 2 + margin)


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = dict(base[k], **v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def patchwork_ground(xyz):
    """Optional ground step with Patchwork++ (``pip install pypatchworkpp``, BSD-2).

    Returns the same keys as :func:`ransac_ground` (the plane is a least-squares fit to the
    Patchwork++ ground points, used for box z and ``height``) plus ``nonground`` (bool mask).
    Raises ImportError with an install hint when the package is missing.
    """
    try:
        import pypatchworkpp  # noqa: PLC0415 - optional dependency
    except ImportError as exc:
        raise ImportError("Patchwork++ is optional: pip install pypatchworkpp (then rerun with --ground patchwork)") from exc
    p = np.asarray(xyz, np.float32).reshape(-1, 3)
    pp = pypatchworkpp.patchworkpp(pypatchworkpp.Parameters())
    pts = np.zeros((len(p), 4), np.float32)
    pts[:, :3] = p
    pp.estimateGround(pts)
    gi = np.asarray(pp.getGroundIndices(), np.int64)
    nonground = np.ones(len(p), bool)
    nonground[gi] = False
    q = p[gi].astype(np.float64)
    if len(q) >= 3:
        A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
        (a1, b1, c1), *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
    else:
        a1 = b1 = 0.0
        c1 = float(np.percentile(p[:, 2], 5)) if len(p) else 0.0
    L = math.sqrt(a1 * a1 + b1 * b1 + 1)
    normal, d = [-a1 / L, -b1 / L, 1 / L], -c1 / L
    pd = p.astype(np.float64)
    height = (normal[0] * pd[:, 0] + normal[1] * pd[:, 1] + normal[2] * pd[:, 2] + d).astype(np.float32)
    return {"normal": normal, "d": d, "inliers": int(len(gi)), "candidates": int(len(p)), "height": height, "nonground": nonground}


def run_pipeline(xyz, **opts):
    """crop -> ground -> height filter -> clustering -> box fit -> size filter.

    Options (see ``PIPELINE_DEFAULTS``): ``cluster`` "grid"|"dbscan", ``box_fit`` "lshape"|"aabb",
    ``ground_method`` "ransac"|"patchwork", ``ground_result`` (a precomputed ground dict, to
    reuse one ground fit across a sweep). Returns detections, stages (name, count, ms) and masks."""
    o = _merge(PIPELINE_DEFAULTS, opts)
    p32 = np.asarray(xyz, np.float32).reshape(-1, 3)
    p = p32.astype(np.float64)
    n = len(p)
    stages = []
    t = [time.perf_counter()]
    t_start = t[0]

    def lap(name, count):
        t1 = time.perf_counter()
        stages.append({"name": name, "count": int(count), "ms": (t1 - t[0]) * 1000})
        t[0] = t1

    lap("input", n)
    kept = (p[:, 0] ** 2 + p[:, 1] ** 2 <= o["max_range"] ** 2) & ~((np.abs(p[:, 0]) < o["ego_len"] / 2) & (np.abs(p[:, 1]) < o["ego_wid"] / 2))
    lap("crop", kept.sum())
    if o.get("ground_result") is not None:
        g = o["ground_result"]
    elif o["ground_method"] == "patchwork":
        g = patchwork_ground(p32)
    else:
        g = ransac_ground(p32, **o["ground"])
    h = g["height"]
    ground = kept & (h < o["h_min"])
    obj = kept & (h >= o["h_min"]) & (h <= o["h_max"])
    if "nonground" in g:  # Patchwork++ decides ground per point; the plane only gives box z
        obj = kept & g["nonground"] & (h <= o["h_max"])
        ground = kept & ~g["nonground"]
    lap("ground", obj.sum())
    cl = dbscan(p32, obj, **o["dbscan"]) if o["cluster"] == "dbscan" else cluster_grid(p32, obj, **o["grid"])
    lap("cluster", cl["n"])
    raw = []
    for k, idx in enumerate(cl["members"]):
        r = fit_aabb(p[idx, 0], p[idx, 1]) if o["box_fit"] == "aabb" else fit_lshape(p[idx, 0], p[idx, 1], **o["lshape"])
        zg = plane_z(g, r["x"], r["y"])
        hgt = max(0.1, float(p32[idx, 2].max()) - zg)
        raw.append({"x": r["x"], "y": r["y"], "z": zg + hgt / 2, "len": max(r["len"], 0.1), "wid": max(r["wid"], 0.1), "hgt": hgt,
                    "yaw": r["yaw"], "points": int(len(idx)), "cluster": k})
    lap("boxes", len(raw))
    bo = o["box"]
    dets = [d for d in raw if bo["min_len"] <= d["len"] <= bo["max_len"] and d["wid"] <= bo["max_wid"]
            and bo["min_hgt"] <= d["hgt"] <= bo["max_hgt"] and d["len"] * d["wid"] <= bo["max_area"]]
    lap("filter", len(dets))
    return {"detections": dets, "raw_boxes": raw, "ground": {"normal": g["normal"], "d": g["d"]}, "stages": stages,
            "masks": {"kept": kept, "ground": ground, "object": obj}, "label": cl["label"], "height": h,
            "total_ms": (time.perf_counter() - t_start) * 1000}


def evaluate_detections(dets, gts, max_dist=2.0, min_iou=0.0, max_range=math.inf):
    """TODO 6. Match detections to ground truth and score them.

    1. keep detections D and labels G whose centre is within ``max_range`` of the origin;
    2. cost[i][j] = BEV centre distance hypot(dx, dy); use ``math.inf`` (forbidden) when the
       distance is > ``max_dist`` or (if ``min_iou > 0``) ``iou_bev < min_iou``;
    3. ``hungarian(cost)["pairs"]`` gives the optimal one-to-one matches (inf pairs dropped);
    4. tp = list of ``{"det": det index, "gt": gt index, "iou": iou_bev, "dist": distance}``
       (indices into the ORIGINAL lists); fp = unmatched detection indices in D;
       fn = unmatched label indices in G;
    5. precision = TP / (TP + FP), recall = TP / (TP + FN), mean_iou = mean IoU over TP
       (each 0.0 when its denominator is 0).

    Returns:
        ``{"tp", "fp", "fn", "precision", "recall", "mean_iou"}``.
    """
    D = [i for i, d in enumerate(dets) if math.hypot(d["x"], d["y"]) <= max_range]
    G = [j for j, g in enumerate(gts) if math.hypot(g["x"], g["y"]) <= max_range]
    cost = [[math.inf] * len(G) for _ in D]
    for r, i in enumerate(D):
        for c, j in enumerate(G):
            dist = math.hypot(dets[i]["x"] - gts[j]["x"], dets[i]["y"] - gts[j]["y"])
            if dist > max_dist or (min_iou > 0 and iou_bev(dets[i], gts[j]) < min_iou):
                continue
            cost[r][c] = dist
    tp, md, mg = [], set(), set()
    if D and G:
        for r, c in hungarian(cost)["pairs"]:
            if not math.isfinite(cost[r][c]):
                continue
            i, j = D[r], G[c]
            tp.append({"det": i, "gt": j, "iou": iou_bev(dets[i], gts[j]), "dist": cost[r][c]})
            md.add(r)
            mg.add(c)
    fp = [D[r] for r in range(len(D)) if r not in md]
    fn = [G[c] for c in range(len(G)) if c not in mg]
    ntp = len(tp)
    precision = ntp / (ntp + len(fp)) if ntp + len(fp) else 0.0
    recall = ntp / (ntp + len(fn)) if ntp + len(fn) else 0.0
    mean_iou = sum(t["iou"] for t in tp) / ntp if ntp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "mean_iou": mean_iou}


def visible_labels(xyz, labels, min_points=5):
    """Labels with at least ``min_points`` LiDAR points inside; returns ``(visible, counts)``."""
    counts = [int(points_in_box(xyz, b).sum()) for b in labels]
    return [b for b, c in zip(labels, counts) if c >= min_points], counts
