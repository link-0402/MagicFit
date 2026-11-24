"""The Line Up bench's measures: how much a mesh's structure changed between two sets of positions, and how it
sits on the body. numpy only, except `gap_stats`, which needs Blender's mathutils.

They are written out here on their own, not taken from the add-on, so the bench checks the add-on's numbers.
They weld and count edges at the size the model was imported at, as the limits were set; the add-on's own
check takes those lengths at Line Up's scale, so on a model whose scale isn't 1 the two differ by the edges
between 3 mm as imported and 3 mm as lined up.
"""

import numpy as np

FLOOR = 0.003  # m: edge ratios are taken over edges at least this long as made
WELD = 1e-5    # m: points on the same grid cell of this size are one vertex


def weld(points):
    """The welded vertex of each point: coincident points (UV and normal seam splits) share one."""
    keys = np.round(np.asarray(points, dtype=np.float64) / WELD).astype(np.int64)
    return np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)


def _mean(merge, count, points):
    members = np.maximum(np.bincount(merge, minlength=count), 1).astype(np.float64)
    return np.stack([np.bincount(merge, points[:, k], count) for k in range(3)], axis=1) / members[:, None]


def _ring_shares(before, after, edges):
    """Per vertex with at least three edges: the leftover of its ring of edges after the best turn and even
    scale from ``before`` to ``after`` (root mean square per edge), over the ring's edge length in ``after``."""
    i = np.concatenate((edges[:, 0], edges[:, 1]))
    j = np.concatenate((edges[:, 1], edges[:, 0]))
    p = before[j] - before[i]
    q = after[j] - after[i]
    n = len(before)
    covariance = np.zeros((n, 3, 3))
    for a in range(3):
        for b in range(3):
            covariance[:, a, b] = np.bincount(i, q[:, a] * p[:, b], n)
    pp = np.bincount(i, (p * p).sum(axis=1), n)
    qq = np.bincount(i, (q * q).sum(axis=1), n)
    count = np.bincount(i, minlength=n)
    u, s, vt = np.linalg.svd(covariance)
    s[np.linalg.det(u @ vt) < 0, 2] *= -1.0
    trace = s.sum(axis=1)
    leftover = np.sqrt(np.maximum(qq - trace * trace / np.maximum(pp, 1e-18), 0.0) / np.maximum(count, 1))
    ring = np.sqrt(qq / np.maximum(count, 1))
    valid = (count >= 3) & (pp > 1e-14)
    return (leftover / np.maximum(ring, 1e-12))[valid]


def _face_normals(points, tris):
    normal = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    length = np.linalg.norm(normal, axis=1)
    return normal / np.maximum(length, 1e-20)[:, None], length / 2.0


def _folds(before, after, tris):
    """For every edge with exactly two triangles, both with an area before and after: the angle between the
    two face normals before and after (degrees, unsigned), and the same angles signed: negative when the
    second triangle's far corner lies behind the first triangle's plane."""
    if not len(tris):
        return np.zeros((2, 0)), np.zeros((2, 0))
    corners = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    far = np.concatenate((tris[:, 2], tris[:, 0], tris[:, 1]))
    owner = np.tile(np.arange(len(tris)), 3)
    keys = np.sort(corners, axis=1)
    code = keys[:, 0] * (int(keys.max()) + 1) + keys[:, 1]
    order = np.argsort(code, kind="stable")
    code, owner, far = code[order], owner[order], far[order]
    starts = np.flatnonzero(np.concatenate(([True], code[1:] != code[:-1])))
    two = starts[np.diff(np.concatenate((starts, [len(code)]))) == 2]
    a, b, corner = owner[two], owner[two + 1], far[two + 1]
    plain, signed = [], []
    areas = []
    for points in (before, after):
        normals, area = _face_normals(points, tris)
        angle = np.degrees(np.arccos(np.clip((normals[a] * normals[b]).sum(axis=1), -1.0, 1.0)))
        behind = ((points[corner] - points[tris[a, 0]]) * normals[a]).sum(axis=1) < 0.0
        plain.append(angle)
        signed.append(np.where(behind, -angle, angle))
        areas.append((area[a] > 1e-12) & (area[b] > 1e-12))
    sound = areas[0] & areas[1]
    return np.array(plain)[:, sound], np.array(signed)[:, sound]


def structure(original, result, tris, scale):
    """How much a mesh's structure changed from ``original`` (as made) to ``result`` (both a row per point,
    ``tris`` their triangles), with ``scale``, the scale given to the whole model, taken out. Coincident
    points are welded first (by ``original``).

    ``edges_ge3mm``       welded edges at least 3 mm long as made; the next four are taken over them
    ``over_1.5x``, ``over_2x``, ``under_0.67x``   edges that long, as a factor of their length as made
    ``ratio_max``         the longest of them
    ``rings_over_0.25``   vertices whose ring of edges is over 0.25 off its shape as made (uneven patches)
    ``bends_over_30deg``  edges whose two faces' angle changed by more than 30 degrees (unsigned)
    ``tear_mm_max``       the farthest a point ends from the middle of the points it shared a spot with
    ``flipped``           edges whose fold changed sides, by more than 30 degrees
    """
    original = np.asarray(original, dtype=np.float64).reshape(-1, 3)
    result = np.asarray(result, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if not len(original):
        return {"edges_ge3mm": 0, "over_1.5x": 0, "over_2x": 0, "under_0.67x": 0, "ratio_max": 0.0,
                "rings_over_0.25": 0, "bends_over_30deg": 0, "tear_mm_max": 0.0, "flipped": 0}
    merge = weld(original)
    count = int(merge.max()) + 1
    old, new = _mean(merge, count, original), _mean(merge, count, result)
    welded = merge[tris]
    welded = welded[(welded[:, 0] != welded[:, 1]) & (welded[:, 1] != welded[:, 2]) & (welded[:, 0] != welded[:, 2])]
    edges = np.concatenate((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0) if len(edges) else np.zeros((0, 2), dtype=np.int64)
    length = np.linalg.norm(old[edges[:, 0]] - old[edges[:, 1]], axis=1)
    keep = length >= FLOOR
    ratio = np.linalg.norm(new[edges[keep, 0]] - new[edges[keep, 1]], axis=1) / (length[keep] * scale)
    plain, signed = _folds(old, new, welded)
    return {
        "edges_ge3mm": int(keep.sum()),
        "over_1.5x": int((ratio > 1.5).sum()), "over_2x": int((ratio > 2.0).sum()),
        "under_0.67x": int((ratio < 1 / 1.5).sum()),
        "ratio_max": float(ratio.max()) if len(ratio) else 0.0,
        "rings_over_0.25": int((_ring_shares(old, new, edges) > 0.25).sum()) if len(edges) else 0,
        "bends_over_30deg": int((np.abs(plain[1] - plain[0]) > 30.0).sum()),
        "tear_mm_max": float(np.linalg.norm(result - new[merge], axis=1).max()) * 1000.0,
        "flipped": int(((signed[0] * signed[1] < 0.0) & (np.abs(signed[1] - signed[0]) > 30.0)).sum()),
    }


def gap_stats(points, body_points, body_tris, reach=0.10, samples=20000, seed=0):
    """How ``points`` sit on the body (``body_points``, ``body_tris``), in Blender only: of up to ``samples``
    of them, those with the body's surface within ``reach`` (m). ``gap_mm_p50`` is their median distance from
    it (mm), ``inside_over_5mm_share`` the share lying over 5 mm under the skin, ``near`` how many there
    were. Both are None when none is near."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons([tuple(float(c) for c in point) for point in np.asarray(body_points)],
                                [tuple(int(k) for k in tri) for tri in np.asarray(body_tris).reshape(-1, 3)])
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pick = np.random.default_rng(seed).choice(len(points), min(samples, len(points)), replace=False)
    signed = []
    for point in points[pick]:
        location, normal, _index, _distance = tree.find_nearest(Vector(point), reach)
        if location is not None:
            signed.append((Vector(point) - location).dot(normal))
    signed = np.array(signed)
    if not len(signed):
        return {"gap_mm_p50": None, "inside_over_5mm_share": None, "near": 0}
    return {"gap_mm_p50": float(np.median(np.abs(signed))) * 1000.0,
            "inside_over_5mm_share": float((signed < -0.005).mean()), "near": int(len(signed))}
