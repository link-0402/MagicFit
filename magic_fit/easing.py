# SPDX-License-Identifier: GPL-3.0-or-later

"""Line Up's easing pass: after an outfit is lined up, rows of its mesh that came out stretched or squashed are
eased back toward the shape they had.

Arrays only (no Blender data). The pass works on the mesh with coincident vertices welded, so seams stay
closed:

- Every edge wants to be its vector in the mesh as made, turned and evenly scaled like the rings of edges
  around its two ends. A ring's scale is free within BAND times Line Up's own scale. Errors count relative to
  the edge's length.
- Every vertex is held where Line Up put it. Near the body it may slide along the skin far more cheaply than
  it may leave it (ALONG_SKIN against OFF_SKIN); farther out, any direction costs the same (LOOSE).

That spreads a stretched row over its neighbors. The lengths below are lengths of the lined up model: the
mesh as made is taken at Line Up's scale, so the size a model was imported at doesn't matter. The pass needs
SciPy (see `unavailable`).
"""

import time
from dataclasses import dataclass

import numpy as np

from .robust_transfer import dependencies

REACH = 0.03        # m: a vertex this close to the body is held to its skin
OFF_SKIN = 0.003    # m off the skin costs as much as...
ALONG_SKIN = 0.02   # ...this far along it
LOOSE = 0.005       # m in any direction costs that much farther from the body
ROUNDS = 12
BAND = (0.75, 1.35) # a ring's scale, times Line Up's scale
LIMIT = 0.02        # m: no vertex moves farther
FLOOR = 0.002       # m: shorter edges count as this long
WELD = 1e-5         # m: vertices on the same grid cell of this size are one

EDGE_FLOOR = 0.003   # m: the worst edge is taken over edges at least this long as made, at Line Up's scale
UNEVEN = 0.25        # a ring this far off its shape as made is an uneven patch
UNEVEN_WARN = 0.02   # the report names a mesh with a larger share of its rings uneven


def unavailable():
    """Why the easing pass can't run on this system, in one line, or None. It needs SciPy alone (Weight
    Transfer also needs robust-laplacian)."""
    if "SciPy" in dependencies.missing():
        return dependencies.problem()
    return None


def _row_numbers(keys):
    """The number of each row of the integer array ``keys`` among its distinct rows, in their sorted order."""
    if not len(keys):
        return np.zeros(0, dtype=np.int64)
    low = keys.min(axis=0)
    spans = [int(span) for span in keys.max(axis=0) - low + 1]
    room = 1
    for span in spans:
        room *= span
    if room >= 2 ** 62:
        return np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)
    # Rows that fit one number sort several times faster as that.
    codes = np.zeros(len(keys), dtype=np.int64)
    for k, span in enumerate(spans):
        codes = codes * span + (keys[:, k] - low[k])
    return np.unique(codes, return_inverse=True)[1].reshape(-1)


class Surface:
    """A mesh's welded graph, built once from its positions as made (``points``) and its triangles ``tris``:
    ``merge`` (the welded vertex of each point), ``count`` (welded vertices) and ``edges`` (unique welded
    edges, i < j). Triangles with two corners at one spot have no edges. Points within WELD weld, so give
    the positions at the size the model ends up at (as made times Line Up's scale, as `settle` does)."""

    def __init__(self, points, tris):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        self.merge = _row_numbers(np.round(points / WELD).astype(np.int64))
        self.count = int(self.merge.max()) + 1 if len(points) else 0
        self._members = np.maximum(np.bincount(self.merge, minlength=self.count), 1).astype(np.float64)
        welded = self.merge[tris] if len(tris) else np.zeros((0, 3), dtype=np.int64)
        welded = welded[(welded[:, 0] != welded[:, 1]) & (welded[:, 1] != welded[:, 2]) &
                        (welded[:, 0] != welded[:, 2])]
        edges = np.sort(np.concatenate((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]])), axis=1)
        # Each edge once, in the order of its two ends: as one number each, which sorts several times faster.
        codes = np.unique(edges[:, 0] * max(self.count, 1) + edges[:, 1])
        self.edges = np.stack((codes // max(self.count, 1), codes % max(self.count, 1)), axis=1)

    def gather(self, values):
        """The mean of ``values`` (a row per point) over each welded vertex's points."""
        values = np.asarray(values, dtype=np.float64)
        return np.stack([np.bincount(self.merge, values[:, k], self.count)
                         for k in range(values.shape[1])], axis=1) / self._members[:, None]

    def spread(self, values):
        """``values`` (a row per welded vertex) for every point."""
        return values[self.merge]


def vertex_normals(points, tris):
    """Unit normals of ``points``, weighted by the areas of their triangles ``tris``."""
    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    faces = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    normals = np.zeros_like(points)
    for k in range(3):
        np.add.at(normals, tris[:, k], faces)
    return normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-20)[:, None]


def _determinants(matrices):
    """The determinant of each 3 x 3 matrix of a stack, written out."""
    a, b, c = matrices[:, 0], matrices[:, 1], matrices[:, 2]
    return (a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1]) - a[:, 1] * (b[:, 0] * c[:, 2] - b[:, 2] * c[:, 0]) +
            a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]))


def ease(surface, original, fitted, scale, body_points=None, body_normals=None):
    """``fitted`` (a row per point of ``surface``) with its rings of edges eased back toward their shape in
    ``original``, the mesh as made. ``scale`` is the scale Line Up gave the whole model; ``body_points`` with
    their unit ``body_normals`` are the body the model was lined up with, if any is near.

    Every edge wants to be its original vector, turned and evenly scaled like the ring around each of its
    ends (the scale within BAND times ``scale``); edges shorter than FLOOR at ``scale`` count as that long.
    Every vertex is held at its fitted place: one within REACH of the body pays for OFF_SKIN along the body's
    normal as much as for ALONG_SKIN along the skin, or as an edge being off by its whole length; one farther
    out pays that for LOOSE in any direction. No vertex moves farther than LIMIT, and one without edges
    stays. Every length is one of the lined up model: ``original`` counts at ``scale``, so a model imported a
    hundred times too small or too large is eased like one of the right size, given a ``surface`` welded at
    that scale too."""
    fitted = np.asarray(fitted, dtype=np.float64)
    n = surface.count
    if not n or not len(surface.edges):
        return fitted.copy()
    dependencies.add_dll_directories()
    import scipy.sparse as sparse
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree

    # The mesh as made, at Line Up's scale: every length below is then one of the lined up model, whatever size
    # it was imported at, and a ring that kept its shape has the scale 1.
    q = surface.gather(original) * scale
    f = surface.gather(fitted)
    i, j = surface.edges[:, 0], surface.edges[:, 1]
    qe = q[i] - q[j]
    w = 1.0 / ((qe * qe).sum(axis=1) + FLOOR * FLOOR)

    # What holding a vertex costs: a 3 x 3 block each, soft along the skin and stiff off it.
    blocks = np.tile(np.eye(3) / (LOOSE * LOOSE), (n, 1, 1))
    if body_points is not None and len(body_points):
        distance, nearest = cKDTree(body_points).query(f)
        near = distance <= REACH
        normals = np.asarray(body_normals, dtype=np.float64)[nearest[near]]
        outer = normals[:, :, None] * normals[:, None, :]
        blocks[near] = outer / (OFF_SKIN * OFF_SKIN) + (np.eye(3)[None] - outer) / (ALONG_SKIN * ALONG_SKIN)

    # (the edges' Laplacian on each axis + the blocks) p = b: the same matrix every round, factorized once.
    index = np.arange(n)
    degree = np.bincount(i, w, n) + np.bincount(j, w, n)
    rows, columns, values = [], [], []
    for k in range(3):
        rows += [3 * i + k, 3 * j + k, 3 * index + k]
        columns += [3 * j + k, 3 * i + k, 3 * index + k]
        values += [-w, -w, degree]
    for a in range(3):
        for b in range(3):
            rows.append(3 * index + a)
            columns.append(3 * index + b)
            values.append(blocks[:, a, b])
    system = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                               shape=(3 * n, 3 * n))
    # The system is symmetric and positive definite, so it pivots on the diagonal. SuperLU's default pivoting
    # took 216 to 310 s on an outfit of 34,535 vertices, against 2 s (2026-11-23), for the same answer.
    solve = splu(system.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                 options={"SymmetricMode": True}).solve
    held = np.einsum("nab,nb->na", blocks, f)

    # Both directions of every edge, for the rings.
    ii, jj, ww = np.concatenate((i, j)), np.concatenate((j, i)), np.concatenate((w, w))
    qd = q[jj] - q[ii]
    made = np.bincount(ii, ww * (qd * qd).sum(axis=1), n)
    p = f.copy()
    for _round in range(ROUNDS):
        # Each ring's best turn and even scale, from its edges as made to its edges now.
        pd = p[jj] - p[ii]
        covariance = np.empty((n, 3, 3))
        for a in range(3):
            for b in range(3):
                covariance[:, a, b] = np.bincount(ii, ww * pd[:, a] * qd[:, b], n)
        u, s, vt = np.linalg.svd(covariance)
        mirrored = _determinants(u) * _determinants(vt) < 0
        u[mirrored, :, 2] *= -1.0
        s[mirrored, 2] *= -1.0
        size = np.clip(np.divide(s.sum(axis=1), made, out=np.ones(n), where=made > 1e-12), BAND[0], BAND[1])
        turn = (u @ vt) * size[:, None, None]
        # Every edge wants to be its vector as made, turned and scaled like the rings at its two ends.
        wanted = 0.5 * (np.einsum("eab,eb->ea", turn[i], qe) + np.einsum("eab,eb->ea", turn[j], qe))
        rhs = held.copy()
        for k in range(3):
            rhs[:, k] += np.bincount(i, w * wanted[:, k], n) - np.bincount(j, w * wanted[:, k], n)
        p = solve(rhs.reshape(-1)).reshape(n, 3)

    move = p - f
    move[np.bincount(ii, minlength=n) == 0] = 0.0
    length = np.linalg.norm(move, axis=1)
    over = length > LIMIT
    move[over] *= (LIMIT / length[over])[:, None]
    return fitted + surface.spread(move)


# -----------------------------------------------------------------------------
# The two measures that decide whether a mesh keeps the eased result

def _edge_ratios(surface, before, after, scale):
    """Per welded edge: its length in ``after`` over its length in ``before`` at ``scale`` (a row per welded
    vertex each), and whether it counts (at least EDGE_FLOOR long in ``before`` at ``scale``)."""
    i, j = surface.edges[:, 0], surface.edges[:, 1]
    made = np.linalg.norm(before[i] - before[j], axis=1) * scale
    ratio = np.linalg.norm(after[i] - after[j], axis=1) / np.maximum(made, 1e-12)
    return ratio, made >= EDGE_FLOOR


def _ring_shares(surface, before, after):
    """`ring_shares` on positions per welded vertex."""
    n = surface.count
    shares = np.full(n, np.nan)
    if not len(surface.edges):
        return shares
    i = np.concatenate((surface.edges[:, 0], surface.edges[:, 1]))
    j = np.concatenate((surface.edges[:, 1], surface.edges[:, 0]))
    p = before[j] - before[i]
    q = after[j] - after[i]
    covariance = np.empty((n, 3, 3))
    for a in range(3):
        for b in range(3):
            covariance[:, a, b] = np.bincount(i, q[:, a] * p[:, b], n)
    pp = np.bincount(i, (p * p).sum(axis=1), n)
    qq = np.bincount(i, (q * q).sum(axis=1), n)
    count = np.maximum(np.bincount(i, minlength=n), 1)
    # The best turn is a mirror where the covariance has a negative determinant: its smallest singular value
    # then counts negative.
    s = np.linalg.svd(covariance, compute_uv=False)
    s[_determinants(covariance) < 0, 2] *= -1.0
    trace = s.sum(axis=1)
    sized = pp > 0.0
    leftover = np.sqrt(np.maximum(qq - np.divide(trace * trace, pp, out=np.zeros(n), where=sized), 0.0) / count)
    ring = np.sqrt(qq / count)
    valid = (np.bincount(i, minlength=n) >= 3) & sized
    shares[valid] = (leftover / np.maximum(ring, 1e-12))[valid]
    return shares


def ring_shares(surface, original, positions):
    """Per welded vertex of ``surface``: how far its ring of edges in ``positions`` is from a turned, evenly
    scaled copy of what it was in ``original`` (both a row per point). The leftover per edge after the best
    turn and even scale (root mean square), over the ring's own edge length in ``positions``: 0 for a ring
    that kept its shape exactly, 0.1 for edges off by a tenth of their length. nan for a vertex with fewer
    than three edges. Every welded edge counts, however short."""
    return _ring_shares(surface, surface.gather(original), surface.gather(positions))


def worst_edge(surface, original, positions, scale, mask=None):
    """The longest edge of ``surface`` in ``positions`` as a factor of its length in ``original`` at ``scale``
    (both a row per point). Only welded edges at least EDGE_FLOOR long in ``original`` at ``scale`` count;
    with ``mask`` (per welded vertex), only those with both ends in it. 0.0 when no edge counts."""
    if not len(surface.edges):
        return 0.0
    ratio, counts = _edge_ratios(surface, surface.gather(original), surface.gather(positions), scale)
    if mask is not None:
        counts = counts & mask[surface.edges[:, 0]] & mask[surface.edges[:, 1]]
    return float(ratio[counts].max()) if counts.any() else 0.0


@dataclass
class Settled:
    """What `settle` decided: the ``positions`` to write (all meshes stacked), and per mesh whether the eased
    result is used (``kept``), its uneven patches in ``positions`` (``uneven``) and its welded vertices with
    at least three edges (``rings``). ``seconds`` is how long it took."""
    positions: np.ndarray
    kept: list
    uneven: list
    rings: list
    seconds: float


def _mesh_groups(merge, mesh_of, meshes):
    """The group of each of ``meshes`` meshes: those sharing a welded vertex (``merge`` and ``mesh_of`` per
    point) are in one."""
    group = list(range(meshes))

    def root(k):
        while group[k] != k:
            k = group[k]
        return k

    if len(merge):
        lowest = np.full(int(merge.max()) + 1, meshes, dtype=np.int64)
        np.minimum.at(lowest, merge, mesh_of)
        shared = lowest[merge] != mesh_of
        for a, b in np.unique(np.stack((lowest[merge][shared], mesh_of[shared]), axis=1), axis=0):
            a, b = root(int(a)), root(int(b))
            group[max(a, b)] = min(a, b)
    return np.array([root(k) for k in range(meshes)], dtype=np.int64)


def settle(original, fitted, tris, sizes, scale, body_points=None, body_normals=None):
    """Ease lined up meshes (`ease`) and keep, per mesh, the eased result only where it is no worse than what
    went in. ``original`` and ``fitted`` are the meshes as made and as lined up, stacked, ``tris`` index into
    them, ``sizes`` is each mesh's number of points, in order, and ``scale`` is the scale Line Up gave the
    model: the meshes as made count at that scale.

    Meshes sharing welded vertices decide together. They keep the eased positions only if those are all
    finite, their worst edge (`worst_edge`) is not longer than in ``fitted`` and they have no more uneven
    patches (rings over UNEVEN, `ring_shares`); otherwise all their points keep ``fitted``. Returns a
    Settled.

    Small loose parts (studs, buttons) are eased like the rest. Fit Shape moves them the rigid way from where
    the bones put them, and the bones squash a part weighted to two of them; keeping that shape here left
    every uneven patch on them (405 on one outfit, against none with them eased, 2026-11-24)."""
    started = time.perf_counter()
    original = np.asarray(original, dtype=np.float64).reshape(-1, 3)
    fitted = np.asarray(fitted, dtype=np.float64).reshape(-1, 3)
    sizes = np.asarray(sizes, dtype=np.int64).reshape(-1)
    meshes = len(sizes)
    # Welded at Line Up's scale, like every other length here: the pass is the same whatever size the model
    # was imported at.
    surface = Surface(original * scale, tris)
    eased = np.array(ease(surface, original, fitted, scale, body_points, body_normals), dtype=np.float64)
    mesh_of = np.repeat(np.arange(meshes), sizes)
    group = _mesh_groups(surface.merge, mesh_of, meshes)
    point_group = group[mesh_of]

    # Numbers that aren't finite are never used, and never reach the measures (their SVDs would fail).
    finite = np.ones(meshes, dtype=bool)
    finite[point_group[~np.isfinite(eased).all(axis=1)]] = False
    eased[~finite[point_group]] = fitted[~finite[point_group]]

    before = surface.gather(original)
    vertex_group = np.zeros(surface.count, dtype=np.int64)
    vertex_group[surface.merge] = point_group
    edge_group = vertex_group[surface.edges[:, 0]]
    worst, uneven, shares = [], [], []
    for positions in (fitted, eased):
        after = surface.gather(positions)
        ratio, counts = _edge_ratios(surface, before, after, scale)
        longest = np.zeros(meshes)
        np.maximum.at(longest, edge_group[counts], ratio[counts])
        worst.append(longest)
        shares.append(_ring_shares(surface, before, after))
        with np.errstate(invalid="ignore"):
            uneven.append(np.bincount(vertex_group[shares[-1] > UNEVEN], minlength=meshes))
    kept = finite & (worst[1] <= worst[0] + 1e-9) & (uneven[1] <= uneven[0])
    kept = kept[group]
    positions = np.where(kept[mesh_of][:, None], eased, fitted)

    # Each mesh's rings and uneven patches in what is returned: a welded vertex counts for every mesh with a
    # point there.
    final = np.where(kept[vertex_group], shares[1], shares[0])
    pairs = np.unique(mesh_of * max(surface.count, 1) + surface.merge)
    mesh, vertex = pairs // max(surface.count, 1), pairs % max(surface.count, 1)
    rings = np.bincount(mesh[np.isfinite(final[vertex])], minlength=meshes)
    with np.errstate(invalid="ignore"):
        patches = np.bincount(mesh[final[vertex] > UNEVEN], minlength=meshes)
    return Settled(positions, [bool(k) for k in kept], [int(k) for k in patches], [int(k) for k in rings],
                   time.perf_counter() - started)
