"""Core tests of Line Up's easing pass (magic_fit/easing.py): arrays only, no scene."""
import os
import sys
import traceback

import bpy  # noqa: F401  (run inside Blender)
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)

from magic_fit import easing  # noqa: E402
from magic_fit.robust_transfer import dependencies  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def cylinder(radius, around=180, along=120, low=0.0, high=0.4):
    """Points and outward unit normals of a tube around Z: the body."""
    angle = np.linspace(0, 2 * np.pi, around, endpoint=False)
    z = np.linspace(low, high, along)
    a, zz = np.meshgrid(angle, z, indexing="ij")
    points = np.stack([radius * np.cos(a).ravel(), radius * np.sin(a).ravel(), zz.ravel()], axis=1)
    normals = np.stack([np.cos(a).ravel(), np.sin(a).ravel(), np.zeros(a.size)], axis=1)
    return points, normals


def tube_mesh(radius=0.10, around=180, along=120):
    """The tube of `cylinder` with its triangles, facing out."""
    points, _normals = cylinder(radius, around, along)
    tris = []
    for a in range(around):
        for z in range(along - 1):
            k, n = a * along + z, ((a + 1) % around) * along + z
            tris += [(k, n, k + 1), (k + 1, n, n + 1)]
    return points, np.array(tris)


def patch(radius, step=0.005, span=np.radians(120), low=0.05, high=0.35):
    """A cloth patch of 5 mm cells on a tube of ``radius``: points, triangles, (columns, rows)."""
    cols = int(radius * span / step) + 1
    rows = int((high - low) / step) + 1
    angle = np.linspace(-span / 2, span / 2, cols)
    z = np.linspace(low, high, rows)
    a, zz = np.meshgrid(angle, z, indexing="ij")
    points = np.stack([radius * np.cos(a).ravel(), radius * np.sin(a).ravel(), zz.ravel()], axis=1)
    tris = []
    for c in range(cols - 1):
        for r in range(rows - 1):
            k = c * rows + r
            tris += [(k, k + rows, k + 1), (k + 1, k + rows, k + rows + 1)]
    return points, np.array(tris), (cols, rows)


def radius_of(points):
    return np.hypot(points[:, 0], points[:, 1])


def edge_worst(before, after, tris, scale=1.0):
    """The longest edge of at least 3 mm, as a factor of its length before (the tests' own measure)."""
    edges = np.unique(np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1), axis=0)
    length = np.linalg.norm(before[edges[:, 0]] - before[edges[:, 1]], axis=1)
    ratio = np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) / (length * scale)
    return float(ratio[length >= 0.003].max())


def pulled(cloth):
    """The patch with its upper half pulled 5 mm up: one row of edges twice as long."""
    fitted = cloth.copy()
    fitted[cloth[:, 2] > 0.2, 2] += 0.005
    return fitted


BODY, BODY_NORMALS = cylinder(0.10)
CLOTH, TRIS, (COLS, ROWS) = patch(0.105)


def test_available():
    check(easing.unavailable() is None, "easing: SciPy is there")
    dependencies.missing()
    saved = dependencies._missing
    try:
        dependencies._missing = ["SciPy"]
        text = easing.unavailable()
        check(isinstance(text, str) and "SciPy" in text, "easing: without SciPy it says why ({})".format(text))
        dependencies._missing = ["robust-laplacian"]
        check(easing.unavailable() is None, "easing: robust-laplacian missing alone doesn't stop it")
    finally:
        dependencies._missing = saved


def test_surface():
    # Two triangles sharing an edge, given as six separate corners: four welded vertices, five edges.
    points = 0.01 * np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
    surface = easing.Surface(points, np.array([(0, 1, 2), (3, 4, 5)]))
    check(surface.count == 4 and len(surface.edges) == 5, "surface: corners at one spot are one vertex")
    check(surface.merge[1] == surface.merge[3] and surface.merge[2] == surface.merge[5], "surface: the seam is welded")
    values = np.arange(18, dtype=float).reshape(6, 3)
    check(np.allclose(surface.gather(values)[surface.merge[1]], (values[1] + values[3]) / 2.0),
          "surface: gather takes the mean of a welded vertex's points")
    check(np.allclose(surface.spread(surface.gather(points)), points), "surface: spread gives every point its vertex's value")


def test_similarity_is_left_alone():
    angle = 0.6
    turn = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    shift = np.array([0.3, -0.2, 1.0])
    fitted = 0.8 * CLOTH @ turn.T + shift
    out = easing.ease(easing.Surface(CLOTH, TRIS), CLOTH, fitted, 0.8, 0.8 * BODY @ turn.T + shift, BODY_NORMALS @ turn.T)
    check(np.abs(out - fitted).max() < 1e-6, "ease: a turned, evenly scaled copy is left alone")


def test_pulled_row_is_eased():
    fitted = pulled(CLOTH)
    out = easing.ease(easing.Surface(CLOTH, TRIS), CLOTH, fitted, 1.0, BODY, BODY_NORMALS)
    before, after = edge_worst(CLOTH, fitted, TRIS), edge_worst(CLOTH, out, TRIS)
    check(abs(before - 2.0) < 1e-6 and after < 1.3, "ease: a row twice as long ends at {:.2f}".format(after))
    off = np.abs(radius_of(out) - radius_of(fitted)).max()
    check(off < 0.0002, "ease: its vertices slide along the skin ({:.3f} mm off it)".format(1000 * off))
    check(np.linalg.norm(out - fitted, axis=1).max() <= easing.LIMIT + 1e-9, "ease: no vertex moves farther than 2 cm")


def test_grown_body_keeps_fit():
    # The body 20 % wider and the cloth with it: a fit that is meant stays.
    grown, grown_normals = cylinder(0.12)
    fitted = CLOTH * [1.2, 1.2, 1.0]
    out = easing.ease(easing.Surface(CLOTH, TRIS), CLOTH, fitted, 1.0, grown, grown_normals)
    tall = (out[:, 2].max() - out[:, 2].min()) / (CLOTH[:, 2].max() - CLOTH[:, 2].min())
    check(np.abs(radius_of(out) - radius_of(fitted)).max() < 0.0002 and abs(tall - 1.0) < 0.03,
          "ease: cloth grown with the body stays on it (length x {:.3f})".format(tall))


def test_without_a_body():
    fitted = pulled(CLOTH)
    surface = easing.Surface(CLOTH, TRIS)
    alone = easing.ease(surface, CLOTH, fitted, 1.0)
    far = easing.ease(surface, CLOTH, fitted, 1.0, BODY + [5.0, 0.0, 0.0], BODY_NORMALS)
    check(np.isfinite(alone).all() and edge_worst(CLOTH, alone, TRIS) < 1.6, "ease: works without a body")
    check(np.abs(far - alone).max() < 1e-9, "ease: a body 5 m away counts as none")


def test_odd_meshes():
    empty = np.zeros((0, 3))
    out = easing.ease(easing.Surface(empty, np.zeros((0, 3), dtype=np.int64)), empty, empty, 1.0)
    check(out.shape == (0, 3), "ease: an empty mesh comes back empty")
    # A stray vertex, a copy of vertex 0 used by its own triangle, and a triangle with two equal corners.
    stray, copy = len(CLOTH), len(CLOTH) + 1
    points = np.concatenate((CLOTH, [[0.5, 0.5, 0.5]], CLOTH[:1]))
    tris = np.concatenate((TRIS, [[0, 1, 1], [copy, ROWS, 1]]))
    fitted = pulled(points)
    out = easing.ease(easing.Surface(points, tris), points, fitted, 1.0, BODY, BODY_NORMALS)
    check(out.shape == points.shape and np.isfinite(out).all(), "ease: odd meshes give finite positions")
    check(np.abs(out[stray] - fitted[stray]).max() < 1e-12, "ease: a vertex without edges stays where it is")
    check(np.abs(out[copy] - out[0]).max() < 1e-9, "ease: vertices at one spot stay together")
    loose = easing.ease(easing.Surface(CLOTH, np.zeros((0, 3), dtype=np.int64)), CLOTH, fitted[:len(CLOTH)], 1.0)
    check(np.abs(loose - fitted[:len(CLOTH)]).max() == 0.0, "ease: a mesh without faces is left alone")


def split_patch(at):
    """The patch as two meshes cut along column ``at``, each with its own copy of that column."""
    first = np.arange((at + 1) * ROWS)
    second = np.arange(at * ROWS, COLS * ROWS)
    points = np.concatenate((CLOTH[first], CLOTH[second]))
    left = TRIS[(TRIS < (at + 1) * ROWS).all(axis=1)]
    right = TRIS[(TRIS >= at * ROWS).all(axis=1)] - at * ROWS + len(first)
    return points, np.concatenate((left, right)), [len(first), len(second)]


def with_ease(fake, run):
    real = easing.ease
    easing.ease = lambda *args, **kwargs: fake(real, *args, **kwargs)
    try:
        return run()
    finally:
        easing.ease = real


def test_measures():
    surface = easing.Surface(CLOTH, TRIS)
    fitted = pulled(CLOTH)
    check(abs(easing.worst_edge(surface, CLOTH, fitted, 1.0) - 2.0) < 1e-6, "measure: the pulled row's worst edge is 2.0")
    check(abs(easing.worst_edge(surface, CLOTH, 2.0 * fitted, 2.0) - 2.0) < 1e-6, "measure: Line Up's scale is taken out")
    check(easing.worst_edge(surface, CLOTH, fitted, 1.0, np.zeros(surface.count, dtype=bool)) == 0.0,
          "measure: no edge in the mask gives 0")
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shares = easing.ring_shares(surface, CLOTH, 0.8 * CLOTH @ turn.T)
    # The share is sqrt(1 - trace^2 / (pp qq)): rounding leaves about 1e-8 where it is exactly 0.
    check(int(np.isfinite(shares).sum()) == 2682 and np.nanmax(shares) < 1e-6,
          "measure: 2682 rings, none uneven in a turned, evenly scaled copy ({:.1e} at most)".format(np.nanmax(shares)))
    check(int((easing.ring_shares(surface, CLOTH, fitted) > easing.UNEVEN).sum()) == 88,
          "measure: the pulled row has 88 uneven patches")
    sheared = CLOTH.copy()
    sheared[:, 2] += 0.6 * radius_of(CLOTH) * np.arctan2(CLOTH[:, 1], CLOTH[:, 0])
    check(int((easing.ring_shares(surface, CLOTH, sheared) > easing.UNEVEN).sum()) == 2682,
          "measure: every ring of a sheared patch is uneven")


def test_settle_eases():
    fitted = pulled(CLOTH)
    settled = easing.settle(CLOTH, fitted, TRIS, [len(CLOTH)], 1.0, BODY, BODY_NORMALS)
    check(settled.kept == [True] and edge_worst(CLOTH, settled.positions, TRIS) < 1.3, "settle: the eased result is used")
    check(settled.uneven == [0] and settled.rings == [2682] and settled.seconds >= 0.0,
          "settle: it counts each mesh's rings and uneven patches")


def test_settle_keeps_input_when_worse():
    fitted = pulled(CLOTH)

    def worse(real, surface, original, fitted, scale, body_points=None, body_normals=None):
        out = fitted.copy()
        out[original[:, 2] > 0.25, 2] += 0.01
        return out

    settled = with_ease(worse, lambda: easing.settle(CLOTH, fitted, TRIS, [len(CLOTH)], 1.0, BODY, BODY_NORMALS))
    check(settled.kept == [False] and np.array_equal(settled.positions, fitted), "settle: a worse result is dropped")
    check(settled.uneven == [88], "settle: the uneven patches are those of what it returns")


def test_settle_per_mesh():
    # A second patch a meter up, away from the first: its own group.
    count = len(CLOTH)
    points = np.concatenate((CLOTH, CLOTH + [0.0, 0.0, 1.0]))
    tris = np.concatenate((TRIS, TRIS + count))
    fitted = pulled(CLOTH)
    fitted = np.concatenate((fitted, fitted + [0.0, 0.0, 1.0]))

    def half_worse(real, surface, original, fitted, scale, body_points=None, body_normals=None):
        out = real(surface, original, fitted, scale, body_points, body_normals)
        out[original[:, 2] > 1.25, 2] += 0.01
        return out

    settled = with_ease(half_worse, lambda: easing.settle(points, fitted, tris, [count, count], 1.0, BODY, BODY_NORMALS))
    check(settled.kept == [True, False] and np.array_equal(settled.positions[count:], fitted[count:]),
          "settle: each mesh decides for itself")
    check(edge_worst(CLOTH, settled.positions[:count], TRIS) < 1.3, "settle: the other mesh is eased")


def test_settle_welded_meshes_decide_together():
    points, tris, sizes = split_patch(COLS // 2)
    fitted = pulled(points)

    def half_worse(real, surface, original, fitted, scale, body_points=None, body_normals=None):
        out = real(surface, original, fitted, scale, body_points, body_normals)
        second = np.arange(len(original)) >= sizes[0]
        out[second & (original[:, 2] > 0.25), 2] += 0.01
        return out

    settled = with_ease(half_worse, lambda: easing.settle(points, fitted, tris, sizes, 1.0, BODY, BODY_NORMALS))
    check(settled.kept == [False, False] and np.array_equal(settled.positions, fitted),
          "settle: meshes that share welded vertices decide together")
    seam = np.abs(settled.positions[sizes[0] - ROWS:sizes[0]] - settled.positions[sizes[0]:sizes[0] + ROWS]).max()
    check(seam < 1e-9, "settle: their seam stays closed")


def test_settle_loose_parts():
    # A stud beside the cloth is eased like the rest: where Line Up only moved it, it stays as it is; where
    # Line Up squashed it, it gets its own shape back.
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    middle = np.array([0.12, 0.0, 0.2])
    stud = middle + 0.006 * corners
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
             (1, 5, 7), (1, 7, 3)]
    count = len(CLOTH)
    points = np.concatenate((CLOTH, stud))
    tris = np.concatenate((TRIS, np.array(faces) + count))
    moved = np.concatenate((pulled(CLOTH), stud + [0.0, 0.0, 0.003]))
    settled = easing.settle(points, moved, tris, [count + 8], 1.0, BODY, BODY_NORMALS)
    check(settled.kept == [True] and np.abs(settled.positions[count:] - moved[count:]).max() < 1e-9,
          "settle: a small loose part that only moved stays as it is")
    squashed = np.concatenate((pulled(CLOTH), middle + 0.006 * corners * [1.0, 1.0, 0.6]))
    settled = easing.settle(points, squashed, tris, [count + 8], 1.0, BODY, BODY_NORMALS)
    tall = [np.ptp(part[:, 2]) / 0.012 for part in (squashed[count:], settled.positions[count:])]
    check(settled.kept == [True] and tall[1] > tall[0] + 0.1,
          "settle: a squashed one gets its shape back ({:.2f} of its height, from {:.2f})".format(tall[1], tall[0]))


def test_settle_not_finite():
    fitted = pulled(CLOTH)

    def broken(real, surface, original, fitted, scale, body_points=None, body_normals=None):
        out = real(surface, original, fitted, scale, body_points, body_normals)
        out[5] = np.nan
        return out

    settled = with_ease(broken, lambda: easing.settle(CLOTH, fitted, TRIS, [len(CLOTH)], 1.0, BODY, BODY_NORMALS))
    check(settled.kept == [False] and np.array_equal(settled.positions, fitted), "settle: numbers that aren't finite are never used")
    empty = easing.settle(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), [0], 1.0)
    check(empty.positions.shape == (0, 3) and empty.kept == [True] and empty.uneven == [0] and empty.rings == [0],
          "settle: an empty mesh settles to nothing")


def test_import_size():
    # The same cloth made 100 times smaller or larger, with the scale that brings it back to its size: the pass
    # takes its lengths at that scale, so it does the same.
    fitted = pulled(CLOTH)
    reference = easing.settle(CLOTH, fitted, TRIS, [len(CLOTH)], 1.0, BODY, BODY_NORMALS)
    surface = easing.Surface(CLOTH, TRIS)
    # At 0.001 times its size the cloth's cells are 5 um, under the weld's 10 um: welded as made, its vertices
    # would merge.
    for size in (0.001, 0.01, 100.0):
        settled = easing.settle(size * CLOTH, fitted, TRIS, [len(CLOTH)], 1.0 / size, BODY, BODY_NORMALS)
        apart = np.abs(settled.positions - reference.positions).max()
        check(settled.kept == reference.kept and apart < 1e-7,
              "settle: cloth made {:g} times its size is eased the same ({:.1e} m apart)".format(size, apart))
        check(settled.rings == reference.rings and settled.uneven == reference.uneven,
              "settle: made {:g} times its size, it has the same rings and uneven patches".format(size))
        worst = easing.worst_edge(surface, size * CLOTH, fitted, 1.0 / size)
        check(abs(worst - 2.0) < 1e-6, "measure: made {:g} times its size, edges count by their length at the scale ({:.3f})".format(
            size, worst))


def test_bench_metrics():
    sys.path.insert(0, os.path.join(ROOT, "tools", "lineup_bench"))
    import metrics
    fitted = pulled(CLOTH)
    row = metrics.structure(CLOTH, fitted, TRIS, 1.0)
    check(row["over_1.5x"] == 87 and row["under_0.67x"] == 0 and abs(row["ratio_max"] - 2.0) < 1e-6 and
          row["rings_over_0.25"] == 88 and row["tear_mm_max"] == 0.0 and row["flipped"] == 0,
          "bench: the pulled row measures as in the spike ({})".format(row))
    check(row["rings_over_0.25"] == int((easing.ring_shares(easing.Surface(CLOTH, TRIS), CLOTH, fitted) > easing.UNEVEN).sum()),
          "bench: its uneven patches are the add-on's")
    gaps = metrics.gap_stats(CLOTH, *tube_mesh())
    check(abs(gaps["gap_mm_p50"] - 5.0) < 0.2 and gaps["inside_over_5mm_share"] == 0.0,
          "bench: cloth 5 mm off the body measures 5 mm ({})".format(gaps))


def test_bench_fit_measures():
    sys.path.insert(0, os.path.join(ROOT, "tools", "lineup_bench"))
    import metrics
    # Cloth 5 mm off a tube of 10 cm. On a tube of 12 cm: 5 mm off it keeps its room, 2 mm off it doesn't.
    source, source_tris = tube_mesh(0.10)
    target, target_tris = tube_mesh(0.12)
    room = metrics.Looseness(CLOTH, 1.0, source, source_tris, target, target_tris)
    kept = room.measure(CLOTH * [0.125 / 0.105, 0.125 / 0.105, 1.0])
    lost = room.measure(CLOTH * [0.122 / 0.105, 0.122 / 0.105, 1.0])
    check(kept["near_vertices"] == len(CLOTH) and kept["kept_within_2mm"] == 1.0 and lost["kept_within_2mm"] == 0.0,
          "bench: cloth that keeps its 5 mm keeps its room, cloth 3 mm closer doesn't ({}, {})".format(kept, lost))
    # The tube, a meter up, stands in for a chest: its front between 1.13 and 1.32 m high, facing -Y. The source
    # body grows from 10 to 12 cm; the cloth, made around +X, is turned to the front and stands at 1.05 to 1.35 m.
    up = np.array([0.0, 0.0, 1.0])
    body, body_tris = tube_mesh(0.10)
    grown, grown_tris = tube_mesh(0.12)
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    cloth = CLOTH @ turn.T + up
    cover = metrics.Coverage(body + up, body_tris, grown + up, cloth, TRIS, grown + up, grown_tris)
    there = cover.measure(cloth * [0.125 / 0.105, 0.125 / 0.105, 1.0], TRIS)
    gone = cover.measure(cloth + up, TRIS)
    # The cloth's two side edges lie exactly on columns of the tube, where a ray can pass the edge: under 5 %.
    check(there["chest_front_spots"] > 50 and there["chest_front_covered"] >= 0.95 and gone["chest_front_covered"] == 0.0,
          "bench: a chest the cloth still lies over is covered, one it left is bare ({}, {})".format(there, gone))


def main():
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        try:
            test()
        except Exception:
            FAILURES.append(test.__name__ + " raised")
            traceback.print_exc()
    print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
    sys.exit(1 if FAILURES else 0)


main()
