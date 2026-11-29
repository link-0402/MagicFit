"""Headless tests for Restore Structure (`magic_fit.restoring`, and the Take Snapshot, Restore Structure and
Discard Snapshot buttons on the Mesh Repair tab), with meshes merged, cut and deleted by Blender's own operators.

Run from the repository root:
    blender -b --factory-startup --python tests/test_restore_core.py
"""

import math
import os
import sys
import traceback

import bmesh
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)

import magic_fit  # noqa: E402
from magic_fit import restoring  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


STEP = 0.004
REACH = 0.01


def grid(columns, rows, place):
    """A grid of ``columns`` x ``rows`` vertices at ``place(i, j)``, in triangles: (positions, triangles, index)."""
    co = np.array([place(i, j) for i in range(columns) for j in range(rows)], dtype=np.float64)
    index = np.arange(len(co)).reshape(columns, rows)
    a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    return co, np.concatenate((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1))), index


def join(*pieces):
    co, tris, first = [], [], 0
    for piece_co, piece_tris in pieces:
        co.append(piece_co)
        tris.append(piece_tris + first)
        first += len(piece_co)
    return np.concatenate(co), np.concatenate(tris)


def sheet(size=31):
    """A flat sheet in the XY plane, 12 cm across."""
    return grid(size, size, lambda i, j: (i * STEP, j * STEP, 0.0))


def split_sheet(size=16):
    """A flat sheet split down the middle like a UV seam: (positions, triangles, the seam's vertex pairs)."""
    left_co, left_tris, left = grid(size, size, lambda i, j: ((i - size + 1) * STEP, j * STEP, 0.0))
    right_co, right_tris, right = grid(size, size, lambda i, j: (i * STEP, j * STEP, 0.0))
    co, tris = join((left_co, left_tris), (right_co, right_tris))
    return co, tris, np.stack((left[-1], right[0] + len(left_co)), axis=1)


def refit(co):
    """A smooth change of shape, like fitting a larger body: 1.4 times as wide, and bent round a cylinder."""
    radius = 0.15
    angle = co[:, 0] * 1.4 / radius
    return np.stack((np.sin(angle) * (radius + co[:, 2]), co[:, 1] * 1.1, np.cos(angle) * (radius + co[:, 2])), axis=1)


def identity_ids(tris):
    """The arrays `restoring.match` takes for a mesh of triangles, numbered as when its snapshot was taken."""
    face = np.repeat(np.arange(len(tris)), 3)
    return face, tris.reshape(-1)


# -----------------------------------------------------------------------------
# Which vertex is which

def test_match_unchanged():
    co, tris, _index = sheet(5)
    face, vertex = identity_ids(tris)
    found = restoring.match(face, vertex, face, vertex, np.arange(len(vertex)), np.arange(len(tris)))
    check(np.array_equal(found.corner, np.arange(len(vertex))) and np.array_equal(found.face, np.arange(len(tris))),
          "an unchanged mesh matches its snapshot corner for corner")
    check(len(found.pairs) == len(co) and not len(found.merged) and not len(found.collapsed),
          "every vertex is found once, none merged, no face collapsed")


def test_match_merged():
    co, tris, seam = split_sheet(4)
    face, vertex = identity_ids(tris)
    # Merge by Distance: the right copies of the seam become the left ones, the numbers of the corners stay.
    merged = vertex.copy()
    for left, right in seam.tolist():
        merged[merged == right] = left
    found = restoring.match(face, vertex, face, merged, np.arange(len(vertex)), np.arange(len(tris)))
    check(sorted(found.merged.tolist()) == sorted(seam[:, 0].tolist()),
          "after a merge, the vertices that hold two snapshot vertices are found ({:d})".format(len(found.merged)))
    held = {tuple(pair) for pair in found.pairs.tolist()}
    check(all((left, right) in held and (left, left) in held for left, right in seam.tolist()),
          "with both of the snapshot's vertices each")
    check(not len(found.collapsed), "no face is taken as collapsed")


def test_match_deleted_and_collapsed():
    co, tris, index = sheet(5)
    face, vertex = identity_ids(tris)
    # One edge is merged away (its two triangles collapse and are removed), and one face is deleted.
    a, b = int(index[2, 2]), int(index[3, 2])
    on_edge = np.flatnonzero(((tris == a).any(axis=1)) & ((tris == b).any(axis=1)))
    deleted = int(np.flatnonzero(~(tris == a).any(axis=1) & ~(tris == b).any(axis=1))[0])
    keep = np.ones(len(tris), dtype=bool)
    keep[on_edge] = False
    keep[deleted] = False
    edited = tris[keep].copy()
    edited[edited == b] = a
    edited_face = np.repeat(np.arange(len(edited)), 3)
    corner_ids = (np.flatnonzero(keep)[:, None] * 3 + np.arange(3)).reshape(-1)
    found = restoring.match(face, vertex, edited_face, edited.reshape(-1), corner_ids, np.flatnonzero(keep))
    check(sorted(found.collapsed.tolist()) == sorted(on_edge.tolist()),
          "faces a merge collapsed are told from a deleted one ({} collapsed, face {} deleted)".format(
              found.collapsed.tolist(), deleted))
    check(found.merged.tolist() == [a], "and the vertex their edge was merged into is found")


def test_match_cut():
    co, tris, _index = sheet(5)
    face, vertex = identity_ids(tris)
    # Subdivide: the pieces of a face carry its number, and new corners carry numbers of other corners.
    edited = np.concatenate((tris, tris[:2]))
    face_ids = np.concatenate((np.arange(len(tris)), [0, 0]))
    corner_ids = np.concatenate((np.arange(len(vertex)), [0, 1, 2, 4, 4, 5]))
    edited_face = np.repeat(np.arange(len(edited)), 3)
    found = restoring.match(face, vertex, edited_face, edited.reshape(-1), corner_ids, face_ids)
    check(found.face[0] == -1 and (found.face[-2:] == -1).all(),
          "faces sharing a number (a face cut in pieces) aren't taken for the snapshot's")
    check((found.face[1:len(tris)] >= 0).all(),
          "the rest still match, also the face whose corner numbers the pieces' new corners repeat")


def test_match_doubled():
    co, tris, _index = sheet(4)
    # A double-sided sheet: the back is a copy of the front on vertices of its own, wound the other way.
    both = np.concatenate((tris, tris[:, ::-1] + len(co)))
    face, vertex = identity_ids(both)
    spots = np.concatenate((np.arange(len(co)), np.arange(len(co))))
    # A merge welds the back onto the front and removes it. One face was deleted before, front and back.
    keep = np.arange(1, len(tris))
    found = restoring.match(face, vertex, np.repeat(np.arange(len(keep)), 3), tris[keep].reshape(-1),
                            (keep[:, None] * 3 + np.arange(3)).reshape(-1), keep, spots)
    check(found.doubled.tolist() == list(range(len(tris) + 1, 2 * len(tris))),
          "faces gone from on top of faces that are still there were removed by a merge ({:d})".format(
              len(found.doubled)))
    check(found.deleted.tolist() == [0, len(tris)] and not len(found.collapsed),
          "a face gone on both sides was deleted")


# -----------------------------------------------------------------------------
# The shape

def test_smooth_change_stays():
    co, tris, _index = sheet()
    stretched = co * np.array([1.5, 0.9, 1.0]) + np.array([0.1, 0.0, 0.3])
    moved = np.linalg.norm(restoring.restore(co, stretched, tris, REACH) - stretched, axis=1).max()
    check(moved < 1e-7, "an even stretch stays exactly as it is ({:.1e} m moved)".format(moved))
    co, tris, index = sheet()
    fitted = refit(co)
    moved = np.linalg.norm(restoring.restore(co, fitted, tris, REACH) - fitted, axis=1)
    inner = index[4:-4, 4:-4].ravel()
    print("      a smooth refit moves {:.3f} mm at most at the border, {:.3f} mm away from it, {:.3f} mm on average"
          .format(moved.max() * 1000, moved[inner].max() * 1000, moved.mean() * 1000))
    check(moved.max() < 0.0005 and moved[inner].max() < 0.0001,
          "a smooth refit (wider, bent round) barely moves: {:.3f} mm at most, at the border, {:.3f} mm away "
          "from it".format(moved.max() * 1000, moved[inner].max() * 1000))


def test_damage_goes():
    co, tris, index = sheet()
    fitted = refit(co)
    rng = np.random.default_rng(7)
    # Vertices shoved about within the surface, as uneven brush strokes leave them.
    shove = rng.uniform(-0.0012, 0.0012, size=(len(co), 2))
    damaged = refit(co + np.stack((shove[:, 0], shove[:, 1], np.zeros(len(co))), axis=1))
    before = np.linalg.norm(damaged - fitted, axis=1)
    restored = restoring.restore(co, damaged, tris, REACH)
    after = np.linalg.norm(restored - fitted, axis=1)
    check(after.mean() < 0.25 * before.mean(),
          "shoved vertices go back into their rows: {:.2f} mm off the clean refit on average, from {:.2f} mm"
          .format(after.mean() * 1000, before.mean() * 1000))
    inner = index[4:-4, 4:-4].ravel()
    check(after[inner].max() < 0.3 * before[inner].max(),
          "away from the border, the worst is {:.2f} mm, from {:.2f} mm".format(
              after[inner].max() * 1000, before[inner].max() * 1000))
    # Rows bunched up over a stretch narrower than Reach.
    bunched = co.copy()
    bunched[:, 0] += 0.0015 * np.sin(co[:, 0] * 2.0 * math.pi / 0.016)
    bunched = refit(bunched)
    before = np.linalg.norm(bunched - fitted, axis=1)
    after = np.linalg.norm(restoring.restore(co, bunched, tris, REACH) - fitted, axis=1)
    check(after[inner].max() < 0.2 * before[inner].max(),
          "bunched rows are spaced evenly again: {:.2f} mm off at most, from {:.2f} mm".format(
              after[inner].max() * 1000, before[inner].max() * 1000))


def test_wide_change_stays():
    co, tris, index = sheet()
    # A bulge 8 cm across, several times Reach: a change of shape, not damage.
    centre = co[index[15, 15]]
    bulge = co.copy()
    bulge[:, 2] += 0.02 * np.exp(-((co - centre) ** 2).sum(axis=1) / (2.0 * 0.02 ** 2))
    restored = restoring.restore(co, bulge, tris, REACH)
    height = restored[index[15, 15], 2]
    check(height > 0.9 * 0.02, "a bulge several times as wide as Reach keeps its height ({:.1f} of 20.0 mm)"
          .format(height * 1000))


def test_only_free_vertices_move():
    co, tris, index = sheet()
    rng = np.random.default_rng(3)
    damaged = co + np.concatenate((rng.uniform(-0.001, 0.001, size=(len(co), 2)), np.zeros((len(co), 1))), axis=1)
    free = np.zeros(len(co), dtype=bool)
    free[index[:15].ravel()] = True
    restored = restoring.restore(co, damaged, tris, REACH, free=free)
    moved = np.linalg.norm(restored - damaged, axis=1)
    check(moved[~free].max() < 1e-7 and moved[free].mean() > 0.0002,
          "only the free vertices move ({:.1e} m the others, {:.2f} mm the free ones on average)".format(
              moved[~free].max(), moved[free].mean() * 1000))


def test_torn_seam_closes():
    co, tris, seam = split_sheet()
    torn = co.copy()
    torn[seam[:, 0], 0] -= 0.0008
    torn[seam[:, 1], 2] += 0.0006
    restored = restoring.restore(co, torn, tris, REACH)
    gap = np.linalg.norm(restored[seam[:, 0]] - restored[seam[:, 1]], axis=1).max()
    check(gap < 1e-9, "vertices at one spot in the snapshot end up at one spot: a torn seam closes ({:.1e} m)"
          .format(gap))


def layers():
    """Two layers 1 mm apart, the upper one finer: (positions, triangles, the lower layer's vertices)."""
    lower_co, lower_tris, _ = grid(31, 31, lambda i, j: (i * STEP, j * STEP, 0.0))
    upper_co, upper_tris, _ = grid(41, 41, lambda i, j: (i * 0.003, j * 0.003, 0.001))
    co, tris = join((lower_co, lower_tris), (upper_co, upper_tris))
    return co, tris, np.arange(len(co)) < len(lower_co)


def test_layers_keep_their_distance():
    co, tris, lower = layers()
    # The lower layer is pushed up through the upper one, over more than Reach.
    pushed = co.copy()
    centre = np.array([0.06, 0.06])
    pushed[lower, 2] += 0.003 * np.exp(-((co[lower, :2] - centre) ** 2).sum(axis=1) / (2.0 * 0.03 ** 2))

    def gap(positions):
        """The upper layer's height over the lower one at its vertices near the middle."""
        from scipy.interpolate import LinearNDInterpolator
        below = LinearNDInterpolator(positions[lower, :2], positions[lower, 2])
        upper = positions[~lower]
        near = np.linalg.norm(upper[:, :2] - centre, axis=1) < 0.04
        return upper[near, 2] - below(upper[near, :2])

    check(gap(pushed).min() < -0.001, "a layer pushed through the one above it ({:.1f} mm through)".format(
        -gap(pushed).min() * 1000))
    alone = gap(restoring.restore(co, pushed, tris, REACH))
    check(alone.min() < 0.0, "stays through it when layers are left to themselves ({:.1f} mm)".format(
        -alone.min() * 1000))
    linked = gap(restoring.restore(co, pushed, tris, REACH, layer_range=0.005))
    check(linked.min() > 0.0005 and linked.max() < 0.0015,
          "comes back under it with Layer Distance: {:.2f} to {:.2f} mm apart (1.00 in the snapshot)".format(
              linked.min() * 1000, linked.max() * 1000))


# -----------------------------------------------------------------------------
# Normals

def test_normals_turn_with_the_surface():
    co, tris, _index = sheet(12)
    rng = np.random.default_rng(5)
    corner_vertex = tris.reshape(-1)
    normals = np.array([0.0, 0.0, 1.0]) + rng.uniform(-0.3, 0.3, size=(len(corner_vertex), 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    angle = math.radians(40.0)
    turn = np.array([[math.cos(angle), 0.0, math.sin(angle)], [0.0, 1.0, 0.0],
                     [-math.sin(angle), 0.0, math.cos(angle)]])
    carried = restoring.carried_normals(co, (co * 1.3) @ turn.T, tris, normals, corner_vertex)
    off = np.degrees(np.arccos(np.clip((carried * (normals @ turn.T)).sum(axis=1), -1.0, 1.0))).max()
    check(off < 0.01, "normals turn with a mesh that is turned and scaled ({:.4f} degrees off)".format(off))
    # Bent round a cylinder, a normal keeps its tilt against the surface.
    fitted = refit(co)
    upright = np.tile([0.0, 0.0, 1.0], (len(corner_vertex), 1))
    carried = restoring.carried_normals(co, fitted, tris, upright, corner_vertex)
    radial = fitted[corner_vertex] * np.array([1.0, 0.0, 1.0])
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    off = np.degrees(np.arccos(np.clip((carried * radial).sum(axis=1), -1.0, 1.0)))
    check(off.max() < 3.0, "and follow it round a bend ({:.2f} degrees off the surface's at most)".format(off.max()))


# -----------------------------------------------------------------------------
# Blender meshes

FOLD = math.radians(40.0)
LEFT = np.array([-0.1, 0.0, 1.0]) / math.hypot(0.1, 1.0)
RIGHT = np.array([math.sin(FOLD), 0.0, math.cos(FOLD)])


def seamed_object(name="Seamed"):
    """The split sheet as an object, its right half folded down 40 degrees at the seam: a UV island and custom
    normals of its own per side, so the seam is a hard edge. Returns (object, positions, triangles, seam pairs)."""
    flat, tris, seam = split_sheet(10)
    left = np.arange(len(flat)) < len(flat) // 2
    co = np.where(left[:, None], flat, np.stack((flat[:, 0] * math.cos(FOLD), flat[:, 1],
                                                 -flat[:, 0] * math.sin(FOLD)), axis=1))
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(co.tolist(), [], tris.tolist())
    uv = mesh.uv_layers.new(name="uv0")
    corner_vertex = np.array([loop.vertex_index for loop in mesh.loops])
    uv.uv.foreach_set("vector", np.stack((flat[corner_vertex, 0] * 4.0 + np.where(left[corner_vertex], 0.3, 0.6),
                                          flat[corner_vertex, 1] * 4.0 + 0.2), axis=1).ravel())
    mesh.shade_smooth()
    mesh.normals_split_custom_set(np.where(left[corner_vertex][:, None], LEFT, RIGHT).tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj, co, tris, seam


def positions(mesh):
    return np.array([vert.co[:] for vert in mesh.vertices])


def corner_normals(mesh):
    return np.array([normal.vector[:] for normal in mesh.corner_normals])


def corner_uvs(mesh):
    return np.array([uv.vector[:] for uv in mesh.uv_layers[0].uv])


def by_number(mesh, values):
    """``values`` per corner of ``mesh`` in the order of its snapshot's corners."""
    numbers = np.array([item.value for item in mesh.attributes[restoring.CORNER_ID].data])
    ordered = np.empty_like(values)
    ordered[numbers] = values
    return ordered


def angles(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0)))


def merge_by_distance(obj, threshold=0.0001):
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=threshold)
    bpy.ops.object.mode_set(mode='OBJECT')


def test_merged_mesh_is_split_again():
    magic_fit.register()
    try:
        obj, co, tris, seam = seamed_object()
        mesh = obj.data
        normals, uvs, edges = corner_normals(mesh), corner_uvs(mesh), len(mesh.edges)
        left = np.array([loop.vertex_index for loop in mesh.loops]) < len(co) // 2
        check(angles(normals, np.where(left[:, None], LEFT, RIGHT)).max() < 0.1,
              "the test mesh has normals of its own on each side of its seam")
        check(bpy.ops.magic_fit.take_snapshot() == {'FINISHED'} and restoring.snapshot_of(obj) is not None,
              "Take Snapshot keeps the mesh")
        merge_by_distance(obj)
        mesh = obj.data
        off = angles(by_number(mesh, corner_normals(mesh)), normals)
        check(len(mesh.vertices) == len(co) - len(seam) and off.max() > 10.0,
              "Merge by Distance welds the seam ({:d} -> {:d} vertices) and loses its hard edge (normals up to "
              "{:.0f} degrees off)".format(len(co), len(mesh.vertices), off.max()))
        # The merged mesh is then turned as a whole, as a refit would turn part of it.
        angle = math.radians(25.0)
        turn = np.array([[math.cos(angle), 0.0, math.sin(angle)], [0.0, 1.0, 0.0],
                         [-math.sin(angle), 0.0, math.cos(angle)]])
        turned = positions(mesh) @ turn.T
        mesh.vertices.foreach_set("co", turned.ravel())
        mesh.update()
        result = bpy.ops.magic_fit.restore_structure()
        mesh = obj.data
        check(result == {'FINISHED'} and len(mesh.vertices) == len(co) and len(mesh.edges) == edges and
              len(mesh.polygons) == len(tris),
              "Restore Structure gives the seam its two rows of vertices back ({:d} vertices, {:d} edges)".format(
                  len(mesh.vertices), len(mesh.edges)))
        check(not mesh.validate(), "the mesh is sound")
        found = restoring._match(mesh, restoring.snapshot_of(obj))
        check(len(found.pairs) == len(co) and not len(found.merged),
              "every vertex is one of the snapshot's again, with its own corners")
        where = np.empty((len(co), 3))
        where[found.pairs[:, 1]] = positions(mesh)[found.pairs[:, 0]]
        moved = np.linalg.norm(where - co @ turn.T, axis=1).max()
        check(moved < 1e-6, "nothing moves, the turn being a change of shape ({:.1e} m)".format(moved))
        off = angles(by_number(mesh, corner_normals(mesh)), normals @ turn.T)
        check(off.max() < 1.0, "the normals are the snapshot's, turned with the mesh: the hard edge is back "
              "({:.2f} degrees off at most)".format(off.max()))
        check(np.abs(by_number(mesh, corner_uvs(mesh)) - uvs).max() < 1e-6, "the UV map is untouched")

        # From Edit Mode with everything selected, the vertices split off count as selected too.
        merge_by_distance(obj)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        result = bpy.ops.magic_fit.restore_structure()
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh = obj.data
        off = angles(by_number(mesh, corner_normals(mesh)), normals @ turn.T)
        check(result == {'FINISHED'} and len(mesh.vertices) == len(co) and off.max() < 1.0,
              "merged again and restored from Edit Mode, both rows of the seam get their normals ({:.2f} degrees "
              "off at most)".format(off.max()))
    finally:
        if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        magic_fit.unregister()


def test_collapsed_and_deleted_faces():
    magic_fit.register()
    try:
        obj, co, tris, seam = seamed_object()
        mesh = obj.data
        uvs = corner_uvs(mesh)
        bpy.ops.magic_fit.take_snapshot()
        # One vertex is moved onto its neighbour, so merging collapses the two faces between them...
        a = int(np.argmin(np.linalg.norm(co - np.array([-0.012, 0.012, 0.0]), axis=1)))
        b = int(np.argmin(np.linalg.norm(co - np.array([-0.016, 0.012, 0.0]), axis=1)))
        mesh.vertices[a].co = mesh.vertices[b].co
        # ...and three faces at a corner are deleted on purpose.
        corner = np.argsort(np.linalg.norm(co[tris].mean(axis=1) - co.max(axis=0), axis=1))[:3]
        bpy.ops.object.mode_set(mode='EDIT')
        bm = bmesh.from_edit_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[int(face)] for face in corner], context='FACES')
        bmesh.update_edit_mesh(mesh)
        bpy.ops.object.mode_set(mode='OBJECT')
        merge_by_distance(obj)
        mesh = obj.data
        collapsed = len(tris) - 3 - len(mesh.polygons)
        check(collapsed == 2, "merging a vertex into its neighbour collapses the faces between them ({:d})".format(
            collapsed))
        result = bpy.ops.magic_fit.restore_structure()
        mesh = obj.data
        check(result == {'FINISHED'} and len(mesh.polygons) == len(tris) - 3,
              "Restore Structure makes the collapsed faces again, and the deleted ones stay deleted ({:d} faces)"
              .format(len(mesh.polygons)))
        check(not mesh.validate(), "the mesh is sound")
        found = restoring._match(mesh, restoring.snapshot_of(obj))
        check((found.face >= 0).all() and not len(found.merged), "every face is the snapshot's")
        where = np.full((len(co), 3), np.nan)
        where[found.pairs[:, 1]] = positions(mesh)[found.pairs[:, 0]]
        apart = np.linalg.norm(where[a] - where[b])
        check(apart > 0.5 * STEP, "the two vertices are apart again ({:.1f} mm, {:.1f} in the snapshot)".format(
            apart * 1000, STEP * 1000))
        numbers = np.array([item.value for item in mesh.attributes[restoring.CORNER_ID].data])
        check(np.abs(corner_uvs(mesh) - uvs[numbers]).max() < 1e-6, "the faces made again have their UVs")
    finally:
        magic_fit.unregister()


def test_double_sided_mesh():
    magic_fit.register()
    try:
        co, tris, _index = sheet(8)
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        mesh = bpy.data.meshes.new("Double")
        mesh.from_pydata(np.concatenate((co, co)).tolist(), [],
                         np.concatenate((tris, tris[:, ::-1] + len(co))).tolist())
        group_weights = np.linspace(0.1, 0.9, len(co))
        obj = bpy.data.objects.new("Double", mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        group = obj.vertex_groups.new(name="j_kosi")
        for vertex, weight in enumerate(np.concatenate((group_weights, group_weights)).tolist()):
            group.add([vertex], weight, 'REPLACE')
        bpy.ops.magic_fit.take_snapshot()
        merge_by_distance(obj)
        mesh = obj.data
        check(len(mesh.polygons) == len(tris) and len(mesh.vertices) == len(co),
              "Merge by Distance removes the back of a double-sided mesh ({:d} of {:d} faces left)".format(
                  len(mesh.polygons), 2 * len(tris)))
        result = bpy.ops.magic_fit.restore_structure()
        mesh = obj.data
        check(result == {'FINISHED'} and len(mesh.polygons) == 2 * len(tris) and len(mesh.vertices) == 2 * len(co),
              "Restore Structure makes it again, on vertices of its own ({:d} faces, {:d} vertices)".format(
                  len(mesh.polygons), len(mesh.vertices)))
        check(not mesh.validate(), "the mesh is sound")
        found = restoring._match(mesh, restoring.snapshot_of(obj))
        check((found.face >= 0).all() and len(found.pairs) == 2 * len(co) and not len(found.doubled),
              "every face and vertex is the snapshot's")
        weights = np.zeros(2 * len(co))
        weights[found.pairs[:, 1]] = [mesh.vertices[int(vertex)].groups[0].weight for vertex in found.pairs[:, 0]]
        check(np.abs(weights - np.concatenate((group_weights, group_weights))).max() < 1e-6,
              "the new vertices have the weights of the vertices they lie on")
    finally:
        magic_fit.unregister()


def test_selection_and_shape_keys():
    magic_fit.register()
    try:
        obj, co, tris, seam = seamed_object()
        obj.shape_key_add(name="Basis", from_mix=False)
        key = obj.shape_key_add(name="Fit", from_mix=False)
        key.value = 1.0
        obj.active_shape_key_index = 1
        bpy.ops.magic_fit.take_snapshot()
        rng = np.random.default_rng(11)
        damaged = co + np.concatenate((rng.uniform(-0.001, 0.001, size=(len(co), 2)), np.zeros((len(co), 1))), axis=1)
        obj.data.shape_keys.key_blocks["Fit"].data.foreach_set("co", damaged.ravel())
        obj.data.update()
        chosen = co[:, 1] > 0.02
        bpy.ops.object.mode_set(mode='EDIT')
        bm = bmesh.from_edit_mesh(obj.data)
        bm.select_mode = {'VERT'}
        for vert in bm.verts:
            vert.select_set(bool(chosen[vert.index]))
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        result = bpy.ops.magic_fit.restore_structure()
        check(result == {'FINISHED'} and bpy.context.mode == 'EDIT_MESH', "Restore Structure works from Edit Mode")
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh = obj.data
        fit = np.array([item.co[:] for item in mesh.shape_keys.key_blocks["Fit"].data])
        basis = np.array([item.co[:] for item in mesh.shape_keys.key_blocks["Basis"].data])
        moved = np.linalg.norm(fit - damaged, axis=1)
        check(moved[~chosen].max() < 1e-7 and moved[chosen].mean() > 0.0002,
              "there, only the selected vertices move ({:.2f} mm on average)".format(moved[chosen].mean() * 1000))
        check(np.abs(basis - co).max() < 1e-7 and np.abs(positions(mesh) - co).max() < 1e-7,
              "in the shape key being edited: the basis stays")
        before = np.linalg.norm(damaged - co, axis=1)[chosen].mean()
        after = np.linalg.norm(fit - co, axis=1)[chosen].mean()
        check(after < 0.5 * before, "and they go back into their rows ({:.2f} mm off, from {:.2f} mm)".format(
            after * 1000, before * 1000))

        snapshot = restoring.snapshot_of(obj).name
        check(bpy.ops.magic_fit.discard_snapshot() == {'FINISHED'} and restoring.snapshot_of(obj) is None and
              snapshot not in bpy.data.meshes and restoring.CORNER_ID not in obj.data.attributes,
              "Discard Snapshot removes the kept mesh and the numbers")
        check(not bpy.ops.magic_fit.restore_structure.poll(), "without a snapshot, Restore Structure is greyed out")
    finally:
        if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        magic_fit.unregister()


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
