# SPDX-License-Identifier: GPL-3.0-or-later

"""Restore Structure: putting back what edits did to a mesh's vertices, from a snapshot taken before them.

Refitting clothing (sculpting, proportional editing, Body Fit, Auto Resize, Merge by Distance to edit across split
seams) leaves the mesh in its new shape but with its structure off: rows of a grid bunch up and zigzag, layers
drift into each other, split vertices are welded and hand-made normals are gone. None of that can be told from the
edited mesh alone, so a snapshot keeps the mesh as it was (`take`), and `restore_object` puts its structure back
into the shape the edits gave it.

Which vertex is which. `take` numbers the mesh's corners and faces in two attributes (`CORNER_ID`, `FACE_ID`).
Measured in Blender 5.2 (2026-11-29): moving, deleting, separating and joining keep both exactly; Merge by
Distance keeps both and every face's corners, but gives a merged vertex the mean of its vertices' numbers, so a
number per vertex would be useless; Subdivide gives new corners means too and its new faces the number of the face
cut. `match` therefore trusts a face only when its number is its alone and its corners are exactly the snapshot
face's, and reads the vertices off those corners: several snapshot vertices on one vertex were merged
(`Match.merged`), and a snapshot face that is gone with two of its corners on one vertex was collapsed by the
merge (`Match.collapsed`), unlike a face that was deleted. A merge also welds the back of a double-sided mesh
onto its front and removes it: a face that is gone while one on the same spots is still there counts as that
(`Match.doubled`). `_split` gives merged vertices their own vertices back and makes those faces again. Faces
that aren't the snapshot's (cut, or added) are left as they are.

The shape (`restore`). The edit is taken as a smooth change of shape plus damage. Around every vertex, how its
ring of edges changed from the snapshot to the edit is fitted as one matrix: a turn times a stretch. The
stretches are averaged over Reach along the mesh, the turns over a third of it, and every edge then wants to be
its snapshot vector under the averaged matrices of its two ends, while every vertex is held where the edit put
it: along the surface as hard as an edge Reach away, across it nine times as hard (`ACROSS`). So the shape the
edit gave the mesh stays down to about a third of Reach (the fit is what the edit was for), and where the
vertices lie in that shape goes back to the snapshot's structure over stretches up to about Reach: stretched
evenly, a grid is still a grid, bunched or shoved rows are not. Vertices at the same spot in the snapshot are
one, so a seam torn open closes. Layers within Layer Distance of each other in the snapshot are linked like
`smoothing` links them: they share their matrices and keep their offset from each other, so a layer pushed
through the one above it comes back out.

Normals (`carried_normals`). The snapshot's corner normals are turned the way the surface around each vertex
turned, and set again: hand-made and split normals come back instead of being recalculated.

`match`, `restore` and `carried_normals` work on arrays; `restore` needs SciPy (`easing.unavailable`).
"""

from dataclasses import dataclass

import bmesh
import numpy as np

from . import easing, fitting, smoothing
from .robust_transfer import dependencies

# The attributes that number a mesh's corners and faces as they were when its snapshot was taken.
CORNER_ID = "magic_fit_snap_corner"
FACE_ID = "magic_fit_snap_face"
# A vertex that isn't to move is held this many times as hard as one that is.
PIN = 1e6
# A vertex is held this many times as hard across the surface as along it (a third of Reach away, as lengths
# go): the shape of the edit is what the fit was made for, where its vertices lie in that shape is the damage.
ACROSS = 9.0
# A direction in which a ring's edges spread less than this share of their widest spread (squared lengths)
# follows the ring's best turn and even scale; from five times this on, it is fitted freely.
SIMILAR = 0.02
# A vertex counts as moved when it ends up farther from where it was than this share of Reach.
MOVED = 0.01
# What `_copy` can copy: per attribute type, the property that holds its values and how many numbers each has.
_VALUES = {
    'FLOAT': ("value", 1, np.float32),
    'INT': ("value", 1, np.int32),
    'BOOLEAN': ("value", 1, bool),
    'FLOAT2': ("vector", 2, np.float32),
    'FLOAT_VECTOR': ("vector", 3, np.float32),
    'FLOAT_COLOR': ("color", 4, np.float32),
    'BYTE_COLOR': ("color", 4, np.float32),
}


class RestoreError(Exception):
    """Why a mesh can't be restored, in words for the user."""


# -----------------------------------------------------------------------------
# Which vertex is which

@dataclass
class Match:
    """What `match` found. ``corner`` and ``face`` give, per corner and face of the edited mesh, the snapshot's
    (-1 for a face that isn't the snapshot's any more, and its corners). ``pairs`` lists (edited vertex, snapshot
    vertex) for every snapshot vertex found, each pair once. ``merged`` are the edited vertices that hold more
    than one snapshot vertex. Of the snapshot faces that are gone, ``collapsed`` are those a merge collapsed,
    ``doubled`` those that lay exactly on a face that is still there, and ``deleted`` the others."""
    corner: np.ndarray
    face: np.ndarray
    pairs: np.ndarray
    merged: np.ndarray
    collapsed: np.ndarray
    doubled: np.ndarray
    deleted: np.ndarray


def match(snap_face, snap_vertex, face, vertex, corner_ids, face_ids, spots=None):
    """Match an edited mesh to its snapshot. ``snap_face`` and ``snap_vertex`` are the face and the vertex of each
    of the snapshot's corners (face after face), ``face`` and ``vertex`` those of the edited mesh's corners,
    ``corner_ids`` and ``face_ids`` the numbers its corners and faces carry. Returns a Match.

    A face is the snapshot's when no other face has its number, it has as many corners as that snapshot face,
    and those carry that face's corner numbers, each once.

    With ``spots`` (per snapshot vertex, the same number for vertices at the same place), a face that is gone
    while another face on the same spots is still there counts as ``doubled``: a merge welds the back of a
    double-sided mesh onto its front and removes it. Nothing tells that from deleting the back on purpose, and
    the merge is the likelier of the two after a snapshot."""
    snap_face = np.asarray(snap_face, dtype=np.int64)
    snap_vertex = np.asarray(snap_vertex, dtype=np.int64)
    face = np.asarray(face, dtype=np.int64)
    vertex = np.asarray(vertex, dtype=np.int64)
    corner_ids = np.asarray(corner_ids, dtype=np.int64)
    face_ids = np.asarray(face_ids, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    if not len(snap_face) or not len(face):
        return Match(np.full(len(face), -1, dtype=np.int64), np.full(len(face_ids), -1, dtype=np.int64),
                     np.zeros((0, 2), dtype=np.int64), empty, empty, empty, empty)
    corners, faces = len(snap_face), int(snap_face.max()) + 1
    vertices = int(snap_vertex.max()) + 1
    size = np.bincount(snap_face, minlength=faces)
    edited_size = np.bincount(face, minlength=len(face_ids))

    named = (face_ids >= 0) & (face_ids < faces)
    name = np.where(named, face_ids, 0)
    times = np.bincount(name[named], minlength=faces)
    numbered = (corner_ids >= 0) & (corner_ids < corners)
    number = np.where(numbered, corner_ids, 0)
    own = numbered & named[face] & (snap_face[number] == name[face])
    own &= np.bincount(number[own], minlength=corners)[number] == 1
    kept = (named & (times[name] == 1) & (edited_size == size[name]) &
            (np.bincount(face[own], minlength=len(face_ids)) == edited_size))

    corner = np.where(kept[face], number, -1)
    held = corner >= 0
    codes = np.unique(vertex[held] * vertices + snap_vertex[corner[held]])
    pairs = np.stack((codes // vertices, codes % vertices), axis=1)
    merged = np.flatnonzero(np.bincount(pairs[:, 0]) > 1)

    # A snapshot face no face is numbered after any more was collapsed when two of its corners are on one
    # vertex now (and the others are still there): deleting a face doesn't bring its vertices together.
    at = np.full(vertices, -1, dtype=np.int64)
    at[pairs[:, 1]] = pairs[:, 0]
    gone = times == 0
    of_gone = np.flatnonzero(gone[snap_face])
    their_face, their_vertex = snap_face[of_gone], at[snap_vertex[of_gone]]
    lost = np.bincount(their_face[their_vertex < 0], minlength=faces) > 0
    order = np.lexsort((their_vertex, their_face))
    their_face, their_vertex = their_face[order], their_vertex[order]
    same = (their_face[1:] == their_face[:-1]) & (their_vertex[1:] == their_vertex[:-1])
    twice = np.bincount(their_face[1:][same], minlength=faces) > 0
    collapsed = gone & twice & ~lost

    doubled = np.zeros(faces, dtype=bool)
    if spots is not None:
        spots = np.asarray(spots, dtype=np.int64)
        present = np.zeros(faces, dtype=bool)
        present[name[kept]] = True
        starts = np.cumsum(size) - size
        for corners_each in np.unique(size[gone & ~collapsed]).tolist():
            alike = np.flatnonzero(size == corners_each)
            on = np.sort(spots[snap_vertex[starts[alike][:, None] + np.arange(corners_each)]], axis=1)
            group = np.unique(on, axis=0, return_inverse=True)[1].reshape(-1)
            there = np.bincount(group[present[alike]], minlength=int(group.max()) + 1) > 0
            doubled[alike] = gone[alike] & ~collapsed[alike] & there[group]
    return Match(corner, np.where(kept, name, -1), pairs, merged, np.flatnonzero(collapsed),
                 np.flatnonzero(doubled), np.flatnonzero(gone & ~collapsed & ~doubled))


# -----------------------------------------------------------------------------
# The shape

class _Nodes:
    """The vertices of the triangles ``tris`` of a mesh at ``original``, those at the same spot as one node:
    ``index`` (the vertices used), ``weld`` (the node of each of them), ``count``, the nodes' ``edges`` and
    ``tris`` (without those that have two corners on one node)."""

    def __init__(self, original, tris):
        used = np.zeros(len(original), dtype=bool)
        used[tris.reshape(-1)] = True
        self.index = np.flatnonzero(used)
        local = np.full(len(original), -1, dtype=np.int64)
        local[self.index] = np.arange(len(self.index))
        self.weld, self.count, self.edges = fitting._weld(original[self.index], local[tris])
        tris = self.weld[local[tris]]
        self.tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
        self._members = np.bincount(self.weld, minlength=self.count).astype(np.float64)

    def gather(self, values):
        """The mean of ``values`` (a row per vertex of the mesh) over each node's vertices."""
        values = values[self.index]
        return np.stack([np.bincount(self.weld, values[:, k], self.count)
                         for k in range(values.shape[1])], axis=1) / self._members[:, None]


def _normals(co, tris, count):
    """Per node: the unit normal of the triangles around it, weighted by their areas, and how much they agree on
    it (1 on a flat ring, 0 where they cancel: the rim of a thin shell, a fold)."""
    faces = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    area = np.linalg.norm(faces, axis=1)
    normals = np.zeros((count, 3))
    total = np.zeros(count)
    for k in range(3):
        for axis in range(3):
            normals[:, axis] += np.bincount(tris[:, k], faces[:, axis], count)
        total += np.bincount(tris[:, k], area, count)
    length = np.linalg.norm(normals, axis=1)
    return normals / np.maximum(length, 1e-30)[:, None], length / np.maximum(total, 1e-30)


def _changes(nodes, before, after):
    """Per node, the matrix that best takes the edges around it in ``before`` to what they are in ``after`` (both
    a row per node): how the surface there turned, grew and stretched. A ring of edges lies in its surface and
    says nothing about the direction across it, so the surface's normal counts as one more edge, as long as the
    ring's own, where the ring has one (`_normals`)."""
    count = nodes.count
    i = np.concatenate((nodes.edges[:, 0], nodes.edges[:, 1]))
    j = np.concatenate((nodes.edges[:, 1], nodes.edges[:, 0]))
    made, now = before[j] - before[i], after[j] - after[i]
    onto = np.empty((count, 3, 3))
    spread = np.empty((count, 3, 3))
    for a in range(3):
        for b in range(3):
            onto[:, a, b] = np.bincount(i, now[:, a] * made[:, b], count)
            spread[:, a, b] = np.bincount(i, made[:, a] * made[:, b], count)
    size = np.trace(spread, axis1=1, axis2=2)
    now_size = np.bincount(i, (now * now).sum(axis=1), count)
    made_normal, made_sure = _normals(before, nodes.tris, count)
    now_normal, now_sure = _normals(after, nodes.tris, count)
    sure = 0.5 * np.minimum(made_sure, now_sure)
    made_normal = made_normal * np.sqrt(sure * size)[:, None]
    now_normal = now_normal * np.sqrt(sure * now_size)[:, None]
    onto += now_normal[:, :, None] * made_normal[:, None, :]
    spread += made_normal[:, :, None] * made_normal[:, None, :]
    # A direction the ring says little about (across a strip one face wide, where its edges run nearly in a
    # line) goes with the ring's best turn and even scale instead: fitted freely, it is noise. The directions
    # it does span are fitted freely, so an uneven stretch is found exactly.
    u, _s, vt = np.linalg.svd(onto)
    u[easing._determinants(u) * easing._determinants(vt) < 0.0, :, 2] *= -1.0
    grown = np.sqrt(now_size / np.maximum(size, 1e-30))
    grown[size <= 0.0] = 1.0
    widths, axes = np.linalg.eigh(spread)
    known = np.clip((widths / np.maximum(widths[:, 2:], 1e-30) - SIMILAR) / (4.0 * SIMILAR), 0.0, 1.0)
    fitted = (onto @ axes) / np.maximum(widths, 1e-30)[:, None, :]
    similar = grown[:, None, None] * (u @ vt @ axes)
    known = known[:, None, :]
    return (known * fitted + (1.0 - known) * similar) @ axes.transpose(0, 2, 1)


def _polar(matrices):
    """Each matrix as a turn times a stretch (a symmetric matrix): (turns, stretches)."""
    u, s, vt = np.linalg.svd(matrices)
    mirrored = easing._determinants(u) * easing._determinants(vt) < 0.0
    u[mirrored, :, 2] *= -1.0
    s[mirrored, 2] *= -1.0
    return u @ vt, np.einsum("nji,nj,njk->nik", vt, s, vt)


def _factor(entries, size):
    """Solves A x = b for the symmetric positive definite matrix with ``entries`` (rows, columns, values)."""
    dependencies.add_dll_directories()
    from scipy import sparse
    from scipy.sparse.linalg import splu
    matrix = sparse.coo_matrix(
        (np.concatenate([np.broadcast_to(values, np.shape(rows)) for rows, _columns, values in entries]),
         (np.concatenate([rows for rows, _columns, _values in entries]),
          np.concatenate([columns for _rows, columns, _values in entries]))), shape=(size, size))
    # It needs no pivoting (see `smoothing.SmoothGraph.smooth` and `easing.ease`).
    return splu(matrix.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                options=dict(SymmetricMode=True)).solve


def restore(original, edited, tris, reach, layer_range=0.0, free=None):
    """``edited`` with the structure of ``original`` put back (both a row per vertex): the positions of the
    vertices of the triangles ``tris``, the others as they are.

    Every edge wants to be its vector in ``original`` changed like the surface around its two ends changed on
    average within ``reach`` (see the module docs), and every vertex is held at its place in ``edited`` as hard as
    an edge ``reach`` away. Surfaces within ``layer_range`` of each other in ``original`` keep their offset from
    each other. Vertices at the same spot in ``original`` end up at the same spot. With ``free`` (per vertex),
    only those vertices move, and the vertices at their spots with them."""
    original = np.asarray(original, dtype=np.float64).reshape(-1, 3)
    edited = np.asarray(edited, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    result = edited.copy()
    if not len(tris):
        return result
    nodes = _Nodes(original, tris)
    made, held = nodes.gather(original), nodes.gather(edited)
    graph = smoothing.SmoothGraph(made, nodes.edges, nodes.tris, layer_range)
    count = nodes.count
    rows = np.repeat(np.arange(count), np.diff(graph.pointers))
    index = np.arange(count)
    # Diffusing for a time of reach squared, as `smoothing` does: links hold whatever the reach is.
    weight = reach * reach * graph.conductance + graph.binding

    def averaged(values, over):
        """``values`` (nodes, 3, 3) averaged over ``over`` along the mesh."""
        pull = over * over * graph.conductance + graph.binding
        solve = _factor([(rows, graph.neighbours, -pull),
                         (index, index, graph.mass + np.bincount(rows, pull, count))], count)
        return solve(graph.mass[:, None] * values.reshape(-1, 9)).reshape(-1, 3, 3)

    # The turns and the stretches are averaged each on their own: matrices turned differently average to
    # smaller ones, which shrank a mesh bent round a body by 3 % (2.5 mm over 17 cm, measured 2026-11-29).
    # And the turns over less: how the surface turns is its shape, which is held more closely too (ACROSS).
    # Averaged over all of Reach, they dragged the layers of an undamaged bulge 1.4 mm along each other.
    fitted = _changes(nodes, made, held)
    change = _polar(averaged(fitted, reach / np.sqrt(ACROSS)))[0] @ averaged(_polar(fitted)[1], reach)

    hold = graph.mass
    loose = np.ones(count, dtype=bool)
    if free is not None:
        loose = np.bincount(nodes.weld, np.asarray(free, dtype=np.float64)[nodes.index], count) > 0
        hold = np.where(loose, hold, hold * PIN)
    # Each node's hold as a 3 x 3 block: ACROSS times as hard along the surface's normal, where it has one.
    normal, sure = _normals(held, nodes.tris, count)
    blocks = (hold[:, None, None] * np.eye(3) +
              (graph.mass * (ACROSS - 1.0) * sure)[:, None, None] * normal[:, :, None] * normal[:, None, :])
    along = made[rows] - made[graph.neighbours]
    wanted = 0.5 * np.einsum("eab,eb->ea", change[rows] + change[graph.neighbours], along)
    target = np.einsum("nab,nb->na", blocks, held)
    for k in range(3):
        target[:, k] += np.bincount(rows, weight * wanted[:, k], count)
    pulls = np.bincount(rows, weight, count)
    entries = [(3 * rows + k, 3 * graph.neighbours + k, -weight) for k in range(3)]
    entries += [(3 * index + a, 3 * index + b, blocks[:, a, b] + (pulls if a == b else 0.0))
                for a in range(3) for b in range(3)]
    placed = _factor(entries, 3 * count)(target.reshape(-1)).reshape(-1, 3)
    if not np.isfinite(placed).all():
        raise RestoreError("The shape couldn't be worked out")
    moves = loose[nodes.weld]
    result[nodes.index[moves]] = placed[nodes.weld[moves]]
    return result


def carried_normals(original, moved, tris, normals, corner_vertex):
    """The corner normals ``normals`` of a mesh at ``original`` as they are once it is at ``moved`` (both a row
    per vertex; ``tris`` its triangles, ``corner_vertex`` each corner's vertex): turned like the surface around
    each vertex turned, vertices at the same spot alike. Unit vectors."""
    original = np.asarray(original, dtype=np.float64).reshape(-1, 3)
    moved = np.asarray(moved, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    turn = np.tile(np.eye(3), (len(original), 1, 1))
    if len(tris):
        nodes = _Nodes(original, tris)
        turn[nodes.index] = _polar(_changes(nodes, nodes.gather(original), nodes.gather(moved)))[0][nodes.weld]
    # Only the turn: a normal keeps its tilt against the surface however the surface is stretched.
    carried = np.einsum("nab,nb->na", turn[np.asarray(corner_vertex, dtype=np.int64)], normals)
    return carried / np.maximum(np.linalg.norm(carried, axis=1), 1e-20)[:, None]


# -----------------------------------------------------------------------------
# Blender meshes

def _ints(collection, name, width=1):
    values = np.empty(len(collection) * width, dtype=np.int32)
    collection.foreach_get(name, values)
    return values.astype(np.int64)


def _vectors(collection, name):
    values = np.empty(len(collection) * 3, dtype=np.float32)
    collection.foreach_get(name, values)
    return values.reshape(-1, 3).astype(np.float64)


def _corner_faces(mesh):
    return np.repeat(np.arange(len(mesh.polygons)), _ints(mesh.polygons, "loop_total"))


def _numbers(mesh, name, domain):
    attribute = mesh.attributes.get(name)
    if attribute is None or attribute.domain != domain or attribute.data_type != 'INT':
        raise RestoreError("'{:s}' lost the numbers its snapshot goes by: take a new snapshot".format(mesh.name))
    return _ints(attribute.data, "value")


def _spots(snapshot):
    """Per vertex of the snapshot, a number its vertices at the same place share."""
    return fitting.weld_groups(_vectors(snapshot.vertices, "co"), fitting.WELD_DISTANCE)[0]


def _match(mesh, snapshot):
    return match(_corner_faces(snapshot), _ints(snapshot.loops, "vertex_index"),
                 _corner_faces(mesh), _ints(mesh.loops, "vertex_index"),
                 _numbers(mesh, CORNER_ID, 'CORNER'), _numbers(mesh, FACE_ID, 'FACE'), _spots(snapshot))


def snapshot_of(obj):
    """The snapshot of ``obj``'s mesh, or None."""
    return getattr(obj, "magic_fit_snapshot", None) if obj is not None and obj.type == 'MESH' else None


def take(obj):
    """Keep ``obj``'s mesh as it is now (Object Mode) as its snapshot, in place of the last one."""
    discard(obj)
    mesh = obj.data
    for name, domain, count in ((CORNER_ID, 'CORNER', len(mesh.loops)), (FACE_ID, 'FACE', len(mesh.polygons))):
        attribute = mesh.attributes.get(name)
        if attribute is not None:
            mesh.attributes.remove(attribute)
        mesh.attributes.new(name, 'INT', domain).data.foreach_set("value", np.arange(count, dtype=np.int32))
    snapshot = mesh.copy()
    snapshot.name = mesh.name + " (snapshot)"
    obj.magic_fit_snapshot = snapshot


def discard(obj):
    """Forget ``obj``'s snapshot. The mesh kept for it goes once no other object (a part separated from this
    one) uses it, and so do the numbers on ``obj``'s mesh unless another object with a snapshot shares it."""
    import bpy
    snapshot = snapshot_of(obj)
    if snapshot is None:
        return
    obj.magic_fit_snapshot = None
    if not snapshot.users:
        bpy.data.meshes.remove(snapshot)
    mesh = obj.data
    if any(other.data == mesh and snapshot_of(other) is not None for other in bpy.data.objects):
        return
    for name in (CORNER_ID, FACE_ID):
        attribute = mesh.attributes.get(name)
        if attribute is not None:
            mesh.attributes.remove(attribute)


def _split(mesh, snapshot, found):
    """Give the vertices of ``mesh`` (Object Mode) that hold several of the snapshot's vertices one vertex per
    snapshot vertex again, each with the corners that were its own, and make the faces the merge collapsed or
    removed again (`Match.merged`, `Match.collapsed`, `Match.doubled`), with vertices of their own where theirs
    are gone, copied from the vertex at their spot. Returns the snapshot faces made."""
    snap_vertex = _ints(snapshot.loops, "vertex_index")
    spots = _spots(snapshot)
    known_at = np.full(int(spots.max()) + 1 if len(spots) else 0, -1, dtype=np.int64)
    known_at[spots[found.pairs[:, 1]]] = found.pairs[:, 1]
    starts = _ints(snapshot.polygons, "loop_start")
    sizes = _ints(snapshot.polygons, "loop_total")
    merged = np.zeros(len(mesh.vertices), dtype=bool)
    merged[found.merged] = True
    vertex = _ints(mesh.loops, "vertex_index")
    at = np.full(len(snapshot.vertices), -1, dtype=np.int64)
    at[found.pairs[:, 1]] = found.pairs[:, 0]
    made = []
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        verts = list(bm.verts)
        loops = [loop for face in bm.faces for loop in face.loops]
        groups = {}
        for corner in np.flatnonzero((found.corner >= 0) & merged[vertex]).tolist():
            groups.setdefault(int(vertex[corner]), {}).setdefault(
                int(snap_vertex[found.corner[corner]]), []).append(loops[corner])
        # The lowest snapshot vertex keeps the vertex (and the corners of faces that aren't the snapshot's). Every
        # other one's corners are ripped off it one by one, which leaves the faces and their corners what they
        # are, and then joined into one vertex, all at once: welding makes the faces it touches anew.
        own, joins = {}, {}
        for parts in groups.values():
            for snap in sorted(parts)[1:]:
                ripped = [bmesh.utils.loop_separate(loop) or loop.vert for loop in parts[snap]]
                own[snap] = ripped[0]
                joins.update((vert, ripped[0]) for vert in set(ripped) if vert != ripped[0])
        if joins:
            bmesh.ops.weld_verts(bm, targetmap=joins)

        def vert_of(snap):
            """The vertex of the snapshot's vertex ``snap``: a new one, like the one at its spot, where it has
            none."""
            vert = own.get(snap)
            if vert is None:
                if at[snap] >= 0:
                    return verts[at[snap]]
                twin = vert_of(int(known_at[spots[snap]]))
                vert = own[snap] = bm.verts.new(twin.co, twin)
            return vert

        corner_layer = bm.loops.layers.int[CORNER_ID]
        face_layer = bm.faces.layers.int[FACE_ID]
        for face in found.collapsed.tolist() + found.doubled.tolist():
            corners = range(int(starts[face]), int(starts[face] + sizes[face]))
            around = [vert_of(int(snap_vertex[corner])) for corner in corners]
            if len(set(around)) < len(around):
                continue
            try:
                new = bm.faces.new(around)
            except ValueError:
                continue
            new[face_layer] = face
            for loop, corner in zip(new.loops, corners):
                loop[corner_layer] = corner
            made.append(face)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return made


def _copy(snapshot, mesh, domain, source, target):
    """Copy the values of every attribute of ``domain`` from the snapshot's elements ``source`` to ``mesh``'s
    elements ``target``, but the numbers the snapshot goes by and the normals."""
    for attribute in snapshot.attributes:
        if (attribute.domain != domain or attribute.name in (CORNER_ID, FACE_ID) or
                attribute.name.startswith(".") or attribute.data_type not in _VALUES):
            continue
        other = mesh.attributes.get(attribute.name)
        if other is None or other.domain != domain or other.data_type != attribute.data_type:
            continue
        prop, width, kind = _VALUES[attribute.data_type]
        values = np.empty(len(attribute.data) * width, dtype=kind)
        attribute.data.foreach_get(prop, values)
        theirs = np.empty(len(other.data) * width, dtype=kind)
        other.data.foreach_get(prop, theirs)
        theirs.reshape(-1, width)[target] = values.reshape(-1, width)[source]
        other.data.foreach_set(prop, theirs)


def _selected(mesh):
    """The vertices of ``mesh`` that are selected and not hidden."""
    selected = np.zeros(len(mesh.vertices), dtype=bool)
    mesh.vertices.foreach_get("select", selected)
    hidden = np.zeros(len(mesh.vertices), dtype=bool)
    mesh.vertices.foreach_get("hide", hidden)
    return selected & ~hidden


def _shape(mesh, name):
    """The positions of ``mesh``'s shape key ``name``, or of the mesh itself where it has no such key."""
    keys = mesh.shape_keys
    block = keys.key_blocks.get(name) if keys is not None and name is not None else None
    return _vectors(mesh.vertices if block is None else block.data, "co")


@dataclass
class Restored:
    """What `restore_object` did: vertices given back to merged ones (``split``), faces a merge took made again
    (``faces``), vertices moved (``moved``) and how far at most (``farthest``, in the mesh's units), corners that
    got their normals back (``normals``), the faces left alone for not being the snapshot's (``other``), and the
    snapshot's faces that stay deleted (``deleted``)."""
    split: int = 0
    faces: int = 0
    moved: int = 0
    farthest: float = 0.0
    normals: int = 0
    other: int = 0
    deleted: int = 0


def restore_object(obj, reach, layer_range, shape=True, normals=True, selected=False):
    """Put the structure of ``obj``'s snapshot back into its mesh (Object Mode): merged vertices get their own
    again, with ``shape`` the shape shown (the active shape key, or the mesh without keys) is restored
    (`restore`), with ``normals`` the snapshot's normals are carried over (`carried_normals`). With ``selected``,
    only selected vertices that aren't hidden move and get normals. Returns a Restored, or None when ``selected``
    and nothing is.

    Lengths are the mesh's own: give ``reach`` and ``layer_range`` in its units."""
    mesh, snapshot = obj.data, snapshot_of(obj)
    if snapshot is None:
        raise RestoreError("'{:s}' has no snapshot".format(obj.name))
    if selected and not _selected(mesh).any():
        return None
    done = Restored()
    found = _match(mesh, snapshot)
    if len(found.merged) or len(found.collapsed) or len(found.doubled):
        before = len(mesh.vertices)
        made = _split(mesh, snapshot, found)
        found = _match(mesh, snapshot)
        done.split = len(mesh.vertices) - before
        if made:
            # Their corners and faces are new: the snapshot has what was on them.
            back = np.zeros(len(snapshot.polygons), dtype=bool)
            back[made] = True
            faces = np.flatnonzero((found.face >= 0) & back[np.maximum(found.face, 0)])
            _copy(snapshot, mesh, 'FACE', found.face[faces], faces)
            corners = np.flatnonzero((found.corner >= 0) & back[_corner_faces(snapshot)[np.maximum(found.corner, 0)]])
            _copy(snapshot, mesh, 'CORNER', found.corner[corners], corners)
            done.faces = len(faces)
    done.other = int((found.face < 0).sum())
    done.deleted = len(found.deleted)
    if not len(found.pairs):
        raise RestoreError("'{:s}' has no face of its snapshot left".format(obj.name))

    edited_vertex, snap_vertex = found.pairs[:, 0], found.pairs[:, 1]
    count = len(snapshot.vertices)
    members = np.bincount(snap_vertex, minlength=count)
    known = members > 0

    def gathered(values, fallback):
        """``values`` per vertex of the mesh as a row per snapshot vertex (the mean where it has several)."""
        result = np.stack([np.bincount(snap_vertex, values[edited_vertex, k], count) for k in range(3)], axis=1)
        result[known] /= members[known, None]
        result[~known] = fallback[~known]
        return result

    snapshot.calc_loop_triangles()
    tris = _ints(snapshot.loop_triangles, "vertices", 3).reshape(-1, 3)
    present = np.zeros(len(snapshot.polygons), dtype=bool)
    present[found.face[found.face >= 0]] = True
    tris = tris[present[_ints(snapshot.loop_triangles, "polygon_index")]]

    free = None
    if selected:
        allowed = _selected(mesh)
        free = np.bincount(snap_vertex, allowed[edited_vertex], count) > 0

    if shape:
        key = obj.active_shape_key
        data = mesh.vertices if key is None else key.data
        co = _vectors(data, "co")
        reference = _shape(snapshot, None if key is None else key.name)
        held = gathered(co, reference)
        placed = restore(reference, held, tris, reach, layer_range, free)
        changed = np.any(placed != held, axis=1)[snap_vertex]
        new = co.copy()
        new[edited_vertex[changed]] = placed[snap_vertex[changed]]
        distance = np.linalg.norm(new - co, axis=1)
        done.moved = int((distance > MOVED * reach).sum())
        done.farthest = float(distance.max(initial=0.0))
        if done.moved:
            data.foreach_set("co", new.astype(np.float32).ravel())
            keys = mesh.shape_keys
            if key is not None and key == keys.reference_key:
                # Like editing the basis in Edit Mode: the mesh and the keys relative to it move along.
                mesh.vertices.foreach_set("co", new.astype(np.float32).ravel())
                for block in keys.key_blocks:
                    if block != key and block.relative_key == key:
                        block.data.foreach_set("co", (_vectors(block.data, "co") + new - co)
                                               .astype(np.float32).ravel())
            mesh.update()

    if normals and snapshot.has_custom_normals:
        # Custom normals are kept relative to the mesh's own vertices (its basis), whatever key is shown.
        base = _vectors(snapshot.vertices, "co")
        carried = carried_normals(base, gathered(_vectors(mesh.vertices, "co"), base), tris,
                                  _vectors(snapshot.corner_normals, "vector"), _ints(snapshot.loops, "vertex_index"))
        target = _vectors(mesh.corner_normals, "vector")
        take_over = found.corner >= 0
        if free is not None:
            # A vertex goes with the selected ones at its spot, like it moves with them.
            weld, spots = fitting.weld_groups(base, fitting.WELD_DISTANCE)
            chosen = (np.bincount(weld, free, spots) > 0)[weld]
            take_over[take_over] = chosen[_ints(snapshot.loops, "vertex_index")[found.corner[take_over]]]
        target[take_over] = carried[found.corner[take_over]]
        mesh.normals_split_custom_set(target.tolist())
        mesh.update()
        done.normals = int(take_over.sum())
    return done
