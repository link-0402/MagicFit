# SPDX-License-Identifier: GPL-3.0-or-later

"""Line Up for unrigged pieces: a .dae export whose pieces each fill the -0.5..0.5 cube and sit at one point.

Such an export holds each prim's mesh filling the -0.5..0.5 cube; the Collada importer gives the object the prim's
scale and a location that every piece of the export shares. So each piece has its true size, but not its place on
the body, nor always its turn (see TURNS). Line Up loads the body the clothes were made for (the first of the
preferences' Source Bodies whose rig has mPelvis, see `body_file`), puts the pieces on it by turning them together
about Z and moving each (pieces that meet at their edges as one, see SEAM_GAP), and then lines that body up with the
FFXIV body, the pieces along with it (see `line_up`).
"""

import itertools
import os
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import lineup, sourcebody

# How exactly a prim's mesh fills the -0.5..0.5 cube.
PRIM_TOLERANCE = 1e-4
# The root prim of an export: smaller than this (m) and with fewer vertices, away from the other pieces.
ROOT_SIZE = 0.10
ROOT_VERTICES = 100
SAME_SPOT = 0.001

# Placing a piece (`place`), measured on 11 exports and a body devkit (2026-11-16): the piece's
# centre tried on a grid of this step (m) over the body, scored by this many of its points, the best
# CANDIDATES (each this far from the others) then moved onto the skin by point-to-plane steps with more.
GRID_STEP = 0.06
COARSE_SAMPLES = 50
FINE_SAMPLES = 300
CANDIDATES = 8
STEPS = 30
# Cloth lies this far out of the skin; the cost counts the TRIM best fitting points (flares and sleeve ends
# stand off), each gap at most CAP, a gap inside the body INSIDE_WEIGHT times.
SKIN_GAP = 0.003
TRIM = 0.6
CAP = 0.05
INSIDE_WEIGHT = 2.0
# A piece is placed when its median gap is at most MAX_GAP and at most MAX_INSIDE of its points are over 5 mm
# inside the body. From 11 exports on that devkit's body (2026-11-16): loose cardigans and a hood 22-28 mm,
# layered skirts' under layers up to 33 % inside; demo signs 206-507 mm, a hidden cylinder 32 mm, heeled
# boots on flat feet 38-40 % and hair (the body has no head) 36-42 % inside. How much better the best place
# scored than the next did not tell them apart: layers and straps slide along legs and hips (1.0-1.9 times).
MAX_GAP = 0.030
MAX_INSIDE = 0.35
INSIDE = 0.005
# Nor may it reach farther than this (m) past the body's bounds: a 2.45 m helper in some exports hugs the legs
# with rings but reaches 1.2-1.4 m past the feet. A hood rises 28-29 cm over the body, which has no head.
MAX_OUTSIDE = 0.35

# The body in the source body file: a mesh this tall (m) bent by a rig with mPelvis; its feet: meshes
# of that rig smaller than FEET_SIZE whose bounds come within FEET_REACH of its lowest point.
BODY_HEIGHT = (1.0, 2.5)
FEET_SIZE = 0.5  # the devkit's flat feet: 0.27 m; its unplaced nails and raised feet: 0.7-1.0 m
FEET_REACH = 0.05


class PiecesError(Exception):
    pass


def is_piece(obj):
    """Whether ``obj`` can be a piece of an import of unrigged pieces: a mesh without vertex groups, Armature
    modifier or armature parent. A prim as the export holds it, or prims joined into one (Ctrl+J), which Line Up
    then moves as one piece."""
    return (obj.type == 'MESH' and not obj.vertex_groups and
            not any(m.type == 'ARMATURE' for m in obj.modifiers) and
            not (obj.parent is not None and obj.parent.type == 'ARMATURE'))


def is_prim(obj):
    """Whether ``obj`` is a piece of such an export as imported: a mesh without vertex groups or Armature
    modifier, filling the -0.5..0.5 cube."""
    if obj.type != 'MESH' or obj.vertex_groups or any(m.type == 'ARMATURE' for m in obj.modifiers):
        return False
    return _fills_unit_cube(obj)


def _fills_unit_cube(obj):
    """Whether the mesh of ``obj`` fills the -0.5..0.5 cube, as the export holds every piece."""
    if not len(obj.data.vertices):
        return False
    corners = np.array([tuple(corner) for corner in obj.bound_box])
    if not obj.modifiers:
        # Without modifiers the bounds are the mesh's own: enough, and Line Up's panel asks on every redraw
        # (reading 15 pieces of 20,000 vertices took 46 ms).
        return bool(np.abs(np.abs(corners) - 0.5).max() <= PRIM_TOLERANCE)
    if np.abs(np.abs(corners) - 0.5).max() > 0.01:
        return False
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return bool(np.abs(co.min(axis=0) + 0.5).max() <= PRIM_TOLERANCE and
                np.abs(co.max(axis=0) - 0.5).max() <= PRIM_TOLERANCE)


def _small(obj):
    return max(obj.dimensions) < ROOT_SIZE and len(obj.data.vertices) < ROOT_VERTICES


def _spot(obj):
    """Where piece ``obj`` sits: the middle of its bounds, in world space. A prim's mesh fills a cube about its
    origin, so that is its location, and it stays where it was once its transforms are applied (Ctrl+A puts every
    origin at the world's). The bounds of its own vertices: ``bound_box`` takes in what modifiers make (an Array
    modifier moved a piece's middle away from the spot it shares with the others')."""
    if obj.modifiers:
        co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        corners = np.stack((co.min(axis=0), co.max(axis=0))) if len(co) else np.zeros((1, 3))
    else:
        corners = np.array([tuple(corner) for corner in obj.bound_box])
    return obj.matrix_world @ Vector(tuple((corners.min(axis=0) + corners.max(axis=0)) / 2.0))


def _is_root(obj, prims, spots):
    """Whether ``obj`` is an export's root prim: small, away from every larger piece (each export's root sits
    at the origin, so two imports' roots share a spot). Without larger pieces (earrings, nails), away from every
    other piece: an export's pieces share a spot (see `_spot`). ``spots``: each piece's `_spot`, filled in as they
    are needed (a piece with modifiers reads its vertices, once)."""
    if not _small(obj):
        return False

    def spot(piece):
        if piece not in spots:
            spots[piece] = _spot(piece)
        return spots[piece]

    here = spot(obj)
    others = ([other for other in prims if other != obj and not _small(other)] or
              [other for other in prims if other != obj])
    return all((spot(other) - here).length > SAME_SPOT for other in others)


def import_state(meshes):
    """'IMPORT' when every mesh is a piece (`is_piece`) and some aren't root prims, as long as one is a prim or
    a body for them is listed (`body_file`; pieces joined into one aren't prims, nor is any mesh without weights);
    else 'MIXED' when some mesh is a prim, else 'NONE'."""
    pieces = bool(meshes) and all(is_piece(obj) for obj in meshes)
    if not any(is_prim(obj) for obj in meshes) and not (pieces and body_file()):
        return 'NONE'
    # A piece that isn't small is no root: asked first, no piece's spot is read (`_spot` reads the vertices of pieces
    # with modifiers: 15 of 20,000 vertices took 19 ms).
    spots = {}
    if pieces and (not all(_small(obj) for obj in meshes) or any(not _is_root(obj, meshes, spots) for obj in meshes)):
        return 'IMPORT'
    return 'MIXED'


def split_import(meshes):
    """(pieces, root prims and meshes without vertices) of an import's prims. A mesh without vertices has nowhere to
    be placed, and is left as it is like a root prim."""
    spots = {}
    empty = [obj for obj in meshes if not len(obj.data.vertices)]
    meshes = [obj for obj in meshes if obj not in empty]
    roots = [obj for obj in meshes if _is_root(obj, meshes, spots)]
    return [obj for obj in meshes if obj not in roots], roots + empty


# A piece with as many vertices and faces as another piece of the import that is at least COPY_SIZE times as large on
# each side of its bounds (shortest to shortest, longest to longest) is a smaller copy of it, not part of the garment.
# A dress's export (2026-12-06) holds the dress, a copy of it at 0.29 times its size, and a band 0.6 m wide with two
# copies at 0.36: Line Up put the small dress on the back of the hips and the small bands on a thigh, and Fit Shape
# moved the dress by up to 21.6 mm to fit them. Pieces of one garment that share a mesh do so at about one size: in 34
# exports, mirrored boots and layered copies at 1.0x, a layered skirt's layers at 1.27x, hair in two sizes at 1.38x.
# But every box prim has the same 24 vertices and 6 faces, so by counts alone a buckle would pass for a copy of a
# demo's board, and two meshes collapsed to a point for copies of each other (0 >= 2 * 0). So a copy also has no
# collapsed side (none under COPY_FLAT m), is scaled evenly (its sides' ratios to the other's within COPY_ALIKE of each
# other: the copies in that export were at 0.29 and 0.36 on every side; the tests' pull of 13 x 57 x 114 mm against
# their board of 0.47 x 0.7 x 1.0 m is at 8.8 to 36), and has the other's shape: its vertices, each in its bounds from
# 0 to 1, within COPY_SHAPE of the other's in the same order, with its axes swapped and mirrored any way (a copy may be
# turned or mirrored).
COPY_SIZE = 2.0
COPY_FLAT = 1e-6
COPY_ALIKE = 1.25
COPY_SHAPE = 1e-2


def smaller_copies(pieces):
    """Piece -> the larger piece of ``pieces`` it is a copy of (see COPY_SIZE)."""
    shapes = []
    for obj in pieces:
        low, high = _world_box(obj) if len(obj.data.vertices) else (np.zeros(3), np.zeros(3))
        shapes.append((len(obj.data.vertices), len(obj.data.polygons), high - low))
    boxed = {}

    def in_box(k):
        """Piece k's world points, each in its bounds from 0 to 1."""
        if k not in boxed:
            points = _world_points(pieces[k])
            low = points.min(axis=0)
            boxed[k] = (points - low) / (points.max(axis=0) - low)
        return boxed[k]

    def copy_of(k, other):
        (count, faces, size), (other_count, other_faces, other_size) = shapes[k], shapes[other]
        if not count or (other_count, other_faces) != (count, faces) or min(size.min(), other_size.min()) < COPY_FLAT:
            return False
        ratios = np.sort(other_size) / np.sort(size)
        if ratios.min() < COPY_SIZE or ratios.max() > COPY_ALIKE * ratios.min():
            return False
        ours, theirs = in_box(k), in_box(other)
        for order in itertools.permutations(range(3)):
            for flips in itertools.product((False, True), repeat=3):
                swapped = ours[:, order]
                swapped = np.where(flips, 1.0 - swapped, swapped)
                if np.abs(swapped - theirs).max() <= COPY_SHAPE:
                    return True
        return False

    copies = {}
    for k, obj in enumerate(pieces):
        larger = [other for other in range(len(pieces)) if other != k and copy_of(k, other)]
        if larger:
            copies[obj] = pieces[max(larger, key=lambda other: np.prod(shapes[other][2]))]
    return copies


def bake(obj):
    """Move the object's matrix into its mesh and shape keys, leaving the object at the identity."""
    obj.data.transform(obj.matrix_world, shape_keys=True)
    obj.matrix_world = Matrix.Identity(4)


# -----------------------------------------------------------------------------
# The body the pieces were made for

def body_file(read=False):
    """The body file Line Up places unrigged pieces on: the absolute path of the first entry of the preferences'
    Source Bodies (`sourcebody.listed`, in the list's order) whose body, as last read, is bent by a rig with mPelvis;
    '' when none. An entry not read at its file's current version counts too, unless ``read`` (the panel can't load
    files; Line Up reads them when it runs, `sourcebody.refresh`). Never loads a file: the panel asks on every
    redraw."""
    for item in sourcebody.listed():
        if item.found is None:
            if not read:
                return item.path
        elif not item.found.error and "mPelvis" in item.found.joints:
            return item.path
    return ""


def unsafe_listed():
    """Why the body of the first listed Source Body whose body can't be appended can't be (its Found's error, as last
    read), or None: told instead of asking for a body file when `body_file` finds none, as that file is listed."""
    return next((item.found.error for item in sourcebody.listed() if item.found is not None and item.found.unsafe),
                None)


@dataclass
class PiecesBody:
    body: object
    feet: list = field(default_factory=list)
    armature: object = None


def _world_points(obj):
    """World positions of the vertices of mesh ``obj``, before modifiers (bound_box isn't ready right after
    an append)."""
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def _world_box(obj):
    points = _world_points(obj)
    return points.min(axis=0), points.max(axis=0)


def _rig_of(obj):
    return next((m.object for m in obj.modifiers if m.type == 'ARMATURE' and m.object is not None), None)


def pick_body(objects, name="the file"):
    """The body for unrigged pieces among ``objects``: of the meshes bent by a rig with mPelvis, as tall as a person
    and not filling the unit cube, the one with the most vertices on the rig that bends the most meshes; and its
    feet (see FEET_SIZE). Raises PiecesError without one."""
    meshes = [obj for obj in objects if obj is not None and obj.type == 'MESH' and len(obj.data.vertices) and
              not _fills_unit_cube(obj)]
    candidates = []
    for obj in meshes:
        rig = _rig_of(obj)
        if rig is None or rig.type != 'ARMATURE' or "mPelvis" not in rig.data.bones:
            continue
        low, high = _world_box(obj)
        if BODY_HEIGHT[0] <= high[2] - low[2] <= BODY_HEIGHT[1]:
            candidates.append(obj)
    if not candidates:
        raise PiecesError("No body for unrigged pieces in '{:s}': it needs a mesh bent by an armature with "
                          "mPelvis".format(name))
    # A devkit's main rig bends the most meshes (body, feet, nails...); a stand-in for cloth simulation has a
    # rig of its own.
    bent = {}
    for obj in objects:
        if obj is not None and obj.type == 'MESH' and _rig_of(obj) is not None:
            bent[_rig_of(obj)] = bent.get(_rig_of(obj), 0) + 1
    rig = max({_rig_of(obj) for obj in candidates}, key=lambda armature: bent[armature])
    body = max((obj for obj in candidates if _rig_of(obj) == rig), key=lambda obj: len(obj.data.vertices))
    world = _world_points(body)
    lowest = world[np.argmin(world[:, 2])]
    feet = []
    for obj in meshes:
        if obj == body or _rig_of(obj) != rig:
            continue
        low, high = _world_box(obj)
        if (high - low).max() < FEET_SIZE and np.linalg.norm(lowest - np.clip(lowest, low, high)) <= FEET_REACH:
            feet.append(obj)
    return PiecesBody(body, feet, rig)


@contextmanager
def loaded_body(path):
    """The body for unrigged pieces of the .blend ``path`` (a PiecesBody), appended for the time of the ``with``
    block at its rest pose, hidden, and removed again after, with everything else the file brought. Only the objects
    of the file that can be appended are (see sourcebody.survey); raises PiecesError, loading nothing, when the file
    can't be read, has no body for the pieces, or its body, feet or rig can't be appended."""
    if not path or not os.path.isfile(path):
        raise PiecesError("The source body file '{:s}' doesn't exist".format(path))
    found = sourcebody.survey(path)
    if found.error or found.pieces_error:
        raise PiecesError(found.error or found.pieces_error)
    wanted = [found.pieces["body"]] + list(found.pieces["feet"])
    reason = next((found.reasons.get(name) for name in wanted + [found.pieces["rig"]] if found.reasons.get(name)),
                  None)
    if reason:
        raise PiecesError(reason)
    before = {item.as_pointer() for item in bpy.data.all_ids}
    try:
        collection = bpy.data.collections.new("Source Body")
        bpy.context.scene.collection.children.link(collection)
        objects, names = sourcebody.append_safe(path, found, PiecesError)
        by_name = dict(zip(names, objects))
        # The rig as the body brought it: it may be linked from another file, and then isn't among the file's own
        # objects.
        rig = _rig_of(by_name[wanted[0]]) if wanted[0] in by_name else None
        gone = next((name for name in wanted if name not in by_name), None if rig is not None else
                    found.pieces["rig"])
        if gone is not None:
            raise PiecesError("'{:s}' has no '{:s}' anymore: run Line Up again".format(os.path.basename(path), gone))
        for obj in objects:
            collection.objects.link(obj)
        for obj in objects:
            obj.hide_set(True)
        bpy.context.view_layer.update()  # their matrices, under their parents
        picked = PiecesBody(by_name[wanted[0]], [by_name[name] for name in found.pieces["feet"]], rig)
        picked.armature.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        yield picked
    finally:
        # Every datablock the load brought, the file's Library entry, fonts and particle settings included.
        added = [item for item in bpy.data.all_ids if item.as_pointer() not in before]
        if added:
            bpy.data.batch_remove(added)


# -----------------------------------------------------------------------------
# Placing a piece on the body

def surface_normals(points, tris):
    """Unit normals of the vertices ``points`` of triangles ``tris``, weighted by the triangles' areas."""
    a, b, c = (points[tris[:, k]] for k in range(3))
    faces = np.cross(b - a, c - a)
    normals = np.zeros_like(points)
    for k in range(3):
        np.add.at(normals, tris[:, k], faces)
    length = np.linalg.norm(normals, axis=1)
    return normals / np.maximum(length, 1e-12)[:, None]


@dataclass
class Placement:
    """Where `place` put a piece: moved by ``offset``, its median gap to the skin ``gap`` (m), the part of its
    points over 5 mm inside the body ``inside``, and how far it reaches past the body's bounds ``outside`` (m)."""
    offset: np.ndarray
    gap: float
    inside: float
    outside: float
    cost: float = 0.0
    # Every spot refined for the piece, this one included, cheapest first (see `choose_together`).
    choices: list = field(default_factory=list)

    @property
    def ok(self):
        return self.gap <= MAX_GAP and self.inside <= MAX_INSIDE and self.outside <= MAX_OUTSIDE


# Pieces of one import are one garment (`choose_together`). A placed piece moves to another of its spots that passes
# the limits and costs under CLEAR times its best only when that spot is over FAR closer to the garment: the closest
# such spot, of spots as close the cheapest. A layered skirt's layers fit the hips and the chest 30 cm above nearly
# alike (9 of 15 land on the hips); a strap fitting either leg keeps its best side.
# The garment's centre is the median of the placed pieces' best spots (weighted by their vertices) on each axis. A
# garment may have no middle piece: taken as they are, the spots of a pair of boots with straps (1000, 100, 1001 and 100
# vertices, at y +-0.10) put that centre on one leg, and every piece that fit there moved to it (real mirrored boots
# were kept apart only by CLEAR: the other leg cost 1.2e-6 against 2e-10). So, given the body's midline, spots are
# taken mirrored: how far each lies to the side of it, either side alike. A spot on one leg and its mirror on the other
# are then one place, and neither is closer. Telling by height alone instead (2026-12-13) let a top's piece of 7,102
# vertices leave its best spot at the hips for an arm at the chest's height, half a metre to the side.
# Only a garment worn on both sides is taken mirrored: at least BOTH_SIDES of the placed pieces' vertices on each side,
# not counting spots within MIDDLE of the midline. A single boot or glove is taken as it is, so its strap or cuff that
# fits the other leg or arm about as well joins it.
BOTH_SIDES = 0.2
MIDDLE = 0.02
CLEAR = 2.0
FAR = 0.15


def _weighted_median(values, weights):
    order = np.argsort(values)
    total = np.cumsum(np.asarray(weights, dtype=np.float64)[order])
    return values[order][np.searchsorted(total, total[-1] / 2.0)]


def choose_together(middles, placements, weights, midline=None, lateral=None):
    """The spot of each piece (unplaced bounds centre ``middles``, `place` results ``placements``, vertex counts
    ``weights``): its best, or a near-best spot that passes the limits and lies over FAR closer to the garment's
    centre; with the body's ``midline`` (a point on it) and ``lateral`` (its unit left-right axis), spots of a garment
    worn on both sides (see BOTH_SIDES) are taken mirrored about it. A piece whose best spot fails stays as it is."""
    placed = [k for k, placement in enumerate(placements) if placement.ok]
    if not placed:
        return list(placements)
    mass = np.array([weights[k] for k in placed], dtype=np.float64)
    if midline is not None:
        side = np.array([np.dot(middles[k] + placements[k].offset - midline, lateral) for k in placed])
        if min(mass[side > MIDDLE].sum(), mass[side < -MIDDLE].sum()) < BOTH_SIDES * mass.sum():
            midline = None
    if midline is None:
        def taken(spot):
            return np.asarray(spot, dtype=np.float64)
    else:
        lateral = np.asarray(lateral, dtype=np.float64)
        forward = np.cross(lateral, (0.0, 0.0, 1.0))

        def taken(spot):
            """``spot`` as (how far to the side of the midline, either side alike; forward; up)."""
            away = np.asarray(spot, dtype=np.float64) - midline
            return np.array((abs(np.dot(away, lateral)), np.dot(away, forward), away[2]))
    spots = np.array([taken(middles[k] + placements[k].offset) for k in placed])
    centre = np.array([_weighted_median(spots[:, axis], mass) for axis in range(3)])

    def apart(spot):
        return np.linalg.norm(taken(spot) - centre)
    chosen = []
    for middle, placement in zip(middles, placements):
        if not placement.ok:
            chosen.append(placement)
            continue
        here = apart(middle + placement.offset)
        near = [choice for choice in placement.choices
                if choice.ok and choice.cost < CLEAR * placement.cost and apart(middle + choice.offset) < here - FAR]
        chosen.append(min(near, key=lambda choice: (apart(middle + choice.offset), choice.cost))
                      if near else placement)
    return chosen


def _gaps(tree, points, body_points, body_normals, reach=None):
    """Each point's gap out of the skin (negative inside), and the normal it was measured along. With
    ``reach``, points farther than that from the body count as ``reach`` outside (the search stops there)."""
    # Threads pay off for the coarse grid's many points only (15 pieces: 7 s, 14 s threaded throughout,
    # 46 s without); for a few hundred, starting them costs more.
    workers = -1 if len(points) > 20000 else 1
    if reach is None:
        _distance, nearest = tree.query(points, workers=workers)
        normals = body_normals[nearest]
        return np.einsum("ij,ij->i", points - body_points[nearest], normals), normals
    distance, nearest = tree.query(points, distance_upper_bound=reach, workers=workers)
    found = np.isfinite(distance)
    gaps = np.full(len(points), reach)
    normals = np.zeros_like(points)
    normals[found] = body_normals[nearest[found]]
    gaps[found] = np.einsum("ij,ij->i", points[found] - body_points[nearest[found]], normals[found])
    return gaps, normals


def _costs(gaps):
    """Cost of each row of ``gaps``: the mean of its TRIM smallest capped squared errors."""
    errors = gaps - SKIN_GAP
    errors = np.where(errors < 0.0, INSIDE_WEIGHT * errors, errors)
    squares = np.minimum(np.abs(errors), CAP) ** 2
    kept = max(1, int(TRIM * squares.shape[-1]))
    return np.sort(squares, axis=-1)[..., :kept].mean(axis=-1)


def body_tree(body_points):
    """The cKDTree of ``body_points``, for `place`."""
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    from scipy.spatial import cKDTree

    return cKDTree(body_points)


def place(points, body_points, body_normals, seed=0, tree=None):
    """Where the piece ``points`` (world) sits on the body (``body_points`` with ``body_normals``; ``tree``: their
    `body_tree`, made here if not given), moved only. Returns a Placement."""
    if tree is None:
        tree = body_tree(body_points)
    rng = np.random.default_rng(seed)
    middle = (points.min(axis=0) + points.max(axis=0)) / 2.0
    centred = points - middle
    half = (centred.max(axis=0) - centred.min(axis=0)) / 2.0
    if np.max(2.0 * half - (body_points.max(axis=0) - body_points.min(axis=0))) > 2.0 * MAX_OUTSIDE:
        # Wherever it goes it reaches farther than MAX_OUTSIDE past the body (a floor or backdrop), and the grid
        # grows with its size (a 10 m floor: about 50 million points): try the body's middle only.
        starts = [(body_points.min(axis=0) + body_points.max(axis=0)) / 2.0]
    else:
        low, high = body_points.min(axis=0) - half, body_points.max(axis=0) + half
        axes = [np.arange(low[k], high[k] + 1e-9, GRID_STEP) for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        # Only centres from which the piece can touch the body.
        reach, _nearest = tree.query(grid, workers=-1)
        grid = grid[reach <= np.linalg.norm(half) + GRID_STEP]

        coarse = centred[rng.choice(len(centred), min(COARSE_SAMPLES, len(centred)), replace=False)]
        # Gaps past CAP cost the same, so the coarse search needn't look farther.
        gaps, _normals = _gaps(tree, (grid[:, None, :] + coarse[None]).reshape(-1, 3), body_points, body_normals,
                               reach=SKIN_GAP + CAP)
        order = np.argsort(_costs(gaps.reshape(len(grid), len(coarse))))
        starts = []
        for index in order:
            if all(np.linalg.norm(grid[index] - other) > 1.5 * GRID_STEP for other in starts):
                starts.append(grid[index])
                if len(starts) == CANDIDATES:
                    break

    fine = centred[rng.choice(len(centred), min(FINE_SAMPLES, len(centred)), replace=False)]
    results = []
    for start in starts:
        at = start.copy()
        for _step in range(STEPS):
            gaps, normals = _gaps(tree, fine + at, body_points, body_normals)
            errors = gaps - SKIN_GAP
            weights = 1.0 / (1.0 + (errors / 0.01) ** 2)
            matrix = (normals * weights[:, None]).T @ normals + 1e-9 * np.eye(3)
            step = np.linalg.solve(matrix, -(normals * (weights * errors)[:, None]).sum(axis=0))
            at = at + step
            if np.linalg.norm(step) < 1e-4:
                break
        results.append((float(_costs(_gaps(tree, fine + at, body_points, body_normals)[0])), at))
    choices = []
    low, high = body_points.min(axis=0), body_points.max(axis=0)
    for cost, at in sorted(results, key=lambda result: result[0]):
        placed = centred + at
        gaps, _normals = _gaps(tree, placed, body_points, body_normals)
        outside = max(0.0, float(np.max(low - placed.min(axis=0))), float(np.max(placed.max(axis=0) - high)))
        choices.append(Placement(at - middle, float(np.median(np.abs(gaps))), float((gaps < -INSIDE).mean()),
                                 outside, cost))
    best = choices[0]
    best.choices = choices
    return best


# The export writes each prim's node with its scale only, not how the prim was turned where it was worn, so a piece
# comes in as its maker uploaded it. Most face the export's forward (+X), but a skirt's and a sweater's pieces
# (2026-12-08) came in a quarter turn off: placed by moving only, the skirt hung 27 mm off the body (4.6 mm turned), and
# Line Up carried it to the FFXIV body a quarter turn off. So an import is placed at each of TURNS (degrees about Z) and
# keeps the turn its pieces fit best at (see `pick_turn`). The source body's forward decides the default: the turn
# that takes +X onto it (``first``), and a second guess, the one that takes -Y onto it (``second``), as every export
# measured that isn't +X-forward faces -Y (a pair of jeans and a top of one maker, capris and panties of another, a pair
# of shorts, that skirt and sweater).
# On a body facing +X (2026-12-08, 83 exports), 7 cost 8-51 times less at 90 (that skirt and sweater, the jeans and top,
# the capris and panties, the shorts); the others at most 2.3 times less at any turn (a snake around the chest; every
# garment under 1.8). A quarter turn either way can tie (that top: 90 and -90 within 1 %, 110 against 109 e-6), so the
# front of a turned top faced back half the time: of two turns past the gate, ``second`` wins a tie within TURN_TIE.
# On a body facing -Y (2026-12-13, 90 exports), -90 is the cheapest turn for 71, but keeping 0 unless another turn cost
# under 1 / TURN_CLEAR as much left 37 at 0, many a quarter turn off (a skirt sideways on one hip): with the gate
# applied to the wrong default there was no gap at it (3.98 kept, 4.17 turned). Trying four turns placed a layered
# skirt's 15 pieces 9 s slower (its Line Up with Stretch Limbs and Fit Shape: 59 to 68 s).
# TURN_TIE: the ties measured need 1.01 (that top) and 0.97 (panties placing more at ``second``, see `pick_turn`); a
# pair of jeans that must stay at ``first`` is 2.33 off. Kept tight so a garment that barely fails at ``first`` doesn't
# flip.
TURNS = (0.0, 90.0, -90.0, 180.0)
TURN_CLEAR = 4.0
TURN_TIE = 1.25


def turn_about_z(degrees, centre):
    """4x4 matrix turning ``degrees`` about the vertical through ``centre``."""
    angle = np.radians(degrees)
    matrix = np.eye(4)
    matrix[:2, :2] = ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle)))
    matrix[:3, 3] = centre - matrix[:3, :3] @ centre
    return matrix


def body_forward(joints):
    """The way a body with ``joints`` (part -> world point) faces, in the XY plane, as Line Up finds a body's facing
    (`lineup.solve`): across its left and right hips and shoulders. +X when it has neither."""
    lateral = np.zeros(3)
    for left, right in (("thigh_l", "thigh_r"), ("upperarm_l", "upperarm_r")):
        if left in joints and right in joints:
            across = np.asarray(joints[left], dtype=np.float64) - np.asarray(joints[right], dtype=np.float64)
            lateral = lateral + across / max(np.linalg.norm(across), 1e-12)
    forward = np.cross(lateral, (0.0, 0.0, 1.0))
    length = np.linalg.norm(forward)
    return forward / length if length > 1e-9 else np.array((1.0, 0.0, 0.0))


def _nearest_turn(degrees):
    """The one of TURNS closest to ``degrees`` about Z."""
    return min(TURNS, key=lambda turn: abs((turn - degrees + 180.0) % 360.0 - 180.0))


def _front_turn(forward):
    """The one of TURNS that takes the export's forward (+X) onto a body's ``forward``."""
    return _nearest_turn(np.degrees(np.arctan2(forward[1], forward[0])))


def pick_turn(costs, ok, weights, forward=(1.0, 0.0, 0.0)):
    """The one of TURNS an import keeps, from each turn's (rows in TURNS order) Placement costs ``costs`` and
    whether each piece placed ``ok`` (columns: the pieces, of ``weights`` vertices), on a body facing ``forward``.

    ``first``, the turn that takes the export's forward (+X) onto the body's, unless another turn costs under
    1 / TURN_CLEAR as much: then the cheapest, or ``second`` (that takes -Y onto it) when it is past the gate too and
    within TURN_TIE of the cheapest. Else ``second`` when ``first`` places under half the vertices ``second`` does
    and ``second`` costs at most TURN_TIE times as much as ``first``."""
    costs, ok = np.asarray(costs, dtype=np.float64), np.asarray(ok, dtype=bool)
    weights = np.asarray(weights, dtype=np.float64)
    first = _front_turn(forward)
    second = _nearest_turn(first + 90.0)
    # Pieces that fail at every turn (a demo's board) cost about the same at each and only flatten the ratios: a
    # failing board measured 9.0e-4 at every turn, a garment 2e-5 to 5e-4 (2026-12-13).
    active = ok.any(axis=0)
    if not active.any():
        active = np.ones(len(weights), dtype=bool)
    cost = dict(zip(TURNS, costs[:, active] @ weights[active] / weights[active].sum()))
    placed = dict(zip(TURNS, ok @ weights))
    clear = [turn for turn in TURNS if TURN_CLEAR * cost[turn] < cost[first]]
    if clear:
        cheapest = min(TURNS, key=lambda turn: cost[turn])
        # The two quarter turns of a top tie within 1 % (110 against 109 e-6): its front faced back half the time.
        return second if second in clear and cost[second] <= TURN_TIE * cost[cheapest] else cheapest
    # Panties of one maker place 34 % of their vertices at ``first`` and 100 % at ``second``, at 34 against 33 e-6
    # (their capris clearly at ``second``); a pair of jeans made for another body places 0 % and 100 % but costs 2.3
    # times as much at ``second``: it stays, and fails placement facing the right way (2026-12-13).
    if placed[first] < 0.5 * placed[second] and cost[second] <= TURN_TIE * cost[first]:
        return second
    return first


def place_import(spread, body_points, body_normals, forward=(1.0, 0.0, 0.0)):
    """Where the pieces of an import (``spread``: each one's points, world) sit on the body facing ``forward``, all
    turned about Z by the one of TURNS `pick_turn` takes. Returns (degrees, the turn as a 4x4 matrix, the turned
    points, a Placement each)."""
    weights = np.array([len(where) for where in spread], dtype=np.float64)
    every = np.concatenate(spread)
    centre = (every.min(axis=0) + every.max(axis=0)) / 2.0
    tree = body_tree(body_points)
    tried = []
    for degrees in TURNS:
        matrix = turn_about_z(degrees, centre)
        turned = [lineup.apply_matrix(matrix, where) for where in spread]
        placements = [place(where, body_points, body_normals, tree=tree) for where in turned]
        tried.append((degrees, matrix, turned, placements))
    turn = pick_turn([[placement.cost for placement in attempt[3]] for attempt in tried],
                     [[placement.ok for placement in attempt[3]] for attempt in tried], weights, forward)
    return tried[TURNS.index(turn)]


# -----------------------------------------------------------------------------
# Lining up an import

def torso_centre(joints):
    """Where a piece that can't be placed goes: halfway between the hips and the neck."""
    return (np.asarray(joints[lineup.TORSO]) + np.asarray(joints[lineup.NECK])) / 2.0


def twin_name(name):
    """The other side's name of a bone of the pieces' body (mHipLeft, L_UPPER_LEG, LEFT_PEC...), or None."""
    for left, right in (("Left", "Right"), ("LEFT", "RIGHT"), ("left", "right")):
        if left in name:
            return name.replace(left, right)
        if right in name:
            return name.replace(right, left)
    for left, right in (("L_", "R_"), ("l_", "r_")):
        if name.startswith(left):
            return right + name[len(left):]
        if name.startswith(right):
            return left + name[len(right):]
    for left, right in (("_L", "_R"), (".L", ".R"), ("_l", "_r"), (".l", ".r")):
        if name.endswith(left):
            return name[:-len(left)] + right
        if name.endswith(right):
            return name[:-len(right)] + left
    return None


# Where a piece spans both legs (a dress's front and back between the thighs), the nearest body point switches
# from one leg to the other between two rows of its vertices, and Line Up pulled that row apart by the difference
# of the legs' moves: on a dress (2026-11-22) up to 9.4 times as long, 87 mm at the hem, the devkit body's legs
# converging about 5 degrees and the FFXIV body's hanging straight. So the share each left group has of it and its
# right twin is smoothed over the piece's surface (coincident vertices welded) over about SIDE_BLEND (m), keeping
# their sum: the hem's opening spreads over the panel. A piece only on one side (a boot, a glove, each trouser
# leg away from the crotch) keeps its weights. On 7 exports for that body, 12 cm beat 8 cm with Fit Shape on (two
# layers of a layered skirt got worse at 8 cm and not at 12) and on the dress; boot pieces crossing the middle went
# from up to 185 times as long to under 4 at either width.
SIDE_BLEND = 0.12
WELD = 1e-5


def even_sides(points, tris, names, weights, width=None):
    """``weights`` (one column per group of ``names``, a row per vertex at ``points`` of the triangles ``tris``)
    with each left and right group's share of their sum smoothed over the surface, about ``width`` (m, by default
    SIDE_BLEND) wide, and their sum kept."""
    width = SIDE_BLEND if width is None else width
    weights = np.asarray(weights, dtype=np.float64)
    index = {name: k for k, name in enumerate(names)}
    pairs = [(k, index[twin_name(name)]) for k, name in enumerate(names)
             if twin_name(name) in index and k < index[twin_name(name)]]
    # Only pairs this piece has both sides of.
    pairs = [(a, b) for a, b in pairs if weights[:, a].any() and weights[:, b].any()]
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if not pairs or not len(tris) or width <= 0:
        return weights
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    import scipy.sparse as sparse
    from scipy.sparse.linalg import splu
    from .robust_transfer.weighttransfer import find_vertex_merge_map

    points = np.asarray(points, dtype=np.float64)
    merge = find_vertex_merge_map(points, WELD)
    count = int(merge.max()) + 1
    members = np.bincount(merge, minlength=count).astype(np.float64)
    centres = np.stack([np.bincount(merge, points[:, k], count) for k in range(3)], axis=1) / members[:, None]
    edges = merge[np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))]
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    # One implicit diffusion step, (I + width^2 L) x = b, L the graph Laplacian with weights 1 / length^2.
    links = width * width / np.maximum(((centres[edges[:, 0]] - centres[edges[:, 1]]) ** 2).sum(axis=1), 1e-12)
    rows, cols = edges[:, 0], edges[:, 1]
    degree = np.bincount(rows, links, count) + np.bincount(cols, links, count)
    system = sparse.coo_matrix((np.concatenate((-links, -links, 1.0 + degree)),
                                (np.concatenate((rows, cols, np.arange(count))),
                                 np.concatenate((cols, rows, np.arange(count))))), shape=(count, count))
    columns = []
    for a, b in pairs:
        columns.append(np.bincount(merge, weights[:, a], count) / members)
        columns.append(np.bincount(merge, weights[:, a] + weights[:, b], count) / members)
    smooth = splu(system.tocsc()).solve(np.stack(columns, axis=1))
    out = weights.copy()
    for k, (a, b) in enumerate(pairs):
        left, total = smooth[:, 2 * k], smooth[:, 2 * k + 1]
        share = np.divide(left, total, out=np.zeros(count), where=total > 1e-9)
        both = weights[:, a] + weights[:, b]
        out[:, a] = both * np.clip(share[merge], 0.0, 1.0)
        out[:, b] = both - out[:, a]
    return out


def hands_only(groups, rig):
    """``groups`` (group name -> weight per body point) with each finger group's weight added to its hand's main
    group (``rig``: what `lineup.rig_parts` gives for the body's armature), so cloth past the wrist borrows from the
    hand only. A cuff hanging over the thumb took the thumb's weights (up to 0.91 on a dress, 2026-12-06), and Line
    Up turned it with the thumb: every cuff edge stretched over 2x joined a vertex the thumb ruled."""
    _parts, deform, main, _guessed = rig
    out = dict(groups)
    for name, part in deform.items():
        if name not in out or part not in lineup.DIGIT_PARTS:
            continue
        hand = main.get(lineup.part_name("hand", lineup.DIGIT_PARTS[part][2]))
        if hand is None or hand == name:
            continue
        column = out.pop(name)
        out[hand] = out[hand] + column if hand in out else column
    return out


def borrow_groups(piece, body_points, body_groups):
    """Give each vertex of ``piece`` the weights of the nearest of ``body_points`` in ``body_groups`` (name ->
    weight per body point), with left and right evened out where the piece spans both sides (`even_sides`), as
    vertex groups."""
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    from scipy.spatial import cKDTree

    points = lineup.mesh_positions(piece)
    _distance, nearest = cKDTree(body_points).query(points)
    names = list(body_groups)
    if not names:
        return
    borrowed = even_sides(points, lineup.mesh_tris(piece), names,
                          np.stack([body_groups[name][nearest] for name in names], axis=1))
    for name, weights in zip(names, borrowed.T):
        levels = np.round(weights * 255.0).astype(np.int64)
        if not levels.any():
            continue
        group = piece.vertex_groups.new(name=name)
        for level in np.unique(levels[levels > 0]):
            group.add(np.flatnonzero(levels == level).tolist(), level / 255.0, 'REPLACE')


# -----------------------------------------------------------------------------
# Pieces that meet at their edges

# These exports lose where each piece was worn (every piece comes in centred on one spot), and Line Up placed each piece
# on its own, so pieces of one garment parted at their seams: a jumpsuit's strap stood off its top (2026-12-11). But
# where two pieces meet, the file still tells how: after one move, one piece's open border lies on the other's. Such
# pieces are put together first and placed as one (`seams`, `seam_groups`). Measured on 96 exports (2026-12-11, borders
# welded at WELD; a piece's "share": its border points within SEAM_GAP of the other's border; "whole": the lesser of the
# two pieces' vertices within SEAM_GAP of the other's): seams of a garment 178 to 1,160 border points, shares 58-100 %
# (that jumpsuit's top and strap 58/59 %), whole 0-20 %, moves up to 439 mm (a pair of boots' soles); hair layers and
# duplicate variants whole 48-100 % (one hair 52-94 %, a hair of 10 pieces 58 % with shares of 52 %, another 66-100 %,
# another 51 %, a bodysuit's layer 48 %); pieces that only touch here and there shares under 50 % (a pair of shorts
# 15/7 %, the first hair's layers 47/48 % with whole 41 %, another hair 35 %).
SEAM_GAP = 0.0005
SEAM_POINTS = 8
SEAM_SHARE = 0.5
COPY_SHARE = 0.4
# A piece lying on the other mirrored in X or Y (a left and a right boot) is no seam: at least COPY_SHARE of it does so,
# and over MIRROR_MARGIN more than unmirrored. A piece that is its own mirror image lies on the other as much either way
# (both counted on SEAM_CHECK points sampled alike, the one set the other's mirror image); the mirrored boot shafts of
# the tests 100 % against 34 %, a band around the waist that is its own mirror image 50 % either way.
MIRROR_MARGIN = 0.2
# The move is voted for (`_voted`): SEAM_VOTERS border points of the piece with the shorter border, each difference to
# the other's border binned SEAM_BIN (m) wide, the SEAM_PEAKS fullest bins tried on SEAM_SAMPLE of its border points,
# and on all of them only when a share reaches SEAM_SHARE * SEAM_LIKELY there; whole is counted on SEAM_CHECK points.
# Over the 96 exports this took at most 2.3 s (a hair's 11 pieces), 1.1 s for the hair of 10 pieces of up to 54,542
# vertices. Sliding the border onto the other's from a few starts instead (translation-only ICP) found other seams with
# each sample size, and 10 s for that hair: it stopped 7 mm short of the jumpsuit's two halves, 4 % of their borders on
# each other where 90 % meet. Within a group, a pair whose move disagrees with the others' by over
# SEAM_AGREE (m) is left out.
SEAM_VOTERS = 16
SEAM_BIN = 0.004
SEAM_PEAKS = 8
SEAM_SAMPLE = 256
SEAM_LIKELY = 0.6
SEAM_CHECK = 2048
SEAM_AGREE = 0.001


def _border(points, tris):
    """(the open border's points, every point) of the triangles ``tris`` of ``points``, points on one spot (within
    WELD: the exports split their meshes along UV seams) taken once."""
    key = np.round(np.asarray(points, dtype=np.float64) / WELD).astype(np.int64)
    _keys, first, weld = np.unique(key, axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    spots = points[first]
    if not len(tris):
        return spots[:0], spots
    corners = weld[np.asarray(tris, dtype=np.int64).reshape(-1, 3)]
    edges = np.sort(np.concatenate((corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]])), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    codes, counts = np.unique(edges[:, 0] * len(spots) + edges[:, 1], return_counts=True)
    once = codes[counts == 1]
    return spots[np.unique(np.concatenate((once // len(spots), once % len(spots))))], spots


def _sample(points, count, seed=0):
    if len(points) <= count:
        return points
    return points[np.random.default_rng(seed).choice(len(points), count, replace=False)]


def _voted(voters, border):
    """Moves that may lay the points ``voters`` on the points ``border``: every difference of a point of ``border``
    and a voter binned SEAM_BIN wide, the mean difference in each of the SEAM_PEAKS fullest bins. Points that meet all
    give one difference, so the move that lays the most voters on the border fills a bin (or the few it straddles)."""
    differences = (border[None] - voters[:, None]).reshape(-1, 3)
    bins = np.floor(differences / SEAM_BIN).astype(np.int64)
    bins -= bins.min(axis=0)
    span = bins.max(axis=0) + 1
    codes = (bins[:, 0] * span[1] + bins[:, 1]) * span[2] + bins[:, 2]
    _codes, inverse, votes = np.unique(codes, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    return [differences[inverse == k].mean(axis=0) for k in np.argsort(-votes, kind="stable")[:SEAM_PEAKS]]


def _on(tree, points):
    """Whether each of ``points`` lies within SEAM_GAP of a point of ``tree``."""
    return tree.query(points, distance_upper_bound=SEAM_GAP)[0] < SEAM_GAP


def _settle(moving, tree, move, reach=SEAM_GAP, steps=5):
    """``move`` refined on the points of ``moving`` that lie within ``reach`` of those of ``tree`` only."""
    move = np.array(move, dtype=np.float64)
    for _step in range(steps):
        distance, nearest = tree.query(moving + move, distance_upper_bound=reach)
        near = distance < reach
        if near.sum() < 3:
            break
        step = (tree.data[nearest[near]] - (moving[near] + move)).mean(axis=0)
        move += step
        if np.linalg.norm(step) < 1e-8:
            break
    return move


def seams(points, tris):
    """The pieces (``points``: each one's world points, ``tris``: its triangles) whose open borders meet after one
    move (see SEAM_GAP): (i, j, the move of piece i laying its border on piece j's) for each pair, i < j."""
    return _seams(points, tris)[0]


def _seams(points, tris):
    """`seams`; for each piece the first piece it is again (itself when none, see below); and for each pair how many
    border points its move lays on the other piece's border (what `seam_groups` trusts most)."""
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    from scipy.spatial import cKDTree

    borders, spots = [], []
    for where, faces in zip(points, tris):
        border, welded = _border(np.asarray(where, dtype=np.float64), faces)
        borders.append((border, cKDTree(border), _sample(border, SEAM_SAMPLE)) if len(border) >= SEAM_POINTS else None)
        spots.append(welded)
    trees = {}

    def lies_on(where, others, move=0.0):
        """The share of the points ``where`` (at most SEAM_CHECK) within SEAM_GAP of piece ``others``' after
        ``move``."""
        if others not in trees:
            trees[others] = cKDTree(spots[others])
        return _on(trees[others], _sample(where, SEAM_CHECK) + move).mean()

    def whole(k, others, move=0.0):
        return lies_on(spots[k], others, move)

    def mirrored(k, axis):
        """Piece k's welded points mirrored along ``axis`` (0: X, 1: Y) about the middle of its bounds."""
        flipped = spots[k].copy()
        flipped[:, axis] = flipped[:, axis].min() + flipped[:, axis].max() - flipped[:, axis]
        return flipped

    # A piece that is another one again (as many points and border points, all on the other's) is searched as that
    # one: hair exports hold several (four pairs among the ten pieces of the hair above).
    same = list(range(len(borders)))
    for k, border in enumerate(borders):
        same[k] = next((other for other in range(k) if same[other] == other and border is not None and
                        borders[other] is not None and len(spots[other]) == len(spots[k]) and
                        len(borders[other][0]) == len(border[0]) and whole(k, other) == 1.0), k)
    known, found, matched = {}, [], []
    for i in range(len(borders)):
        for j in range(i + 1, len(borders)):
            if borders[i] is None or borders[j] is None or same[i] == same[j]:
                continue
            p, q = sorted((same[i], same[j]))
            if (p, q) not in known:
                # The piece with the shorter border moves: most of it lies on the other's where they meet.
                a, b = (q, p) if len(borders[q][0]) < len(borders[p][0]) else (p, q)
                move, count = _seam(borders[a], borders[b])
                # Copies and layers lie on each other: much of each piece on the other. Of pieces that meet, the
                # smaller can lie much on the larger (a top's: 48 %, the larger's 13 % on it), so the lesser
                # share counts.
                if move is not None and min(whole(a, b, move), whole(b, a, -move)) >= COPY_SHARE:
                    move = None
                # A left and a right boot at one spot: round tops meet, the shafts lie on each other mirrored. A piece
                # that is its own mirror image (a band around the waist) lies on the other as much either way. Seams
                # are found before the import is turned, so on one a quarter turn off left and right lie along X.
                if move is not None:
                    straight = whole(a, b, move)
                    for axis in (0, 1):
                        mirror = lies_on(mirrored(a, axis), b, move)
                        if mirror >= COPY_SHARE and mirror > straight + MIRROR_MARGIN:
                            move = None
                            break
                known[p, q] = (move if move is None or a == p else -move), count
            move, count = known[p, q]
            if move is not None:
                found.append((i, j, move if same[i] == p else -move))
                matched.append(count)
    return found, same, matched


def _seam(a, b):
    """The move laying the border of piece ``a`` on that of ``b`` (each: its border points, their tree, a sample of
    them) where it meets that (see SEAM_POINTS, SEAM_SHARE), and how many of a's border points it lays there; or
    (None, 0)."""
    border_a, tree_a, sample_a = a
    border_b, tree_b, sample_b = b
    # Each voted move settled on the sample (within a bin, then within SEAM_GAP), the one laying the most of it on b's
    # border kept; of the best two, the one laying the most of a's whole border there (a move one row of points along a
    # seam can do nearly as well on a sample).
    tried = []
    for move in _voted(_sample(sample_a, SEAM_VOTERS), border_b):
        move = _settle(sample_a, tree_b, _settle(sample_a, tree_b, move, SEAM_BIN))
        tried.append((int(_on(tree_b, sample_a + move).sum()), move))
    tried.sort(key=lambda found: -found[0])
    likely = SEAM_SHARE * SEAM_LIKELY
    if tried[0][0] < likely * len(sample_a) and _on(tree_a, sample_b - tried[0][1]).mean() < likely:
        return None, 0
    settled = [_settle(border_a, tree_b, move) for _count, move in tried[:2 if len(sample_a) < len(border_a) else 1]]
    move = max(settled, key=lambda move: int(_on(tree_b, border_a + move).sum()))
    on_b, on_a = _on(tree_b, border_a + move), _on(tree_a, border_b - move)
    if on_b.sum() < SEAM_POINTS or max(on_b.mean(), on_a.mean()) < SEAM_SHARE:
        return None, 0
    return move, int(on_b.sum())


def _links(pairs):
    links = {}
    for i, j, move in pairs:
        links.setdefault(i, []).append((j, -move))  # piece i moved by move lies on piece j
        links.setdefault(j, []).append((i, move))
    return links


def _moves_along(pairs, anchor, count):
    """Each piece's move along ``pairs`` from ``anchor`` (unmoved), breadth first; None unless it reaches ``count``
    pieces."""
    links = _links(pairs)
    moves, queue = {anchor: np.zeros(3)}, [anchor]
    while queue:
        k = queue.pop(0)
        for other, step in links.get(k, ()):
            if other not in moves:
                moves[other] = moves[k] + step
                queue.append(other)
    return moves if len(moves) == count else None


def _agree(moves, pairs):
    return [(i, j, move) for i, j, move in pairs if np.linalg.norm(moves[i] - moves[j] - move) <= SEAM_AGREE]


def seam_groups(sizes, pairs, matched=None):
    """The pieces (``sizes``: each one's vertex count) put together by ``pairs`` (from `seams`): (the groups, each
    (its pieces' indices, each one's move), in the order of their first piece; the pairs they keep). In a group the
    piece with the most vertices stays and the others move along the pairs. Where the pairs close a loop, one of them
    may be wrong, so each way through the group that leaves one pair out is tried: the moves the most pairs agree with
    (within SEAM_AGREE) are kept, of those the ones whose pairs that disagree have the fewest border points on each
    other (``matched``, one count per pair, from `_seams`; in a loop of three with one wrong pair, each way agrees with
    two, and a wrong pair at no move is likely, every piece coming in at one spot), then the ones moving the pieces
    least; and the pairs that disagree are left out."""
    pairs = [(i, j, np.asarray(move, dtype=np.float64)) for i, j, move in pairs]
    matched = [1] * len(pairs) if matched is None else list(matched)
    strength = {(i, j): count for (i, j, _move), count in zip(pairs, matched)}

    def left_out(way, inside):
        return (sum(strength[i, j] for i, j, _move in inside) -
                sum(strength[i, j] for i, j, _move in _agree(way, inside)))

    links = _links(pairs)
    moves, groups = {}, []
    for first in range(len(sizes)):
        if first in moves:
            continue
        members, queue = {first}, [first]
        while queue:
            for other, _step in links.get(queue.pop(), ()):
                if other not in members:
                    members.add(other)
                    queue.append(other)
        anchor = max(sorted(members), key=lambda k: sizes[k])
        inside = [pair for pair in pairs if pair[0] in members]
        if len(inside) < len(members):
            found = _moves_along(inside, anchor, len(members))
        else:
            ways = [way for way in (_moves_along(inside[:k] + inside[k + 1:], anchor, len(members))
                                    for k in range(len(inside))) if way is not None]
            found = min(ways, key=lambda way: (-len(_agree(way, inside)), left_out(way, inside),
                                               sum(np.linalg.norm(move) for move in way.values())))
        moves.update(found)
        members = sorted(members)
        groups.append((members, [moves[k] for k in members]))
    return groups, _agree(moves, pairs)


# Pieces put together stay together while they are placed (every pair of vertices that met within 0.5 mm on the body
# the pieces were made for), but Line Up then moves each piece on its own (`lineup.plan`, `even_sides`, `lineup.ease`
# per mesh, the carry), and they part again in places. Measured on 12 exports (2026-12-11): medians about 0, p90 up to
# 4 mm, the worst pairs 1.5-6.6 mm apart (a jumpsuit's halves 5.3 mm, a pair of boots' soles 6.6, other boots 5.9, a
# pair of shorts 5.9, a dress 4.9); with Fit Shape off `lineup.plan` alone opened them 1.6-6.1 mm, with it on mostly
# the ease (another jumpsuit: 0.008 mm after the carry, 4.85 after the ease), those soles the carry
# (`sourcebody.carry`); each piece's sides evened out and eased on its own, likely. So after Line Up the vertices that
# met are put back together at their middle (`close_seams`), and each piece's vertices around move along smoothly
# (`spread_seam`), none from SEAM_SPREAD (m) along the surface on. On those exports, with Fit Shape on and off, the
# vertices that met end 0.0000 mm apart and the edges around keep 0.78-1.32 times their length, but where the closing
# moves of seam vertices a few mm apart differ by 1-3 mm (the second jumpsuit 0.86-1.38, a pair of panties
# 0.73-1.94); reaching out 10 or 20 times the largest move instead changed none of it, nor did cotangent weights
# (2026-12-11).
SEAM_SPREAD = 0.02


def seam_vertices(points, pairs):
    """For each pair (i, j, move) of pieces put together (``points``: each one's world points, put together): (i,
    vertices of i, j, vertices of j), two vertices that are each other's nearest in the other piece and lie within
    SEAM_GAP. (Each vertex with every one within SEAM_GAP, a seam where one piece lies on the other, as a pair of
    panties' two layers, chains its vertices into one, and closing it pulls them all to one point.)"""
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    from scipy.spatial import cKDTree

    trees, found = {}, []
    for i, j, _move in pairs:
        for k in (i, j):
            if k not in trees:
                trees[k] = cKDTree(points[k])
        distance, theirs = trees[j].query(points[i], distance_upper_bound=SEAM_GAP)
        ours = np.flatnonzero(distance < SEAM_GAP)
        theirs = theirs[ours]
        back = trees[i].query(points[j][theirs])[1]
        ours, theirs = ours[back == ours], theirs[back == ours]
        if len(ours):
            found.append((i, ours, j, theirs))
    return found


def _shift_mesh(obj, shift):
    """Move the vertices of mesh ``obj`` (every shape key) by ``shift`` (a row per vertex, world space)."""
    local = shift @ np.linalg.inv(np.array(obj.matrix_world)[:3, :3]).T
    mesh = obj.data
    blocks = list(mesh.shape_keys.key_blocks) if mesh.shape_keys is not None else []
    for data in [mesh.vertices] + [block.data for block in blocks]:
        co = np.empty(len(mesh.vertices) * 3)
        data.foreach_get("co", co)
        data.foreach_set("co", (co.reshape(-1, 3) + local).ravel())
    mesh.update()


def spread_seam(points, tris, seam, moves, reach):
    """The move of each vertex of a piece (``points``, triangles ``tris``) whose vertices ``seam`` move by ``moves``
    (a row each): harmonic over its surface (coincident vertices welded, each edge weighted 1 / length^2), so the
    vertices around follow smoothly, none from ``reach`` (m, along the surface) away from the seam on, nor those of
    parts the seam isn't on. (Taking the move of the nearest seam vertex instead, neighbours took different ones:
    edges up to 4.5 times as long on 13 exports.)"""
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    import scipy.sparse as sparse
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import splu
    from .robust_transfer.weighttransfer import find_vertex_merge_map

    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    merge = find_vertex_merge_map(points, WELD)
    count = int(merge.max()) + 1
    members = np.bincount(merge, minlength=count).astype(np.float64)
    centres = np.stack([np.bincount(merge, points[:, k], count) for k in range(3)], axis=1) / members[:, None]
    values = np.zeros((count, 3))
    hits = np.bincount(merge[seam], minlength=count)
    np.add.at(values, merge[seam], moves)
    fixed = hits > 0
    values[fixed] /= hits[fixed, None]
    edges = merge[np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))]
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    if len(edges):
        rows, cols = edges[:, 0], edges[:, 1]
        lengths = np.maximum(np.linalg.norm(centres[rows] - centres[cols], axis=1), 1e-9)
        distance = dijkstra(sparse.coo_matrix((lengths, (rows, cols)), shape=(count, count)).tocsr(), directed=False,
                            indices=np.flatnonzero(fixed), min_only=True, limit=reach)
        free = np.flatnonzero(~fixed & (distance < reach))
        if len(free):
            links = 1.0 / lengths ** 2
            degree = np.bincount(rows, links, count) + np.bincount(cols, links, count)
            laplacian = sparse.coo_matrix((np.concatenate((-links, -links, degree)),
                                           (np.concatenate((rows, cols, np.arange(count))),
                                            np.concatenate((cols, rows, np.arange(count))))),
                                          shape=(count, count)).tocsr()[free]
            # The free vertices' rows, L x = 0: what the fixed ones (the seam's moves, the rest none) give.
            values[free] = splu(laplacian[:, free].tocsc()).solve(-(laplacian @ values))
    return values[merge]


def close_seams(pieces, met):
    """Put the vertices that met (``met``, from `seam_vertices`) of ``pieces`` back together, each at the middle of
    those it met (and those they met: where three pieces meet, as a stacked copy and the piece both meet), each
    piece's vertices around moved along (`spread_seam`)."""
    if not met:
        return
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    involved = sorted({k for i, _ours, j, _theirs in met for k in (i, j)})
    where = [lineup.mesh_positions(pieces[k]) for k in involved]
    start = dict(zip(involved, np.cumsum([0] + [len(points) for points in where])))
    everything = np.concatenate(where)
    first = np.concatenate([start[i] + ours for i, ours, _j, _theirs in met])
    second = np.concatenate([start[j] + theirs for _i, _ours, j, theirs in met])
    _count, label = connected_components(
        coo_matrix((np.ones(len(first)), (first, second)), shape=(len(everything), len(everything))), directed=False)
    seam = np.unique(np.concatenate((first, second)))
    sums = np.zeros((len(everything), 3))
    np.add.at(sums, label[seam], everything[seam])
    middle = sums[label[seam]] / np.bincount(label[seam], minlength=len(everything))[label[seam], None]
    for k, points in zip(involved, where):
        mine = (seam >= start[k]) & (seam < start[k] + len(points))
        move = middle[mine] - everything[seam[mine]]
        _shift_mesh(pieces[k], spread_seam(points, lineup.mesh_tris(pieces[k]), seam[mine] - start[k], move,
                                           SEAM_SPREAD))


def _named(obj, copies):
    return obj.name if not copies else "{:s} (and {:d} {:s})".format(obj.name, copies,
                                                                     "copy" if copies == 1 else "copies")


def joined_names(pieces, pairs, same):
    """(name, name) of each two pieces of ``pairs`` put together, pieces that are another one again (``same``, from
    `_seams`) told once with it: "A (and 2 copies)"."""
    sides = {}
    for i, j, _move in pairs:
        if same[i] > same[j]:
            i, j = j, i
        found = sides.setdefault((same[i], same[j]), (set(), set()))
        found[0].add(i)
        found[1].add(j)
    return [(_named(pieces[p], len(left) - 1), _named(pieces[q], len(right) - 1))
            for (p, q), (left, right) in sides.items()]


@dataclass
class PiecesResult:
    """What `line_up` did: the names of the pieces it ``placed`` on the source body, those that ``failed`` (put at
    its torso), the root prims and meshes without vertices it ``skipped``, and Line Up's ``plan``. ``around``: the
    source body's name when the pieces were carried from it to the body by shape; else ``not_around`` says why not
    ("" when it wasn't asked for). ``copies``: (name, name of the larger piece) of the pieces left as they were
    because they are smaller copies of another (see COPY_SIZE). ``turn``: degrees about Z the pieces were turned to
    fit the source body (see TURNS), and ``extra_turn`` how far past the turn that takes their forward (+X) onto the
    body's, one of TURNS (0 for an export that faced the body's way). ``joined``: (name, name) of the pieces put
    together where their edges meet (see SEAM_GAP)."""
    placed: list
    failed: list
    skipped: list
    plan: object
    around: str = ""
    not_around: str = ""
    copies: list = field(default_factory=list)
    turn: float = 0.0
    joined: list = field(default_factory=list)
    extra_turn: float = 0.0


def _surface(objects):
    """Rest positions, triangles and weights (group name -> weight per point) of ``objects``, as one."""
    points, tris, groups, first = [], [], {}, 0
    for obj in objects:
        co = lineup.mesh_positions(obj)
        names = [group.name for group in obj.vertex_groups]
        weights = lineup.mesh_weights(obj, names)
        for k, name in enumerate(names):
            column = groups.setdefault(name, [])
            column.append((first, weights.column(k)))
        points.append(co)
        tris.append(lineup.mesh_tris(obj) + first)
        first += len(co)
    columns = {}
    for name, parts in groups.items():
        column = np.zeros(first)
        for start, values in parts:
            column[start:start + len(values)] = values
        columns[name] = column
    return np.concatenate(points), np.concatenate(tris), columns


def _plan(pieces, loaded, body, depsgraph, stretch, fit, around):
    """Line Up's Plan for the placed ``pieces`` on the source body ``loaded``, and the source body's name when they
    were carried from it by shape (`plan_around`), else "" and why not ("" when not asked for)."""
    if fit and around:
        try:
            return plan_around(pieces, loaded, body, depsgraph, stretch), loaded.body.name, ""
        except Exception as error:
            if not isinstance(error, (sourcebody.SourceBodyError, lineup.LineUpError)):
                traceback.print_exc()  # not one of the route's own reasons: for whoever traces the report
            why = str(error) or type(error).__name__
    else:
        why = ""
    return lineup.plan(pieces, loaded.armature, body, depsgraph, stretch=stretch, fit=fit), "", why


# Carried by shape, cloth keeps its gap to the source body, also where it lay inside it: a dress's bodice lay up to
# 10 mm inside the devkit body's bust (22 % of it inside, 2026-12-06), and carried, 15 % of it ended inside the FFXIV
# body. So cloth inside the body, or closer to it than OUT, is pushed out along the skin's normal to OUT.
# The push of a point is given whole to the cloth within LAYERS of it (the layers over it: a lining 2 mm under the outer
# panel stays under it) and fades out from there to SPREAD, so the cloth around comes along smoothly. It goes the way
# of the pushes around (their normals, weighted by push and fade), not along each point's own nearest normal: those
# turn 25-75° between neighbours where the nearest skin changes sides, and edges 1-5 mm long stretched up to 30x on
# a pair of boots (2026-12-06). Where the pushes around disagree, the point moves less. No push is over DEEPEST,
# the width of the fade, so the cloth around a push tilts by 45° at most.
OUT = 0.001
LAYERS = 0.005
SPREAD = 0.02
DEEPEST = SPREAD - LAYERS
# Pushed points spread to the cloth around in batches: one sparse matrix of a 300,000-vertex hair ran out of memory.
# The batches run in THREADS threads. Hair is dense: a hair of 436,336 vertices (on the devkit body's hips,
# since that body has no head) had 114,582 points to push with 2.8 billion pairs within SPREAD, and took 363 s with
# np.add.at; with each spot once (half its vertices share one), sparse products and 8 threads, 11 s (1 thread: 65 s).
# The process's peak working set: 0.94 GB before; with batches of 1,024 in 8 threads 5.8 GB, of 32 0.89 GB.
BATCH = 32
THREADS = 8


def push_out(points, body_points, body_tris):
    """``points`` (n x 3, world) pushed out of the body (``body_points``, ``body_tris``): see OUT."""
    from concurrent.futures import ThreadPoolExecutor
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    import scipy.sparse as sparse
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    # Points on one spot (welded seams, layers of one mesh) push and are pushed alike: each spot once, a push it gives
    # counted once per point on it (`counts`).
    spots, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    tree = BVHTree.FromPolygons(np.asarray(body_points, dtype=np.float64).tolist(),
                                np.asarray(body_tris, dtype=np.int64).reshape(-1, 3).tolist())
    gaps = np.full(len(spots), np.inf)
    normals = np.zeros_like(spots)
    for k, point in enumerate(map(Vector, spots.tolist())):
        location, normal, _index, _distance = tree.find_nearest(point)
        if location is not None:
            gaps[k] = (point - location).dot(normal)
            normals[k] = normal
    short = np.flatnonzero(gaps < OUT)
    if not len(short):
        return points.copy()
    needed = np.minimum(OUT - gaps[short], DEEPEST)
    given = needed * counts[short]
    # Each point takes the largest push near it (whole within LAYERS, fading linearly to nothing at SPREAD), the way
    # the pushes near it go on average: the weighted mean of their normals, of length 1 where they agree.
    everything = cKDTree(spots)

    def spread(first):
        batch = slice(first, first + BATCH)
        pairs = cKDTree(spots[short[batch]]).sparse_distance_matrix(everything, SPREAD, output_type="coo_matrix")
        pairs.data = np.clip((SPREAD - pairs.data) / (SPREAD - LAYERS), 0.0, 1.0)
        fade = pairs.tocsr()
        largest = (sparse.diags(needed[batch]) @ fade).max(axis=0).toarray().ravel()
        return largest, fade.T @ (normals[short[batch]] * given[batch, None]), fade.T @ given[batch]

    push = np.zeros(len(spots))
    way = np.zeros_like(spots)
    weight = np.zeros(len(spots))
    with ThreadPoolExecutor(THREADS) as pool:
        for largest, ways, weights in pool.map(spread, range(0, len(short), BATCH)):
            np.maximum(push, largest, out=push)
            way += ways
            weight += weights
    # Each pushed point's own push counts once more (the matrix has it too, at distance 0).
    push[short] = np.maximum(push[short], needed)
    way[short] += normals[short] * needed[:, None]
    weight[short] += needed
    moving = weight > 0.0
    shift = np.zeros_like(spots)
    shift[moving] = way[moving] / weight[moving, None] * push[moving, None]
    return points + shift[inverse.ravel()]


def plan_around(pieces, loaded, body, depsgraph, stretch):
    """Line Up's Plan for the placed ``pieces``, fitted around the source body ``loaded`` as the route with a source
    body does for rigged clothes (`sourcebody.fit`): planned together with that body, then carried from it to ``body``
    by Resize's by-shape field, pushed out of the body (`push_out`) and eased, so they keep the room they had on it.
    Fit Shape alone aims every piece at the skin: a dress that sat 4 mm off the devkit body's thighs ended 32 mm off
    the FFXIV body's, and 8 % of it inside (2026-12-06). Raises when the route can't be taken (sourcebody.Refused:
    the bodies can't be matched by shape)."""
    result = lineup.plan(pieces, loaded.armature, body, depsgraph, stretch=stretch, fit=True, reference=loaded.body)
    carried = sourcebody.carry(result, body, depsgraph, loaded.body.name)
    carried = push_out(carried, *lineup.body_surface(body, depsgraph))
    lineup.ease(result, body, depsgraph, fitted=carried)
    result.reference = None
    return result


def line_up(context, meshes, body, stretch, fit, around=True, path=None):
    """Line up the import of unrigged pieces ``meshes`` with ``body``: the pieces put on the source body of the file
    ``path`` (by default `body_file`'s, read), those that meet at their edges put together first (`seams`), all turned
    together (`place_import`) and each piece, or pieces put together, moved; then that body lined up with ``body`` and
    the pieces along with it (`lineup.plan`); with ``fit`` and ``around``, the pieces carried from that body to
    ``body`` by shape (`plan_around`; when that can't be done, lined up as without it), and the edges put together
    closed again (`close_seams`). Root prims, meshes without vertices and smaller copies of other pieces
    (`smaller_copies`) stay as they are; pieces put together that can't be placed as one are placed each on its own,
    and pieces that can't be placed go to the torso and move with it. Returns a PiecesResult; raises PiecesError or
    lineup.LineUpError, leaving the pieces (and their shape keys) as they were."""
    from .robust_transfer import dependencies
    problem = dependencies.problem()  # placing pieces needs SciPy, evening sides robust-laplacian too
    if problem is not None:
        raise PiecesError(problem)
    if path is None:
        path = body_file(read=True)
    pieces, roots = split_import(meshes)
    copies = smaller_copies(pieces)
    pieces = [obj for obj in pieces if obj not in copies]
    if not pieces:
        raise PiecesError("No unrigged pieces to line up: the selected meshes are root prims or meshes without "
                          "vertices")
    saved = []
    for obj in pieces:
        co = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", co)
        # Every shape key moves with the vertices (`lineup.write_meshes` reads them), and goes back with them.
        keys = {}
        for block in obj.data.shape_keys.key_blocks if obj.data.shape_keys is not None else ():
            keys[block.name] = np.empty(len(obj.data.vertices) * 3)
            block.points.foreach_get("co", keys[block.name])  # ``data`` is about 100 times slower
        saved.append((obj, obj.matrix_world.copy(), co, keys, obj.data))
        if obj.data.users > 1:
            # Its own mesh, so baking doesn't move the others using it (before loading the body, which removes
            # what was added since).
            obj.data = obj.data.copy()
    try:
        with loaded_body(path) as loaded:
            for obj in pieces:
                bake(obj)
            # Pieces that meet at their edges are put together, and placed as one.
            each = [lineup.mesh_positions(obj) for obj in pieces]
            pairs, same, matched = _seams(each, [lineup.mesh_tris(obj) for obj in pieces])
            together, joined = seam_groups([len(where) for where in each], pairs, matched)
            for members, moves in together:
                for k, move in zip(members, moves):
                    if np.any(move):
                        pieces[k].data.transform(Matrix.Translation(Vector(move)), shape_keys=True)
                        each[k] = each[k] + move
            met = seam_vertices(each, joined)
            # A pair kept in a loop agrees with the others within SEAM_AGREE, but its vertices may not meet within
            # SEAM_GAP: nothing of it is closed, so it isn't told as put together.
            closed = {(i, j) for i, _ours, j, _theirs in met}
            joined = [pair for pair in joined if pair[:2] in closed]
            points, tris, groups = _surface([loaded.body] + loaded.feet)
            normals = surface_normals(points, tris)
            rig = lineup.rig_parts(loaded.armature)
            deforming = rig[1]
            groups = hands_only({name: column for name, column in groups.items() if name in deforming}, rig)
            joints = lineup.armature_rig(loaded.armature, rig=rig)[2]
            torso = torso_centre(joints)
            placed, failed = [], []
            forward = body_forward(joints)
            turn, matrix, spread, placements = place_import(
                [np.concatenate([each[k] for k in members]) for members, _moves in together], points, normals, forward)
            if turn:
                for obj in pieces:
                    obj.data.transform(Matrix(matrix.tolist()), shape_keys=True)
            # Pieces put together that can't be placed as one (a wrong pair, or pieces too far apart for one place on
            # the body) go back where they were and are placed each on its own, as without seams, and no longer count
            # as put together.
            units, apart, tree = [], set(), None
            for (members, moves), where, placement in zip(together, spread, placements):
                if placement.ok or len(members) == 1:
                    units.append((members, where, placement))
                    continue
                apart.update(members)
                for k, move in zip(members, moves):
                    if np.any(move):
                        pieces[k].data.transform(Matrix.Translation(Vector(-(matrix[:3, :3] @ move))), shape_keys=True)
                        each[k] = each[k] - move
                    alone = lineup.apply_matrix(matrix, each[k])
                    if tree is None:
                        tree = body_tree(points)
                    units.append(([k], alone, place(alone, points, normals, tree=tree)))
            joined = [pair for pair in joined if pair[0] not in apart]
            met = [pair for pair in met if pair[0] not in apart]
            middles = [(where.min(axis=0) + where.max(axis=0)) / 2.0 for _members, where, _placement in units]
            # Mirrored about the midline through the torso (see `choose_together`).
            placements = choose_together(middles, [placement for _members, _where, placement in units],
                                         [len(where) for _members, where, _placement in units], torso,
                                         np.cross((0.0, 0.0, 1.0), forward))
            # Each group's move (to the torso when it can't be placed) goes to all its pieces.
            offsets = {}
            for (members, where, _placement), placement in zip(units, placements):
                offset = placement.offset if placement.ok else torso - (where.min(axis=0) + where.max(axis=0)) / 2.0
                offsets.update((k, (offset, placement.ok)) for k in members)
            for k, obj in enumerate(pieces):
                offset, ok = offsets[k]
                (placed if ok else failed).append(obj)
                obj.data.transform(Matrix.Translation(Vector(offset)), shape_keys=True)
            for obj in placed:
                borrow_groups(obj, points, groups)
            depsgraph = context.evaluated_depsgraph_get()
            # Pieces left at the torso move with it and take no part in the fit (nor in the carry, which would take
            # them for clothes inside the body); with nothing placed, they are all Line Up has to go by.
            planned = placed or failed
            result, around_name, not_around = _plan(planned, loaded, body, depsgraph, stretch, fit, around)
            lineup.write_meshes(result)
            # Pieces at the torso move as one; those Line Up moved each on its own are put back together.
            close_seams(pieces, [pair for pair in met if pieces[pair[0]] in planned])
            if placed:
                torso = Matrix(result.solution.transforms[lineup.TORSO].tolist())
                for obj in failed:
                    obj.data.transform(torso, shape_keys=True)
    except Exception:
        for obj, matrix, co, keys, mesh in saved:
            if obj.data != mesh:
                copy = obj.data
                obj.data = mesh
                bpy.data.meshes.remove(copy)
            obj.vertex_groups.clear()
            obj.data.vertices.foreach_set("co", co)
            for block in obj.data.shape_keys.key_blocks if obj.data.shape_keys is not None else ():
                if block.name in keys:
                    block.data.foreach_set("co", keys[block.name])
            obj.data.update()
            obj.matrix_world = matrix
        raise
    finally:
        for obj in pieces:
            obj.vertex_groups.clear()
    result.armature = None  # the source body's rig is gone; its rest pose never moves
    return PiecesResult([obj.name for obj in placed], [obj.name for obj in failed],
                            [obj.name for obj in roots], result, around_name, not_around,
                            [(obj.name, larger.name) for obj, larger in copies.items()], turn,
                            joined_names(pieces, joined, same), _nearest_turn(turn - _front_turn(forward)))
