# SPDX-License-Identifier: GPL-3.0-or-later

"""Line Up for Second Life pieces: Firestorm's .dae exports, without rigging.

Firestorm exports each prim's mesh filling the -0.5..0.5 cube; the Collada importer gives the object the prim's
scale and a location that every piece of the export shares. So each piece has its true size, but not its place on
the body, nor always its turn (see TURNS). Line Up loads the Second Life body the clothes were made for (an eBody
devkit, set in the add-on's preferences), puts the pieces on it by turning them together about Z and moving each,
and then lines that body up with the FFXIV body, the pieces along with it (see `line_up`).
"""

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

# Placing a piece (`place`), measured on 11 Firestorm exports and an eBody devkit (2026-11-16): the piece's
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
# inside the body. From 11 Firestorm exports on the eBody (2026-11-16): loose cardigans and a hood 22-28 mm,
# layered skirts' under layers up to 33 % inside; demo signs 206-507 mm, a hidden cylinder 32 mm, heeled
# boots on flat feet 38-40 % and hair (the eBody has no head) 36-42 % inside. How much better the best place
# scored than the next did not tell them apart: layers and straps slide along legs and hips (1.0-1.9 times).
MAX_GAP = 0.030
MAX_INSIDE = 0.35
INSIDE = 0.005
# Nor may it reach farther than this (m) past the body's bounds: the Lumi exports' 2.45 m helper hugs the legs
# with rings but reaches 1.2-1.4 m past the feet. A hood rises 28-29 cm over the eBody, which has no head.
MAX_OUTSIDE = 0.35

# The body in the Second Life Body file: a mesh this tall (m) bent by a rig with mPelvis; its feet: meshes
# of that rig smaller than FEET_SIZE whose bounds come within FEET_REACH of its lowest point.
BODY_HEIGHT = (1.0, 2.5)
FEET_SIZE = 0.5  # the eBody's flat feet: 0.27 m; its unplaced nails and raised feet: 0.7-1.0 m
FEET_REACH = 0.05


class SecondLifeError(Exception):
    pass


def is_piece(obj):
    """Whether ``obj`` can be a piece of a Second Life import: a mesh without vertex groups, Armature modifier
    or armature parent. A prim as Firestorm exports it, or prims joined into one (Ctrl+J), which Line Up then
    moves as one piece."""
    return (obj.type == 'MESH' and not obj.vertex_groups and
            not any(m.type == 'ARMATURE' for m in obj.modifiers) and
            not (obj.parent is not None and obj.parent.type == 'ARMATURE'))


def is_prim(obj):
    """Whether ``obj`` is a piece of a Firestorm export as imported: a mesh without vertex groups or Armature
    modifier, filling the -0.5..0.5 cube."""
    if obj.type != 'MESH' or obj.vertex_groups or any(m.type == 'ARMATURE' for m in obj.modifiers):
        return False
    return _fills_unit_cube(obj)


def _fills_unit_cube(obj):
    """Whether the mesh of ``obj`` fills the -0.5..0.5 cube, as Second Life stores every piece."""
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


def _is_root(obj, prims):
    """Whether ``obj`` is an export's root prim: small, away from every larger piece (each export's root sits
    at the origin, so two imports' roots share a spot). Without larger pieces (earrings, nails), away from every
    other piece: an export's pieces share a spot."""
    if not _small(obj):
        return False
    here = obj.matrix_world.translation
    others = ([other for other in prims if other != obj and not _small(other)] or
              [other for other in prims if other != obj])
    return all((other.matrix_world.translation - here).length > SAME_SPOT for other in others)


def import_state(meshes):
    """'IMPORT' when every mesh is a piece (`is_piece`) and some aren't root prims, as long as one is a prim or
    the Second Life Body is set (pieces joined into one aren't prims, nor is any mesh without weights); else
    'MIXED' when some mesh is a prim, else 'NONE'."""
    pieces = bool(meshes) and all(is_piece(obj) for obj in meshes)
    if not any(is_prim(obj) for obj in meshes) and not (pieces and body_setting()):
        return 'NONE'
    if pieces and any(not _is_root(obj, meshes) for obj in meshes):
        return 'IMPORT'
    return 'MIXED'


def split_import(meshes):
    """(pieces, root prims) of an import's prims."""
    roots = [obj for obj in meshes if _is_root(obj, meshes)]
    return [obj for obj in meshes if obj not in roots], roots


# A piece with as many vertices and faces as another piece of the import that is at least COPY_SIZE times as large on
# every axis is a smaller copy of it, not part of the garment. The Brielle Dress's export (2026-12-06) holds the dress, a
# copy of it at 0.29 times its size, and a band 0.6 m wide with two copies at 0.36: Line Up put the small dress on the
# back of the hips and the small bands on a thigh, and Fit Shape moved the dress by up to 21.6 mm to fit them. Pieces of
# one garment that share a mesh do so at about one size: in 34 exports, mirrored boots and layered copies at 1.0x,
# storm skirt layers at 1.27x, hair in two sizes at 1.38x.
COPY_SIZE = 2.0


def smaller_copies(pieces):
    """Piece -> the larger piece of ``pieces`` it is a copy of (see COPY_SIZE)."""
    shapes = []
    for obj in pieces:
        low, high = _world_box(obj) if len(obj.data.vertices) else (np.zeros(3), np.zeros(3))
        shapes.append((len(obj.data.vertices), len(obj.data.polygons), np.sort(high - low)))
    copies = {}
    for obj, (count, faces, size) in zip(pieces, shapes):
        larger = [other for other, (other_count, other_faces, other_size) in zip(pieces, shapes)
                  if other is not obj and count and (other_count, other_faces) == (count, faces) and
                  np.all(other_size >= COPY_SIZE * size)]
        if larger:
            copies[obj] = max(larger, key=lambda other: np.prod(shapes[pieces.index(other)][2]))
    return copies


def bake(obj):
    """Move the object's matrix into its mesh, leaving the object at the identity."""
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)


# -----------------------------------------------------------------------------
# The Second Life body

def body_setting():
    """The Second Life Body file set in the add-on's preferences ('' when none, or when the add-on isn't enabled
    as such: in the tests)."""
    addon = bpy.context.preferences.addons.get(__package__)
    path = getattr(getattr(addon, "preferences", None), "second_life_body", "") if addon is not None else ""
    return bpy.path.abspath(path) if path else ""


@dataclass
class SecondLifeBody:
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
    """The Second Life body among ``objects``: of the meshes bent by a rig with mPelvis, as tall as a person and
    not filling the unit cube, the one with the most vertices on the rig that bends the most meshes; and its
    feet (see FEET_SIZE). Raises SecondLifeError without one."""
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
        raise SecondLifeError("No Second Life body in '{:s}': it needs a mesh bent by an armature with "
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
    return SecondLifeBody(body, feet, rig)


@contextmanager
def loaded_body(path):
    """The Second Life body of the .blend ``path`` (a SecondLifeBody), appended for the time of the ``with``
    block at its rest pose, hidden, and removed again after, with everything else the file brought."""
    if not path or not os.path.isfile(path):
        raise SecondLifeError("The Second Life Body file '{:s}' doesn't exist".format(path))
    before = {item.as_pointer() for item in bpy.data.all_ids}
    try:
        collection = bpy.data.collections.new("Second Life Body")
        bpy.context.scene.collection.children.link(collection)
        try:
            with bpy.data.libraries.load(path, link=False) as (source, loaded):
                loaded.objects = list(source.objects)
        except OSError:
            raise SecondLifeError("The Second Life Body file '{:s}' isn't a .blend file".format(path)) from None
        objects = [obj for obj in loaded.objects if obj is not None]
        for obj in objects:
            collection.objects.link(obj)
        for obj in objects:
            obj.hide_set(True)
        bpy.context.view_layer.update()  # their matrices, under their parents
        picked = pick_body(objects, os.path.basename(path))
        feet = ", ".join("'{:s}'".format(obj.name) for obj in picked.feet) or "none"
        _described[(path, os.path.getmtime(path))] = "Body '{:s}', feet {:s}".format(picked.body.name, feet)
        picked.armature.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        yield picked
    finally:
        # Every datablock the load brought, the file's Library entry, fonts and particle settings included.
        added = [item for item in bpy.data.all_ids if item.as_pointer() not in before]
        if added:
            bpy.data.batch_remove(added)


_described = {}


def described(path):
    """What `describe` found in the file at its current version, or None before it looked (UI drawing can't
    load data)."""
    if not path or not os.path.isfile(path):
        return describe(path)
    return _described.get((path, os.path.getmtime(path)))


def describe(path):
    """What the Second Life Body file holds, in a few words (once per file version)."""
    if not path or not os.path.isfile(path):
        return "The Second Life Body file '{:s}' doesn't exist".format(path)
    key = (path, os.path.getmtime(path))
    if key not in _described:
        try:
            with loaded_body(path):
                pass  # it notes what it found
        except SecondLifeError as error:
            _described[key] = str(error)
    return _described[key]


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


# Pieces of one import are one garment (`choose_together`): its centre is where most of it lands (the median of
# the placed pieces' best spots, weighted by their vertices). A placed piece moves to another of its spots that
# passes the limits and costs under CLEAR times its best only when that spot is over FAR closer to that centre.
# The storm skirt's layers fit the hips and the chest 30 cm above nearly alike (9 of 15 land on the hips);
# a strap fitting either leg keeps its best side, both being about as far from the centre.
CLEAR = 2.0
FAR = 0.15


def _weighted_median(values, weights):
    order = np.argsort(values)
    total = np.cumsum(np.asarray(weights, dtype=np.float64)[order])
    return values[order][np.searchsorted(total, total[-1] / 2.0)]


def choose_together(middles, placements, weights):
    """The spot of each piece (unplaced bounds centre ``middles``, `place` results ``placements``, vertex counts
    ``weights``): its best, or a near-best spot that passes the limits and lies over FAR closer to the garment's
    centre. A piece whose best spot fails stays as it is."""
    placed = [k for k, placement in enumerate(placements) if placement.ok]
    if not placed:
        return list(placements)
    spots = np.array([middles[k] + placements[k].offset for k in placed])
    mass = [weights[k] for k in placed]
    centre = np.array([_weighted_median(spots[:, axis], mass) for axis in range(3)])
    chosen = []
    for middle, placement in zip(middles, placements):
        if not placement.ok:
            chosen.append(placement)
            continue
        here = np.linalg.norm(middle + placement.offset - centre)
        near = [choice for choice in placement.choices
                if choice.ok and choice.cost < CLEAR * placement.cost and
                np.linalg.norm(middle + choice.offset - centre) < here - FAR]
        chosen.append(min(near, key=lambda choice: np.linalg.norm(middle + choice.offset - centre))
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


def place(points, body_points, body_normals, seed=0):
    """Where the piece ``points`` (world) sits on the body (``body_points`` with ``body_normals``), moved only.
    Returns a Placement."""
    from .robust_transfer import dependencies
    dependencies.add_dll_directories()
    from scipy.spatial import cKDTree

    tree = cKDTree(body_points)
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


# Firestorm writes each prim's node with its scale only, not how the prim was turned where it was worn, so a piece
# comes in as its maker uploaded it. Most face Second Life's forward (+X), as the eBody does, but the Roxy Skirt's and
# Sweater's pieces (2026-12-08) came in a quarter turn off: placed by moving only, the skirt hung 27 mm off the eBody
# (4.6 mm turned), and Line Up carried it to the FFXIV body a quarter turn off. So an import is placed at each of TURNS
# (degrees about Z) and keeps the turn its pieces fit best at (their costs weighted by vertices), 0 unless another costs
# under 1 / TURN_CLEAR as much. Of 83 Firestorm exports on the eBody, 7 cost 8-51 times less at 90 (Roxy Skirt and
# Sweater, Liasu Jeans and Top, kelsi capris and panties, Cheeky Distress Shorts); the others at most 2.3 times less at
# any turn (a snake around the chest; every garment under 1.8). A quarter turn either way can tie (the Liasu Top: 90 and
# -90 within 1 %), so the front of a turned top may face back. Trying four turns placed the storm skirt's 15 pieces 9 s
# slower (its Line Up with Stretch Limbs and Fit Shape: 59 to 68 s).
TURNS = (0.0, 90.0, -90.0, 180.0)
TURN_CLEAR = 4.0


def turn_about_z(degrees, centre):
    """4x4 matrix turning ``degrees`` about the vertical through ``centre``."""
    angle = np.radians(degrees)
    matrix = np.eye(4)
    matrix[:2, :2] = ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle)))
    matrix[:3, 3] = centre - matrix[:3, :3] @ centre
    return matrix


def place_import(spread, body_points, body_normals):
    """Where the pieces of an import (``spread``: each one's points, world) sit on the body, all turned about Z by
    the one of TURNS they fit best at (see TURN_CLEAR). Returns (degrees, the turn as a 4x4 matrix, the turned
    points, a Placement each)."""
    weights = np.array([len(where) for where in spread], dtype=np.float64)
    every = np.concatenate(spread)
    centre = (every.min(axis=0) + every.max(axis=0)) / 2.0
    tried = []
    for degrees in TURNS:
        matrix = turn_about_z(degrees, centre)
        turned = [lineup.apply_matrix(matrix, where) for where in spread]
        placements = [place(where, body_points, body_normals) for where in turned]
        cost = float(np.dot([placement.cost for placement in placements], weights) / weights.sum())
        tried.append((cost, degrees, matrix, turned, placements))
    best = min(tried, key=lambda attempt: attempt[0])
    if TURN_CLEAR * best[0] >= tried[0][0]:
        best = tried[0]
    return best[1:]


# -----------------------------------------------------------------------------
# Lining up an import

def torso_centre(joints):
    """Where a piece that can't be placed goes: halfway between the hips and the neck."""
    return (np.asarray(joints[lineup.TORSO]) + np.asarray(joints[lineup.NECK])) / 2.0


def twin_name(name):
    """The other side's name of a Second Life bone (mHipLeft, L_UPPER_LEG, LEFT_PEC...), or None."""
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
# of the legs' moves: on a dress (2026-11-22) up to 9.4 times as long, 87 mm at the hem, the eBody's legs
# converging about 5 degrees and the FFXIV body's hanging straight. So the share each left group has of it and its
# right twin is smoothed over the piece's surface (coincident vertices welded) over about SIDE_BLEND (m), keeping
# their sum: the hem's opening spreads over the panel. A piece only on one side (a boot, a glove, each trouser
# leg away from the crotch) keeps its weights. On 7 eBody exports, 12 cm beat 8 cm with Fit Shape on (two storm
# skirt layers got worse at 8 cm and not at 12) and on the dress; boot pieces crossing the middle went from up
# to 185 times as long to under 4 at either width.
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


@dataclass
class SecondLifeResult:
    """What `line_up` did: the names of the pieces it ``placed`` on the Second Life body, those that ``failed``
    (put at its torso), the root prims it ``skipped``, and Line Up's ``plan``. ``around``: the Second Life body's
    name when the pieces were carried from it to the body by shape; else ``not_around`` says why not ("" when it
    wasn't asked for). ``copies``: (name, name of the larger piece) of the pieces left as they were because they are
    smaller copies of another (see COPY_SIZE). ``turn``: degrees about Z the pieces were turned to fit the Second Life
    body (see TURNS)."""
    placed: list
    failed: list
    skipped: list
    plan: object
    around: str = ""
    not_around: str = ""
    copies: list = field(default_factory=list)
    turn: float = 0.0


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
    """Line Up's Plan for the placed ``pieces`` on the Second Life body ``loaded``, and the Second Life body's name
    when they were carried from it by shape (`plan_around`), else "" and why not ("" when not asked for)."""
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


# Carried by shape, cloth keeps its gap to the Second Life body, also where it lay inside it: the Brielle Dress's
# bodice lay up to 10 mm inside the eBody's bust (22 % of it inside, 2026-12-06), and carried, 15 % of it ended inside
# the FFXIV body. So cloth inside the body, or closer to it than OUT, is pushed out along the skin's normal to OUT.
# The push of a point is given whole to the cloth within LAYERS of it (the layers over it: a lining 2 mm under the outer
# panel stays under it) and fades out from there to SPREAD, so the cloth around comes along smoothly. It goes the way
# of the pushes around (their normals, weighted by push and fade), not along each point's own nearest normal: those
# turn 25-75° between neighbours where the nearest skin changes sides, and edges 1-5 mm long stretched up to 30x on
# the Arctic boots (2026-12-06). Where the pushes around disagree, the point moves less. No push is over DEEPEST,
# the width of the fade, so the cloth around a push tilts by 45° at most.
OUT = 0.001
LAYERS = 0.005
SPREAD = 0.02
DEEPEST = SPREAD - LAYERS
# Pushed points spread to the cloth around in batches: one sparse matrix of a 300,000-vertex hair ran out of memory.
# The batches run in THREADS threads. Hair is dense: the Magika Admire hair (436,336 vertices, on the eBody's hips
# since it has no head) had 114,582 points to push with 2.8 billion pairs within SPREAD, and took 363 s with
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
    """Line Up's Plan for the placed ``pieces``, fitted around the Second Life body as the route with a source body
    does (`sourcebody.fit`): planned together with that body, then carried from it to ``body`` by Resize's by-shape
    field, pushed out of the body (`push_out`) and eased, so they keep the room they had on it. Fit Shape alone aims
    every piece at the skin: a dress that sat 4 mm off the eBody's thighs ended 32 mm off the FFXIV body's, and 8 % of
    it inside (2026-12-06). Raises when the route can't be taken (sourcebody.Refused: the bodies can't be matched by
    shape)."""
    result = lineup.plan(pieces, loaded.armature, body, depsgraph, stretch=stretch, fit=True, reference=loaded.body)
    carried = sourcebody.carry(result, body, depsgraph, loaded.body.name)
    carried = push_out(carried, *lineup.body_surface(body, depsgraph))
    lineup.ease(result, body, depsgraph, fitted=carried)
    result.reference = None
    return result


def line_up(context, meshes, body, stretch, fit, around=True):
    """Line up the Second Life import ``meshes`` with ``body``: the pieces put on the Second Life body, turned
    together (`place_import`) and each moved, then that body lined up with ``body`` and the pieces along with it
    (`lineup.plan`); with ``fit`` and
    ``around``, the pieces carried from that body to ``body`` by shape (`plan_around`; when that can't be done,
    lined up as without it). Root prims and smaller copies of other pieces (`smaller_copies`) stay as they are;
    pieces that can't be placed go to the torso and move with it. Returns a SecondLifeResult; raises SecondLifeError
    or lineup.LineUpError, leaving the pieces as they were."""
    from .robust_transfer import dependencies
    problem = dependencies.problem()  # placing pieces needs SciPy, evening sides robust-laplacian too
    if problem is not None:
        raise SecondLifeError(problem)
    pieces, roots = split_import(meshes)
    copies = smaller_copies(pieces)
    pieces = [obj for obj in pieces if obj not in copies]
    saved = []
    for obj in pieces:
        co = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", co)
        saved.append((obj, obj.matrix_world.copy(), co, obj.data))
        if obj.data.users > 1:
            # Its own mesh, so baking doesn't move the others using it (before loading the body, which removes
            # what was added since).
            obj.data = obj.data.copy()
    try:
        with loaded_body(body_setting()) as loaded:
            for obj in pieces:
                bake(obj)
            points, tris, groups = _surface([loaded.body] + loaded.feet)
            normals = surface_normals(points, tris)
            rig = lineup.rig_parts(loaded.armature)
            deforming = rig[1]
            groups = hands_only({name: column for name, column in groups.items() if name in deforming}, rig)
            torso = torso_centre(lineup.armature_rig(loaded.armature, rig=rig)[2])
            placed, failed = [], []
            turn, matrix, spread, placements = place_import([lineup.mesh_positions(obj) for obj in pieces], points,
                                                            normals)
            if turn:
                for obj in pieces:
                    obj.data.transform(Matrix(matrix.tolist()))
            middles = [(where.min(axis=0) + where.max(axis=0)) / 2.0 for where in spread]
            placements = choose_together(middles, placements, [len(where) for where in spread])
            for obj, where, placement in zip(pieces, spread, placements):
                if placement.ok:
                    offset = placement.offset
                    placed.append(obj)
                else:
                    offset = torso - (where.min(axis=0) + where.max(axis=0)) / 2.0
                    failed.append(obj)
                obj.data.transform(Matrix.Translation(Vector(offset)))
            for obj in placed:
                borrow_groups(obj, points, groups)
            depsgraph = context.evaluated_depsgraph_get()
            # Pieces left at the torso move with it and take no part in the fit (nor in the carry, which would take
            # them for clothes inside the body); with nothing placed, they are all Line Up has to go by.
            planned = placed or failed
            result, around_name, not_around = _plan(planned, loaded, body, depsgraph, stretch, fit, around)
            lineup.write_meshes(result)
            if placed:
                torso = Matrix(result.solution.transforms[lineup.TORSO].tolist())
                for obj in failed:
                    obj.data.transform(torso)
    except Exception:
        for obj, matrix, co, mesh in saved:
            if obj.data != mesh:
                copy = obj.data
                obj.data = mesh
                bpy.data.meshes.remove(copy)
            obj.vertex_groups.clear()
            obj.data.vertices.foreach_set("co", co)
            obj.data.update()
            obj.matrix_world = matrix
        raise
    finally:
        for obj in pieces:
            obj.vertex_groups.clear()
    result.armature = None  # the Second Life rig is gone; its rest pose never moves
    return SecondLifeResult([obj.name for obj in placed], [obj.name for obj in failed],
                            [obj.name for obj in roots], result, around_name, not_around,
                            [(obj.name, larger.name) for obj, larger in copies.items()], turn)
