# SPDX-License-Identifier: GPL-3.0-or-later

"""Skin squished by the clothing that moves against it, for the Squish tool.

Squish moves the selected clothing like Fit Move (see `moving`). The body's own selection doesn't count: the skin
moves only with the clothing. The skin under clothing that moves goes in or out with it, by as much as the
clothing moves along the skin's normal, so the gap between them stays as it is; clothing moved along the skin
slides over it. The skin around takes up the volume: where skin is pressed in, the skin next to it bulges out by
as much, and the other way round. Clothing that isn't moved rides on the skin under it, so it goes out with the bulge
instead of being run through by it.

A press (``press`` of `SquishMove`) takes the clothing into the skin or out of it instead of one way: each vertex
along the normal of the skin under it, so curved clothing (a whole top, a band around a thigh) goes in all around.

The bulge is the shape that keeps the skin smooth while carrying the volume as short a way as it can (see
`SquishMove._respond`): it rises next to what is pressed in and is gone a Bulge Width from it. Everything is
worked out once, when the move starts, as what a move of one unit along each axis does; a move is then that, times
how far it goes. So moving back takes the squish out again. A move of its own is worked out on the skin and the
clothing as they were before the moves that brought them where they are (see `Memory`), so moving the clothing
back in a later move gives that start again too.

Like `fitting`, nothing here depends on Blender's data: positions are world space.
"""

import numpy as np
from mathutils.bvhtree import BVHTree

from .fitting import WELD_DISTANCE, BodySurface, _barycentric, _mesh_distance, weld_groups
from .moving import FitMove
from .robust_transfer import dependencies

# The skin moves along its normals smoothed over this distance (see `smoothed_normals`).
NORMAL_SMOOTH = 0.02
# How far the skin carries volume, in Bulge Widths: the bulge peaks about 1.5 of these from what is pressed in and
# is gone at 5 (see `SquishMove._respond`).
LENGTH = 0.2
# The skin bends over this many of those lengths, so it leaves what is pressed in without a crease.
BEND = 0.5
# The skin is worked out up to this many Bulge Widths from what is pressed in (along it); beyond, it stays.
REACH = 1.5
# Volume carried this many times as far as that is let go, so there is an answer where no skin is left to take it
# up (all of it moves).
LEAK = 4.0
# The least a skin vertex counts for the volume, as a share of the area around it (where its smoothed normal
# points far off its own).
MIN_FACING = 0.1

# Clothing this far inside the skin (clipping already, or with a nipple poking through) still lies over it.
COVER_INSIDE = 0.005
# Up to this many layers of clothing over a skin vertex are looked at, each at least this far past the one before
# (see `_Cover`).
LAYERS = 16
LAYER_STEP = 1e-5
# Skin held at least this firmly goes with the clothing all the way; skin held less firmly is pulled towards
# that, `PULL` times as hard as its neighbours hold it where it is half held (see `SquishMove._respond`).
FIRM = 0.95
PULL = 1.0
# Smoothed normals that add up to less than this share of the normals around (opposite sides of something thin
# cancelling out) are left as the vertex's own (see `smoothed_normals`).
CANCEL = 0.3
# Cells (half the smoothing radius wide) this many along each axis either way can hold points within the radius.
CELL_REACH = 2
# A press takes each clothing vertex in along the normal of the skin under it. For clothing that floats off the
# skin, that is averaged over this distance (in space), all of it from `NORMAL_SMOOTH` off: a strip over the
# cleavage then goes into it rather than apart toward both sides, while stockings on two thighs keep their own.
PRESS_SMOOTH = 0.04
# Meshes within this of where a remembered move left them (world space, every vertex) are taken to be as it left
# them, for up to this many moves back (see `Memory`).
REMEMBER_WITHIN = 1e-5
REMEMBER_MOVES = 32


class _Cells:
    """Points (n, 3) gathered in cubes ``size`` wide, to find what lies around other points fast, however many points
    that is. Each cell stands at the middle of its points, by their ``weights``."""

    def __init__(self, co, size, weights):
        self.size = size
        keys, member = np.unique(np.floor(co / size).astype(np.int64), axis=0, return_inverse=True)
        self.member = member.ravel()
        self.count = len(keys)
        plain = np.stack([np.bincount(self.member, co[:, k], minlength=self.count) for k in range(3)], axis=1)
        plain /= np.bincount(self.member, minlength=self.count)[:, None]
        total = self.sum(weights)
        middle = np.stack([self.sum(weights * co[:, k]) for k in range(3)], axis=1)
        self.middle = np.where(total[:, None] > 0.0, middle / np.maximum(total, 1e-30)[:, None], plain)
        # Cells by a code of their place.
        self._low = keys.min(axis=0)
        self._span = keys.max(axis=0) - self._low + 1
        codes = self._code(keys)
        self._order = np.argsort(codes)
        self._codes = codes[self._order]

    def _code(self, places):
        places = places - self._low
        inside = np.all((places >= 0) & (places < self._span), axis=1)
        code = (places[:, 0] * self._span[1] + places[:, 1]) * self._span[2] + places[:, 2]
        return np.where(inside, code, -1)

    def sum(self, values):
        """``values`` per point, added up per cell."""
        return np.bincount(self.member, values, minlength=self.count)

    def around(self, points, reach):
        """For every cell up to ``reach`` cells along each axis from each of ``points``: (the points, their cells)."""
        cell = np.floor(points / self.size).astype(np.int64)
        steps = range(-reach, reach + 1)
        for offset in ((x, y, z) for x in steps for y in steps for z in steps):
            wanted = self._code(cell + offset)
            at = np.minimum(np.searchsorted(self._codes, wanted), self.count - 1)
            there = np.flatnonzero((self._codes[at] == wanted) & (wanted >= 0))
            yield there, self._order[at[there]]


def smoothed_normals(body, radius):
    """The body's normals (a `fitting.BodySurface`, welded) averaged over ``radius`` around each vertex (in space,
    not along the body), so neighbours move along nearly the same line and never cross, however finely the body is
    meshed there. Each counts by its area, less with distance. Both sides of a pit or a crease (a navel, under the
    bust) count, so they move the same way, out of it, instead of into each other; where they nearly cancel out
    (something thin), a vertex keeps its own normal."""
    area = np.linalg.norm(body.area_normals, axis=1)
    return _spread(body.co, body.area_normals, area, radius, body.normals)


def _spread(co, vectors, weights, radius, own):
    """Directions at points ``co`` averaged over ``radius`` around each point, in space: ``vectors`` are the
    directions times their ``weights``, and each counts less with distance. Where they nearly cancel out, a point
    keeps its ``own`` direction."""
    count = len(co)
    # The vectors are gathered in cells half the radius wide, each standing at the middle of its weight, so this
    # takes as long however many points lie within the radius.
    cells = _Cells(co, 0.5 * radius, weights)
    cell_vector = np.stack([cells.sum(vectors[:, k]) for k in range(3)], axis=1)
    cell_weight = cells.sum(weights)
    total = np.zeros((count, 3))
    whole = np.zeros(count)
    for there, other in cells.around(co, CELL_REACH):
        distance = np.linalg.norm(co[there] - cells.middle[other], axis=1)
        weight = np.clip(1.0 - (distance / radius) ** 2, 0.0, None) ** 2
        total[there] += weight[:, None] * cell_vector[other]
        whole[there] += weight * cell_weight[other]
    size = np.linalg.norm(total, axis=1)
    kept = size > CANCEL * whole
    spread = own.copy()
    spread[kept] = total[kept] / size[kept, None]
    return spread


def smoothstep(x):
    """0 at 0 and below, 1 at 1 and above, easing in and out between."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _surface(co, tris):
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return BodySurface(co, tris, BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True))


def _welded_surface(co, tris, distance):
    """The body (positions ``co``, triangles ``tris``) as a `fitting.BodySurface` whose vertices closer than
    ``distance`` are welded, so a seam split wider than the surface's own weld still stays closed and isn't taken
    for an open border of the skin. Returns (the surface, vertex -> welded vertex of the surface)."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if distance <= WELD_DISTANCE:
        body = _surface(co, tris)
        return body, body._weld
    groups, count = weld_groups(co, distance)
    merged = np.zeros((count, 3))
    np.add.at(merged, groups, co)
    merged /= np.bincount(groups, minlength=count)[:, None]
    tris = groups[tris]
    # Triangles with corners welded together have nothing left to them.
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
    body = _surface(merged, tris)
    return body, body._weld[groups]


# The skin of the last move, kept for the next one until its shape changes: (positions, triangles, weld
# distance, (the surface, vertex -> welded vertex, its smoothed normals)). Nothing changes them later.
_skin_cache = None


def _skin(co, tris, distance):
    """`_welded_surface` of the body and its `smoothed_normals`, the same as the last move's when the body is."""
    global _skin_cache
    entry = _skin_cache
    if (entry is not None and entry[2] == distance and np.array_equal(entry[0], co) and
            np.array_equal(entry[1], tris)):
        return entry[3]
    body, weld = _welded_surface(co, tris, distance)
    skin = body, weld, smoothed_normals(body, NORMAL_SMOOTH)
    _skin_cache = (co.copy(), tris.copy(), distance, skin)
    return skin


def clear_cache():
    global _skin_cache
    _skin_cache = None


class _Cover:
    """The clothing over each vertex of the skin (``body``, a `fitting.BodySurface`, with its smoothed
    ``normals``): the clothing (positions ``cloth_co``, triangles ``cloth_tris``) that moves, where it lies over
    the vertex rather than beside it.

    Clothing within ``max_gap`` takes the skin in or out all the way when it moves, clothing farther off less
    and less, and not at all at twice that. It lies over a skin vertex when the vertex's normal runs into it (out of
    the skin, or up to `COVER_INSIDE` inside it: clothing that clips, a nipple poking through), so skin behind
    the clothing's own skin (the far side of an arm) is left alone. So is skin that looks at the clothing from
    the other side (the other thigh, the other breast): ``cloth_facing`` is the normal of the skin each clothing
    vertex lies on, and clothing on skin that faces away from a vertex's own normal isn't that vertex's.
    Clothing that doesn't move isn't in the way of clothing that does, under it or over it. Where several layers
    that move lie over a vertex (a lining under its shell, which proportional editing takes less far when they are
    joined only at the rim), the one that takes the most of the move counts: the skin goes with it, and the layers
    under it ride on the skin, so none is run through. Only the layers up to the first that lies on skin facing the
    other way are looked at: what lies beyond is the far side of another part.

    Skin whose normal passes the clothing by less than the skin's own edges are long (beside the clothing's
    edge, or either side of a string that lies between two rows of vertices) is held to the move less and less
    firmly (see `drive`), so the dent follows the clothing rather than the skin's rows of vertices.

    ``covered`` marks the skin with any of the clothing over it.
    """

    def __init__(self, body, normals, cloth_co, cloth_tris, cloth_facing, max_gap):
        self.body, self.normals = body, normals
        self.cloth_co, self.cloth_tris, self.max_gap = cloth_co, cloth_tris, max_gap
        self.cloth_facing = cloth_facing
        self._cloth_list = cloth_co.tolist()
        # How far each skin vertex lies from its neighbours.
        count = len(body.co)
        lengths = np.linalg.norm(body.co[body.edges[:, 0]] - body.co[body.edges[:, 1]], axis=1)
        ends = body.edges.ravel()
        self._spacing = (np.bincount(ends, np.repeat(lengths, 2), minlength=count) /
                         np.maximum(np.bincount(ends, minlength=count), 1))
        self.covered = self.drive(np.ones(len(cloth_co)))[1] > 0.0

    def drive(self, cloth_share):
        """What the clothing that moves, of which each vertex takes ``cloth_share`` of the move, does to each
        skin vertex: (how much of the move it wants the vertex to take, how firmly it holds it to that: 1 under
        the clothing, less and less beside its edge, 0 away from it)."""
        points = self.body.co
        amount, hold = np.zeros(len(points)), np.zeros(len(points))
        tris = self.cloth_tris[(cloth_share[self.cloth_tris] > 0.0).any(axis=1)] if len(self.cloth_tris) else ()
        if not len(tris) or not len(points):
            return amount, hold
        reach = 2.0 * self.max_gap
        # Only skin near that clothing can be under it.
        moving = self.cloth_co[np.unique(tris)]
        near = np.flatnonzero(((points >= moving.min(axis=0) - reach) &
                               (points <= moving.max(axis=0) + reach)).all(axis=1))
        tree = BVHTree.FromPolygons(self._cloth_list, tris.tolist(), all_triangles=True)
        find, cast = tree.find_nearest, tree.ray_cast
        normals = self.normals[near]
        origins = points[near] - COVER_INSIDE * normals
        # Per vertex: the clothing's closest point, and every layer of it its normal runs into.
        location = np.zeros((len(near), 3))
        index = np.full(len(near), -1, dtype=np.int64)
        over, layer, layer_at, layer_gap = [], [], [], []
        for k, (point, origin, normal) in enumerate(zip(points[near].tolist(), origins.tolist(), normals.tolist())):
            hit, _normal, tri, _distance = find(point, reach)
            if hit is None:
                continue
            location[k] = hit
            index[k] = tri
            gone = 0.0
            for _ in range(LAYERS):
                start = [origin[axis] + gone * normal[axis] for axis in range(3)]
                hit, _normal, tri, distance = cast(start, normal, reach + COVER_INSIDE - gone)
                if hit is None:
                    break
                over.append(k)
                layer.append(tri)
                layer_at.append(hit)
                layer_gap.append(max(gone + distance - COVER_INSIDE, 0.0))
                gone += distance + LAYER_STEP
        found = index >= 0
        if not found.any():
            return amount, hold

        def taken(location, index, normals, distance):
            # How much of the move the clothing at these points passes on, by how far off it is: nothing where
            # it lies on skin that faces the other way. Returns that, and whether it faces these vertices' way.
            corners = tris[index]
            bary = _barycentric(location, *(self.cloth_co[corners[:, k]] for k in range(3)))
            share = np.einsum("nk,nk->n", bary, cloth_share[corners])
            facing = np.einsum("nk,nkj,nj->n", bary, self.cloth_facing[corners], normals) >= 0.0
            return facing * share * (1.0 - smoothstep((distance - self.max_gap) / self.max_gap)), facing

        # Of the layers over a vertex, the one that takes the most of the move counts: the skin goes with it, and
        # so do the layers under it, which ride on the skin. Clothing on skin that faces the other way lies on
        # another part (a gloved finger held near the thigh), and so does all that lies beyond it.
        along = np.zeros(len(near))
        if over:
            over = np.array(over)
            share, facing = taken(np.array(layer_at), np.array(layer), normals[over], np.array(layer_gap))
            order = np.arange(len(over))
            beyond = np.full(len(near), len(over))
            np.minimum.at(beyond, over[~facing], order[~facing])
            np.maximum.at(along, over, share * (order < beyond[over]))
        near, location, index, normals, along = near[found], location[found], index[found], normals[found], along[found]
        # The closest point lies over the vertex by how far it is along the vertex's normal, and beside it by
        # the rest. Clothing behind the skin belongs to the far side of something thin.
        offset = location - points[near]
        distance = np.linalg.norm(offset, axis=1)
        height = np.einsum("ij,ij->i", offset, normals)
        beside = np.linalg.norm(offset - height[:, None] * normals, axis=1)
        edge = np.clip(1.0 - beside / np.maximum(self._spacing[near], 1e-30), 0.0, 1.0)
        edge[height < -COVER_INSIDE] = 0.0
        closest = taken(location, index, normals, distance)[0]
        under = along > 0.0
        amount[near] = np.where(under, np.maximum(along, np.where(edge >= 1.0, closest, 0.0)), closest)
        hold[near] = np.where(under, 1.0, edge)
        hold[amount <= 0.0] = 0.0
        return amount, hold


class SquishMove:
    """How far each vertex of the body and the clothing goes when the ``selected`` vertices move, see the module.

    ``co`` holds world space positions, the body's ``body_count`` vertices first, then the clothing's; ``edges``
    and ``tris`` index them. Selected clothing vertices, and with ``proportional_size`` the vertices around them,
    move as in `moving.FitMove` (``falloff``, ``weld_distance`` and ``fade_distance`` are its). Selected skin
    doesn't move by itself; skin welded to clothing that moves goes with it, whichever way. Then:

    - Skin under clothing that moves (within ``max_gap``, less and less up to twice that, see `_Cover`) goes in
      or out with the clothing over it: as far as the clothing goes along the skin's normal. Clothing moved along
      the skin slides over it.
    - The rest of the skin takes up ``bulge`` times the volume that displaces (1: all of it), within about
      ``width`` (see `_respond`). Vertices that aren't ``movable`` (hidden ones) stay put, and so do the skin's
      open borders where no clothing covers them: there it meets the skin of other models.
    - Clothing that doesn't move itself rides on the skin under it, by how close it lies (as above).

    With ``rest`` (positions like ``co``), the move is worked out on the meshes there and added to ``co``: on where
    they were before the moves that left them at ``co`` (see `Memory`).

    With ``press``, a move's first part is how deep the clothing goes into the skin (less than 0: out of it), each
    clothing vertex along the normal of the skin under it (averaged for clothing that floats off it, see
    `PRESS_SMOOTH`), and the other two do nothing. Skin welded to the clothing goes the clothing's way. The skin under it goes in with it along its own normal, as for a move along that normal.

    ``indices`` are the vertices that move at all, ``size`` the proportional size.
    """

    def __init__(
            self, co, edges, tris, selected, movable, body_count, *,
            width=0.07, bulge=1.0, max_gap=0.03, proportional_size=None, falloff='SMOOTH',
            weld_distance=WELD_DISTANCE, fade_distance=0.0, rest=None, press=False,
    ):
        self.start = np.array(co, dtype=np.float64).reshape(-1, 3)
        self.press = bool(press)
        shape = self.start if rest is None else np.array(rest, dtype=np.float64).reshape(-1, 3)
        tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        movable = np.asarray(movable, dtype=bool)
        n = self.body_count = int(body_count)
        self.width, self.bulge = width, bulge
        # The skin moves only with the clothing: a stray selection on the body doesn't move it.
        selected = np.array(selected, dtype=bool)
        selected[:n] = False
        self.move = FitMove(
            shape, np.asarray(edges, dtype=np.int64).reshape(-1, 2), selected, movable,
            tris=tris, weld_distance=weld_distance, fade_distance=fade_distance,
        )
        self.cloth_rest = cloth_co = shape[n:]
        cloth_tris = tris[tris[:, 0] >= n] - n
        body, weld, self.normals = _skin(shape[:n], tris[tris[:, 0] < n], weld_distance)
        self.body, self.weld = body, weld
        count = len(body.co)
        # The vertices that stay put: those that may not move, and the ones welded to them (see `moving.FitMove`).
        self.fixed = fixed = self.move.fixed[self.move.weld]
        # How much of a move each vertex keeps near those; welded skin by the least of its vertices.
        fade = self.move.fade[self.move.weld]
        self.fade = np.ones(count)
        np.minimum.at(self.fade, weld, fade[:n])
        # Each clothing vertex lies on its closest point of the skin, and rides on it.
        near = body.nearest(cloth_co)
        self.ride_corners = near.corners
        self.ride_bary = near.bary
        facing = np.einsum("nk,nkj->nj", near.bary, self.normals[near.corners]) * near.found[:, None]
        self.facing = facing
        # What one unit of the move does: the skin's move along its normal (``unit`` @ the move), the skin's move
        # when it goes in or out with that (``along``), the move of skin welded to the clothing (``whole``) and
        # the clothing's own, by its share (``own``). A press goes into the skin, each vertex along the normal of
        # the skin under it; its depth is the move's first part.
        normals = self.normals
        if self.press:
            size = np.linalg.norm(facing, axis=1)
            into = -facing / np.maximum(size, 1e-30)[:, None]
            if len(into):
                # On the skin, the skin under it says which way is in. Farther off, its closest point can jump
                # between the sides of a crease, so the way the clothing around it goes counts more and more.
                spread = _spread(cloth_co, into, np.ones(len(into)), PRESS_SMOOTH, into)
                off = smoothstep(np.abs(near.distance) / NORMAL_SMOOTH)[:, None]
                into = (1.0 - off) * into + off * spread
                into /= np.maximum(np.linalg.norm(into, axis=1, keepdims=True), 1e-30)
            first = np.array([1.0, 0.0, 0.0])
            self.unit = np.zeros((count, 3))
            self.unit[:, 0] = -1.0
            self.along = normals[:, :, None] * self.unit[:, None, :]
            self.own = into[:, :, None] * first
            # Skin welded to clothing goes the clothing's way, so the seam stays closed.
            group = self.move.weld
            way = np.zeros((len(self.move.points), 3))
            way[group[n:]] = into
            welded = np.zeros(len(self.move.points), dtype=bool)
            welded[group[n:]] = True
            skin_way = -normals
            on = welded[group[:n]]
            skin_way[weld[on]] = way[group[:n][on]]
            self.whole = skin_way[:, :, None] * first
        else:
            self.unit = normals
            self.along = normals[:, :, None] * normals[:, None, :]
            self.whole = self.own = np.eye(3)
        self.cover = _Cover(body, self.normals, cloth_co, cloth_tris, facing, max_gap)
        # Welded skin moves only when all of it may.
        self.held = np.zeros(count, dtype=bool)
        self.held[weld[fixed[:n]]] = True
        self.held |= body.open_vertex & ~self.cover.covered
        self.held |= self.fade <= 0.0
        ride = np.where(near.found, 1.0 - smoothstep((np.abs(near.distance) - max_gap) / max_gap), 0.0)
        self.ride_share = ride * fade[n:] * ~fixed[n:]
        self.set_proportional(proportional_size, falloff)

    def set_proportional(self, size, falloff='SMOOTH'):
        """Proportional editing with this size (world space distance along the mesh), or off (None)."""
        self.move.set_proportional(size, falloff)
        self.size = self.move.size
        n, weld = self.body_count, self.weld
        share = self.move.share
        count = len(self.body.co)
        # Skin welded to clothing goes with it by the clothing's share, whichever way, so the seam stays closed.
        # Only the clothing's share counts: the proportional falloff that runs on along the body from such a weld
        # doesn't move the skin.
        group = self.move.weld
        partner = np.zeros(len(self.move.points))
        np.maximum.at(partner, group[n:], share[n:])
        direct = np.zeros(count)
        np.maximum.at(direct, weld, partner[group[:n]])
        amount, hold = self.cover.drive(share[n:])
        amount *= self.fade
        hold[self.held | (amount <= 0.0)] = 0.0
        # Skin under the clothing goes in or out with it (or with what it is welded to, whichever is more); skin
        # beside its edge is only pulled along.
        firm = hold >= FIRM
        pressed = np.where(firm, amount, 0.0)
        drive = np.maximum(direct, pressed)
        # What each vertex does per unit of the move, as a matrix: welded skin goes with the move, skin under the
        # clothing with the part of it along the skin's normal, and the rest as worked out.
        along = self.along
        driven = direct[:, None, None] * self.whole + np.maximum(pressed - direct, 0.0)[:, None, None] * along
        free = self._respond(drive, driven, np.where(firm, 0.0, hold), amount)
        skin = driven + free
        matrices = np.empty((len(share), 3, 3))
        matrices[n:] = share[n:, None, None] * self.own
        matrices[:n] = skin[weld] * ~self.fixed[:n, None, None]
        # The clothing rides on what the skin under it does beyond the clothing's own move: all the way with
        # skin that goes farther in or out than it does, and with the rest of the skin by what its own move
        # leaves.
        corners, own = self.ride_corners, share[n:]
        beyond = (np.maximum(drive[corners] - own[:, None], 0.0)[:, :, None, None] * along[corners] +
                  (1.0 - own)[:, None, None, None] * free[corners])
        ride = np.einsum("nk,nkij->nij", self.ride_bary, beyond)
        matrices[n:] += self.ride_share[:, None, None] * ride
        self.indices = np.flatnonzero(np.abs(matrices).max(axis=(1, 2)) > 0.0)
        # The last row stands for the vertices that don't move.
        self._row = np.full(len(share), len(self.indices), dtype=np.int64)
        self._row[self.indices] = np.arange(len(self.indices))
        self._matrices = np.concatenate((matrices[self.indices], np.zeros((1, 3, 3))))

    def _respond(self, drive, driven, pull, target):
        """What the skin that isn't moved does when the skin that is goes ``driven`` (a matrix per welded vertex)
        times the move, which takes it in or out by ``drive`` times the move's part along its normal: a matrix per
        welded vertex (n, 3, 3), to multiply with the move. Skin under the clothing goes only in or out, so the
        skin around doesn't follow clothing slid along it; skin welded to the clothing goes all the way and takes
        the skin next to it along a little, as a seam would (left behind, that skin folded). Skin with a ``pull``
        (0 to 1, beside the clothing's edge) is drawn towards going ``target`` times the move's part along its
        normal, the harder the closer its pull is to 1, against what its neighbours make of it.

        The skin is a sheet that resists stretching and bending, over flesh that keeps its volume and resists
        being carried sideways: its moves ``u`` make ``u L u + bend^2 u L M^-1 L u + v S^-1 v / length^4`` as
        small as it gets (the first two for each axis), with ``L`` the body's Laplacian, ``M`` the area around
        each vertex, ``v`` the volume each vertex displaces as it goes along its normal (``bulge`` times that for
        the skin that is moved) and ``S = L`` (plus a little of ``M``, see `LEAK`). The last part is what makes
        pressed skin bulge out next to it: volume can't go away (``S^-1`` of a net volume is huge), and the
        farther it is carried, the more it costs. In the open, the height of such a sheet satisfies
        ``length^4 * laplacian^2 d + d = 0``: a wave that dies away over a few lengths. This skin moves any way,
        not along its own normal only: where the normals of neighbouring vertices point every which way (the
        crotch), moving each along its own folds the skin. Without SciPy and robust-laplacian, only the skin
        that is moved moves.
        """
        body, normals = self.body, self.normals
        count = len(body.co)
        free = np.zeros((count, 3, 3))
        active = drive > 0.0
        if not (active.any() or (pull > 0.0).any()) or dependencies.missing():
            return free
        distance, _ = _mesh_distance(body.co, body.edges, active | (pull > 0.0), REACH * self.width)
        inside = np.isfinite(distance)
        tris = body.corners[inside[body.corners].all(axis=1)]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
        if not len(tris):
            return free
        used = np.unique(tris)
        # The skin at the rim of what is worked out stays, like the skin beyond it.
        rim = np.zeros(count, dtype=bool)
        rim[body.edges[~inside[body.edges[:, 1]], 0]] = True
        rim[body.edges[~inside[body.edges[:, 0]], 1]] = True
        loose = np.flatnonzero(~(active | self.held | rim)[used])
        fixed = np.flatnonzero((active | self.held | rim)[used])
        if not len(loose):
            return free

        dependencies.add_dll_directories()
        import robust_laplacian
        import scipy.sparse as sparse
        from scipy.sparse.linalg import splu

        local = np.full(count, -1, dtype=np.int64)
        local[used] = np.arange(len(used))
        laplacian, mass = robust_laplacian.mesh_laplacian(body.co[used], local[tris])
        laplacian = laplacian.tocsr()
        mass = np.maximum(mass.diagonal(), 1e-30)
        length = LENGTH * self.width
        stiffness = laplacian + (BEND * length) ** 2 * (laplacian @ sparse.diags(1.0 / mass) @ laplacian)
        # The volume each vertex displaces as it moves along its smoothed normal.
        area = np.einsum("ij,ij->i", body.area_normals, normals) / 6.0
        area = np.maximum(area, MIN_FACING * np.linalg.norm(body.area_normals, axis=1) / 6.0)[used]
        # In units that keep the numbers of the two halves of the system alike.
        unit = area.mean()
        area = area / unit
        carry = laplacian + sparse.diags(mass / (LEAK * REACH * self.width) ** 2)
        some = len(loose)
        rows = np.arange(some)
        # The volume the loose vertices displace, by the axis they move along.
        volume = [sparse.coo_matrix((area[loose] * normals[used[loose], k], (loose, rows)), shape=(len(used), some))
                  for k in range(3)]
        sheet = stiffness[loose][:, loose]
        # Skin beside the clothing's edge, on a spring to where the clothing would take it.
        firmness = pull[used[loose]]
        spring = PULL * sheet.diagonal() * firmness / (1.0 - firmness)
        sheet = sheet + sparse.diags(spring)
        system = sparse.bmat([[sheet, None, None, volume[0].T],
                              [None, sheet, None, volume[1].T],
                              [None, None, sheet, volume[2].T],
                              [volume[0], volume[1], volume[2], -(length ** 4 / unit ** 2) * carry]], format="csc")
        # One column for a move of one unit along each axis.
        along = self.along[used]
        pulled = (spring * target[used[loose]])[:, None, None] * along[loose]
        moved = driven[used[fixed]]
        coupling = stiffness[loose][:, fixed]
        wanted = np.zeros((3 * some + len(used), 3))
        for axis in range(3):
            wanted[axis * some + rows] = pulled[:, axis, :] - coupling @ moved[:, axis, :]
        wanted[3 * some + fixed] = -self.bulge * area[fixed, None] * drive[used[fixed], None] * self.unit[used[fixed]]
        solution = splu(system).solve(wanted)
        free[used[loose]] = solution[:3 * some].reshape(3, some, 3).transpose(1, 0, 2)
        return free

    def positions(self, translation, indices=None):
        """World space positions of vertices ``indices`` (by default: those that move) after moving the selection
        by ``translation``."""
        if indices is None:
            indices = self.indices
        return self.start[indices] + self._matrices[self._row[indices]] @ np.asarray(translation, dtype=np.float64)

    def slides(self, translation):
        """Whether the clothing that moves goes more along the skin it lies on than in or out of it: in this move,
        or in all the moves since where it is worked out (``rest``, see `Memory`) together, once they have gone
        farther along it than the bulge dies away over (`LENGTH` times ``width``). So moves that each go a little
        along the skin, in and back out, count as the slide they add up to, and a way back to the start that
        drifts a little on the way still gives the start."""
        translation = np.asarray(translation, dtype=np.float64)
        n = self.body_count
        share = self.move.share[n:]
        since = self.positions(translation, np.arange(n, len(self.start))) - self.cloth_rest
        own = np.broadcast_to(self.own @ translation, since.shape)
        return self._along(own, share, REMEMBER_WITHIN) or self._along(since, share, LENGTH * self.width)

    def _along(self, moved, weight, least):
        """Whether the clothing's moves ``moved`` go more along the skin than in or out of it, each counted by its
        ``weight``, and farther along it than ``least`` on average."""
        size = np.linalg.norm(self.facing, axis=1)
        on = (size > 0.0) & (weight > 0.0)
        normals = self.facing[on] / size[on, None]
        out = np.einsum("ij,ij->i", moved[on], normals)
        along = np.linalg.norm(moved[on] - out[:, None] * normals, axis=1)
        weight = weight[on]
        return bool((weight * along).sum() > max((weight * np.abs(out)).sum(), least * weight.sum()))


class Memory:
    """Where the meshes were before the Squish moves that left them where they are, to work the next move out on
    (``rest`` of `SquishMove`). A move works the squish out on the skin it finds, and the dent and the bulge make
    that skin another one, so a second move back from there leaves a ridge where the first had reached; worked out
    on the start, it gives that start back exactly.

    It holds one set of meshes (``key``) and the positions each remembered move left them at (``states``), so an
    undo goes back along them. Meshes anywhere else (edited otherwise, another set of meshes, an undo past the
    first) start afresh, and so does the move after one that slid the clothing along the skin: worked out on the
    start, the next press would dent the skin the clothing slid off. Where it left them is a start of its own
    (``starts``), while what came before stays for an undo to go back to. Kept while Blender runs, nothing goes
    into the file.
    """

    def __init__(self):
        self.key, self.states, self.starts = None, [], []

    def start(self, key, co):
        """The positions to work a move out on, for the meshes ``key`` at world positions ``co``."""
        co = np.array(co, dtype=np.float64).reshape(-1, 3)
        if key == self.key:
            for k in range(len(self.states) - 1, -1, -1):
                state = self.states[k]
                if state.shape == co.shape and np.abs(state - co).max(initial=0.0) <= REMEMBER_WITHIN:
                    del self.states[k + 1:], self.starts[k + 1:]
                    return self.states[max(j for j in range(k + 1) if self.starts[j])]
        self.key, self.states, self.starts = key, [co], [True]
        return co

    def moved(self, co, afresh=False):
        """A move left the meshes at ``co``; with ``afresh``, the next one starts from there."""
        self.states.append(np.array(co, dtype=np.float64).reshape(-1, 3))
        self.starts.append(bool(afresh) or len(self.states) == 1)
        while len(self.states) > REMEMBER_MOVES + 1:
            # The oldest goes first, but never the start the moves after it came from.
            oldest = 0 if self.starts[1] else 1
            del self.states[oldest], self.starts[oldest]
