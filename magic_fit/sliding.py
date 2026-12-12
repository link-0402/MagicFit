# SPDX-License-Identifier: GPL-3.0-or-later

"""Sliding the selected vertices along the body: pulling a cup sideways off the chest, a strap off a
shoulder, a waistband down.

Moving clothing and shrinkwrapping it back onto the body sends every vertex to its own closest spot
of the surface: layers collapse into one shell, hems and details are flattened, and where the move
runs into the body the mesh bunches up. `FitSlide` moves the mesh along the body instead:

- What is grabbed moves as one piece. Each step, the selection goes along the body under it and turns
  with it, by the rigid move that fits best where the body leads it (`_rigid`). Every vertex takes its
  share of that one move (the vertices proportional editing reaches, theirs), so the cloth keeps its
  own shape: which way a vertex goes never depends on which spot of the body happens to be closest to
  it.
- Every vertex keeps its distance from the body, as the body is smoothed over ``SMOOTHING``. After the
  move, each one goes straight toward that smoothed body or away from it until it is as far from it as
  when the slide started (inside the body, as far inside). Layers, hems, thickness and folds keep
  their distances, so they stay what they are, and nothing is snapped to the surface. Small bumps and
  narrow creases are bridged rather than followed: beside a nipple, the real body's closest spots face
  sideways, and going toward them would push the cloth around it and crumple it; a crease or a gap the
  cloth slides onto stays bridged.
- Cloth that started on a bump settles back once it leaves it, rather than keeping the bump's height:
  a vertex goes down by at most as much as its start distance from the smoothed body exceeded its real
  one (the bump under it), so off the bump it ends within ``SETTLE`` (1 mm) of its start distance from
  the real body, along its line. That holds for each step where the vertex follows the body fully; one
  that follows it partly settles over several steps, and where its line meets no body nothing holds
  it.
- Where the real body would come through the cloth all the same (a nipple), the cloth is lifted over
  it like a tent, so it stands off the body around it by up to the bump's height. The tent's radius is
  the height it lifts by over ``TENT_SLOPE``, but at most ``TENT``: tents higher than
  ``TENT * TENT_SLOPE`` (1.5 mm) are steeper than ``TENT_SLOPE``.
- The cloth keeps its shape. Lying on another part of the body takes another shape (a cup that leaves
  the breast gets flatter), and going straight toward the body squeezes or stretches the mesh along
  it. So before each step the mesh is eased (`_ease`): every edge wants to be what it would be had
  the mesh only moved, turned like the edges around its two ends, and the vertices go where that
  leads along the body, not toward it or away from it. It needs SciPy; without it, that part is left
  out.

Parts farther from the body than ``max_distance`` only move and ease, and so do parts past an open
edge of the body.

The slide is worked out in steps of at most ``MAX_STEP``, each from where the last one left the mesh.
It follows the path it is led along: `slide` adds to what was done before.

Shares, split seams and the fade toward vertices that may not move are `moving.FitMove`'s. Like
`fitting`, nothing here depends on the 3D view: positions are world space.
"""

import math

import numpy as np

from .moving import FitMove
from .robust_transfer import dependencies

# The slide goes this far along the body at a time, at most.
MAX_STEP = 0.005
# How many vertices tell where the body leads what is grabbed (see `_rigid`).
SAMPLES = 256
# Where the body turns away from a move, the step along it gets at most this much longer than the
# move's shadow on the body.
MAX_GAIN = 2.0
# What is grabbed counts as lying on one side of the body when the body's normals under it add up to at
# least this much of their number; around a limb, they cancel out and the move is taken as it is.
ONE_SIDED = 0.3
# The fit toward no turn at all, as a share of the spread of the vertices it is made from: with too few
# of them to tell (one vertex, a line of them), the move doesn't turn.
STIFFNESS = 0.01
# Vertices farther from the middle of what is grabbed than this many times its radius turn about it
# as if they were that far: a turn that follows the chest under a cup would swing a strap's far end
# on the back the other way.
REACH = 2.0
# Parts follow the body fully up to this share of the Max Distance from it, and less and less from
# there to all of it.
CLING_FULL = 0.5
# Vertices keep their distances from the body smoothed over this far (see `fitting.BodySurface.smoothed`).
SMOOTHING = 0.02
# How far along its direction away from the smoothed body a vertex looks for the real body under it.
LOOK = 0.2
# Where the real body would come through, the cloth is lifted over it in a tent whose radius is its
# height over this slope, but at most this (so tents higher than TENT * TENT_SLOPE are steeper); tents
# are worked out in chunks of this many.
TENT = 0.015
TENT_SLOPE = 0.1
TENT_CHUNK = 64
# How much farther from the real body (along its line) than it started a vertex may end, each step it
# follows the body fully, going down by no more than the bump it started on: cloth slid off a bump
# settles back to within this. A tighter limit flips small triangles of hardware standing off the body,
# and cloth near the armpit.
SETTLE = 0.001
# Easing (see `_ease`): how often per step, the length edges shorter than it count as, and how much a
# vertex is held where it is, as a share of the pull of its edges.
EASE_ROUNDS = 2
EASE_FLOOR = 0.002
EASE_HOLD = 0.05


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _tent(points, need):
    """How far each of (n, 3) ``points`` is lifted by the tents over the others: each point that needs
    to go ``need`` farther from the body raises the points around it by ``need`` times smoothstep(1 -
    distance / radius), its radius ``need / TENT_SLOPE`` but at most ``TENT``; a point takes the
    highest of those."""
    tent = np.zeros(len(points))
    sources = np.flatnonzero(need > 0.0)
    if not len(sources):
        return tent
    radii = np.minimum(TENT, np.maximum(need / TENT_SLOPE, 1e-6))
    # Chunks of sources close together (sorted by cells ``TENT`` wide), each against the points around
    # it only.
    order = sources[np.lexsort(np.floor(points[sources] / TENT).T[::-1])]
    for first in range(0, len(order), TENT_CHUNK):
        rows = order[first:first + TENT_CHUNK]
        reach = radii[rows].max()
        low, high = points[rows].min(axis=0) - reach, points[rows].max(axis=0) + reach
        close = np.flatnonzero(((points >= low) & (points <= high)).all(axis=1))
        off = points[close][None, :, :] - points[rows][:, None, :]
        t = np.clip(1.0 - np.sqrt(np.einsum("ijk,ijk->ij", off, off)) / radii[rows, None], 0.0, 1.0)
        tent[close] = np.maximum(tent[close], (need[rows, None] * (t * t * (3.0 - 2.0 * t))).max(axis=0))
    return tent


def _rotation_vector(rotation):
    """The axis of a rotation matrix times its angle."""
    skew = 0.5 * np.array([
        rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1],
    ])
    sine = float(np.linalg.norm(skew))
    if sine < 1e-12:
        return skew
    return skew * (math.atan2(sine, 0.5 * (np.trace(rotation) - 1.0)) / sine)


def _turned(vectors, axis, angles):
    """``vectors`` (n, 3) turned about the unit ``axis`` by ``angles`` (n)."""
    cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
    along = (vectors @ axis)[:, None] * axis
    return vectors * cosine + np.cross(axis, vectors) * sine + along * (1.0 - cosine)


class FitSlide(FitMove):
    """Slides a mesh's ``selected`` vertices along ``body`` (a `fitting.BodySurface`), see the module.

    Takes what `moving.FitMove` takes: selected vertices go all the way, the vertices proportional
    editing reaches part of it, hidden ones stay. ``co`` holds the positions of all vertices as the
    slide has left them (world space) and ``touched`` the ones it has moved.

    Every vertex keeps its distance from the body smoothed over ``SMOOTHING``, settles back by up to the
    bump it started on (to within ``SETTLE`` of its start distance from the real body), and is lifted
    over what of the real body would come through (see the module).

    Parts farther from the body than ``max_distance`` (None: no limit) don't follow its shape, they only
    move along; nor do parts past an open edge of the body (below a torso on its own).
    """

    def __init__(self, body, co, edges, selected, movable, *, max_distance=None, **options):
        self.body = body
        self.max_distance = max_distance
        self.at = None
        super().__init__(co, edges, selected, movable, **options)
        count = len(self.points)
        # Where each welded vertex is now, and where it would be had it only moved (see `_ease`).
        self.at = self.points.copy()
        self.moved = self.points.copy()
        self.co = self.start.copy()
        # Per welded vertex, once the slide reaches it: how much it follows the body (0..1), how far it
        # started from the smoothed body (negative inside) and from the real body along the same line
        # (infinite where that line doesn't meet it, or only far off), and the spot of the body closest to it now with the
        # body's normal there and the direction straight away from the smoothed body. ``rest`` keeps
        # those three as they started.
        self.measured = np.zeros(count, dtype=bool)
        self.cling = np.zeros(count)
        self.depth = np.zeros(count)
        self.real_depth = np.full(count, np.inf)
        self.spot = self.points.copy()
        self.normal = np.zeros((count, 3))
        self.away = np.zeros((count, 3))
        self.rest = (self.spot.copy(), self.normal.copy(), self.away.copy())
        self.touched = np.empty(0, dtype=np.int64)
        # Rounds of easing still to do (a fraction: see `_step`).
        self._owed = 0.0
        self._reach()

    def set_proportional(self, size, falloff='SMOOTH'):
        super().set_proportional(size, falloff)
        if self.at is not None:
            self._reach()

    def restart(self):
        """Put every vertex back where the slide found it."""
        self.at[:] = self.points
        self.moved[:] = self.points
        self.co[:] = self.start
        self._owed = 0.0
        for now, rest in zip((self.spot, self.normal, self.away), self.rest):
            now[:] = rest

    def _reach(self):
        """The welded vertices that move, their shares, and the ones that lead the move."""
        share = np.zeros(len(self.points))
        share[self.weld] = self.share
        self.moving = np.flatnonzero(share > 0.0)
        self.moving_share = share[self.moving]
        self.touched = np.union1d(self.touched, self.indices)
        self._system = None
        new = self.moving[~self.measured[self.moving]]
        if len(new):
            # Measured where the slide found them, also for vertices it reaches later (a larger
            # proportional size): the distance from the smoothed body they keep, and the one from the real
            # body they settle back toward (see `_step`).
            points = self.points[new]
            near = self.body.nearest(points)
            over = near.found & ~near.beyond
            cling = np.ones(len(new))
            if self.max_distance is not None:
                full = CLING_FULL * self.max_distance
                t = np.clip((np.abs(near.distance) - full) / max(self.max_distance - full, 1e-12), 0.0, 1.0)
                cling = 1.0 - t * t * (3.0 - 2.0 * t)
            self.cling[new] = np.where(over, cling, 0.0)
            away, base = self._smoothed(near)
            self.depth[new] = _dot(points - base, away)
            hit = self.body.along(points, away, np.full(len(new), LOOK))
            real_depth = _dot(points - hit.location, away)
            # A line that meets the body more than ``TENT`` nearer or farther than the smoothed body is
            # (another part of it) counts as meeting none.
            keep = hit.found & (np.abs(real_depth - self.depth[new]) < TENT)
            self.real_depth[new] = np.where(keep, real_depth, np.inf)
            for now, rest, value in zip((self.spot, self.normal, self.away), self.rest,
                                        (near.location, near.normal, away)):
                rest[new] = np.where(over[:, None], value, rest[new])
                # Vertices reached later haven't moved yet.
                now[new] = rest[new]
            self.measured[new] = True
        # The leaders: some of the grabbed vertices, spread evenly. Where the body leads them is where
        # everything goes; the vertices around them only take their shares of it.
        self.leaders = np.empty(0, dtype=np.int64)
        if len(self.moving):
            grabbed = np.flatnonzero(self.moving_share >= self.moving_share.max() * (1.0 - 1e-9))
            picks = np.linspace(0, len(grabbed) - 1, min(len(grabbed), SAMPLES))
            self.leaders = grabbed[np.unique(np.round(picks).astype(np.int64))]

    def slide(self, delta, view=None):
        """Slide what is grabbed by ``delta`` (a world space move) along the body, on from where it is.

        The move is laid onto the body under what is grabbed: with ``view`` (the unit direction the
        user looks along), along that direction, so on screen it goes where ``delta`` does; without,
        straight down onto it and stretched back to the length of ``delta``, and a move of several steps
        turns with what is grabbed, so it goes around the body rather than off it. Returns the indices of
        the vertices that move.
        """
        delta = np.asarray(delta, dtype=np.float64)
        length = float(np.linalg.norm(delta))
        if not len(self.moving) or length <= 0.0:
            return self.indices
        steps = max(1, math.ceil(length / MAX_STEP))
        step = delta / steps
        for _ in range(steps):
            turn = self._step(step, view)
            if view is None and turn is not None:
                step = turn @ step
        self.co[self.indices] = self.start[self.indices] + (self.at - self.points)[self.weld[self.indices]]
        return self.indices

    def _step(self, delta, view):
        """One step of `slide`. Returns how what is grabbed turned (a rotation matrix), if it did."""
        # Eased by how far the slide goes, not by how many steps it takes to get there.
        self._owed += EASE_ROUNDS * float(np.linalg.norm(delta)) / MAX_STEP
        rounds = int(self._owed)
        self._owed -= rounds
        self._ease(rounds)
        moving, share = self.moving, self.moving_share
        leaders = moving[self.leaders]
        weight = share[self.leaders]
        normal = self._facing(leaders, weight)
        along = self._along(delta, view, normal)

        # Where the body leads the leaders: the spots under them go along it by the step, and the rigid
        # move that takes them there best is the move.
        follows = self.cling[leaders] > 0.0
        spots = np.where(follows[:, None], self.spot[leaders], self.at[leaders])
        landed = spots + along
        if follows.any():
            landed[follows] = self._land(spots[follows], along, self.normal[leaders[follows]])
        middle, move, rotation = self._rigid(spots, landed, weight)
        twist = _rotation_vector(rotation)
        if normal is not None:
            # Sliding, not spinning: no turn about the body's normal.
            twist = twist - normal * (twist @ normal)
        angle = float(np.linalg.norm(twist))
        axis = twist / angle if angle > 1e-12 else np.array([0.0, 0.0, 1.0])
        # As fast as the move asks, measured at the leader in the middle.
        pivot = spots[np.argmin(np.linalg.norm(spots - middle, axis=1))] - middle
        went = move + _turned(pivot[None, :], axis, np.array([angle]))[0] - pivot
        if normal is not None:
            went = went - normal * (went @ normal)
        speed = float(np.linalg.norm(went))
        wanted = float(np.linalg.norm(along))
        rate = min(max(wanted / speed, 0.5), 2.0) if speed > 1e-12 else 1.0
        radius = REACH * math.sqrt(float((weight * _dot(spots - middle, spots - middle)).sum() / weight.sum()))
        amount = share * rate

        def carried(points):
            """``points`` after their shares of that move."""
            arm = points - middle
            arm = arm * np.minimum(1.0, radius / np.maximum(np.linalg.norm(arm, axis=1), 1e-30))[:, None]
            return points + amount[:, None] * move + _turned(arm, axis, amount * angle) - arm

        # Every moving vertex takes its share of that move.
        self.moved[moving] = carried(self.moved[moving])
        target = carried(self.at[moving])

        # Then back to its own distance from the smoothed body, straight toward it or away from it, settled
        # back by up to the bump it started on; and over what of the real body would come through: lifted
        # where it would, and around that in a tent.
        rows = np.flatnonzero(self.cling[moving] > 0.0)
        if len(rows):
            groups = moving[rows]
            points = target[rows]
            near = self.body.nearest(points)
            over = near.found & ~near.beyond
            away, base = self._smoothed(near)
            lift = self.depth[groups] - _dot(points - base, away)
            hit = self.body.along(points, away, np.full(len(rows), LOOK))
            real = np.where(hit.found & np.isfinite(self.real_depth[groups]),
                            self.real_depth[groups] - _dot(points - hit.location, away), -np.inf)
            # At most ``SETTLE`` farther from the real body than it started, but lowered for that by no more
            # than the bump it started on (how much farther it was from the smoothed body than from the real
            # one): cloth settles back from a bump it started on, but isn't pulled into a crease or a gap it
            # slides onto, which stays bridged.
            bump = np.maximum(self.depth[groups] - self.real_depth[groups], 0.0)
            lift = np.maximum(np.minimum(lift, np.where(np.isfinite(real), real + SETTLE, np.inf)), lift - bump)
            # Past an open edge of the body, nothing lifts the others.
            lift = lift + _tent(points, np.where(over, np.maximum(real - lift, 0.0), 0.0))
            lift = np.where(over, self.cling[groups] * lift, 0.0)
            target[rows] += lift[:, None] * away
            self.spot[groups] = np.where(over[:, None], near.location, target[rows])
            self.normal[groups] = np.where(over[:, None], near.normal, self.normal[groups])
            self.away[groups] = np.where(over[:, None], away, self.away[groups])
        self.at[moving] = target
        if angle * rate < 1e-12:
            return None
        return _turned(np.eye(3), axis, np.full(3, angle * rate)).T

    def _ease(self, rounds):
        """Ease the moving vertices toward the shape they'd have had they only moved (``moved``), along
        the body, ``rounds`` times.

        Every edge wants to be its vector in ``moved``, turned like the edges around its two ends are
        turned now; edges shorter than ``EASE_FLOOR`` count as that long, so errors count by the edge's
        length. Vertices that don't move hold their neighbors, and every vertex is held a little where
        it is (``EASE_HOLD``). Where that leads the vertices, what is grabbed stays where the slide took
        it as a whole (easing rearranges it, it doesn't pull it back), and no vertex goes toward the
        smoothed body or away from it, by how much it follows the body."""
        if rounds < 1:
            return
        if self._system is None:
            self._system = self._factorized()
        if not self._system:
            return
        solve, ends, others, partner, anchored, pull, hold = self._system
        moving, share = self.moving, self.moving_share
        count = len(moving)
        made = self.moved[moving[ends]] - self.moved[others]
        away, cling = self.away[moving], self.cling[moving]
        grabbed = share >= share.max() * (1.0 - 1e-9)
        for _round in range(rounds):
            at = self.at[moving]
            now = at[ends] - self.at[others]
            # How the edges around each vertex are turned: from what they'd be to what they are.
            spread = np.empty((count, 3, 3))
            for a in range(3):
                for b in range(3):
                    spread[:, a, b] = np.bincount(ends, pull * now[:, a] * made[:, b], count)
            u, _s, vt = np.linalg.svd(spread)
            mirrored = np.linalg.det(u) * np.linalg.det(vt) < 0.0
            u[mirrored, :, 2] *= -1.0
            turn = u @ vt
            wanted = pull[:, None] * 0.5 * (np.einsum("eab,eb->ea", turn[ends], made) +
                                            np.einsum("eab,eb->ea", turn[partner], made))
            wanted[anchored] += pull[anchored, None] * self.at[others[anchored]]
            goal = hold[:, None] * at
            for k in range(3):
                goal[:, k] += np.bincount(ends, wanted[:, k], count)
            move = solve(goal) - at
            move -= (cling * _dot(away, move))[:, None] * away
            move -= share[:, None] * (move[grabbed].mean(axis=0) / share.max())
            move -= (cling * _dot(away, move))[:, None] * away
            self.at[moving] = at + move

    def _factorized(self):
        """What `_ease` needs for the vertices that move now, or () when it can't run: (the solver of its
        system, per edge end at a moving vertex: that vertex's row, the vertex at the other end, the row
        whose turn counts for that end, whether that end doesn't move, the edge's pull; per row: how much
        the vertex is held)."""
        moving = self.moving
        count = len(moving)
        if not count or "SciPy" in dependencies.missing():
            return ()
        row = np.full(len(self.points), -1, dtype=np.int64)
        row[moving] = np.arange(count)
        made = self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]]
        pull = 1.0 / (_dot(made, made) + EASE_FLOOR * EASE_FLOOR)
        ends = np.concatenate((self.edges[:, 0], self.edges[:, 1]))
        others = np.concatenate((self.edges[:, 1], self.edges[:, 0]))
        pull = np.concatenate((pull, pull))
        keep = row[ends] >= 0
        ends, others, pull = row[ends[keep]], others[keep], pull[keep]
        if not len(ends):
            return ()
        dependencies.add_dll_directories()
        import scipy.sparse as sparse
        from scipy.sparse.linalg import splu

        anchored = row[others] < 0
        partner = np.where(anchored, ends, row[others])
        degree = np.bincount(ends, pull, count)
        hold = np.where(degree > 0.0, EASE_HOLD * degree, 1.0)
        index = np.arange(count)
        system = sparse.coo_matrix(
            (np.concatenate((degree + hold, -pull[~anchored])),
             (np.concatenate((index, ends[~anchored])), np.concatenate((index, partner[~anchored])))),
            shape=(count, count))
        # Symmetric and positive definite, so it pivots on the diagonal (see `easing.ease`).
        solve = splu(system.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                     options={"SymmetricMode": True}).solve
        return solve, ends, others, partner, anchored, pull, hold

    def _land(self, spots, step, normals):
        """Where the ``spots`` of the body (with its ``normals`` there) get to when they go by ``step``
        along it. A step goes as far along the body as it is long, not just as far as its shadow on the
        body (see ``MAX_GAIN``). Past an open edge of the body, a spot goes on by the step as it is."""
        flat = step - normals * (normals @ step)[:, None]
        gain = float(np.linalg.norm(step)) / np.maximum(np.linalg.norm(flat, axis=1), 1e-30)
        near = self.body.nearest(spots + flat * np.minimum(gain, MAX_GAIN)[:, None])
        return np.where((near.found & ~near.beyond)[:, None], near.location, spots + step)

    def _smoothed(self, near):
        """The body smoothed over ``SMOOTHING`` under the spots ``near`` gives (a `fitting.Nearest`): unit
        directions away from it, and the points they start from."""
        directions, bases = self.body.smoothed_vertices(SMOOTHING, np.unique(near.corners[near.found]))
        away = np.einsum("ij,ijk->ik", near.bary, directions[near.corners])
        away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-30)
        return away, np.einsum("ij,ijk->ik", near.bary, bases[near.corners])

    def _facing(self, groups, weight):
        """The way the body faces under the welded vertices ``groups``, weighted, or None when they lie
        around it (see ``ONE_SIDED``) or none of them is over it."""
        weight = weight * self.cling[groups]
        total = float(weight.sum())
        if total <= 0.0:
            return None
        normal = (weight[:, None] * self.normal[groups]).sum(axis=0)
        length = float(np.linalg.norm(normal))
        return normal / length if length > ONE_SIDED * total else None

    @staticmethod
    def _along(delta, view, normal):
        """The move ``delta`` laid onto the body under what is grabbed (facing ``normal``), see `slide`."""
        if normal is None:
            return delta
        length = float(np.linalg.norm(delta))
        off = float(delta @ normal)
        if view is not None:
            view = np.asarray(view, dtype=np.float64)
            facing = float(view @ normal)
            if abs(facing) > 1e-6:
                along = delta - view * (off / facing)
                reach = float(np.linalg.norm(along))
                return along * min(1.0, MAX_GAIN * length / max(reach, 1e-30))
        along = delta - normal * off
        reach = float(np.linalg.norm(along))
        return along * min(MAX_GAIN, length / max(reach, 1e-30))

    @staticmethod
    def _rigid(before, after, weight):
        """The rigid move taking the points ``before`` to ``after`` best, by ``weight``: (the middle of
        ``before``, how far it goes, the rotation about it)."""
        total = weight.sum()
        middle = (weight[:, None] * before).sum(axis=0) / total
        landed = (weight[:, None] * after).sum(axis=0) / total
        a = before - middle
        b = after - landed
        spread = (weight[:, None, None] * a[:, :, None] * b[:, None, :]).sum(axis=0)
        size = float((weight * _dot(a, a)).sum())
        spread += STIFFNESS * max(size, 1e-30) * np.eye(3)
        u, _s, vt = np.linalg.svd(spread)
        flip = np.sign(np.linalg.det(vt.T @ u.T))
        rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
        return middle, landed - middle, rotation
