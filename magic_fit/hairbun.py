# SPDX-License-Identifier: GPL-3.0-or-later

"""Hair buns: Own Skeleton's bun chains (Bun Chains), for a bun or topknot standing on the head, whose whole mass
follows its chain so it can wobble.

- The loose hair (`hairrig._hanging`: over the face, or standing off the cap) falls into clumps: welded vertices joined
  by a mesh edge or closer than TOUCH (`clumps`). A clump with at least MIN_MASS (m²) of loose hair, more than half of
  it over the scalp (a scalp share of `hairing.SCALP_HALF` or more), stands on the head (`masses`, largest first).
- How much of the hair follows a bun chain running from ``root`` to ``tip`` (`follow`): the hair of the clumps with
  loose hair within MASS_SEED of the chain's upper half (from the middle of root to tip, to the tip), from MASS_BASE
  above the hair's cap on (all of it from MASS_FULL), within MASS_REACH of their loose hair (fading out over MASS_FADE),
  and from MASS_BELOW below the chain's root plane up (through the root, square to the chain), evened out over the mesh
  (MASS_SMOOTH) so the bun's rim doesn't tear when it sways. It depends only on the chain's root and tip: the user can
  move the bones, or make a hand-made chain a bun chain in the list.
- A bun's chain (`plan`): from the cap under the middle of the hair that follows its mass (without the root plane), out
  along the head's gradient there, as far as BUN_LENGTH of that hair reaches; two bones, the joint halfway.

`hairlanes.plan` (and Detect, `hairlanes.detect`) takes the hair that follows a bun chain out of the other areas, and
`hairing.hair_weights` gives it to the bun's bones after the other chains' weights. That finds the bun's hair in the
meshes it weights only: a bun split over several meshes follows its chain whole only when they are weighted together.
Like `hairing`, nothing here depends on the 3D view.
"""

import numpy as np

from . import hairing, hairlanes, hairrig
from .hairing import SCALP_HALF, smoothstep

# Loose (hanging) welded vertices joined by a mesh edge or closer than this (metres) are one clump.
TOUCH = 0.01
# A clump with at least this much loose hair (m², `hairing.vertex_areas` on the welded mesh), more than half of it over
# the scalp, stands on the head: a bun or topknot.
MIN_MASS = 0.01
# Hair follows a bun chain from MASS_BASE (metres) beyond the hair's cap depth on, all of it from MASS_FULL...
MASS_BASE = 0.004
MASS_FULL = 0.030
# ...within MASS_REACH (metres) of its clumps' loose hair, fading out over MASS_FADE.
MASS_REACH = 0.015
MASS_FADE = 0.035
# Passes evening what follows a bun chain out over the welded mesh's edges, each a half step toward the neighbors'
# mean: neighbors never differ much, so the bun's rim doesn't tear when it sways.
MASS_SMOOTH = 12
# A clump follows a bun chain when it has loose hair within this (metres) of the chain's upper half: from the middle
# of its root to its tip, to its tip.
MASS_SEED = 0.02
# Hair below a bun chain's root plane (through its first joint, square to root to tip) fades out over this (metres):
# none of it MASS_BELOW below the plane, all of it from the plane up. Nothing is cut above the tip.
MASS_BELOW = 0.02
# A bun's chain reaches as far out along its axis as this share (by area) of the hair that follows its mass.
BUN_LENGTH = 0.98
# Hair that follows a bun chain more than this goes into no other chain (`hairlanes.plan`).
BUN_TAKES = 0.5
# Hair following a bun's mass less than this (without the root plane) doesn't count where its chain goes (`plan`).
BUN_MEMBER = 1e-3
# The step (metres) the head's gradient is measured over, either way.
GRADIENT_STEP = 0.005


class Clumps:
    """The loose hair of a mesh in clumps (`clumps`), on its welded mesh: ``weld`` (point -> welded vertex), ``rest``
    ((count, 3), world space), ``edges`` ((m, 2)), ``used`` (in a triangle), ``share`` (scalp share), ``head`` (head
    distance), ``area`` (m², `hairing.vertex_areas`), per welded vertex; ``loose`` (the welded vertices that hang,
    `hairrig._hanging`), ``clump`` (each one's clump, from 0) and ``sizes`` (each clump's loose area, m²)."""

    __slots__ = ("weld", "rest", "edges", "used", "share", "head", "area", "loose", "clump", "sizes")

    def __init__(self, weld, rest, edges, used, share, head, area, loose, clump, sizes):
        self.weld = weld
        self.rest = rest
        self.edges = edges
        self.used = used
        self.share = share
        self.head = head
        self.area = area
        self.loose = loose
        self.clump = clump
        self.sizes = sizes


def clumps(points, tris, rig, cap, weld=None):
    """The loose hair of hair ``points`` (world space, rest pose) with triangles ``tris`` on ``rig`` in clumps
    (`Clumps`), for a hair whose cap lies ``cap`` off the head (`hairing.cap_depth`); None when there is no mesh.
    ``weld`` (vertex -> welded group) is found when None."""
    mesh = hairrig._welded(np.asarray(points, dtype=np.float64), tris, weld)
    if mesh is None:
        return None
    weld, count, rest, t, edges = mesh
    share = rig.scalp(rest)
    head = rig.head_distance(rest)
    area = hairing.vertex_areas(rest, t)
    used = np.zeros(count, dtype=bool)
    used[t.ravel()] = True
    loose = np.flatnonzero(used & hairrig._hanging(share, head, cap))
    slot = np.full(count, -1, dtype=np.int64)
    slot[loose] = np.arange(len(loose))
    joined = slot[edges]
    pairs = [joined[(joined >= 0).all(axis=1)]]
    if len(loose) > 1:
        pairs.append(hairlanes._touching(rest[loose], TOUCH))
    clump = hairing.components(len(loose), np.vstack(pairs))
    sizes = np.bincount(clump, area[loose], minlength=int(clump.max()) + 1 if len(clump) else 0)
    return Clumps(weld, rest, edges, used, share, head, area, loose, clump, sizes)


def masses(found):
    """The clumps of ``found`` (`clumps`) that stand on the head, largest first: the loose welded vertices of each, at
    least MIN_MASS of them, more than half of it (by area) over the scalp."""
    result = []
    for k in np.argsort(-found.sizes, kind="stable").tolist():
        if found.sizes[k] < MIN_MASS:
            break
        mine = found.loose[found.clump == k]
        if float(found.area[mine][found.share[mine] >= SCALP_HALF].sum()) > 0.5 * float(found.sizes[k]):
            result.append(mine)
    return result


def _spread(found, cap, seed, root=None, axis=None):
    """How much of each welded vertex of ``found`` follows the hair of the welded vertices ``seed``: from MASS_BASE
    beyond ``cap`` on (MASS_FULL), within MASS_REACH of ``seed`` (MASS_FADE), with ``root`` and ``axis`` (world space,
    unit) above the root plane (MASS_BELOW), evened out over the mesh (MASS_SMOOTH)."""
    spread = smoothstep((found.head - cap - MASS_BASE) / (MASS_FULL - MASS_BASE)) * found.used
    at = np.flatnonzero(spread > 0.0)
    if len(at) and len(seed):
        tree = hairing._kd_tree(found.rest[seed])
        apart = np.array([tree.find(found.rest[index])[2] for index in at.tolist()])
        spread[at] *= 1.0 - smoothstep((apart - MASS_REACH) / MASS_FADE)
    else:
        spread[:] = 0.0
    if root is not None:
        spread *= smoothstep(((found.rest - root) @ axis + MASS_BELOW) / MASS_BELOW)
    edges = found.edges
    count = len(spread)
    degree = np.maximum(np.bincount(edges.ravel(), minlength=count), 1)
    for _ in range(MASS_SMOOTH):
        mean = (np.bincount(edges[:, 0], spread[edges[:, 1]], minlength=count)
                + np.bincount(edges[:, 1], spread[edges[:, 0]], minlength=count)) / degree
        spread = 0.5 * spread + 0.5 * mean
    return spread


def _segment_distance(points, start, end):
    """The distance of each of ``points`` to the segment from ``start`` to ``end``."""
    span = end - start
    t = np.clip((points - start) @ span / max(float(span @ span), 1e-18), 0.0, 1.0)
    return np.linalg.norm(points - start - t[:, None] * span, axis=1)


def _chain_follow(found, cap, root, tip):
    """`follow` per welded vertex of ``found``."""
    root, tip = np.asarray(root, dtype=np.float64), np.asarray(tip, dtype=np.float64)
    length = float(np.linalg.norm(tip - root))
    if length <= 1e-9 or not len(found.loose):
        return np.zeros(len(found.rest))
    close = _segment_distance(found.rest[found.loose], 0.5 * (root + tip), tip) < MASS_SEED
    if not close.any():
        return np.zeros(len(found.rest))
    seed = found.loose[np.isin(found.clump, np.unique(found.clump[close]))]
    return _spread(found, cap, seed, root, (tip - root) / length)


def follow(points, tris, rig, cap, root, tip, weld=None):
    """How much of each of hair ``points`` (world space, rest pose) with triangles ``tris`` on ``rig`` follows a bun
    chain running from world ``root`` to world ``tip`` (0 to 1), for a hair whose cap lies ``cap`` off the head: the
    hair of the clumps with loose hair within MASS_SEED of the chain's upper half, standing from MASS_BASE beyond the
    cap (all of it from MASS_FULL), near their loose hair (MASS_REACH, MASS_FADE), and above the root plane
    (MASS_BELOW), evened out over the welded mesh (MASS_SMOOTH). 0 everywhere when no clump lies that close. ``weld``
    as `clumps`."""
    found = clumps(points, tris, rig, cap, weld)
    if found is None:
        return np.zeros(len(points))
    return _chain_follow(found, cap, root, tip)[found.weld]


def _outward(rig, point):
    """The direction away from ``rig``'s head at world ``point``: the gradient of its head distance."""
    steps = np.eye(3) * GRADIENT_STEP
    grad = rig.head_distance(point + steps) - rig.head_distance(point - steps)
    return grad / max(float(np.linalg.norm(grad)), 1e-9)


def plan(found, rig, cap, count):
    """(chains, follows): the bun chains (`hairrig.ChainPlan`, world space, kind "bun") of the ``count`` largest
    standing masses of ``found`` (`clumps`, `masses`) on ``rig`` for a hair whose cap lies ``cap`` off the head, and
    how much of each point follows each ((points, chains), `follow`). Each mass's chain starts on the cap under the
    middle (by area) of the hair that follows the mass (as `follow` has it without the root plane, seeded by the mass
    itself), runs out along the head's gradient there (`_outward`) as far as BUN_LENGTH of that hair reaches, and has
    two bones, the joint halfway. A mass whose chain would be shorter than `hairrig.MIN_CHAIN_LENGTH` gets none."""
    chains, follows = [], []
    for mine in masses(found)[:count]:
        spread = _spread(found, cap, mine)
        spread[mine] = 1.0
        members = np.flatnonzero(found.used & (spread > BUN_MEMBER))
        weight = found.area[members] * spread[members] + 1e-12
        centre = np.average(found.rest[members], axis=0, weights=weight)
        axis = _outward(rig, centre)
        base = centre - axis * (float(rig.head_distance(centre[None])[0]) - cap)
        along = (found.rest[members] - base) @ axis
        order = np.argsort(along, kind="stable")
        reach = min(int(np.searchsorted(np.cumsum(weight[order]) / weight.sum(), BUN_LENGTH)), len(order) - 1)
        length = float(along[order][reach])
        if length < hairrig.MIN_CHAIN_LENGTH:
            continue
        tip = base + length * axis
        followed = _chain_follow(found, cap, base, tip)[found.weld]
        chains.append(hairrig.ChainPlan("bun", np.vstack((base, base + 0.5 * length * axis)), tip,
                                        float(found.area[members].sum()), True, hairrig._angle(rig, base),
                                        np.flatnonzero(followed > 0.0), light=False, length=length))
        follows.append(followed)
    return chains, np.column_stack(follows) if follows else np.zeros((len(found.weld), 0))
