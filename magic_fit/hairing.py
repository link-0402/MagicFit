# SPDX-License-Identifier: GPL-3.0-or-later

"""Hair weights: picking an FFXIV hair skeleton for new hair, and giving the hair its weights.

FFXIV moves hair with bones the game swings with its hair physics. Every race's body has four of them,
j_kami_a and j_kami_b down the back of the head and j_kami_f_l / j_kami_f_r at the temples, and each
hairstyle can load a hair skeleton on top (chara/human/cXXXX/skeleton/hair/hNNNN), picked by the hair's EST
entry: about a hundred per race, with bones like j_ex_h0170_ke_a (a chain down the back), _ke_f (bangs) or
_side_a01_l. Every hair bone points along its local X axis, toward the hair it moves, and swings about its
head.

Hair Weights needs no weights and no armature:

- The race's head (a signed distance grid of the game's face model, see tools/make_hair_reference.py)
  tells how far each vertex hangs from the scalp. Hair on the scalp follows the head; hair farther out
  hangs from the hair bones: none of it closer than Hang Start, 63 % of it Hang Length farther out and
  95 % three times as far (1 - exp(-(distance - start) / length)), as the game's hair and well-made
  modded hair both do on average. With the hair's own skeleton (`hairrig`) its chains tell instead: each
  takes the hair from about its first joint down, the hair over the face and what stands off the cap, a light
  chain a third of the latter, and all of a strand that leaves the scalp (see `own_hanging`); a bun chain takes the
  bun or topknot standing around it whole (`hairbun`).
- The hanging part goes to a chain of hair bones (a chain runs from a bone hanging from the head down
  its children, and on past the last one along its axis), by a score of how close the vertex is to
  it, how far around the head from it, whether it falls on the side of the head the chain's hair
  goes to (front or back), how far below the chain's end it hangs (bangs chains reach less far) and
  whether it lies above the chain's start; the body's hair bones count for less. The score is fitted
  on which chains modded hair and the game's hair give their hanging hair: most modders split long
  hair at the ears, the back on the back chain, the front locks on j_kami_f_l/r. Each loose part (a
  strand or card) takes its vertices' choice as a whole when they mostly agree, so strands don't tear
  between chains.
- Along a chain, the bones share the hair by how far down it the vertex is, blending around each
  joint. When the hair is longer than the chain, the joints move part of the way (Chain Stretch)
  toward being spread evenly over its length, as modders weight long hair: the tips then swing with
  the whole chain instead of flailing from its last bone.
- What stays with the head is shared with the neck (j_kubi) below the head's pivot and the upper back
  (j_sebo_c) below the neck (Neck Weight). The game's Miqo'te hair has the cat ears: a hair that has
  them (a part standing out along an ear bone) gives them to the ear bones (Ears); hair that only
  covers the scalp there stays with the head.
- Hair lying on hair (cards over cards, strands over a scalp cap, a card folded over, the hair's other
  meshes) is held together: each vertex is held to where it lies on another layer, along its normal
  within Layer Range, and the weights are smoothed a little along the mesh (see `hold_layers`). Weighted
  each by its own distance from the scalp and chains, layers a few millimetres apart would swing apart
  and pass through each other, showing the inner layer's shading in spots.

The best skeleton for a hair is found by a score of how its chains fit the hair: how close the hanging
hair is to a chain and how far it hangs past one, how much of it each bone would move, how many bones
there are, how far down and how far behind the head they reach compared with the hair. Its weights were fitted on 1,870
vanilla hairs (to behave like the game's own weights and skeletons when the head tilts and turns) and
116 long modded hairs (to pick what modders picked for them); see docs/development.md.

Like `painting`, nothing here depends on the 3D view.
"""

import contextlib
import math
import os
from itertools import chain as flatten
from operator import itemgetter

import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import fitting, goals, straighten
from .goals import DEFAULT_MAX_GROUPS, smoothstep

REFERENCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hair_reference.npz")
RACE_NAMES = {
    "c0101": "Hyur Midlander male", "c0201": "Hyur Midlander female", "c0301": "Hyur Highlander male",
    "c0401": "Hyur Highlander female", "c0501": "Elezen male", "c0601": "Elezen female",
    "c0701": "Miqo'te male", "c0801": "Miqo'te female", "c0901": "Roegadyn male", "c1001": "Roegadyn female",
    "c1101": "Lalafell male", "c1201": "Lalafell female", "c1301": "Au Ra male", "c1401": "Au Ra female",
    "c1501": "Hrothgar male", "c1601": "Hrothgar female", "c1701": "Viera male", "c1801": "Viera female",
}
HEAD = "j_kao"
NECK = "j_kubi"
UPPER_BACK = "j_sebo_c"
# The body's own hair bones, in every race's skeleton.
BODY_HAIR = ("j_kami_a", "j_kami_b", "j_kami_f_l", "j_kami_f_r")
BACK_HAIR = frozenset(("j_kami_a", "j_kami_b"))
FRONT_HAIR = frozenset(("j_kami_f_l", "j_kami_f_r"))
# Miqo'te hair can have the cat ears, which follow the ear bones.
EARS = ("j_mimi_l", "j_mimi_r")
EAR_RACES = frozenset(("c0701", "c0801"))
EAR_REACH = 0.12
# A hair has an ear when at least EAR_AREA of it (m²) lies more than EAR_FOUND out along the ear bone and
# within EAR_FOUND_RADIUS of it: the game's ears have 52 cm² and more there, long modded hair without
# ears 22 cm² at most.
EAR_AREA = 0.0035
EAR_FOUND = 0.04
EAR_FOUND_RADIUS = 0.025
# The ear bone takes its ear from none at its head to all EAR_RISE out along it, within EAR_RADIUS of it
# and fading out over EAR_FADE beyond: close to how the game weights its ears, and never abruptly.
EAR_RISE = 0.04
EAR_RADIUS = 0.015
EAR_FADE = 0.03
# Hair bones point along their local X axis; a bone without children reaches this far for the score.
LEAF_REACH = 0.10
# Which chain takes a vertex's hanging part: chains share it by exp(-score), the score being the terms
# (see `chain_terms`) times CHAIN_WEIGHTS:
#   distance    metres from the chain (its last bone going on along its axis)
#   around      metres around the head from where the chain is at the vertex's height
#   side        how far around the head the vertex is from where the chain's hair goes (1 - cos: 0 on
#               that side, 2 opposite)
#   past        metres below the chain's lowest joint
#   past_bangs  the same, for a chain at the front middle (bangs)
#   above       metres above the chain's first joint
#   back_body   1 for j_kami_a/b when the hair skeleton has chains of its own
#   front_body  1 for j_kami_f_l/r
# Fitted on 558 modded and game hairs (tools/fit_hair_matching.py measure-chains and fit-chains), then
# made twice as sharp, and back_body half as big again (modders use a skeleton's own chains more than
# the game does): that moves hair most like theirs when each chain swings on its own.
CHAIN_TERMS = ("distance", "around", "side", "past", "past_bangs", "above", "back_body", "front_body")
CHAIN_WEIGHTS = np.array((56.102, 15.306, 1.4592, 19.051, 23.882, 115.35, 4.7798, 5.0543))
# Where a chain's hair goes: its mean direction around the head from its first joint down to this far
# below the head bone.
CHAIN_HOME_DEPTH = 0.3
# A loose part takes its vertices' choice of chain when that many of them (by area) agree...
PART_AGREEMENT = 0.7
# ...fully from this much more on.
PART_AGREEMENT_RANGE = 0.2
# Joints blend over at least this, and at least the distance to the next joint times JOINT_SPREAD.
JOINT_SPREAD = 1.0
# A chain's hair length: where this share of the hair assigned to it (by hanging weight) ends.
HAIR_LENGTH_SHARE = 0.98
# Bones placed at a Blender armature: they point along their own Y axis, like the game's; the length
# only matters for display.
BONE_LENGTH = 0.05
# Shares below this don't count.
SHARE_EPSILON = 1e-6
# Layers (hair lying on hair: cards over cards, strands over a scalp cap) within LAYER_RANGE of each other
# are held together as hard as LAYER_BIND times the area around a vertex, so they end up with the same
# weights (to within about 1 / (1 + 2 * LAYER_BIND)), and the weights are smoothed over LAYER_SMOOTH along
# the mesh (see `hold_layers`). Weights below LAYER_CUTOFF are dropped then, as Smooth does.
LAYER_RANGE = 0.01
LAYER_BIND = 50.0
LAYER_SMOOTH = 0.01
LAYER_CUTOFF = 0.002
# Looking for the layer a vertex lies on, a ray passes at most this many triangles of its own sheets, each
# by this much.
LAYER_HITS = 4
LAYER_STEP = 1e-5
# Holding layers together is solved by conjugate gradients: at most this many steps, until the square of what's
# left is this share of where it started (weights within about 1e-4; real hair takes 90 to 300 steps).
LAYER_SOLVE_ITERATIONS = 1000
LAYER_SOLVE_TOLERANCE = 1e-8
# The score looks at this many triangles of the hair at most (picked at random, by area).
SCORE_TRIANGLES = 8000

# The skeleton score, in two steps: every skeleton by SCORE_FEATURES (cheap), then the SHORTLIST best of
# them by FULL_FEATURES, which also pose the hair with each skeleton's weights. Both are standardised
# features (see `_features`) times weights, fitted with tools/fit_hair_matching.py (see docs/development.md):
# vanilla hairs by how their weights behave when the head tilts and turns, modded hairs by the skeleton
# their modder picked.
SCORE_FEATURES = (
    "cov_mse", "uncovered5", "uncovered10", "n_bones", "log_bones", "useless2", "useless5", "bone_to_hair",
    "bone_to_free", "misalign", "upstream", "entropy", "is_none", "overhang", "mean_assigned_dist",
    "kami_mass", "hair_len", "skel_reach", "chain_depth", "reach_gap", "depth_x_len", "back_depth", "n_paths",
    "back_gap", "back_gap_abs",
)
SCORE_WEIGHTS = np.array((
    -0.3937, 0.2063, -0.4393, -1.3956, -2.4834, 0.7654, -0.4443, -0.3137, -0.2967, 0.4409, -0.9289, 0.3361, -0.9155,
    0.2968, -1.969, 1.3601, 0.0, 0.5422, 0.2179, -0.3093, 0.8893, 0.3768, 2.0148, -0.3904, -0.0502,
))
SCORE_MEAN = np.array((
    0.0069773, 0.81193, 0.4735, 4.4062, 1.5754, 0.18203, 0.30902, 0.023249, 0.17231, 0.46946, 0.12391, 0.66855,
    0.010639, 0.024731, 0.103, 0.33375, 0.09979, 0.040594, 1.2505, 0.059196, 0.12575, 1.0065, 3.9885, 0.061372,
    0.096525,
))
SCORE_STD = np.array((
    0.0027232, 0.25366, 0.35234, 3.378, 0.43926, 0.24414, 0.29111, 0.019003, 0.036534, 0.39722, 0.21057, 0.27911,
    0.1026, 0.034419, 0.049028, 0.28314, 0.13698, 0.093992, 0.59939, 0.16478, 0.20091, 0.77803, 2.5249, 0.11,
    0.080928,
))
FULL_FEATURES = SCORE_FEATURES[:15] + ("stretch", "lag") + SCORE_FEATURES[15:]
FULL_WEIGHTS = np.array((
    -0.6387, 0.4963, 0.0082, -0.6173, -1.7582, 0.4567, -0.3754, -0.1456, -0.2252, -0.013, -0.5573, 0.3106, -0.4823,
    0.1048, -1.2028, -2.7551, 0.4153, 0.5394, 0.0, 0.0918, 0.4742, -0.0524, 0.8251, 0.059, 1.1502, -0.4203, -0.1655,
))
FULL_MEAN = np.array((
    0.0069773, 0.81193, 0.4735, 4.4062, 1.5754, 0.18203, 0.30902, 0.023249, 0.17231, 0.46946, 0.12391, 0.66855,
    0.010639, 0.024731, 0.103, 0.023648, 0.014284, 0.33375, 0.09979, 0.040594, 1.2505, 0.059196, 0.12575, 1.0065,
    3.9885, 0.061372, 0.096525,
))
FULL_STD = np.array((
    0.0027232, 0.25366, 0.35234, 3.378, 0.43926, 0.24414, 0.29111, 0.019003, 0.036534, 0.39722, 0.21057, 0.27911,
    0.1026, 0.034419, 0.049028, 0.013451, 0.012238, 0.28314, 0.13698, 0.093992, 0.59939, 0.16478, 0.20091, 0.77803,
    2.5249, 0.11, 0.080928,
))
SHORTLIST = 10
# The poses the full score tilts and turns the head in (axis, degrees): the neck takes a third of each,
# the head the rest, and the hair bones lag behind, back part of the way (POSE_LAG) toward how they hung.
POSES = (((1.0, 0.0, 0.0), 30.0), ((1.0, 0.0, 0.0), -30.0), ((0.0, 1.0, 0.0), 30.0), ((0.0, 1.0, 0.0), -30.0),
         ((0.0, 0.0, 1.0), 45.0))
POSE_LAG = 0.6
# The neck weight of the hair the full score compares with, rigid on the head and neck.
POSE_NECK_WEIGHT = 0.5
# Hair of which less than this share (by area) hangs has nothing for hair bones to swing: no skeleton
# fits it better than none.
MIN_HANGING = 0.01
# The score's own hanging share, fixed: the one it was fitted with.
SCORE_HANG_START = 0.025
SCORE_HANG_LENGTH = 0.08
# The Joint Blend of the weights the full score poses, fixed: the one it was fitted with.
SCORE_JOINT_BLEND = 0.10
# Handicap of all four body hair bones in the score's distances when a hair skeleton has chains.
SCORE_BODY_HAIR_HANDICAP = 0.08
# The scalp (see `HeadField.scalp`): where the head's scalp share is at least SCALP_HALF, tuned on the
# Miqo'te, Au Ra and Viera women and the real test hair. A point's share is blended from its SCALP_NEIGHBOURS
# nearest head points.
SCALP_HALF = 0.65
SCALP_NEIGHBOURS = 4
# Nothing lower than the scalp goes is scalp: a point more than SCALP_BELOW (metres) below the lowest head point
# with a share of at least SCALP_HALF in its direction (bins of SCALP_BIN degrees around the head's vertical
# axis through j_kao) has a scalp share of 0.
SCALP_BELOW = 0.01
SCALP_BIN = 15.0
# Hair over the scalp stands off it when it lies STAND_MARGIN farther out than the hair's cap depth (see
# `cap_depth`), blending in over STAND_BLEND.
STAND_MARGIN = 0.03
STAND_BLEND = 0.01
# With the hair's own skeleton, a chain takes hair from none to all of it over RAMP_SHARE of its first bone's
# length, centred on its first joint; a light chain (`hairrig.Lock`) takes at most LIGHT_SHARE of what stands
# off the cap. Its weights count hair as over the scalp from none at a scalp share SCALP_BLEND below SCALP_HALF
# to all of it at SCALP_HALF, where the hair rig holds it (`hairrig`).
RAMP_SHARE = 0.5
LIGHT_SHARE = 1.0 / 3.0
SCALP_BLEND = 0.2
# Below a chain's first joint the chain takes all of a loose part whose hair it takes there leaves the scalp,
# however close to the head it lies (bangs hanging 1-2.5 cm in front of the temple): none when FREE_START of that
# hair's area lies off the scalp (weighted by how far off, `own_hanging`), all from FREE_START + FREE_BLEND. Of a
# whole loose part, a cap lying on the head has 0-4 %, bang strands and ponytail cards 40-100 % (the user's
# c0201h0127, 2026-11-21). Only hair within FREE_REACH of the chain (metres), fading out over FREE_FADE: that hair's
# bangs and ponytail lie within 1.7 and 3.8 cm of their chains, while short hair with few chains has cap strands
# 7-19 cm from the nearest one (c0801h0001, h0052, h0194).
FREE_START = 0.10
FREE_BLEND = 0.15
FREE_REACH = 0.04
FREE_FADE = 0.02
# A hair with less than CAP_MIN_AREA (m²) over the scalp has no cap of its own: its cap depth is CAP_FALLBACK.
CAP_FALLBACK = 0.01
CAP_MIN_AREA = 0.001
# Head points are looked up this many hair points at a time.
HEAD_CHUNK = 2048


class HairError(Exception):
    """Why hair weights can't be worked out; the message is meant for the user."""


# -----------------------------------------------------------------------------
# Reference data

class Bone:
    """A bone of a race's skeleton: ``name``, ``parent`` (name or None), ``rest`` (4x4, Blender model
    space: rotation and position of the game's bind pose, Z up), ``head`` and ``x`` (its unit X axis,
    along which a hair bone points)."""

    __slots__ = ("name", "parent", "rest", "head", "x")

    def __init__(self, name, parent, rest):
        self.name = name
        self.parent = parent
        self.rest = np.asarray(rest, dtype=np.float64)
        self.head = self.rest[:3, 3].copy()
        x = self.rest[:3, 0]
        self.x = x / max(np.linalg.norm(x), 1e-12)


class HeadField:
    """The signed distance to a race's head (metres, negative inside): from a grid of 1 cm cells near the
    head, and from points spread over its surface beyond the grid's reach (12.7 cm). ``scalp_share`` gives
    each of those points its scalp share (0..1): the share of the game's hairstyles that hold hair there on
    the head, 0 on the front of the face (see tools/make_scalp_map.py); all 0 without a scalp map. `scalp` and
    `scalp_gap` look the scalp up for any point. ``axis`` ((x, y), the head bone's) is the head's vertical axis
    the scalp's lowest reach is measured around (SCALP_BELOW); None: the middle of the head points."""

    def __init__(self, origin, step, grid, surface, scalp=None, axis=None):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.step = float(step)
        self.grid = np.asarray(grid, dtype=np.float32) / 1000.0
        self.reach = float(self.grid.max()) - 0.002
        self.surface = np.asarray(surface, dtype=np.float64)
        self.scalp_share = (np.zeros(len(self.surface)) if scalp is None
                            else np.asarray(scalp, dtype=np.float64))
        self.axis = self.surface[:, :2].mean(0) if axis is None else np.asarray(axis, dtype=np.float64)[:2]
        # The lowest scalp point in each direction around the axis; -inf where none is (no limit).
        self.scalp_floor = np.full(int(round(360.0 / SCALP_BIN)), -np.inf)
        on = self.scalp_share >= SCALP_HALF
        if on.any():
            lowest = np.full(len(self.scalp_floor), np.inf)
            np.minimum.at(lowest, self._bins(self.surface[on]), self.surface[on, 2])
            self.scalp_floor = np.where(np.isfinite(lowest), lowest, -np.inf)
        self._tree = None

    def _bins(self, points):
        """The SCALP_BIN bin of each of ``points`` around the head's vertical axis (from straight behind, all
        round)."""
        angle = np.degrees(np.arctan2(points[:, 0] - self.axis[0], points[:, 1] - self.axis[1])) % 360.0
        return np.minimum((angle / SCALP_BIN).astype(np.int64), len(self.scalp_floor) - 1)

    @staticmethod
    def _nearest(points, targets, count):
        """The ``count`` nearest of ``targets`` to each of ``points`` ((n, count) indices, nearest first) and how
        far they are."""
        # Squared distances are |p|² + |t|² - 2 p·t, around the targets' middle so the terms stay small. |p|² is
        # the same for all of a point's targets, so the nearest are picked by |t|² - 2 p·t (one matrix product
        # per chunk, of the points with a 1 appended), one argmin after another (much faster than argpartition
        # for a few), and |p|² is added to the picked ones only.
        middle = targets.mean(0)
        targets = targets - middle
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3) - middle
        count = min(count, len(targets))
        product = np.vstack((-2.0 * targets.T, (targets * targets).sum(1)[None]))
        index = np.zeros((len(points), count), dtype=np.int64)
        distance = np.zeros((len(points), count))
        for start in range(0, len(points), HEAD_CHUNK):
            chunk = points[start:start + HEAD_CHUNK]
            partial = np.hstack((chunk, np.ones((len(chunk), 1)))) @ product
            rows = np.arange(len(chunk))
            squares = np.zeros((len(chunk), count))
            for k in range(count):
                nearest = np.argmin(partial, axis=1)
                index[start + rows, k] = nearest
                squares[:, k] = partial[rows, nearest]
                partial[rows, nearest] = np.inf
            squares += (chunk * chunk).sum(1)[:, None]
            distance[start:start + HEAD_CHUNK] = np.sqrt(np.maximum(squares, 0.0))
        return index, distance

    def scalp(self, points):
        """The scalp share at ``points``: the inverse-distance mean of their SCALP_NEIGHBOURS nearest head
        points' shares; 0 more than SCALP_BELOW below the lowest scalp point in their direction."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        index, distance = self._nearest(points, self.surface, SCALP_NEIGHBOURS)
        weight = 1.0 / np.maximum(distance, 1e-4)
        share = (self.scalp_share[index] * weight).sum(1) / weight.sum(1)
        return np.where(points[:, 2] < self.scalp_floor[self._bins(points)] - SCALP_BELOW, 0.0, share)

    def scalp_gap(self, points, cap=0.0):
        """How far ``points`` are from the scalp beyond the hair's cap depth ``cap``: the straight distance to
        the nearest head point with a scalp share of at least SCALP_HALF, less ``cap``, and never below 0
        (infinite without a scalp)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        on = self.surface[self.scalp_share >= SCALP_HALF]
        if not len(on):
            return np.full(len(points), np.inf)
        _index, distance = self._nearest(points, on, 1)
        return np.maximum(distance[:, 0] - cap, 0.0)

    def distance(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        shape = np.array(self.grid.shape)
        f = (points - self.origin) / self.step
        i0 = np.floor(f).astype(np.int64)
        t = f - i0
        inside = np.all((i0 >= 0) & (i0 < shape - 1), axis=1)
        result = np.full(len(points), np.inf)
        i0 = i0[inside]
        t = t[inside]
        acc = np.zeros(len(i0))
        for dx in (0, 1):
            wx = t[:, 0] if dx else 1.0 - t[:, 0]
            for dy in (0, 1):
                wy = t[:, 1] if dy else 1.0 - t[:, 1]
                for dz in (0, 1):
                    wz = t[:, 2] if dz else 1.0 - t[:, 2]
                    acc += wx * wy * wz * self.grid[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        result[inside] = acc
        far = ~(result < self.reach)
        if far.any():
            if self._tree is None:
                self._tree = _kd_tree(self.surface)
            nearest = np.array([self._tree.find(Vector(p))[2] for p in points[far]])
            result[far] = np.maximum(nearest, self.reach)
        return result


class Reference:
    """FFXIV's hair skeletons, the bones hair hangs from and the heads of every race (hair_reference.npz)."""

    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls(REFERENCE_FILE)
        return cls._instance

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            d = {key: data[key] for key in data.files}
        self.races = tuple(str(r) for r in d["races"])
        names = [str(n) for n in d["bone_names"]]
        self._base = {}
        for race, bone, parent, rest in zip(d["base_race"], d["base_bone"], d["base_parent"], d["base_rest"]):
            self._base.setdefault(self.races[race], []).append(
                Bone(names[bone], names[parent] if parent >= 0 else None, rest))
        self._skeletons = {}
        for race, number, start, count in zip(d["skel_race"], d["skel_id"], d["skel_start"], d["skel_count"]):
            bones = [Bone(names[d["sb_bone"][i]], names[d["sb_parent"][i]], d["sb_rest"][i])
                     for i in range(start, start + count)]
            self._skeletons[(self.races[race], int(number))] = bones
        self._est = {}
        for race, hair_set, skeleton in zip(d["est_race"], d["est_set"], d["est_skel"]):
            self._est.setdefault((self.races[race], int(skeleton)), []).append(int(hair_set))
        self._heads = {}
        step = float(d["sdf_step"])
        for index, race in enumerate(self.races):
            shape = tuple(int(s) for s in d["sdf_shape"][index])
            start = int(d["sdf_offset"][index])
            grid = d["sdf_data"][start:start + int(np.prod(shape))].reshape(shape)
            scalp = d["head_scalp"][index] if "head_scalp" in d else None
            head = next((bone for bone in self._base.get(race, ()) if bone.name == HEAD), None)
            self._heads[race] = HeadField(d["sdf_origin"][index], step, grid, d["head_points"][index], scalp,
                                          None if head is None else head.head[:2])

    def skeletons(self, race):
        """The hair skeleton numbers the game has for ``race``, ascending."""
        return sorted(number for r, number in self._skeletons if r == race)

    def has_skeleton(self, race, number):
        return (race, number) in self._skeletons

    def vanilla_hairs(self, race, number):
        """The game's hairstyles (hair set numbers) of ``race`` whose EST entry is ``number``."""
        return sorted(self._est.get((race, number), ()))

    def head(self, race):
        return self._heads[race]

    def body_bones(self, race):
        return list(self._base[race])

    def rig(self, race, number):
        """The bones hair of ``race`` can use with hair skeleton ``number`` (0: none, only the body's)."""
        bones = self.body_bones(race)
        have = {bone.name for bone in bones}
        skeleton = []
        for bone in self._skeletons.get((race, number), ()):
            if bone.name not in have:
                bones.append(bone)
                have.add(bone.name)
                skeleton.append(bone.name)
        return HairRig(race, number, bones, self.head(race), skeleton)


def race_items():
    """Enum items of the races (code, name, description)."""
    return [(code, name, "Hair for {:s}s ({:s})".format(name, code)) for code, name in RACE_NAMES.items()]


def skeleton_label(number):
    return "h{:04d}".format(number) if number > 0 else "None"


# -----------------------------------------------------------------------------
# Rig

class HairRig:
    """The bones a hair can hang from, for one race and hair skeleton, in Blender model space (moved by
    ``offset`` when the hair's armature has its head elsewhere). ``skeleton`` names the bones of the hair
    skeleton (the others are the body's). A ``custom`` rig's skeleton is the hair's own (`hairrig`): a chain
    for every lock that hangs, so the body's hair bones take none of it. Its ``cap_depth`` is the hair's
    (`cap_depth`, kept when its chains were built; None when that isn't known), ``light`` holds the first
    bone names of its light chains (`hairrig.Lock`) and ``buns`` its bun chains (`hairbun`) by their first bones'
    names: (the chain's bone names, root to tip; where its last bone ends, (3,), model space)."""

    def __init__(self, race, number, bones, head, skeleton, offset=None, custom=False, cap_depth=None,
                 light=frozenset(), buns=None):
        self.race = race
        self.number = number
        self.bones = bones
        self.by_name = {bone.name: bone for bone in bones}
        self.head_field = head
        self.skeleton = list(skeleton)
        self.offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)
        self.custom = custom
        self.cap_depth = cap_depth
        self.light = frozenset(light)
        self.buns = {name: (tuple(bones), np.asarray(tip, dtype=np.float64))
                     for name, (bones, tip) in (buns or {}).items()}

    def moved(self, offset):
        return HairRig(self.race, self.number, self.bones, self.head_field, self.skeleton, offset, self.custom,
                       self.cap_depth, self.light, self.buns)

    def hair_bones(self):
        """The bones hair hangs from: the body's j_kami_* (unless the rig is ``custom``) and the hair
        skeleton's, in rig order."""
        own = set(self.skeleton)
        body = () if self.custom else BODY_HAIR
        return [bone for bone in self.bones if bone.name in body or bone.name in own]

    def skeleton_bones(self):
        own = set(self.skeleton)
        return [bone for bone in self.bones if bone.name in own]

    def head_distance(self, points):
        return self.head_field.distance(np.asarray(points, dtype=np.float64) - self.offset)

    def scalp(self, points):
        """The scalp share at world space ``points`` (see `HeadField.scalp`)."""
        return self.head_field.scalp(self.model(points))

    def scalp_gap(self, points, cap=0.0):
        """How far world space ``points`` are from the scalp beyond the hair's cap depth ``cap`` (see
        `HeadField.scalp_gap`)."""
        return self.head_field.scalp_gap(self.model(points), cap)

    def head_height(self, name=HEAD):
        return float(self.by_name[name].head[2] + self.offset[2])

    def model(self, points):
        """World space ``points`` in the rig's model space."""
        return np.asarray(points, dtype=np.float64) - self.offset


# -----------------------------------------------------------------------------
# Geometry helpers

def vertex_areas(co, tris):
    if not len(tris):
        return np.zeros(len(co))
    a = np.linalg.norm(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]), axis=1) / 6.0
    areas = np.zeros(len(co))
    for k in range(3):
        np.add.at(areas, tris[:, k], a)
    return areas


def components(count, edges):
    """Connected component of each of ``count`` nodes joined by ``edges`` ((m, 2)), numbered from 0."""
    return fitting._connected(count, np.asarray(edges, dtype=np.int64).reshape(-1, 2))[0]


def hanging_share(distance, start, length):
    """The share of hair ``distance`` from the scalp that hangs from the hair bones."""
    return 1.0 - np.exp(-np.maximum(0.0, np.asarray(distance, dtype=np.float64) - start) / max(length, 1e-6))


def cap_depth(points, tris, rig, share=None):
    """How far the hair's cap lies off the head: the area-weighted median head distance (none inside) of its
    vertices over the scalp (scalp share at least SCALP_HALF), or CAP_FALLBACK when less than CAP_MIN_AREA of
    it lies there. ``share`` is the points' scalp share (`HairRig.scalp`) when already known."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    distance = rig.head_distance(points)
    area = vertex_areas(points, np.asarray(tris, dtype=np.int64).reshape(-1, 3))
    share = rig.scalp(points) if share is None else np.asarray(share, dtype=np.float64)
    over = (share >= SCALP_HALF) & np.isfinite(distance)
    if area[over].sum() < CAP_MIN_AREA:
        return CAP_FALLBACK
    depth = np.maximum(distance[over], 0.0)
    order = np.argsort(depth)
    cumulative = np.cumsum(area[over][order]) / area[over].sum()
    return float(depth[order][min(np.searchsorted(cumulative, 0.5), len(order) - 1)])


def neck_split(points, rig, neck_weight):
    """Shares of what stays with the body: (head, neck, upper back), by height between the neck's pivot
    (0) and the head's (1): the neck takes ``neck_weight`` from a quarter of the way up on down, the
    upper back takes it over from a quarter below the neck's pivot."""
    head = rig.head_height(HEAD)
    neck = rig.head_height(NECK)
    h = (np.asarray(points)[:, 2] - neck) / max(head - neck, 1e-6)
    below_head = 1.0 - smoothstep((h - 0.25) / 0.75)
    back = smoothstep((-h - 0.25) / 0.75)
    neck_share = neck_weight * below_head * (1.0 - back)
    back_share = neck_weight * back
    return 1.0 - neck_share - back_share, neck_share, back_share


# -----------------------------------------------------------------------------
# Chains

class Chain:
    """Bones from one hanging from the body down to a bone without children: ``bones`` (Bone), their
    ``heads`` and ``axes`` ((k, 3)), the length of each segment (``seg``, k - 1) and the distance down
    the chain of each joint (``joints``, k, from 0)."""

    def __init__(self, bones):
        self.bones = bones
        self.heads = np.array([bone.head for bone in bones])
        self.axes = np.array([bone.x for bone in bones])
        self.seg = np.array([max(float(np.dot(self.heads[k + 1] - self.heads[k], self.axes[k])), 1e-4)
                             for k in range(len(bones) - 1)])
        self.joints = np.concatenate([[0.0], np.cumsum(self.seg)])
        self.root = bones[0].name

    def project(self, points):
        """Distance of ``points`` to the chain (its last bone going on along its axis) and how far down
        the chain their closest point is."""
        best, down, _along = self._closest(points)
        return best, down

    def along(self, points):
        """How far down the chain ``points`` are, as `project` measures it, but signed above its first
        joint: a point closest to the first bone and before its head is that far up the bone's axis
        (negative)."""
        return self._closest(points)[2]

    def _closest(self, points):
        best = np.full(len(points), np.inf)
        down = np.zeros(len(points))
        along = np.zeros(len(points))
        count = len(self.bones)
        for k in range(count):
            v = points - self.heads[k]
            raw = v @ self.axes[k]
            t = np.clip(raw, 0.0, self.seg[k] if k < count - 1 else np.inf)
            d = np.linalg.norm(v - t[:, None] * self.axes[k][None], axis=1)
            closer = d < best
            best[closer] = d[closer]
            down[closer] = self.joints[k] + t[closer]
            along[closer] = np.where(raw < 0.0, raw, t)[closer] if k == 0 else down[closer]
        return best, down, along


def chains_of(bones):
    """Chains through ``bones`` (Bone): one per bone without children, from its topmost ancestor among
    ``bones``."""
    names = {bone.name for bone in bones}
    children = {bone.name: [c for c in bones if c.parent == bone.name] for bone in bones}
    result = []

    def walk(bone, path):
        path = path + [bone]
        if not children[bone.name]:
            result.append(Chain(path))
        for child in children[bone.name]:
            walk(child, path)

    for bone in bones:
        if bone.parent not in names:
            walk(bone, [])
    return result


def segment_shares(down, joints, widths):
    """Shares of a chain's bones ((n, k)) at ``down`` along it: the joints (all but the first) blend
    over ``widths``, a smoothstep centred on each."""
    n = len(down)
    k = len(joints)
    below = np.ones((n, k))
    for j in range(1, k):
        width = max(widths[j], 1e-4)
        below[:, j] = smoothstep((down - joints[j] + 0.5 * width) / width)
    below = np.minimum.accumulate(below, axis=1)
    return below - np.concatenate([below[:, 1:], np.zeros((n, 1))], axis=1)


def chain_at(chain, heights):
    """Points of ``chain`` at ``heights``: on its bones between their joints, below the last joint on
    along the last bone's axis (if it points down), and at the first joint otherwise."""
    heads = chain.heads
    heights = np.asarray(heights, dtype=np.float64)
    result = np.repeat(heads[:1], len(heights), axis=0)
    done = np.zeros(len(heights), dtype=bool)
    for k in range(len(heads) - 1):
        a, b = heads[k], heads[k + 1]
        low, high = min(a[2], b[2]), max(a[2], b[2])
        if high - low <= 1e-6:
            continue
        on = ~done & (heights >= low) & (heights <= high)
        if on.any():
            t = (heights[on] - a[2]) / (b[2] - a[2])
            result[on] = a + t[:, None] * (b - a)
            done |= on
    below = ~done & (heights < heads[:, 2].min())
    if below.any():
        last, axis = heads[-1], chain.axes[-1]
        result[below] = last + ((heights[below] - last[2]) / axis[2])[:, None] * axis if axis[2] < -0.3 else last
    return result


def _around(offset_a, offset_b):
    """Angles (radians) around the head between horizontal offsets from its axis ((n, 2) each)."""
    d = np.abs(np.arctan2(offset_a[:, 0], offset_a[:, 1]) - np.arctan2(offset_b[:, 0], offset_b[:, 1]))
    return np.minimum(d, 2.0 * np.pi - d)


def chain_terms(model, rig, chains):
    """The terms of each chain's score (CHAIN_TERMS) for ``model`` in the rig's model space:
    (n, len(chains), len(CHAIN_TERMS))."""
    head = rig.by_name[HEAD].head
    axis = np.array((0.0, head[1]))
    offset = model[:, :2] - axis
    radius = np.linalg.norm(offset, axis=1)
    toward = offset / np.maximum(radius, 1e-6)[:, None]
    own = any(chain.root not in BODY_HAIR for chain in chains)
    terms = np.zeros((len(model), len(chains), len(CHAIN_TERMS)))
    for c, chain in enumerate(chains):
        distance, _down = chain.project(model)
        at = chain_at(chain, model[:, 2])[:, :2] - axis
        around = _around(offset, at) * np.minimum(radius, np.linalg.norm(at, axis=1))
        path = chain_at(chain, np.linspace(chain.heads[:, 2].max(), head[2] - CHAIN_HOME_DEPTH, 12))[:, :2] - axis
        home = (path / np.maximum(np.linalg.norm(path, axis=1), 1e-6)[:, None]).mean(0)
        strength = float(np.linalg.norm(home))
        home = home / strength if strength > 1e-3 else np.array((0.0, 1.0))
        side = (1.0 - toward @ home) * np.clip(radius / 0.05, 0.0, 1.0) * min(strength, 1.0)
        # Bangs: a chain starting at the front middle that stays near it (side-swept bangs can hang long).
        bangs = abs(chain.heads[0, 0]) < 0.02 and abs(path[:, 0].mean()) < 0.05 and home[1] < -0.5
        past = np.maximum(0.0, chain.heads[:, 2].min() - model[:, 2])
        above = np.maximum(0.0, model[:, 2] - chain.heads[:, 2].max())
        terms[:, c, 0] = distance
        terms[:, c, 1] = around
        terms[:, c, 2] = side
        terms[:, c, 3] = past
        terms[:, c, 4] = past if bangs else 0.0
        terms[:, c, 5] = above
        terms[:, c, 6] = float(own and chain.root in BACK_HAIR)
        terms[:, c, 7] = float(chain.root in FRONT_HAIR)
    return terms


def chain_shares(model, rig, chains):
    """How much of each vertex's hanging part each chain takes ((n, len(chains)), rows adding up to 1),
    for ``model`` in the rig's model space (see CHAIN_WEIGHTS)."""
    score = chain_terms(model, rig, chains) @ CHAIN_WEIGHTS
    share = np.exp(-(score - score.min(1, keepdims=True)))
    return share / share.sum(1, keepdims=True)


def own_hanging(points, tris, rig, chains, part=None, share=None):
    """How much of hair ``points`` (world space, rest pose) with triangles ``tris`` hangs from each of
    the ``chains`` of the hair's own skeleton (``rig`` custom): (n, len(chains)). ``part`` numbers each point's
    loose part (from 0); without it each point is a part of its own. ``share`` is `chain_shares` of the points
    when already known.

    A chain takes the hair down it (`Chain.along`) from none half a ramp above its first joint to all of it
    half a ramp below, the ramp being RAMP_SHARE of its first bone's length: hair above a chain stays with
    the head, wherever its bones are. Of that, it takes the hair over the face and of the hair over the scalp
    what stands off the cap, from STAND_MARGIN beyond the hair's cap depth on (`HairRig.cap_depth`, measured
    from these points when not known), blending in over STAND_BLEND; a light chain takes only LIGHT_SHARE of
    that. Hair is over the scalp by its scalp share (`HairRig.scalp`): none of it SCALP_BLEND below
    SCALP_HALF, all of it from SCALP_HALF on, so all the hair `hairrig` holds counts as over the scalp. Hair
    lying on the cap over the scalp stays with the head, except below the first joint: there the chain takes
    all of a loose part whose hair it takes there (the part's points it has the most of, below its first joint)
    leaves the scalp (FREE_START, FREE_BLEND), within FREE_REACH of it (fading out over FREE_FADE). So the user's
    bones decide where strands start to hang, and a cap lying on the head under a chain raised onto it stays,
    joined to other hanging hair or not."""
    model = rig.model(points)
    scalp_share = rig.scalp(points)
    cap = rig.cap_depth if rig.cap_depth is not None else cap_depth(points, tris, rig, share=scalp_share)
    scalp = smoothstep((scalp_share - SCALP_HALF + SCALP_BLEND) / SCALP_BLEND)
    stand = smoothstep((rig.head_distance(points) - cap - STAND_MARGIN) / STAND_BLEND)
    area = vertex_areas(points, np.asarray(tris, dtype=np.int64).reshape(-1, 3))
    part = np.arange(len(points)) if part is None else np.asarray(part)
    parts = int(part.max()) + 1 if len(part) else 0
    nearest = (chain_shares(model, rig, chains) if share is None else share).argmax(1)
    hang = np.zeros((len(points), len(chains)))
    for i, chain in enumerate(chains):
        distance, _down, along = chain._closest(model)
        width = RAMP_SHARE * (float(chain.seg[0]) if len(chain.seg) else BONE_LENGTH)
        ramp = smoothstep((along + 0.5 * width) / width)
        light = LIGHT_SHARE if chain.root in rig.light else 1.0
        taken = (nearest == i) & (along > 0.0)
        total = np.bincount(part[taken], area[taken], minlength=parts)
        off = np.bincount(part[taken], (area * (1.0 - scalp))[taken], minlength=parts) / np.maximum(total, 1e-12)
        free = smoothstep((off - FREE_START) / FREE_BLEND)[part] * (1.0 - smoothstep((distance - FREE_REACH) / FREE_FADE))
        hang[:, i] = ramp * np.maximum((1.0 - scalp) + scalp * stand * light, free * ramp)
    return hang


# -----------------------------------------------------------------------------
# Weights

def ear_shares(points, tris, rig):
    """{ear bone: share of each vertex} of the cat ears the hair ``points`` (rig model space) with
    triangles ``tris`` has: nothing for other races, or for an ear the hair doesn't have."""
    result = {}
    if rig.race not in EAR_RACES:
        return result
    area = vertex_areas(points, np.asarray(tris, dtype=np.int64).reshape(-1, 3))
    for name in EARS:
        bone = rig.by_name.get(name)
        if bone is None:
            continue
        v = points - bone.head
        t = v @ bone.x
        d = np.linalg.norm(v - np.clip(t, 0.0, EAR_REACH)[:, None] * bone.x[None], axis=1)
        if area[(t > EAR_FOUND) & (t < EAR_REACH) & (d < EAR_FOUND_RADIUS)].sum() < EAR_AREA:
            continue
        result[name] = smoothstep(t / EAR_RISE) * (1.0 - smoothstep((d - EAR_RADIUS) / EAR_FADE))
    return result


def hair_weights(points, tris, rig, *, hang_start=0.025, hang_length=0.07, neck_weight=0.3,
                 chain_stretch=0.5, joint_blend=0.30, ears=True, layer_range=LAYER_RANGE, fixed=None, weld=None):
    """Bone weights of hair ``points`` (world space, rest pose, (n, 3)) with triangles ``tris``: (bone
    names, (n, len(names)) weights adding up to 1 per vertex).

    How much of the hair hangs comes from ``hang_start`` and ``hang_length``, or with the hair's own
    skeleton (a ``custom`` rig) from its chains (see `own_hanging`). Its bun chains (``rig.buns``) are left out of
    that; last, the hair that follows each (`hairbun.follow`) moves with it, shared along its bones, and the rest of
    every vertex's weights make up the difference. That hair is found among ``points`` only (not ``fixed``): a bun
    split over several meshes is weighted whole only when they are weighted together. Layers within ``layer_range``
    of each
    other are held together (see `hold_layers`), also to ``fixed``: (points, triangles, weights in the
    columns of the names) of the hair's other parts, weighted before, which keep their weights. ``weld``
    (vertex -> welded group) joins vertices sharing a position into loose parts; by default they are found
    here."""
    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    model = rig.model(points)
    count = len(points)
    names = [bone.name for bone in rig.bones]
    column = {name: i for i, name in enumerate(names)}
    weights = np.zeros((count, len(names)))

    hair = rig.hair_bones()
    # Bun chains take their hair last, by their own rule (`hairbun`), each along its own bones: the other chains (a
    # branch off a bun's bone too, as its own kind says) are weighted without them.
    buns = [(Chain([rig.by_name[name] for name in bones]), tip) for bones, tip in rig.buns.values()
            if all(name in rig.by_name for name in bones)]
    own = {tuple(bone.name for bone in chain.bones) for chain, _tip in buns}
    chains = [chain for chain in chains_of(hair) if tuple(bone.name for bone in chain.bones) not in own]
    if chains:
        down = np.zeros((count, len(chains)))
        for i, chain in enumerate(chains):
            down[:, i] = chain.project(model)[1]
        share = chain_shares(model, rig, chains)
        if weld is None:
            weld, weld_count = fitting.weld_groups(points, fitting.WELD_DISTANCE)
        else:
            weld_count = int(weld.max()) + 1 if len(weld) else 0
        part = None
        if len(tris):
            wt = weld[tris]
            part = components(weld_count, np.vstack([wt[:, [0, 1]], wt[:, [1, 2]]]))[weld]
        # How much of each vertex hangs from each chain: the same for every chain, unless the hair has its own.
        if rig.custom:
            hang = own_hanging(points, tris, rig, chains, part, share)
            hanging = (share * hang).sum(1)
        else:
            hanging = hanging_share(rig.head_distance(points), hang_start, hang_length)
            hang = None
        # Loose parts take their vertices' choice as a whole when they mostly agree.
        if part is not None:
            parts = int(part.max()) + 1
            mass = vertex_areas(points, tris) * np.maximum(hanging, 1e-3)
            pooled = np.zeros((parts, len(chains)))
            np.add.at(pooled, part, share * mass[:, None])
            pooled /= np.maximum(pooled.sum(1, keepdims=True), 1e-12)
            agree = smoothstep((pooled.max(1) - PART_AGREEMENT) / PART_AGREEMENT_RANGE)[part]
            share = (1.0 - agree)[:, None] * share + agree[:, None] * pooled[part]
        if hang is not None:
            hanging = (share * hang).sum(1)
        nearest = share.argmax(1)
        for i, chain in enumerate(chains):
            joints = chain.joints.copy()
            widths = np.full(len(chain.bones), joint_blend)
            if len(chain.bones) > 1:
                mine = nearest == i
                w = hanging[mine]
                length = chain.joints[-1]
                if mine.sum() > 10 and w.sum() > 1e-6:
                    order = np.argsort(down[mine, i])
                    cumulative = np.cumsum(w[order]) / w.sum()
                    length = down[mine, i][order][min(np.searchsorted(cumulative, HAIR_LENGTH_SHARE), len(order) - 1)]
                even = length * np.arange(len(chain.bones)) / len(chain.bones)
                joints = chain.joints + chain_stretch * (np.maximum(chain.joints, even) - chain.joints)
                spacing = np.diff(joints)
                if rig.custom:
                    # The hair's own bones are short (bangs: about 7 cm): a joint blends over at most the
                    # shorter bone next to it, so no vertex takes more than two bones of one chain.
                    widths[1:] = np.minimum(joint_blend, np.minimum(spacing, np.append(spacing[1:], np.inf)))
                else:
                    widths[1:] = np.maximum(joint_blend, JOINT_SPREAD * spacing)
            shares = segment_shares(down[:, i], joints, widths)
            hangs = hanging if hang is None else hang[:, i]
            for k, bone in enumerate(chain.bones):
                weights[:, column[bone.name]] += hangs * share[:, i] * shares[:, k]
    if ears:
        for name, ear in ear_shares(model, tris, rig).items():
            weights *= (1.0 - ear)[:, None]
            weights[:, column[name]] += ear
    head, neck, back = neck_split(points, rig, neck_weight)
    rest = np.clip(1.0 - weights.sum(1), 0.0, 1.0)
    weights[:, column[HEAD]] += rest * head
    weights[:, column[NECK]] += rest * neck
    weights[:, column[UPPER_BACK]] += rest * back
    if layer_range > 0.0:
        weights = hold_layers(points, tris, weights, layer_range, fixed=fixed)
    if buns:
        # hairbun imports this module.
        from . import hairbun
        cap = rig.cap_depth if rig.cap_depth is not None else cap_depth(points, tris, rig)
        if weld is None:
            weld = fitting.weld_groups(points, fitting.WELD_DISTANCE)[0]
        found = hairbun.clumps(points, tris, rig, cap, weld)
        for chain, tip in buns if found is not None else ():
            # The hair that follows the chain moves with it whole, shared along its bones as on any chain of the
            # hair's own: a joint blends over at most the shorter bone next to it.
            follow = hairbun._chain_follow(found, cap, chain.heads[0] + rig.offset, tip + rig.offset)[found.weld]
            spacing = np.diff(chain.joints)
            widths = np.full(len(chain.bones), joint_blend)
            widths[1:] = np.minimum(joint_blend, np.minimum(spacing, np.append(spacing[1:], np.inf)))
            shares = segment_shares(chain.project(model)[1], chain.joints, widths)
            weights *= (1.0 - follow)[:, None]
            for k, bone in enumerate(chain.bones):
                weights[:, column[bone.name]] += follow * shares[:, k]
    return names, weights


# -----------------------------------------------------------------------------
# Layers

def unique_triangles(tris):
    """``tris`` without repeats (any order of the same corners), without those missing a corner, in their
    order: double-sided hair has a copy of each triangle facing the other way, on the same vertices."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
    if not len(tris):
        return tris
    return tris[np.sort(np.unique(np.sort(tris, axis=1), axis=0, return_index=True)[1])]


def vertex_normals(points, tris):
    """Each point's normal, whichever way round its triangles face ((n, 3); zero without triangles): the
    direction its triangles' normals (weighted by area) lie closest to."""
    a, b, c = (points[tris[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    outer = np.einsum("ij,ik->ijk", normal, normal) / np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None, None]
    total = np.zeros((len(points), 3, 3))
    for k in range(3):
        np.add.at(total, tris[:, k], outer)
    values, vectors = np.linalg.eigh(total)
    result = vectors[:, :, 2]
    result[values[:, 2] <= 1e-20] = 0.0
    return result


def layer_links(points, tris, reach):
    """The layers each of ``points`` (welded) lies on, with triangles ``tris`` (`unique_triangles`): the
    first triangle hit going from it along its normal, each way, within ``reach``, that isn't of a sheet
    it lies on (see `fitting.mesh_sheets`; a card, or a layer of a folded one). Returns (points, the hit
    triangles' corners (k, 3), barycentric coordinates there (k, 3), distances)."""
    empty = (np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3)), np.zeros(0))
    if not len(tris) or reach <= 0.0:
        return empty
    sheet, sheets = fitting.mesh_sheets(points, tris)
    lying_on = set((tris.T.reshape(-1) * sheets + np.tile(sheet, 3)).tolist())
    sheet = sheet.tolist()
    normals = vertex_normals(points, tris)
    tree = BVHTree.FromPolygons(points.tolist(), tris.tolist(), all_triangles=True)
    cast = tree.ray_cast
    found, hits, locations, distances = [], [], [], []
    for node, (point, normal) in enumerate(zip(points.tolist(), normals.tolist())):
        if normal == [0.0, 0.0, 0.0]:
            continue
        for sign in (1.0, -1.0):
            ray = (sign * normal[0], sign * normal[1], sign * normal[2])
            # From just off the point, not to hit its own triangles there, then past the point's own sheets
            # (where a card curves or ends at the point).
            origin = (point[0] + LAYER_STEP * ray[0], point[1] + LAYER_STEP * ray[1], point[2] + LAYER_STEP * ray[2])
            travelled = LAYER_STEP
            for _ in range(LAYER_HITS):
                hit, _normal, index, distance = cast(origin, ray, reach - travelled)
                if hit is None:
                    break
                travelled += distance
                if node * sheets + sheet[index] not in lying_on:
                    found.append(node)
                    hits.append(index)
                    locations.append(hit)
                    distances.append(travelled)
                    break
                travelled += LAYER_STEP
                if travelled >= reach:
                    break
                origin = (hit[0] + LAYER_STEP * ray[0], hit[1] + LAYER_STEP * ray[1], hit[2] + LAYER_STEP * ray[2])
    if not found:
        return empty
    found = np.array(found, dtype=np.int64)
    corners = tris[np.array(hits, dtype=np.int64)]
    bary = fitting._barycentric(np.array(locations), *(points[corners[:, k]] for k in range(3)))
    bary = np.clip(bary, 0.0, None)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1e-12)
    return found, corners, bary, np.array(distances)


def hold_layers(points, tris, weights, layer_range, *, fixed=None):
    """``weights`` ((n, k), rows adding up to 1) of hair ``points`` with triangles ``tris``, its layers
    held together: each vertex is held to the layers it lies on (`layer_links`) within ``layer_range``
    (letting go a little farther, as Smooth's links do) as hard as `LAYER_BIND` times the area around
    it, and the weights are smoothed along the mesh over about `LAYER_SMOOTH`, so that they change
    gradually where one layer stops lying on another. Layers lying on each other end up with about the
    same weights, so they move together and don't pass through each other as the bones swing; elsewhere
    the weights change little.

    ``fixed`` (points, triangles, weights) are the hair's other parts: layers lying on them take their
    weights, and they keep theirs. Weights below `LAYER_CUTOFF` are dropped."""
    from . import smoothing
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    count = len(points)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    known = np.zeros(count, dtype=bool)
    if fixed is not None and len(fixed[0]):
        fixed_points, fixed_tris, fixed_weights = fixed
        points = np.concatenate((points, np.asarray(fixed_points, dtype=np.float64)))
        tris = np.concatenate((tris, np.asarray(fixed_tris, dtype=np.int64).reshape(-1, 3) + count))
        weights = np.concatenate((weights, np.asarray(fixed_weights, dtype=np.float64)))
        known = np.concatenate((known, np.ones(len(fixed_points), dtype=bool)))
    weld, nodes = fitting.weld_groups(points, fitting.WELD_DISTANCE)
    rest = np.zeros((nodes, 3))
    rest[weld] = points
    t = unique_triangles(weld[tris])
    # Each welded vertex's weights: those it's fixed at (a vertex of another part where a mesh was split),
    # else the mean of its vertices'.
    fixed_node = np.zeros(nodes, dtype=bool)
    fixed_node[weld[known]] = True
    use = known == fixed_node[weld]
    values = np.zeros((nodes, weights.shape[1]))
    np.add.at(values, weld[use], weights[use])
    values /= np.maximum(np.bincount(weld[use], minlength=nodes), 1)[:, None]
    if not len(t) or fixed_node.all():
        return values[weld[:count]]

    area = vertex_areas(rest, t)
    mass = np.maximum(area, smoothing.MIN_MASS * (float(np.median(area[area > 0.0])) if (area > 0.0).any() else 1e-6))
    found, corners, bary, distance = layer_links(rest, t, layer_range * (1.0 + smoothing.FADE))
    hold = LAYER_BIND * mass[found] * smoothing._fade(distance, layer_range)
    # The weights x minimise the sum of: mass * (x - values)^2 at each welded vertex; hold * (x at a vertex -
    # x where it lies on another layer, by the barycentric coordinates there)^2 for each link (holding it to
    # that point, not to each corner: that would even out the whole triangle, spreading weights as far as
    # the triangles are wide); and the smoothing, LAYER_SMOOTH^2 * the cotangent weight * (x at one end of
    # an edge - x at the other)^2. Each term's matrix entries:
    ends = np.column_stack((found, corners))
    factor = np.column_stack((np.ones(len(found)), -bary))
    rows = [np.arange(nodes), np.repeat(ends, 4, axis=1).reshape(-1)]
    columns = [np.arange(nodes), np.tile(ends, (1, 4)).reshape(-1)]
    entries = [mass, (hold[:, None, None] * factor[:, :, None] * factor[:, None, :]).reshape(-1)]
    edges, conductance = straighten.cotangent_weights(rest, t)
    if len(conductance):
        mean = float(conductance.mean())
        conductance = LAYER_SMOOTH * LAYER_SMOOTH * np.clip(
            conductance, smoothing.MIN_CONDUCTANCE * mean, smoothing.MAX_CONDUCTANCE * mean)
        a, b = edges[:, 0], edges[:, 1]
        rows += [a, b, a, b]
        columns += [a, b, b, a]
        entries += [conductance, conductance, -conductance, -conductance]
    rows, columns, entries = np.concatenate(rows), np.concatenate(columns), np.concatenate(entries)

    # Solved for the welded vertices that aren't fixed (the fixed ones' terms move to the right-hand side),
    # and only for the bones the hair has weights for (the rig has the whole body's).
    used = np.flatnonzero(values.any(axis=0))
    free = np.flatnonzero(~fixed_node)
    local = np.full(nodes, -1, dtype=np.int64)
    local[free] = np.arange(len(free))
    mine = local[rows] >= 0
    rhs = mass[free, None] * values[np.ix_(free, used)]
    border = mine & (local[columns] < 0)
    np.add.at(rhs, local[rows[border]], -entries[border, None] * values[np.ix_(columns[border], used)])
    inside = mine & ~border
    values[np.ix_(free, used)] = _solve(len(free), local[rows[inside]], local[columns[inside]], entries[inside],
                                        rhs, values[np.ix_(free, used)])

    values = np.maximum(values[weld[:count]], 0.0)
    largest = values.argmax(1)
    values[values < LAYER_CUTOFF] = 0.0
    values[np.arange(count), largest] = np.maximum(values[np.arange(count), largest], LAYER_CUTOFF)
    return values / values.sum(1, keepdims=True)


def _solve(size, rows, columns, entries, rhs, guess):
    """Solve A x = ``rhs`` for each of its columns, A being the symmetric positive definite ``size`` square
    matrix with ``entries`` at ``rows``, ``columns`` (repeats adding up), by conjugate gradients from
    ``guess``, multiplying by A with SciPy where it's there. (A sparse LU fills in badly once layers link
    the mesh across: 30 s on a hair of 90,000 vertices, where this takes 2 s.)"""
    from . import smoothing
    diagonal = np.bincount(rows[rows == columns], entries[rows == columns], minlength=size)
    solver = smoothing._direct_solver()
    if solver is not None:
        matrix = solver[0].csr_matrix((entries, (rows, columns)), shape=(size, size))

        def multiply(x):
            return matrix @ x
    else:
        # The repeats added up first, as SciPy's matrix does: the links and edges give each entry about three
        # times (1.2 million for 436,000 on a hair of 37,000 vertices), multiplied at every iteration.
        cells, at = np.unique(rows * size + columns, return_inverse=True)
        entries = np.bincount(at.reshape(-1), entries)
        rows, columns = cells // size, cells % size

        def multiply(x):
            product = np.empty_like(x)
            for column in range(x.shape[1]):
                product[:, column] = np.bincount(rows, entries * x[columns, column], minlength=size)
            return product

    return straighten._conjugate_gradient(multiply, rhs, guess, 1.0 / diagonal, LAYER_SOLVE_ITERATIONS,
                                          LAYER_SOLVE_TOLERANCE)


# -----------------------------------------------------------------------------
# Picking a skeleton

def _sample(points, tris, count, seed=0):
    """At most ``count`` triangles of the hair, picked at random by area, and their vertices."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if len(tris) > count:
        area = np.linalg.norm(np.cross(points[tris[:, 1]] - points[tris[:, 0]],
                                       points[tris[:, 2]] - points[tris[:, 0]]), axis=1)
        total = area.sum()
        rng = np.random.default_rng(seed)
        p = area / total if total > 0 else None
        tris = tris[rng.choice(len(tris), count, replace=False, p=p)]
    used = np.zeros(len(points), dtype=bool)
    used[tris.ravel()] = True
    remap = np.cumsum(used) - 1
    return points[used], remap[tris]


def _segments(bones, reach):
    """(head, axis, length) of each bone: to its farthest child along its axis, else ``reach``."""
    result = []
    for bone in bones:
        length = max([float(np.dot(c.head - bone.head, bone.x)) for c in bones if c.parent == bone.name],
                     default=0.0)
        result.append((bone.head, bone.x, length if length > 1e-4 else reach))
    return result


def _kd_tree(points):
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(Vector(point), index)
    tree.balance()
    return tree


def _rotation(axis, angle):
    x, y, z = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array(((c + x * x * t, x * y * t - z * s, x * z * t + y * s),
                     (y * x * t + z * s, c + y * y * t, y * z * t - x * s),
                     (z * x * t - y * s, z * y * t + x * s, c + z * z * t)))


def _part_way(rotation, keep):
    """``keep`` of the turn ``rotation`` makes (about the same axis)."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rotation) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.eye(3)
    axis = np.array((rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]))
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # half a turn: any axis the rotation keeps
        w, v = np.linalg.eigh(rotation + rotation.T)
        axis = v[:, np.argmax(w)]
        norm = 1.0
    return _rotation(axis / norm, angle * keep)


def pose(rig, axis, degrees):
    """Bone matrices ({name: 4x4}, rig model space) with the head tilted or turned by ``degrees`` about
    ``axis``: the neck turns a third of it, the head the rest, and the hair bones lag (POSE_LAG)."""
    hair = {bone.name for bone in rig.hair_bones()}
    turns = {}
    matrices = {}
    angle = math.radians(degrees)
    for bone in rig.bones:
        parent = bone.parent if bone.parent in matrices else None
        parent_turn = turns[parent] if parent else np.eye(3)
        parent_matrix = matrices[parent] if parent else np.eye(4)
        if bone.name == NECK:
            turn = parent_turn @ _rotation(axis, angle / 3.0)
        elif bone.name == HEAD:
            turn = parent_turn @ _rotation(axis, angle * 2.0 / 3.0)
        elif bone.name in hair:
            turn = _part_way(parent_turn, 1.0 - POSE_LAG)
        else:
            turn = parent_turn
        pivot = parent_matrix[:3, :3] @ bone.head + parent_matrix[:3, 3]
        matrix = np.eye(4)
        matrix[:3, :3] = turn
        matrix[:3, 3] = pivot - turn @ bone.head
        turns[bone.name] = turn
        matrices[bone.name] = matrix
    return matrices


def skin(points, names, weights, matrices):
    """``points`` deformed by bone ``weights`` (columns ``names``) with bone ``matrices``."""
    result = np.zeros_like(points)
    for column, name in enumerate(names):
        w = weights[:, column]
        if name not in matrices or not w.any():
            continue
        m = matrices[name]
        result += w[:, None] * (points @ m[:3, :3].T + m[:3, 3])
    return result


class _Hair:
    """What the score needs of a hair, measured once for every skeleton."""

    def __init__(self, points, tris, reference, race, offset):
        points = np.asarray(points, dtype=np.float64) - offset
        self.points, self.tris = _sample(points, tris, SCORE_TRIANGLES)
        self.area = vertex_areas(self.points, self.tris)
        head = reference.head(race)
        self.hanging = hanging_share(head.distance(self.points), SCORE_HANG_START, SCORE_HANG_LENGTH)
        self.tree = _kd_tree(self.points) if len(self.points) else None
        free = self.points[self.hanging > 0.5]
        self.free_tree = _kd_tree(free) if len(free) else None
        base = {bone.name: bone for bone in reference.body_bones(race)}
        self.head_z = base[HEAD].head[2]
        self.head_y = base[HEAD].head[1]
        below = self.head_z - self.points[:, 2]
        hanging = self.hanging > 0.5
        self.hair_length = float(np.percentile(below[hanging], 95)) if hanging.sum() > 10 else 0.0
        # How far behind the head the hanging hair reaches (95 % of it by area).
        mass = self.area * self.hanging
        behind = self.points[:, 1] - self.head_y
        order = np.argsort(behind)
        cumulative = np.cumsum(mass[order]) / max(mass.sum(), 1e-12)
        self.hair_back = 0.0
        if len(order):
            self.hair_back = float(behind[order][min(np.searchsorted(cumulative, 0.95), len(order) - 1)])
        self.reference = reference
        self.race = race
        self._rigid = None
        edges = np.vstack([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        self.edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.lengths = np.linalg.norm(self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]], axis=1)

    def rigid(self):
        """The hair posed in POSES with only the head and neck: what hanging hair lags behind."""
        if self._rigid is None:
            rig = self.reference.rig(self.race, 0)
            head, neck, back = neck_split(self.points, rig, POSE_NECK_WEIGHT)
            weights = np.stack([head, neck, back], axis=1)
            names = [HEAD, NECK, UPPER_BACK]
            self._rigid = [skin(self.points, names, weights, pose(rig, axis, degrees)) for axis, degrees in POSES]
        return self._rigid


def _deformation(hair, rig):
    """(stretch, lag) of the hair with ``rig``'s hair weights in POSES: how much its edges stretch, and
    how far its hanging part lags behind the head."""
    # As fitted: on a sample of the hair's triangles, whose layers don't hold together.
    names, weights = hair_weights(hair.points, hair.tris, rig, joint_blend=SCORE_JOINT_BLEND, layer_range=0.0)
    mass = hair.area * hair.hanging
    total = max(mass.sum(), 1e-12)
    stretch = []
    lag = []
    for (axis, degrees), rigid in zip(POSES, hair.rigid()):
        posed = skin(hair.points, names, weights, pose(rig, axis, degrees))
        lengths = np.linalg.norm(posed[hair.edges[:, 0]] - posed[hair.edges[:, 1]], axis=1)
        stretch.append(np.mean(np.abs(lengths - hair.lengths) / np.maximum(hair.lengths, 1e-6))
                       if len(lengths) else 0.0)
        lag.append((mass * np.linalg.norm(posed - rigid, axis=1)).sum() / total)
    return float(np.mean(stretch)), float(np.mean(lag))


def _features(hair, rig):
    """The score's features (SCORE_FEATURES) of ``rig``'s skeleton for ``hair``."""
    bones = rig.hair_bones()
    count = len(hair.points)
    f = {}
    wA = hair.area * hair.hanging
    total = max(wA.sum(), 1e-12)
    body = np.array([bone.name in BODY_HAIR for bone in bones])
    own = np.flatnonzero(~body)
    segments = _segments(bones, LEAF_REACH)
    dist = np.zeros((count, len(bones)))
    for i, (head, axis, length) in enumerate(segments):
        v = hair.points - head
        t = np.clip(v @ axis, 0.0, length)
        dist[:, i] = np.linalg.norm(v - t[:, None] * axis[None], axis=1)
    if len(own):
        dist = dist + SCORE_BODY_HAIR_HANDICAP * body[None, :]
    closest = dist.min(1)
    nearest = dist.argmin(1)
    f["cov_mse"] = (wA * np.minimum(closest, 0.1) ** 2).sum() / total
    f["uncovered5"] = (wA * (closest > 0.05)).sum() / total
    f["uncovered10"] = (wA * (closest > 0.10)).sum() / total
    f["n_bones"] = len(own)
    f["log_bones"] = math.log1p(len(own))
    f["is_none"] = float(not len(own))
    f["mean_assigned_dist"] = (wA * closest).sum() / total
    soft = np.exp(-((dist - closest[:, None]) / 0.05) ** 2)
    soft /= soft.sum(1, keepdims=True)
    mass = (wA[:, None] * soft).sum(0) / total
    f["kami_mass"] = float(mass[body].sum()) if body.any() else 0.0
    if len(own):
        moved = mass[own]
        f["useless2"] = float((moved < 0.02).mean())
        f["useless5"] = float((moved < 0.05).mean())
        p = moved / max(moved.sum(), 1e-12)
        f["entropy"] = (float(-(p * np.log(np.maximum(p, 1e-12))).sum() / max(math.log(len(own)), 1e-9))
                        if len(own) > 1 else 0.0)
        near_hair, near_free = [], []
        for i in own:
            head, axis, length = segments[i]
            samples = head[None] + np.linspace(0.0, length, 6)[:, None] * axis[None]
            near_hair.append(np.mean([min(hair.tree.find(Vector(s))[2], 0.2) for s in samples])
                             if hair.tree is not None else 0.2)
            near_free.append(np.mean([min(hair.free_tree.find(Vector(s))[2], 0.2) for s in samples])
                             if hair.free_tree is not None else 0.2)
        f["bone_to_hair"] = float(np.mean(near_hair))
        f["bone_to_free"] = float(np.mean(near_free))
    else:
        f["useless2"] = f["useless5"] = f["entropy"] = f["bone_to_hair"] = f["bone_to_free"] = 0.0
    misaligned = upstream = overhang = 0.0
    for i, bone in enumerate(bones):
        mine = nearest == i
        if not mine.any():
            continue
        head, axis, length = segments[i]
        v = hair.points[mine] - head
        dn = np.linalg.norm(v, axis=1)
        t = v @ axis
        w = wA[mine]
        misaligned += (w * (1.0 - t / np.maximum(dn, 1e-9))).sum()
        upstream += (w * (t < -0.02)).sum()
        if not any(other.parent == bone.name for other in bones):
            overhang += (w * np.maximum(0.0, t - length)).sum()
    f["misalign"] = misaligned / total
    f["upstream"] = upstream / total
    f["overhang"] = overhang / total
    # How far down the hair skeleton reaches, and its chains, against the hair's length.
    skeleton = [bone for bone in bones if bone.name not in BODY_HAIR]
    if skeleton:
        reach = max(hair.head_z - (bone.head[2] + min(0.0, LEAF_REACH * bone.x[2])) for bone in skeleton)
        chains = chains_of(skeleton)
        depth = max(len(chain.bones) for chain in chains)
        back = max([len(chain.bones) for chain in chains if chain.heads[:, 1].mean() > hair.head_y] or [0])
        paths = len(chains)
    else:
        reach = depth = back = paths = 0
    f["hair_len"] = hair.hair_length
    f["skel_reach"] = reach
    f["chain_depth"] = depth
    f["reach_gap"] = hair.hair_length - reach
    f["depth_x_len"] = hair.hair_length * depth
    f["back_depth"] = back
    f["n_paths"] = paths
    # How much farther behind the head the hair reaches than the skeleton's bones: long chains far back
    # (h0170's) suit full hair, closer ones (h0160's) slimmer hair.
    ends = [p for (head, axis, length) in _segments(skeleton, LEAF_REACH) for p in (head, head + axis * length)]
    f["back_gap"] = hair.hair_back - max(p[1] - hair.head_y for p in ends) if ends else 0.0
    f["back_gap_abs"] = abs(f["back_gap"])
    return np.array([f[name] for name in SCORE_FEATURES], dtype=np.float64)


def hanging_fraction(points, tris, race, *, offset=None, hang_start=0.025, hang_length=0.07, reference=None):
    """The share of the hair (by area) that hangs from the hair bones with these settings."""
    reference = reference or Reference.get()
    offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    area = vertex_areas(points, np.asarray(tris, dtype=np.int64).reshape(-1, 3))
    if area.sum() <= 0.0:
        return 0.0
    hanging = hanging_share(reference.head(race).distance(points - offset), hang_start, hang_length)
    return float((area * hanging).sum() / area.sum())


def rank_skeletons(points, tris, race, *, offset=None, hang_start=0.025, hang_length=0.07, reference=None):
    """Every hair skeleton of ``race`` (and 0 for none) scored for hair ``points``/``tris`` (world space,
    rest pose): a list of (number, score), best first. Hair that hardly hangs (MIN_HANGING, with
    ``hang_start`` and ``hang_length``) gets none first: nothing of it would swing."""
    reference = reference or Reference.get()
    offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        raise HairError("The hair has no vertices")
    hair = _Hair(points, tris, reference, race, offset)
    scored = []
    for number in [0] + reference.skeletons(race):
        rig = reference.rig(race, number)
        features = _features(hair, rig)
        scored.append((float(((features - SCORE_MEAN) / SCORE_STD) @ SCORE_WEIGHTS), number, rig, features))
    scored.sort(key=lambda item: -item[0])
    shortlist = []
    for _score, number, rig, features in scored[:SHORTLIST]:
        full = np.concatenate([features[:15], _deformation(hair, rig), features[15:]])
        shortlist.append((number, float(((full - FULL_MEAN) / FULL_STD) @ FULL_WEIGHTS)))
    shortlist.sort(key=lambda item: -item[1])
    result = shortlist + [(number, score) for score, number, _rig, _features_ in scored[SHORTLIST:]]
    fraction = hanging_fraction(points, tris, race, offset=offset, hang_start=hang_start,
                                hang_length=hang_length, reference=reference)
    if fraction < MIN_HANGING:
        result.sort(key=lambda item: item[0] != 0)
    return result


# -----------------------------------------------------------------------------
# Armature

def weighted_armature(obj):
    """The armature deforming ``obj`` (see `straighten.deforming_armature`), or None. While Customize+ is
    on, that's the armature whose hidden rig deforms it: bones go on the armature, not on the rig."""
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        return None
    from .cplus import rig as cplus_rig
    armature = modifier.object
    return armature.parent if cplus_rig.is_rig(armature) and armature.parent is not None else armature


def armature_offset(armature_object, rig):
    """How far the armature's head bone is from the race's (world space), or zeros."""
    if armature_object is None:
        return np.zeros(3)
    bone = armature_object.data.bones.get(HEAD)
    if bone is None:
        return np.zeros(3)
    head = np.array(armature_object.matrix_world @ bone.head_local, dtype=np.float64)
    return head - rig.by_name[HEAD].head


def needed_bones(rig, names):
    """``names`` and every ancestor of them in ``rig``, parents first."""
    wanted = []
    seen = set()

    def add(name):
        if name in seen or name not in rig.by_name:
            return
        parent = rig.by_name[name].parent
        if parent is not None:
            add(parent)
        seen.add(name)
        wanted.append(name)

    for name in names:
        add(name)
    return wanted


@contextlib.contextmanager
def editing_bones(context, armature_object):
    """Edit Mode on ``armature_object`` for a ``with`` block, which gets its edit bones. Afterwards the
    armature is in Object Mode (its bones as edited) and the active object and its mode are as they were (a
    mesh in Weight Paint stays in it); a Customize+ rig of the armature is made again with the new bones.
    Raises (RuntimeError) when the armature isn't in the view layer."""
    import bpy
    previous_active = context.view_layer.objects.active
    previous_mode = previous_active.mode if previous_active is not None else 'OBJECT'
    hidden = None
    try:
        if previous_active is not None and previous_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        hidden = armature_object.hide_get()
        armature_object.hide_set(False)
        # This raises when the armature isn't in the view layer (its collection is excluded).
        context.view_layer.objects.active = armature_object
        bpy.ops.object.mode_set(mode='EDIT')
        yield armature_object.data.edit_bones
    finally:
        if armature_object.mode == 'EDIT':
            bpy.ops.object.mode_set(mode='OBJECT')
        if hidden is not None:
            armature_object.hide_set(hidden)
        context.view_layer.objects.active = previous_active
        if previous_active is not None and previous_mode != 'OBJECT' and previous_active.type == 'MESH':
            try:
                bpy.ops.object.mode_set(mode=previous_mode)
            except RuntimeError:
                pass
    # A Customize+ rig is a copy of its armature: while it's on, it's made again with the new bones.
    from .cplus import rig as cplus_rig
    if cplus_rig.is_on(armature_object):
        cplus_rig.connect(armature_object, cplus_rig.ensure(context, armature_object))


def ensure_bones(context, armature_object, rig, names):
    """Add the bones ``names`` (and their ancestors) of ``rig`` that ``armature_object`` lacks, in the
    game's rest pose (moved by the rig's offset). Returns the names added."""
    existing = set(armature_object.data.bones.keys())
    missing = [name for name in needed_bones(rig, names) if name not in existing]
    if not missing:
        return []
    to_armature = np.array(armature_object.matrix_world.inverted_safe(), dtype=np.float64)
    with editing_bones(context, armature_object) as edit_bones:
        for name in missing:
            bone = rig.by_name[name]
            rest = bone.rest.copy()
            rest[:3, 3] += rig.offset
            local = to_armature @ rest
            # Rest bones hold no scale.
            rotation = local[:3, :3]
            rotation = rotation / np.maximum(np.linalg.norm(rotation, axis=0), 1e-12)[None, :]
            local[:3, :3] = rotation
            edit = edit_bones.new(name)
            edit.head = (0.0, 0.0, 0.0)
            edit.tail = (0.0, getattr(rig, "bone_length", BONE_LENGTH), 0.0)
            edit.matrix = Matrix(local.tolist())
            edit.use_deform = True
            if bone.parent is not None and bone.parent in edit_bones:
                edit.parent = edit_bones[bone.parent]
    return missing


def new_armature(context, name, collection):
    """An empty armature object at the world origin, in ``collection``."""
    import bpy
    data = bpy.data.armatures.new(name)
    armature_object = bpy.data.objects.new(name, data)
    collection.objects.link(armature_object)
    return armature_object


def add_armature_modifier(obj, armature_object):
    modifier = obj.modifiers.new(name="Armature", type='ARMATURE')
    modifier.object = armature_object
    modifier.use_vertex_groups = True
    return modifier


# -----------------------------------------------------------------------------
# Stroke

class HairStroke(goals.GoalStroke):
    """Blends a mesh's weights toward its hair weights, dab by dab.

    ``rest_co`` and ``tris`` are the mesh in the rest pose (world space) and ``rig`` the `HairRig` of the
    hair's race and skeleton, moved to its armature. The hair weights are ``weights`` (bone names, a row per
    vertex) when they were worked out already (for several meshes at once), else they're worked out here,
    held to the ``fixed`` parts (see `hair_weights`). See `goals.GoalStroke` for how the weights change
    (``replace``: the hair weights replace all the old ones, as the Hair Weights button does).
    """

    def __init__(self, obj, rest_co, tris, rig, *, weights=None, fixed=None, hang_start=0.025, hang_length=0.07,
                 neck_weight=0.3, chain_stretch=0.5, joint_blend=0.30, ears=True, layer_range=LAYER_RANGE,
                 max_groups=DEFAULT_MAX_GROUPS, group_mode='ALL', replace=False):
        super().__init__(obj, rest_co, max_groups=max_groups, group_mode=group_mode, replace=replace)
        self.rig = rig
        if weights is None:
            tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
            welded_tris = self.weld[tris] if len(tris) else tris
            names, weights = hair_weights(
                self.rest, welded_tris, rig, hang_start=hang_start, hang_length=hang_length,
                neck_weight=neck_weight, chain_stretch=chain_stretch, joint_blend=joint_blend, ears=ears,
                layer_range=layer_range, fixed=fixed, weld=np.arange(self.weld_count),
            )
        else:
            # One goal per welded vertex: the mean of its vertices' (alike but for rounding).
            names, per_vertex = weights
            weights = np.zeros((self.weld_count, len(names)))
            np.add.at(weights, self.weld, per_vertex)
            weights /= np.maximum(np.bincount(self.weld, minlength=self.weld_count), 1)[:, None]
        self.goal_names = names
        self.goal_weights = weights
        self.hair_names = {bone.name for bone in rig.bones}
        self.column_group = [self.name_to_group.get(name, -1) for name in names]

    def _goal(self, vert, group, param, shares):
        row = self.goal_weights[group]
        result = {}
        for column in np.flatnonzero(row > SHARE_EPSILON).tolist():
            key = self.column_group[column]
            if key < 0:
                key = self._key(self.goal_names[column])
                if key is None:
                    continue
            elif key in self.locked:
                continue
            result[key] = result.get(key, 0.0) + float(row[column])
        total = sum(result.values())
        if total <= 1e-12:
            return None
        return [(1.0, {key: share / total for key, share in result.items()})]

    def _goal_arrays(self, groups, params):
        # `_goal` for all of ``groups`` at once.
        rows = self.goal_weights[groups]
        rows = np.where(rows > SHARE_EPSILON, rows, 0.0)
        width = len(self.groups)
        names, targets = [], []
        for column, name in enumerate(self.goal_names):
            key = self.column_group[column]
            if key < 0:
                key = self._key(name)
                if isinstance(key, str):
                    names.append(key)
                    key = width + len(names) - 1
            elif key in self.locked:
                key = None
            targets.append(-1 if key is None else key)
        goal = np.zeros((len(groups), width + len(names)))
        for column, key in enumerate(targets):
            if key >= 0:
                goal[:, key] += rows[:, column]
        total = goal.sum(axis=1)
        aimed = total > 1e-12
        goal = np.divide(goal, total[:, None], out=np.zeros_like(goal), where=aimed[:, None])
        return goal, names

    def _group_created(self, group, name):
        if name in self.goal_names:
            self.column_group[self.goal_names.index(name)] = group

    def _group_forgotten(self, group, name):
        self.column_group = [-1 if index == group else index for index in self.column_group]


# -----------------------------------------------------------------------------
# Setting up

def weight_params(settings):
    """`hair_weights` keyword arguments from the settings (`Scene.magic_fit`)."""
    return dict(
        hang_start=settings.hair_hang_start,
        hang_length=settings.hair_hang_length,
        neck_weight=settings.hair_neck_weight,
        chain_stretch=settings.hair_chain_stretch,
        joint_blend=settings.hair_joint_blend,
        ears=settings.hair_ears,
        layer_range=settings.hair_layer_range,
    )


def stroke_params(settings):
    """`HairStroke` keyword arguments from the brush settings (`Scene.magic_fit`)."""
    return dict(weight_params(settings), max_groups=settings.hair_max_groups, group_mode=settings.group_mode)


def hair_parts(context, targets, armature, race):
    """The hair's other parts: meshes that aren't ``targets`` but were given hair weights for ``race``
    before (with a game hair skeleton or the hair's own, see `same_skeleton`), deformed by ``armature`` or,
    when the targets have none yet, sharing a collection with them."""
    data = {target.data.as_pointer() for target in targets}
    collections = {collection for target in targets for collection in target.users_collection}
    result = []
    for obj in context.scene.objects:
        if obj.type != 'MESH' or obj.data.as_pointer() in data:
            continue
        state = getattr(obj, "magic_fit_hair", None)
        if state is None or state.race != race or state.skeleton < 0:
            continue
        own = weighted_armature(obj)
        if own is None:
            continue
        if armature is not None and own != armature:
            continue
        if armature is None and not collections.intersection(obj.users_collection):
            continue
        result.append(obj)
    return result


def other_race_parts(context, targets, armature, race):
    """Meshes other than ``targets`` given Hair Weights with ``armature``'s own skeleton (`hairrig`) for a
    race other than ``race``: building the armature's chains for ``race`` takes their bones away."""
    data = {target.data.as_pointer() for target in targets}
    result = []
    for obj in context.scene.objects:
        if obj.type != 'MESH' or obj.data.as_pointer() in data:
            continue
        state = getattr(obj, "magic_fit_hair", None)
        if state is None or not state.custom or state.skeleton < 0 or not state.race or state.race == race:
            continue
        if weighted_armature(obj) == armature:
            result.append(obj)
    return result


def same_skeleton(part, number, custom):
    """Whether the hair's other ``part`` (`hair_parts`) was weighted with the hair skeleton ``number``, or
    with the hair's own skeleton when ``custom``: parts with their own skeleton all share the armature's
    chains, and none of them shares a game hair skeleton (not even none, 0)."""
    state = part.magic_fit_hair
    if custom or state.custom:
        return bool(custom and state.custom)
    return state.skeleton == number


def deform_weights(obj):
    """The vertex group weights of ``obj``'s mesh, read through bmesh's deform layer (Python reads them far faster
    there than from ``MeshVertex.groups``): (how many groups each vertex is in, then their group indices and their
    weights, vertex after vertex)."""
    count = len(obj.data.vertices)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        layer = bm.verts.layers.deform.active
        if layer is None:
            return np.zeros(count, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
        # Python reads each vertex's groups fastest as two lists, its group indices and its weights.
        deform = list(map(itemgetter(layer), bm.verts))
        groups = [vert.keys() for vert in deform]
        values = [vert.values() for vert in deform]
    finally:
        bm.free()
    sizes = np.fromiter(map(len, groups), dtype=np.int64, count=count)
    total = int(sizes.sum())
    return (sizes, np.fromiter(flatten.from_iterable(groups), dtype=np.int64, count=total),
            np.fromiter(flatten.from_iterable(values), dtype=np.float64, count=total))


def bone_weights(obj, names):
    """The weights of ``obj``'s vertices on the bones ``names`` ((n, len(names)), each row adding up to 1),
    and which vertices have any."""
    count = len(obj.data.vertices)
    sizes, groups, values = deform_weights(obj)
    # Each vertex group's column; groups of other bones go to a column past the bones, dropped at the end.
    column = np.full(max(len(obj.vertex_groups), int(groups.max(initial=-1)) + 1), len(names), dtype=np.int64)
    for group in obj.vertex_groups:
        if group.name in names:
            column[group.index] = names.index(group.name)
    cells = np.repeat(np.arange(count) * (len(names) + 1), sizes) + column[groups]
    # (Counted as floats also with no weights at all: bincount gives integers then.)
    weights = np.bincount(cells, np.where(values > 0.0, values, 0.0), minlength=count * (len(names) + 1))
    weights = weights.astype(np.float64).reshape(count, len(names) + 1)[:, :len(names)]
    total = weights.sum(1)
    has = total > 1e-6
    weights[has] /= total[has, None]
    return weights, has


def fixed_parts(rests, parts, names):
    """The hair's other ``parts`` (meshes, weighted before) as `hair_weights`' ``fixed``: their vertices
    with weights on the bones ``names``, the triangles between them and those weights; their rest pose
    geometry is ``rests`` (`straighten.rest_geometry`). None when there's nothing."""
    points, tris, weights = [], [], []
    start = 0
    for obj, rest in zip(parts, rests):
        part_weights, has = bone_weights(obj, names)
        if len(part_weights) != len(rest.co) or not has.any():
            continue
        index = np.cumsum(has) - 1
        part_tris = np.asarray(rest.tris, dtype=np.int64).reshape(-1, 3)
        part_tris = part_tris[has[part_tris].all(1)]
        points.append(np.asarray(rest.co, dtype=np.float64)[has])
        tris.append(index[part_tris] + start)
        weights.append(part_weights[has])
        start += int(has.sum())
    if not points:
        return None
    return np.concatenate(points), np.concatenate(tris), np.concatenate(weights)


# The custom properties Hair Weights puts on each hair mesh with a hair skeleton, for exporters (such as
# Instant Edit) to set the hair's EST entry in the mod: the entry (the skeleton's number) and the race
# (c0801) whose skeleton it is.
EST_PROPERTY = "xiv_est_hair"
EST_RACE_PROPERTY = "xiv_est_race"


def tag_est(obj, race, number):
    """Put the EST entry the hair skeleton ``number`` of ``race`` needs on ``obj``, or take it off when
    the hair has no hair skeleton (0: the game's EST entry for the hair can stay as it is)."""
    if number:
        obj[EST_PROPERTY] = int(number)
        obj.id_properties_ui(EST_PROPERTY).update(
            description="The hair skeleton (EST entry) this hair needs. Set by Magic Fit's Hair Weights",
            min=1, max=9999)
        obj[EST_RACE_PROPERTY] = race
        obj.id_properties_ui(EST_RACE_PROPERTY).update(
            description="The race the hair skeleton belongs to. Set by Magic Fit's Hair Weights")
        return
    for key in (EST_PROPERTY, EST_RACE_PROPERTY):
        if key in obj:
            del obj[key]


def _has_state(hair):
    return hair is not None and hair.race in RACE_NAMES and hair.skeleton >= 0


def object_skeleton(obj, settings):
    """(race, skeleton number) the hair ``obj`` was given (0 for the hair's own skeleton), else the
    settings' race and picked skeleton (0 for Own Skeleton; None when the settings ask for the best match
    and the hair has none yet)."""
    hair = getattr(obj, "magic_fit_hair", None)
    if _has_state(hair):
        return hair.race, hair.skeleton
    if settings.hair_skeleton_mode == 'PICK':
        return settings.hair_race, settings.hair_skeleton
    if settings.hair_skeleton_mode == 'CUSTOM':
        return settings.hair_race, 0
    return settings.hair_race, None


def uses_custom_rig(obj, settings):
    """Whether the hair ``obj`` hangs from its own skeleton (`hairrig`): it was given Hair Weights with it,
    or it has no hair weights yet and the settings ask for Own Skeleton."""
    hair = getattr(obj, "magic_fit_hair", None)
    if _has_state(hair):
        return bool(hair.custom)
    return settings.hair_skeleton_mode == 'CUSTOM'


def build_stroke(context, obj, settings):
    """A `HairStroke` for the brush on ``obj``, which must have an armature with its hair bones (the Hair
    Weights button gives it one; with the hair's own skeleton, its chains for the race). Raises `HairError`
    when it can't be set up."""
    from . import hairrig
    modifier = straighten.deforming_armature(obj)
    if modifier is None:
        raise HairError("Hair needs an Armature modifier: give it Hair Weights first")
    race, number = object_skeleton(obj, settings)
    if number is None:
        raise HairError("Give the hair Hair Weights first, or pick its skeleton")
    reference = Reference.get()
    custom = uses_custom_rig(obj, settings)
    if custom:
        # The armature the hair's own bones are on (not a Customize+ rig of it), as Hair Weights left them: no
        # Edit Mode during a stroke to read the user's edits back (`hairrig.sync_rig`).
        armature = weighted_armature(obj)
        if not hairrig.has_rig(armature, race):
            raise HairError("Give the hair Hair Weights first")
        rig = hairrig.custom_rig(armature, race, reference)
    else:
        if number and not reference.has_skeleton(race, number):
            raise HairError("{:s} has no hair skeleton {:s}".format(RACE_NAMES[race], skeleton_label(number)))
        rig = reference.rig(race, number)
        rig = rig.moved(armature_offset(modifier.object, rig))
        missing = [bone.name for bone in rig.hair_bones() if modifier.object.data.bones.get(bone.name) is None]
        if missing:
            raise HairError("Armature '{:s}' lacks the hair bones of {:s}: give the hair Hair Weights first".format(
                modifier.object.name, skeleton_label(number)))
    params = stroke_params(settings)
    parts = []
    if params["layer_range"] > 0.0:
        parts = [part for part in hair_parts(context, (obj,), weighted_armature(obj), race)
                 if same_skeleton(part, number, custom)]
    # Read together: each read puts posed armatures in their rest position and back, evaluating the scene twice.
    rest, *part_rests = straighten.rest_geometry(context, [obj] + parts, ('INDEXED',) * (1 + len(parts)))
    fixed = fixed_parts(part_rests, parts, [bone.name for bone in rig.bones]) if parts else None
    weight_kwargs = weight_params(settings)
    # The hair's own bones can be moved, deleted or added in Edit Mode: where they are is part of the key.
    own = tuple((bone.name, bone.parent, tuple(bone.rest.ravel().tolist())) for bone in rig.skeleton_bones()) \
        if custom else ()
    # So are its bun chains (their bones and where they end), and the hair's cap depth and light chains its rig
    # state keeps.
    buns = tuple(sorted((name, bones, tuple(tip.tolist())) for name, (bones, tip) in rig.buns.items()))
    key = (obj.data.as_pointer(), race, number, custom, own, tuple(rig.offset.tolist()),
           tuple(sorted(weight_kwargs.items())), buns, rig.cap_depth, tuple(sorted(rig.light)))
    arrays = [rest.co, rest.tris] + (list(fixed) if fixed is not None else [])
    weights = _brush_weights(key, arrays, lambda: hair_weights(rest.co, rest.tris, rig, fixed=fixed, **weight_kwargs))
    return HairStroke(obj, rest.co, rest.tris, rig, weights=weights, **params)


# The hair weights the brush worked out last, kept for the next stroke on the same hair, until the hair, its
# other parts' weights or the settings change: holding the layers together takes a moment. Those of the last
# few hairs, newest first, so switching between a hair's parts doesn't work them out again at each stroke.
BRUSH_CACHE_SIZE = 4
_brush_cache = []


def _brush_weights(key, arrays, work_out):
    for index, entry in enumerate(_brush_cache):
        if (entry[0] == key and len(entry[1]) == len(arrays)
                and all(np.array_equal(old, new) for old, new in zip(entry[1], arrays))):
            _brush_cache.insert(0, _brush_cache.pop(index))
            return entry[2]
    weights = work_out()
    # The hair's old weights go: they're for a mesh or other parts it no longer has.
    _brush_cache[:] = [entry for entry in _brush_cache if entry[0] != key][:BRUSH_CACHE_SIZE - 1]
    _brush_cache.insert(0, (key, [np.array(array, copy=True) for array in arrays], weights))
    return weights


def clear_cache():
    _brush_cache.clear()
