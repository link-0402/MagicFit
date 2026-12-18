# SPDX-License-Identifier: GPL-3.0-or-later

"""Lining up an imported model with a body.

A body or outfit ripped from another game, or made for VRChat or The Sims, stands in its own pose and
proportions: arms out in a T-pose or hanging down, longer legs, another height, sometimes facing another
way. Lining it up with the body (the devkit's Mannequin) gives refitting a place to start: the same size
and pose, with its joints on the body's joints.

Both skeletons are reduced to the same parts: the torso (pelvis, spine, chest, breasts...), the neck and
head, and per side the clavicle, upper arm, forearm, hand, thigh, shin and foot, and three segments of
each finger. Bones are sorted into parts by their names, as the common naming schemes spell them (Unity
and VRChat, Mixamo, Unreal, 3ds Max Biped, Rigify, DAZ, MMD, The Sims, FFXIV..., and The Sims' names hashed,
bone_1b82d8b2); bones whose names say nothing (jiggle, skirt, tail bones...) join their parent's part. A
finger's bones are numbered from the hand out. A part's joint is the head of its main bone, the one the next
part hangs from. A rig whose bones hang from none (Cyberpunk 2077's imports) is sorted by the names and
places of its bones instead (`flat_parts`), and copies of one rig on several armatures are one model. A
model without a usable armature is sorted by the names of its vertex groups instead, and
its joints are estimated from its weights, where one part's weight hands over to the next. When the names
say nothing at all (bone_00, bone_01...), the groups are sorted by how they overlap and where they lie on
either side of the model's midline.

Then, from the torso out:

- The torso turns so its hips and shoulders face the body's way, scales so its shoulders are as high
  above its hips as the body's are, and moves onto the body's hips. Half a body (a top without hips, a
  bottom without shoulders) stands upright like the body, is sized by its arms or legs, and moves onto the
  body's shoulders or hips.
- Each other part starts where the part above leaves its joint and turns about it, the least it takes to
  point the way the body's does: limb segments at the next joint, hands at the knuckles, each finger
  segment along the body's finger, which straightens curled fingers (or, where the body has no such
  finger, along the finger's first segment).
- The neck and head turn and move with the torso: rigs put those joints anywhere from the skull's base to
  the jaw, so matching them would stretch necks for nothing. Clavicles turn with the torso too, since its
  scale already puts the shoulders at the body's height, and rigs start them anywhere from the breastbone
  to the side of the neck. Feet keep their angle to the torso, so heels stay heels.
- With Stretch Limbs, each clavicle and limb segment then stretches lengthwise (not in girth) until its end
  lands on the body's next joint: its points slide along, easing in from its joint (`ramp`), rather than
  the segment being scaled. So the stretch changes smoothly where one segment's weight hands over to the
  next, and nothing past a segment's end stretches on. Without it, segments keep their length (scaled
  with the torso) and only turn. The shins stretch to where the feet belong: rigs have their ankle joints
  anywhere in the foot, so the feet are laid on the body's feet by their shape (`place_feet`).

Every point then moves by the blend of its parts' moves, weighted by its vertex group weights, the way an
armature bends a mesh (linear blend skinning).

Joints estimated from weights are a few centimetres off, depending on how the weights were painted. For a
model that is a body (or skin tight), `refine_joints` then corrects them against the body's surface: after
lining up, wherever the model's surface around a joint sits off the body's as a whole, the joint moves by
that much, if that makes the offset go away. That can't find a knee that is off along the leg, but it
puts hips and shoulders where the model's own shape says they are.

With Fit Shape, the lined-up model's surface is then brought onto the body's (`fit_shape`): each vertex
group, a bone, scales along and across its part, turns and moves a little, as far as its points' match with
the body's surface says and within what keeps the mesh from stretching where one bone's weights hand over to
the next. It pushes the model out where the body pokes through and draws it in only where it's close, so
loose clothing keeps its shape; small loose parts keep theirs too.

Like the other engines, this works on world space arrays and doesn't need the 3D view.
"""

import re

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import easing, fitting, hairing, resizing, straighten

TORSO, NECK, HEAD = "torso", "neck", "head"
SIDES = ("l", "r")
ARM = ("clavicle", "upperarm", "forearm", "hand")
LEG = ("thigh", "shin", "foot")
FINGERS = ("thumb", "index", "middle", "ring", "little")
# Segments per finger, from the hand out; a finger's bones past the third join the third.
DIGITS = 3


def part_name(kind, side=None):
    return kind if side is None else "{:s}_{:s}".format(kind, side)


def digit_name(finger, segment, side):
    """Part of segment ``segment`` (1 to DIGITS, from the hand out) of a finger: "index2_l"."""
    return part_name("{:s}{:d}".format(finger, segment), side)


PARTS = (TORSO, NECK, HEAD) + tuple(part_name(kind, side) for side in SIDES for kind in ARM + LEG) + tuple(
    digit_name(finger, segment, side) for side in SIDES for finger in FINGERS for segment in range(1, DIGITS + 1))
PART_INDEX = {part: index for index, part in enumerate(PARTS)}
# The part each part hangs from.
PARENT = {NECK: TORSO, HEAD: NECK}
for _side in SIDES:
    for _chain in (ARM, LEG):
        _names = (TORSO,) + tuple(part_name(kind, _side) for kind in _chain)
        PARENT.update(zip(_names[1:], _names[:-1]))
    for _finger in FINGERS:
        _names = (part_name("hand", _side),) + tuple(digit_name(_finger, k, _side) for k in range(1, DIGITS + 1))
        PARENT.update(zip(_names[1:], _names[:-1]))
# Segments reaching from their joint to the next part's; the others (hands, feet, head, fingertips) end in
# themselves.
NEXT = {NECK: HEAD}
for _side in SIDES:
    for _a, _b in (("clavicle", "upperarm"), ("upperarm", "forearm"), ("forearm", "hand"), ("thigh", "shin"),
                   ("shin", "foot")):
        NEXT[part_name(_a, _side)] = part_name(_b, _side)
    for _finger in FINGERS:
        for _k in range(1, DIGITS):
            NEXT[digit_name(_finger, _k, _side)] = digit_name(_finger, _k + 1, _side)
# The finger segment parts, and which finger each is (part -> (finger, segment, side)).
DIGIT_PARTS = {digit_name(finger, segment, side): (finger, segment, side)
               for side in SIDES for finger in FINGERS for segment in range(1, DIGITS + 1)}
# Parts that keep their angle to the torso instead of turning with the part they hang from: rigs put the
# neck and head joints in different places (the head's at the skull's base or up at the jaw), so a line
# between them says nothing about the pose. Feet keep their angle so heels stay heels.
FEET = ("foot_l", "foot_r")
UPRIGHT = {NECK, HEAD} | set(FEET)
# Parts that turn with the torso: the torso's scale already puts the shoulders at the body's height, and
# rigs start clavicles anywhere from the breastbone to the side of the neck.
SHOULDERS = {"clavicle_l", "clavicle_r"}
# Segments Stretch Limbs stretches: the others keep the model's proportions.
STRETCHED = {part_name(kind, side) for side in SIDES
             for kind in ("clavicle", "upperarm", "forearm", "thigh", "shin")}
# Parts a model needs, by name or weights, to be lined up by its bones or groups.
KEY_PARTS = ("thigh_l", "thigh_r", "upperarm_l", "upperarm_r")
# The parts of each half of a body, fingers aside: what a top or a bottom lacks by being one.
HALF_PARTS = {"upper": {NECK, HEAD} | {part_name(kind, side) for side in SIDES for kind in ARM},
              "lower": {part_name(kind, side) for side in SIDES for kind in LEG}}
# Half a body as sized, in torso lengths: a bottom reaches this far above its hips (a waistband, up to a
# high-necked gown's collar, not a head), a top at most this far below its shoulders (see `_half_fits`).
HALF_ABOVE = (0.1, 1.4)
HALF_BELOW = 1.25

# A limb segment stretches at most by this factor (or shrinks by its inverse) to reach the next joint...
MAX_STRETCH = 2.0
# ...and a clavicle's end moves off its line by at most this angle (degrees) to reach the shoulder.
MAX_SHEAR = 35.0
# A stretched segment's stretch fades in over this share of its length from each end (see `ramp`).
RAMP_EASE = 0.2
# An armature's bones sit at one spot when their heads spread over at most this share of the model's size;
# they're then put where their vertex groups are, at least this long (in torso lengths).
BONE_SPOT = 0.001
BONE_LEAST = 0.03
# Unnamed groups: a hand's branch is its thumb when it starts at most this share as far from the wrist as
# the other branches do...
FINGER_THUMB = 0.75
# ...and a side's only limb (a top's arm, a bottom's leg) is a leg when it drops at least this share of how
# far it reaches: arms in an A-pose drop about 0.7 of it, legs nearly all.
LEG_DROP = 0.85
# Refining joints against the body: body vertices this far around a joint (in torso lengths, from the hips
# to the shoulders)...
REFINE_RADIUS = 0.19
# ...look for the model's surface this far (in torso lengths) and must find it for this share of them.
REFINE_REACH = 0.12
REFINE_COVERAGE = 0.6
# Offsets up to this (in torso lengths) are what blending the parts does around a joint, not the joint
# being off: they're left alone, and longer ones shortened by it.
REFINE_SLACK = 0.01
# A joint moved for an offset must leave at most this share of it, or it's put back.
REFINE_SHRINK = 0.8
REFINE_ROUNDS = 3
# Body vertices sampled around each joint at most.
REFINE_SAMPLES = 600
# The joints refined: those of the limbs. The others don't move the model's surface (the neck and head
# turn and move with the torso; a clavicle only stretches toward its shoulder), or are too small.
REFINED = {part_name(kind, side) for side in SIDES
           for kind in ("upperarm", "forearm", "hand", "thigh", "shin", "foot")}
# A bone is posed when its pose matrix is off the rest position's by more than this: importing an FBX leaves
# some bones about 1e-5 off, which is rounding and not a pose.
POSE_SLACK = 1e-4
# Feet of a model whose joints are estimated stay level while the torso tips by less than this (degrees): see
# `solve`.
FEET_TILT = 20.0


class LineUpError(Exception):
    """Why a model can't be lined up (shown to the user)."""


# -----------------------------------------------------------------------------
# Bone names

_SIDE_WORDS = {"l": "l", "left": "l", "lf": "l", "lft": "l", "r": "r", "right": "r", "rt": "r", "rgt": "r"}

# Words naming a part, most specific first: the first kind with a matching word wins. Words are matched
# against single words of a name and against two neighbouring words run together ("Up Leg" -> "upleg").
_KIND_WORDS = (
    ("foot", ("toe", "toes", "toebase", "ball", "foot", "feet", "ankle", "heel", "tarsal", "metatarsal",
              "metatarsals")),
    ("hand", ("finger", "fingers", "thumb", "index", "middle", "ring", "pinky", "pinkie", "little", "hand",
              "wrist", "palm", "carpal", "metacarpal", "metacarpals")),
    ("forearm", ("forearm", "lowerarm", "loarm", "elbow", "ulna", "forearmbend", "forearmtwist")),
    ("upperarm", ("upperarm", "uparm", "arm", "bicep", "biceps", "becep", "tricep", "triceps", "brachi",
                  "brochi", "deltoid", "humerus", "shldr", "shldrbend", "shldrtwist", "shouldertwist")),
    ("clavicle", ("clavicle", "clav", "collar", "collarbone", "shoulder", "scapula", "trape", "trapezius")),
    ("thigh", ("thigh", "upleg", "upperleg", "femur", "thighbend", "thightwist")),
    ("shin", ("calf", "shin", "knee", "lowerleg", "loleg", "crus", "tibia")),
    ("leg", ("leg",)),
    ("neck", ("neck",)),
    ("head", ("head", "headtop", "skull", "jaw", "eye", "eyes", "eyelid", "ear", "ears", "hair", "face", "brow",
              "lip", "lips", "tongue", "teeth", "nose", "cheek", "mouth", "chin")),
    ("torso", ("pelvis", "hips", "hip", "spine", "chest", "upperchest", "torso", "abdomen", "abs", "waist",
               "breast", "breasts", "boob", "boobs", "bust", "belly", "tummy", "stomach", "butt", "glute",
               "buttock", "upperbody", "lowerbody", "pectoral", "pecs", "pectro", "rib", "ribs", "back",
               "sternum", "venter")),
)
# Words also found inside longer ones ("upperarm01", "leftforearm"), checked in the same order.
_EMBEDDED = (
    ("foot", ("foot", "ankle")),
    ("hand", ("finger", "thumb", "hand", "wrist")),
    ("forearm", ("forearm", "lowerarm", "elbow")),
    ("upperarm", ("upperarm",)),
    ("clavicle", ("clavicle", "shoulder")),
    ("thigh", ("thigh", "upperleg", "upleg")),
    ("shin", ("calf", "lowerleg", "knee")),
    ("neck", ("neck",)),
    ("head", ("head",)),
    ("torso", ("pelvis", "spine", "chest", "breast", "abdomen")),
)
# FFXIV's skeleton: j_ (joints) and n_ (attachment points) bones named by their second word.
_XIV_WORDS = {
    "kosi": "torso", "sebo": "torso", "mune": "torso", "hara": "torso", "sippo": "torso", "sk": "torso",
    "kubi": "neck",
    "kao": "head", "ago": "head", "f": "head", "kami": "head", "mimi": "head", "zera": "head", "ex": "head",
    "sako": "clavicle", "kataarmor": "clavicle",
    "hkata": "upperarm",
    "hhiji": "forearm", "hijisoubi": "forearm",
    "te": "hand", "hte": "hand", "oya": "hand", "hito": "hand", "naka": "hand", "kusu": "hand", "ko": "hand",
    "hizasoubi": "shin",
}
_XIV_LETTERED = {("ude", "a"): "upperarm", ("ude", "b"): "forearm", ("asi", "a"): "thigh", ("asi", "b"): "shin",
                 ("asi", "c"): "shin", ("asi", "d"): "foot", ("asi", "e"): "foot"}
# MMD's Japanese names: sides, and parts with the longer words first.
_JP_SIDES = (("左", "l"), ("右", "r"))
_JP_KINDS = (("足首", "foot"), ("つま先", "foot"), ("手首", "hand"), ("手捩", "forearm"), ("指", "hand"),
             ("ひじ", "forearm"), ("肘", "forearm"), ("腕", "upperarm"), ("肩", "clavicle"), ("ひざ", "shin"),
             ("膝", "shin"), ("足", "thigh"), ("首", "neck"), ("頭", "head"), ("上半身", "torso"), ("下半身", "torso"),
             ("腰", "torso"), ("胸", "torso"))
# Fingers: words of most rigs, FFXIV's second word, MMD's names, and 3ds Max Biped's numbers (Finger0 is
# the thumb, Finger12 the index finger's third bone).
_FINGER_WORDS = (("thumb", ("thumb",)), ("index", ("index", "forefinger", "pointer")),
                 ("middle", ("middle", "mid")), ("ring", ("ring",)), ("little", ("little", "pinky", "pinkie")))
_XIV_FINGERS = {"oya": "thumb", "hito": "index", "naka": "middle", "kusu": "ring", "ko": "little"}
_JP_FINGERS = (("親指", "thumb"), ("人指", "index"), ("人差指", "index"), ("中指", "middle"), ("薬指", "ring"),
               ("小指", "little"))
# Bones of the palm, though some rigs name them after a finger (index_metacarpal_l).
_PALM_WORDS = ("metacarpal", "metacarpals", "carpal", "palm")
# The Sims 4's bones, whose meshes store only a 32-bit FNV-1 hash of each name in lower case: imports that
# couldn't look the names up call the groups "bone_" and the hash in hex (XIV Port Studio's .glb).
_SIMS_BONES = ("b__Pelvis__", "b__Spine0__", "b__Spine1__", "b__Spine2__", "b__Neck__", "b__Head__") + tuple(
    "b__{:s}_{:s}__".format(side, bone) for side in "LR" for bone in (
        "Clavicle", "UpperArm", "ShoulderTwist", "Elbow", "ForeArm", "ForeArmTwist", "Hand", "Thigh", "ThighTwist",
        "Calf", "Foot", "Thumb0", "Thumb1", "Thumb2", "Index0", "Index1", "Index2", "Mid0", "Mid1", "Mid2", "Ring0",
        "Ring1", "Ring2", "Pinky0", "Pinky1", "Pinky2")) + ("b__CAS_L_Breast__", "b__CAS_R_Breast__")


def _fnv1(text):
    """32-bit FNV-1 hash of ``text``, as The Sims 4 hashes bone names."""
    value = 0x811C9DC5
    for byte in text.encode("ascii"):
        value = (value * 0x01000193) & 0xFFFFFFFF
        value ^= byte
    return value


_SIMS_HASHES = {"{:08x}".format(_fnv1(name.lower())): name for name in _SIMS_BONES}


def unhashed(name):
    """A bone name, with The Sims 4's for a group named after the hash of one ("bone_1b82d8b2")."""
    match = re.fullmatch(r"bone_([0-9A-Fa-f]{8})", name)
    return _SIMS_HASHES.get(match.group(1).lower(), name) if match else name


def words(name):
    """The words of a bone name, lower case, without digits: "mixamorig:LeftUpLeg" -> mixamorig left up leg."""
    text = re.sub(r"[^0-9A-Za-z]+", " ", name)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
    result = []
    for word in text.lower().split():
        word = re.sub(r"[0-9]+", "", word)
        if word:
            result.append(word)
    return result


def _kind_of(tokens):
    candidates = set(tokens)
    for a, b in zip(tokens, tokens[1:]):
        candidates.add(a + b)
    for kind, keys in _KIND_WORDS:
        if any(key in candidates for key in keys):
            return kind
    # Not "handle" (attachment points LEFT_HANDLE, RIGHT_HANDLE sit at the chest).
    flat = "".join(token for token in tokens if token != "handle")
    for kind, keys in _EMBEDDED:
        if any(key in flat for key in keys):
            return kind
    return None


def classify(name):
    """(kind, side) of a bone name: kind is one of the part kinds, "leg" (thigh or shin, depending on the
    other bones) or None; side is "l", "r" or None."""
    name = unhashed(name)
    jp_side = next((side for mark, side in _JP_SIDES if mark in name), None)
    for mark, kind in _JP_KINDS:
        if mark in name:
            return kind, jp_side
    tokens = words(name)
    if not tokens:
        return None, jp_side
    if tokens[0] == "b":
        tokens = ["middle" if token == "mid" else token for token in tokens]  # The Sims' b__L_Mid0__
    raw = re.sub(r"[^0-9A-Za-z]+", " ", name).lower().split()
    # FFXIV: j_ude_a_l, n_hizasoubi_r...
    if raw[0] in ("j", "n", "iv", "ya") and len(raw) > 1:
        side = raw[-1] if raw[-1] in SIDES else None
        kind = _XIV_WORDS.get(raw[1])
        if kind is None and len(raw) > 2:
            kind = _XIV_LETTERED.get((raw[1], raw[2]))
        if kind is not None:
            return kind, side
    side = None
    rest = []
    for token in tokens:
        if token in _SIDE_WORDS:
            side = _SIDE_WORDS[token]
        else:
            rest.append(token)
    if side is None and rest:
        # "lthigh" written in lower case: a side letter stuck to a part word.
        first = rest[0]
        if len(first) > 3 and first[0] in "lr" and _kind_of([first[1:]]) is not None:
            side, rest = first[0], [first[1:]] + rest[1:]
    kind = _kind_of(rest)
    if kind == TORSO and side is not None and any(token in ("hip", "hips") for token in rest):
        kind = "thigh"  # LeftHip, Hip_L: the thigh bone
    return kind, side


def finger_of(name):
    """The finger ("thumb", "index", "middle", "ring", "little") a hand bone's name says it belongs to, or
    None (the palm, or a name that doesn't say)."""
    name = unhashed(name)
    for mark, finger in _JP_FINGERS:
        if mark in name:
            return finger
    raw = re.sub(r"[^0-9A-Za-z]+", " ", name).lower().split()
    if len(raw) > 1 and raw[0] in ("j", "n", "iv", "ya") and raw[1] in _XIV_FINGERS:
        return _XIV_FINGERS[raw[1]]
    tokens = words(name)
    if any(token in _PALM_WORDS for token in tokens):
        return None
    if "inhand" in (a + b for a, b in zip(tokens, tokens[1:])) and "thumb" not in tokens:
        return None  # Cyberpunk's LeftInHandIndex: in the palm (the thumb's is its first segment)
    for finger, keys in _FINGER_WORDS:
        if any(key in tokens for key in keys):
            return finger
    match = re.search(r"finger([0-4])", name.lower())
    return FINGERS[int(match.group(1))] if match else None


# -----------------------------------------------------------------------------
# Parts of a rig

def _resolve_legs(kinds, parents=None):
    """Settle "leg" bones: the first leg bone out from the torso is the thigh, a leg bone below a thigh
    the shin (Mixamo's LeftUpLeg / LeftLeg, VRChat's Leg_L / Knee_L). Without a hierarchy, a leg bone is
    the shin where the same side has a thigh bone."""
    resolved = dict(kinds)
    for name, (kind, side) in kinds.items():
        if kind != "leg":
            continue
        if parents is not None:
            above = False
            parent = parents.get(name)
            while parent is not None:
                if kinds.get(parent, (None, None))[0] in ("thigh", "leg"):
                    above = True
                    break
                parent = parents.get(parent)
        else:
            above = any(k == "thigh" and s == side for k, s in kinds.values())
        resolved[name] = ("shin" if above else "thigh", side)
    return resolved


def bone_parts(names, parents):
    """Part of each bone (``names``; ``parents``: name -> parent name or None), from its name, else the
    nearest ancestor's. Limb bones without a side take their ancestor's part."""
    kinds = _resolve_legs({name: classify(name) for name in names}, parents)
    # mShoulder is the upper arm in rigs that name it so, below mCollar.
    for side, word in (("l", "Left"), ("r", "Right")):
        if "mCollar" + word in kinds and "mShoulder" + word in kinds:
            kinds["mShoulder" + word] = ("upperarm", side)
    parts = {}

    def part_of(name):
        if name in parts:
            return parts[name]
        kind, side = kinds.get(name, (None, None))
        parent = parents.get(name)
        if kind in (TORSO, NECK, HEAD):
            result = kind
        elif kind is not None and side is not None:
            result = part_name(kind, side)
        elif parent is not None:
            result = part_of(parent)
        else:
            result = TORSO
        parts[name] = result
        return result

    for name in names:
        part_of(name)
    return _split_fingers(names, parts, parents)


def _split_fingers(names, parts, parents):
    """Move a hand's bones named after a finger to that finger's segments, numbered by how many of the
    finger's bones are above them. Bones below a finger's that say nothing go with it."""
    hands = {part_name("hand", side) for side in SIDES}
    fingers = {name: finger_of(name) for name in names if parts.get(name) in hands}
    found = {}

    def digit(name):
        """(finger, segment) of a hand bone, or None for the palm."""
        if name not in found:
            parent = parents.get(name)
            above = digit(parent) if parent in fingers else None
            own = fingers[name]
            if own is None:
                found[name] = above
            elif above is not None and above[0] == own:
                found[name] = (own, min(above[1] + 1, DIGITS))
            else:
                found[name] = (own, 1)
        return found[name]

    result = dict(parts)
    for name in fingers:
        value = digit(name)
        if value is not None:
            result[name] = digit_name(value[0], value[1], parts[name][-1])
    return result


def split_finger_groups(parts, points, weights):
    """Move a hand's vertex groups named after a finger (``parts``: group name -> part; ``weights`` over
    the groups of ``points``) to that finger's segments. Without an armature to tell which hangs from
    which, they're numbered by how far their weights lie from the rest of the hand."""
    result = dict(parts)
    centroids = weights.centroids(points)
    mass = weights.mass()
    index = {name: k for k, name in enumerate(weights.names)}
    for side in SIDES:
        hand = part_name("hand", side)
        groups = [name for name, part in parts.items() if part == hand and name in index and mass[index[name]] > 0]
        fingers = {name: finger_of(name) for name in groups}
        palm = [index[name] for name in groups if fingers[name] is None] or [index[name] for name in groups]
        if not palm or not any(fingers.values()):
            continue
        middle = np.average(centroids[palm], axis=0, weights=mass[palm])
        for finger in FINGERS:
            own = sorted((name for name in groups if fingers[name] == finger),
                         key=lambda name: np.linalg.norm(centroids[index[name]] - middle))
            for rank, name in enumerate(own):
                result[name] = digit_name(finger, min(rank + 1, DIGITS), side)
    return result


def main_bones(parts, parents):
    """The main bone of each part (``parts``: bone name -> part), which the part turns about: of the bones
    the next part hangs from (the clavicle bone above the upper arm's, not a helper beside it), the
    topmost; the one with the most bones below it on a tie."""
    depth = {}

    def depth_of(name):
        if name not in depth:
            parent = parents.get(name)
            depth[name] = 0 if parent is None else depth_of(parent) + 1
        return depth[name]

    below = {name: 0 for name in parts}
    carries = {name: set() for name in parts}  # parts of the bones below each bone
    for name, part in parts.items():
        parent = parents.get(name)
        while parent is not None:
            if parent in below:
                below[parent] += 1
                carries[parent].add(part)
            parent = parents.get(parent)
    best = {}
    for name, part in parts.items():
        after = NEXT.get(part)
        carrying = after is not None and after in carries[name]
        key = (not carrying, depth_of(name), -below[name], name)
        if part not in best or key < best[part][0]:
            best[part] = (key, name)
    return {part: name for part, (_key, name) in best.items()}


# -----------------------------------------------------------------------------
# Rigs without a hierarchy

# A bone named after a limb part goes with the part before or after it when it lies at most this share as far
# from that part's segment as from its own: a twist bone named after the joint it leads to (Cyberpunk's
# l_Wrist_0_JNT lies along the forearm)...
FLAT_NEARER = 0.5
# ...and a bone whose name says nothing goes with a segment it lies along, at most this share of the segment's
# length off its line (a twist bone), else with the part its weights or its place say.
FLAT_OFF_LINE = 0.25


def is_flat(parents):
    """Whether a rig (``parents``: bone name -> parent name or None) has no hierarchy to tell its parts by: no
    bone hangs from one that hangs from another. Importers make such rigs from meshes that store only their
    bones' names and places, as Cyberpunk 2077's do."""
    return len(parents) > 1 and not any(parents.get(parent) is not None
                                        for parent in parents.values() if parent is not None)


_FINGER_KEYS = frozenset(key for _finger, keys in _FINGER_WORDS for key in keys)
_KNOWN_WORDS = frozenset(key for _kind, keys in _KIND_WORDS for key in keys) | _FINGER_KEYS | {"inhand"}


def _extra_words(name):
    """How many words of a bone name say neither its side nor its part: a part's main bone has the plainest
    name (LeftForeArm, against l_elbow_bend_A_mscl_JNT or l_Wrist_0_JNT)."""
    tokens = [token for token in words(unhashed(name)) if token not in _SIDE_WORDS]
    known = set()
    for k, (a, b) in enumerate(zip(tokens, tokens[1:])):
        if a + b in _KNOWN_WORDS:
            known.update((k, k + 1))
    return sum(1 for k, token in enumerate(tokens) if k not in known and token not in _KNOWN_WORDS)


def _off_segment(point, start, end):
    """(along, off): where ``point`` lies along the segment from ``start`` to ``end`` (0 at its start, 1 at its
    end) and how far it is from the segment's nearest point."""
    axis = end - start
    length = float(np.dot(axis, axis))
    along = float(np.dot(point - start, axis)) / length if length > 1e-12 else 0.0
    return along, float(np.linalg.norm(start + np.clip(along, 0.0, 1.0) * axis - point))


def flat_parts(names, heads):
    """Parts of the bones of a rig without a hierarchy (``names``; ``heads``: name -> head position), from
    their names and places. Returns (part of every bone, main bone of each part, the bones whose part was
    only guessed from their place).

    Each part's main bone is the one with the plainest name (LeftUpLeg, not l_thigh_0_JNT), and on a tie the
    nearest to the main bone of the part above (the thigh's is LeftUpLeg, nearer the hips than LeftLeg, which
    is then the shin's). A finger's plainest bones are its segments, numbered from the hand out. Each part
    reaches from its main bone's head to the next part's (a hand to its knuckles). The other bones keep the
    part their names say, unless they lie clearly nearer the part before or after it (twist bones named after
    the next joint), and other bones of a finger go with the nearest of its segments or the hand. A bone whose
    name says nothing goes with the segment it lies along (a twist bone), else is only guessed: with the
    nearest part."""
    kinds = {name: classify(name) for name in names}
    extras = {name: _extra_words(name) for name in names}
    fingers = {name: finger_of(name) for name in names if kinds[name][0] == "hand" and kinds[name][1] is not None}
    fingers = {name: finger for name, finger in fingers.items() if finger is not None}
    # Bones of the palm named after a finger (LeftInHandIndex) aren't the hand's main bone either.
    fingered = {name for name in names if _FINGER_KEYS & set(words(unhashed(name)))}

    def candidates(part):
        """Bones named after ``part`` (thighs and shins: also those named "leg"), and whether exactly."""
        if part in (TORSO, NECK, HEAD):
            return [(name, True) for name in names if kinds[name][0] == part]
        kind, side = part.rsplit("_", 1)
        found = []
        for name in names:
            own, own_side = kinds[name]
            if own_side != side or name in fingered:
                continue
            if own == kind:
                found.append((name, True))
            elif own == "leg" and kind in ("thigh", "shin"):
                found.append((name, False))
        return found

    main = {}
    for part in PARTS:
        if part in DIGIT_PARTS:
            continue
        found = [(name, exact) for name, exact in candidates(part) if name not in main.values()]
        if not found:
            continue
        if part == TORSO:
            # Nearest the hips: the middle of the bones named after the thighs, if any.
            thighs = [heads[name] for side in SIDES for name, _exact in candidates(part_name("thigh", side))]
            near = np.mean(thighs, axis=0) if thighs else None
        else:
            above = PARENT[part]
            while above != TORSO and above not in main:
                above = PARENT[above]
            near = heads[main[above]] if above in main else None
        main[part] = min(found, key=lambda item: (
            extras[item[0]], not item[1],
            0.0 if near is None else float(np.linalg.norm(heads[item[0]] - near)), item[0]))[0]
    for side in SIDES:
        hand = part_name("hand", side)
        if hand not in main:
            continue
        for finger in FINGERS:
            own = [name for name, which in fingers.items() if which == finger and kinds[name][1] == side]
            if not own:
                continue
            plainest = min(extras[name] for name in own)
            segments = sorted((name for name in own if extras[name] == plainest),
                              key=lambda name: float(np.linalg.norm(heads[name] - heads[main[hand]])))
            for rank, name in enumerate(segments):
                part = digit_name(finger, min(rank + 1, DIGITS), side)
                main.setdefault(part, name)

    # Each part's segment: from its main bone's head to the next part's, a hand's to its knuckles.
    joints = {part: np.asarray(heads[name], dtype=np.float64) for part, name in main.items()}
    ends = {}
    for part, joint in joints.items():
        aim = _aim(joints, part)
        ends[part] = joint if aim is None else joint + aim
    if TORSO in joints and NECK in joints:
        ends[TORSO] = joints[NECK]

    def nearest(point, parts):
        return min(parts, key=lambda part: _off_segment(point, joints[part], ends[part])[1])

    parts = {name: part for part, name in main.items()}
    guessed = set()
    limbs = set(ARM + LEG)
    for name in names:
        if name in parts:
            continue
        point = np.asarray(heads[name], dtype=np.float64)
        kind, side = kinds[name]
        if kind in (TORSO, NECK, HEAD):
            parts[name] = kind
            continue
        if name in fingers:
            own = [digit_name(fingers[name], k, side) for k in range(1, DIGITS + 1)] + [part_name("hand", side)]
            own = [part for part in own if part in joints]
            if own:
                parts[name] = nearest(point, own)
                continue
        if side is not None and (kind in limbs or kind == "leg"):
            own = [part_name(k, side) for k in (("thigh", "shin") if kind == "leg" else (kind,))]
            own = [part for part in own if part in joints]
            if own:
                part = nearest(point, own)
                distance = _off_segment(point, joints[part], ends[part])[1]
                others = [other for other in (PARENT[part], NEXT.get(part)) if other in joints and other != TORSO]
                if others:
                    other = nearest(point, others)
                    if _off_segment(point, joints[other], ends[other])[1] < FLAT_NEARER * distance:
                        part = other
                parts[name] = part
                continue
            parts[name] = part_name(kind, side) if kind != "leg" else part_name("thigh", side)
            continue
        # A name that says nothing: the segment it lies along, else the nearest part, only guessed.
        along = []
        for part, joint in joints.items():
            length = np.linalg.norm(ends[part] - joint)
            if part in (TORSO, NECK, HEAD) or length <= 1e-9:
                continue
            share, off = _off_segment(point, joint, ends[part])
            if 0.0 <= share <= 1.0 and off <= FLAT_OFF_LINE * length:
                along.append((off / length, part))
        if along:
            parts[name] = min(along)[1]
        else:
            parts[name] = nearest(point, list(joints)) if joints else TORSO
            guessed.add(name)
    return parts, main, guessed


def settle_guessed(group_parts, guessed, weights):
    """Give the vertex groups of ``guessed`` bones (see `flat_parts`) the part they share the most weight with,
    as the groups of a model without an armature do (``group_parts``: group name -> part; ``weights`` over
    its groups). Returns the changed parts (group name -> part)."""
    known = {name: part for name, part in group_parts.items() if name not in guessed}
    if not known:
        return {}
    shared = weights.shared(weights.by_part(known))
    changed = {}
    for index, name in enumerate(weights.names):
        if name in guessed and shared[index].max() > 0.0:
            changed[name] = PARTS[int(np.argmax(shared[index]))]
    return changed


def group_parts_by_name(names, weights=None):
    """Part of each vertex group (``names``) from its name alone, for a model without an armature. Groups
    whose names say nothing join the part they share the most weight with (``weights``, a Weights over
    ``names``), else the torso. Returns (group name -> part, how many groups were named)."""
    kinds = _resolve_legs({name: classify(name) for name in names})
    parts = {}
    for name in names:
        kind, side = kinds[name]
        if kind in (TORSO, NECK, HEAD):
            parts[name] = kind
        elif kind is not None and side is not None:
            parts[name] = part_name(kind, side)
    named = len(parts)
    unnamed = [index for index, name in enumerate(names) if name not in parts]
    if unnamed and weights is not None and parts:
        shared = weights.shared(weights.by_part(parts))
        for index in unnamed:
            if shared[index].max() > 0.0:
                parts[names[index]] = PARTS[int(np.argmax(shared[index]))]
    for name in names:
        parts.setdefault(name, TORSO)
    return parts, named


def has_key_parts(parts, count=3):
    """Whether ``parts`` (name -> part) include at least ``count`` of the thighs and upper arms."""
    found = set(parts.values())
    return sum(part in found for part in KEY_PARTS) >= count


def has_half(parts):
    """Whether ``parts`` (name -> part) are enough to line up by: three of the thighs and upper arms, or at
    least both of either, half a body (a top or a bottom)."""
    found = set(parts.values())
    return has_key_parts(parts) or {"thigh_l", "thigh_r"} <= found or {"upperarm_l", "upperarm_r"} <= found


# -----------------------------------------------------------------------------
# Weights

class Weights:
    """Vertex group weights of ``count`` points over the groups ``names``, normalized per point (unweighted
    points have none), kept sparse: point ``vertex[k]`` has ``weight[k]`` in group ``group[k]``."""

    def __init__(self, count, names, vertex=(), group=(), weight=()):
        self.count = int(count)
        self.names = list(names)
        vertex = np.asarray(vertex, dtype=np.int64)
        group = np.asarray(group, dtype=np.int64)
        weight = np.asarray(weight, dtype=np.float64)
        keep = weight > 0.0
        self.vertex, self.group, weight = vertex[keep], group[keep], weight[keep]
        total = np.bincount(self.vertex, weight, minlength=self.count)
        self.weight = weight / total[self.vertex] if len(weight) else weight

    @classmethod
    def stack(cls, names, sets):
        """One set of weights (over the same ``names``) for the points of ``sets``, one after another."""
        if not sets:
            return cls(0, names)
        first = np.cumsum([0] + [weights.count for weights in sets])
        return cls(first[-1], names, np.concatenate([w.vertex + f for w, f in zip(sets, first)]),
                   np.concatenate([w.group for w in sets]), np.concatenate([w.weight for w in sets]))

    def rows(self, points):
        """The weights of only the points ``points`` (indices, ascending), as they are (not normalized again)."""
        number = np.full(self.count, -1, dtype=np.int64)
        number[points] = np.arange(len(points))
        kept = number[self.vertex] >= 0
        result = Weights(len(points), self.names)
        result.vertex, result.group, result.weight = number[self.vertex[kept]], self.group[kept], self.weight[kept]
        return result

    def column(self, group):
        """Every point's weight in one group."""
        result = np.zeros(self.count)
        chosen = self.group == group
        result[self.vertex[chosen]] = self.weight[chosen]
        return result

    def mass(self):
        """Each group's weight summed over the points."""
        return np.bincount(self.group, self.weight, minlength=len(self.names))

    def centroids(self, points):
        """Each group's centroid, the points weighted by its weights."""
        sums = np.zeros((len(self.names), 3))
        np.add.at(sums, self.group, self.weight[:, None] * points[self.vertex])
        return sums / np.maximum(self.mass()[:, None], 1e-12)

    def overlap(self):
        """Groups x groups: how much weight each pair shares (products of their weights, summed over the
        points); 0 on the diagonal."""
        size = len(self.names)
        result = np.zeros((size, size))
        if not len(self.vertex):
            return result
        order = np.argsort(self.vertex, kind="stable")
        vertex, group, weight = self.vertex[order], self.group[order], self.weight[order]
        slot = np.arange(len(vertex)) - np.searchsorted(vertex, vertex)
        slots = int(slot.max()) + 1
        groups = np.full((self.count, slots), -1, dtype=np.int64)
        weights = np.zeros((self.count, slots))
        groups[vertex, slot] = group
        weights[vertex, slot] = weight
        for a in range(slots):
            for b in range(slots):
                if a == b:
                    continue
                used = (groups[:, a] >= 0) & (groups[:, b] >= 0)
                if used.any():
                    np.add.at(result, (groups[used, a], groups[used, b]), weights[used, a] * weights[used, b])
        return result

    def by_part(self, parts):
        """Points x PARTS: each point's weight per part (``parts``: group name -> part; other groups don't
        count)."""
        lookup = np.array([PART_INDEX[parts[name]] if name in parts else -1 for name in self.names] + [-1])
        columns = lookup[self.group]
        used = columns >= 0
        result = np.zeros((self.count, len(PARTS)))
        np.add.at(result, (self.vertex[used], columns[used]), self.weight[used])
        return result

    def shared(self, part_weights):
        """Groups x PARTS: how much weight each group shares with each part (``part_weights``: points x
        PARTS)."""
        result = np.zeros((len(self.names), part_weights.shape[1]))
        np.add.at(result, self.group, self.weight[:, None] * part_weights[self.vertex])
        return result


def boundary(points, first, second):
    """Where weight ``first`` hands over to ``second`` (two columns of point weights): the centroid of
    the points both weigh, weighted by the product. None if they share none."""
    share = first * second
    total = share.sum()
    if total <= 1e-12:
        return None
    return (points * share[:, None]).sum(axis=0) / total


def joints_from_weights(points, part_weights):
    """Joint of every part that hands over from the part above it, estimated from the weights (points x
    PARTS)."""
    joints = {}
    present = part_weights.sum(axis=0) > 0.0
    for part in PARTS[1:]:
        if not present[PART_INDEX[part]]:
            continue
        parent = PARENT[part]
        # A part missing in between (no clavicle) hands over from the one above it.
        while parent != TORSO and not present[PART_INDEX[parent]]:
            parent = PARENT[parent]
        joint = boundary(points, part_weights[:, PART_INDEX[parent]], part_weights[:, PART_INDEX[part]])
        if joint is not None:
            joints[part] = joint
    return joints


# -----------------------------------------------------------------------------
# Groups without telling names

def _spanning_tree(overlap, mass, root):
    """Maximum spanning tree of the groups by the weight they share (Prim's), grown from group ``root``.
    Returns the parent index of each group: -1 for the root and for groups sharing nothing with the
    tree."""
    count = len(mass)
    parent = np.full(count, -1)
    alive = mass > 0.0
    if not alive[root]:
        return parent
    in_tree = np.zeros(count, dtype=bool)
    in_tree[root] = True
    best = np.where(alive & ~in_tree, overlap[root], -1.0)
    best_from = np.full(count, root)
    while True:
        candidate = int(np.argmax(best))
        if best[candidate] <= 0.0:
            break
        in_tree[candidate] = True
        parent[candidate] = best_from[candidate]
        better = alive & ~in_tree & (overlap[candidate] > best)
        best[better] = overlap[candidate][better]
        best_from[better] = candidate
        best[in_tree] = -1.0
    return parent


def _polyline_lengths(points):
    """Distance along the polyline through ``points`` to each of them."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(steps)))


def _arm_cuts(along, lengths):
    """Where an arm's clavicle and upper arm end, as indices into ``along`` (distances along the arm to
    where its groups hand over, the last at the wrist), from the body's arm (``lengths``: distances along
    it to its upper arm, forearm and hand joints). The elbow is where it lies as far along as the body's;
    the shoulder where the upper arm is as long for the forearm as the body's. Rigs start clavicles at very
    different places, so their share of the arm says little. Returns [shoulder, elbow] or None."""
    if len(along) < 3:
        return None
    share = along[1:-1] / max(along[-1], 1e-12)
    elbow = 1 + int(np.argmin(np.abs(share - lengths[2] / lengths[3])))
    upper = (along[-1] - along[elbow]) * (lengths[2] - lengths[1]) / max(lengths[3] - lengths[2], 1e-12)
    shoulder = int(np.argmin(np.abs(along[elbow] - along[:elbow] - upper)))
    return [shoulder, elbow]


class _GroupTree:
    """Vertex groups as a tree by the weight they share, with where each lies."""

    def __init__(self, points, weights):
        self.points = points
        self.weights = weights
        self.names = weights.names
        self.mass = weights.mass()
        self.alive = self.mass > 0.0
        self.centroids = weights.centroids(points)
        self.overlap = weights.overlap()
        self.parent = np.full(len(self.names), -1)
        self.children = [[] for _ in self.names]
        self._columns = {}

    def grow(self, root):
        """Hang the groups from ``root`` along the tree of what they share most."""
        self.parent = _spanning_tree(self.overlap, self.mass, root)
        self.children = [[] for _ in self.names]
        for group, parent in enumerate(self.parent):
            if parent >= 0:
                self.children[parent].append(group)

    def column(self, group):
        if group not in self._columns:
            self._columns[group] = self.weights.column(group)
        return self._columns[group]

    def handover(self, a, b):
        point = boundary(self.points, self.column(a), self.column(b))
        return (self.centroids[a] + self.centroids[b]) / 2.0 if point is None else point

    def chain(self, root, members):
        """Path from ``root`` to the farthest group of ``members``, stepping between centroids."""
        distance = {root: 0.0}
        order = [root]
        for group in order:
            for child in self.children[group]:
                if child in members and child not in distance:
                    distance[child] = distance[group] + np.linalg.norm(self.centroids[child] - self.centroids[group])
                    order.append(child)
        path = [max(distance, key=distance.get)]
        while path[-1] != root:
            path.append(self.parent[path[-1]])
        return path[::-1]


def _label_fingers(tree, hand, before, members, side):
    """Finger segments among an arm's groups (``members``) hanging from its hand group ``hand``, which
    hangs from group ``before`` (or None). Each branch off the hand is a finger, its groups numbered from
    the hand out. The thumb is the branch starting nearest the wrist, clearly nearer than the others; the
    others are named across the knuckles from the thumb's side, index to little. Without a thumb to tell
    which side that is, fingers stay with the hand. Returns group -> part."""
    wrist = tree.handover(before, hand) if before is not None else tree.centroids[hand]
    branches = []
    for child in tree.children[hand]:
        if child not in members:
            continue
        chain = [child]
        while True:
            below = [group for group in tree.children[chain[-1]] if group in members]
            if not below:
                break
            chain.append(max(below, key=lambda group: tree.mass[group]))
        branches.append((chain, tree.handover(hand, child)))
    if len(branches) < 3:
        return {}
    reach = np.array([np.linalg.norm(base - wrist) for _chain, base in branches])
    thumb = int(np.argmin(reach))
    rest = [k for k in range(len(branches)) if k != thumb]
    if reach[thumb] >= FINGER_THUMB * np.median(reach[rest]):
        return {}
    bases = np.array([branches[k][1] for k in rest])
    across = np.linalg.svd(bases - bases.mean(axis=0), full_matrices=False)[2][0]
    if np.dot(branches[thumb][1] - bases.mean(axis=0), across) > 0.0:
        across = -across
    rest.sort(key=lambda k: float(np.dot(branches[k][1], across)))
    result = {}
    for finger, k in zip(FINGERS, [thumb] + rest):
        for segment, group in enumerate(branches[k][0]):
            result[group] = digit_name(finger, min(segment + 1, DIGITS), side)
    return result


def _mirror_axis(points, samples=1000, step=5.0):
    """The horizontal direction from a model's right to its left (sign aside) and where its midline lies
    along it: the one, to within ``step`` degrees, the model is mirrored across best for how far it spreads
    along it. A body is mirrored left to right, not front to back, even where it spreads about as far front
    to back (two legs close together); where it isn't quite mirrored (a hand held differently), it spreads
    wider left to right. Returns (unit 2D vector, position of the midline along it)."""
    flat = points[:, :2]
    chosen = points[np.linspace(0, len(points) - 1, min(samples, len(points))).astype(np.int64)]
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    best = None
    for angle in np.radians(np.arange(0.0, 180.0, step)):
        axis = np.array((np.cos(angle), np.sin(angle)))
        low, high = np.percentile(flat @ axis, (0.5, 99.5))
        midline = (low + high) / 2.0
        mirrored = chosen.copy()
        mirrored[:, :2] -= 2.0 * np.outer(chosen[:, :2] @ axis - midline, axis)
        # On average: legs, round as they are, mirror front to back about as well as across; the rest tells.
        mismatch = np.mean([tree.find(point)[2] for point in mirrored]) / max(high - low, 1e-6)
        if best is None or mismatch < best[0]:
            best = (mismatch, axis, midline)
    _mismatch, axis, midline = best
    sign = np.sign(axis[0]) if abs(axis[0]) >= abs(axis[1]) else np.sign(axis[1])
    return axis * sign, midline * sign


def label_anonymous(points, weights, target_joints):
    """Part of each vertex group when their names say nothing (bone_00, bone_01...), from how the groups
    overlap and where they lie. The model is taken to stand upright (+Z) with its left on +X, or on +Y
    when it spreads along Y; feet pointing the other way flip that. ``target_joints`` (the body's, with
    all limb joints) lend their proportions to find joints along each limb. Returns group name -> part."""
    tree = _GroupTree(points, weights)
    names, alive, centroids, mass = tree.names, tree.alive, tree.centroids, tree.mass
    if alive.sum() < 3:
        return {name: TORSO for name in names}

    # Sideways: the horizontal direction the model spreads the most along (arms, shoulders, hips), and its
    # midline, both from where its points are rather than how much weight each group has: a skirt weighted
    # to one leg would pull a weighted midline off the body's.
    lateral, midline = _mirror_axis(points[np.unique(weights.vertex)])
    across = centroids[:, :2] @ lateral - midline
    heights = centroids[:, 2]
    # The model's size: how far its groups spread, whichever way (half a body spreads less high than wide).
    size = max(np.ptp(centroids[alive], axis=0).max(), 1e-6)
    # In the middle: groups with a fifth of their own points well to each side of the midline (a pelvis whose
    # weight an uneven skirt pulls to one side still does), and those lying there that don't keep to one side
    # of it (a leg whose skirt bunches toward the middle does).
    straddles = np.zeros(len(names), dtype=bool)
    one_sided = np.zeros(len(names), dtype=bool)
    for group in np.flatnonzero(alive):
        own = tree.column(group) >= 0.5
        if own.sum() >= 3:
            spread = points[own][:, :2] @ lateral - midline
            low, high = np.percentile(spread, (20, 80))
            straddles[group] = low < -0.02 * size and high > 0.02 * size
            low, high = np.percentile(spread, (5, 95))
            one_sided[group] = high < 0.005 * size or low > -0.005 * size
    central = alive & (straddles | (~one_sided & (np.abs(across) < 0.03 * size)))
    if not central.any():
        central = alive & (np.abs(across) <= np.abs(across[alive]).min() + 1e-9)
    # No group hangs from one on the other side: what joins them (a skirt weighted to both legs) isn't a limb.
    off = alive & ~central
    tree.overlap[off[:, None] & off[None, :] & (across[:, None] * across[None, :] < 0.0)] = 0.0
    # The tree hangs from the heaviest group in the middle (the chest or pelvis), so limbs run outward.
    tree.grow(int(np.argmax(np.where(central, mass, -1.0))))

    # Groups off the middle, joined in the tree, form the limbs (and bits like breasts or ears).
    components = []
    seen = np.zeros(len(names), dtype=bool)
    for group in range(len(names)):
        if not alive[group] or central[group] or seen[group]:
            continue
        members, stack = [], [group]
        seen[group] = True
        while stack:
            current = stack.pop()
            members.append(current)
            neighbours = tree.children[current] + ([tree.parent[current]] if tree.parent[current] >= 0 else [])
            for other in neighbours:
                if alive[other] and not central[other] and not seen[other]:
                    seen[other] = True
                    stack.append(other)
        components.append(members)

    parts = {}
    limbs, bits = [], []
    for members in components:
        root = next((g for g in members if tree.parent[g] < 0 or central[tree.parent[g]]), members[0])
        attach = tree.parent[root]
        base = centroids[attach] if attach >= 0 else centroids[root]
        extent = max(np.linalg.norm(centroids[g] - base) for g in members)
        side = "l" if np.average(across[members], weights=mass[members]) > 0.0 else "r"
        lowest = min(heights[g] for g in members)
        (limbs if extent >= 0.2 * size else bits).append((members, root, attach, side, base[2], lowest, extent))
    # Per side, the leg is the limb reaching lowest, the arm the other one hanging from highest up. A side with
    # only one (a top or a bottom) has a leg when it hangs about straight down.
    arms, legs = {}, {}
    for side in SIDES:
        mine = [limb for limb in limbs if limb[3] == side]
        if len(mine) >= 2:
            legs[side] = min(mine, key=lambda limb: limb[5])
            arms[side] = max((limb for limb in mine if limb is not legs[side]), key=lambda limb: limb[4])
        elif len(mine) == 1:
            _members, _root, _attach, _side, base_height, lowest, extent = mine[0]
            (legs if base_height - lowest > LEG_DROP * extent else arms)[side] = mine[0]

    def fill(members, fallback):
        """Groups of a limb off its main chain take the part of the group they hang from."""
        for group in members:
            if names[group] in parts:
                continue
            current = group
            while names[current] not in parts and tree.parent[current] >= 0 and tree.parent[current] in members:
                current = tree.parent[current]
            parts[names[group]] = parts.get(names[current], fallback)

    def target_lengths(chain_parts):
        if not all(part in target_joints for part in chain_parts):
            return None
        return _polyline_lengths(np.array([target_joints[part] for part in chain_parts]))

    shoulders, spans = [], []
    for side, (members, root, attach, _side, _base, _lowest, _extent) in arms.items():
        inside = set(members)
        chain = tree.chain(root, inside)
        order = [part_name(kind, side) for kind in ARM]
        lengths = target_lengths(order)
        start = tree.handover(attach, root) if attach >= 0 else centroids[root]
        # The hand is where the chain branches into fingers.
        hand = next((k for k, g in enumerate(chain) if k > 0 and sum(c in inside for c in tree.children[g]) >= 3),
                    None)
        if hand is None:
            hand = len(chain) - 1  # no fingers: the last group is the hand
        arm = chain[:hand]
        if lengths is not None and arm:
            points_ = [start] + [tree.handover(a, b) for a, b in zip(arm, arm[1:])]
            points_.append(tree.handover(arm[-1], chain[hand]))
            along = _polyline_lengths(np.array(points_))
            cuts = _arm_cuts(along, lengths)
            if cuts is not None:
                bounds = cuts + [len(arm)]
                for kind, (first, end) in zip(ARM[:3], zip([0] + bounds[:-1], bounds)):
                    for group in arm[first:end]:
                        parts[names[group]] = part_name(kind, side)
                shoulders.append(points_[cuts[0]])
                spans.append((along[-1] - along[cuts[0]], lengths[3] - lengths[1]))
        for group in chain[hand:]:
            parts[names[group]] = order[3]
        fill(members, order[1])
        wrist = chain[hand - 1] if hand > 0 else (attach if attach >= 0 else None)
        for group, part in _label_fingers(tree, chain[hand], wrist, inside, side).items():
            parts[names[group]] = part

    # The model's size from the arms (shoulder to wrist), else from the legs themselves.
    scale = None
    if spans:
        scale = float(np.mean([model / max(body, 1e-12) for model, body in spans]))
    for side, (members, root, attach, _side, _base, _lowest, _extent) in legs.items():
        inside = set(members)
        chain = tree.chain(root, inside)
        order = [part_name(kind, side) for kind in LEG]
        lengths = target_lengths(order)
        start = tree.handover(attach, root) if attach >= 0 else centroids[root]
        kinds = [order[0]] * len(chain)
        if lengths is not None and len(chain) > 1:
            points_ = [start] + [tree.handover(a, b) for a, b in zip(chain, chain[1:])]
            along = _polyline_lengths(np.array(points_))
            if scale is None:
                lowest = min(tree.points[tree.column(g) > 0.5][:, 2].min(initial=centroids[g][2]) for g in chain)
                scale = (start[2] - lowest) / max(target_joints[order[0]][2], 1e-12)
            knee = 1 + int(np.argmin(np.abs(along[1:] - lengths[1] * scale)))
            if along[knee] < 0.6 * lengths[1] * scale:
                knee = len(chain)  # a stub (a top's shorts) ending well above where a knee would be
            ankle = None
            if knee + 1 < len(along):
                k = knee + 1 + int(np.argmin(np.abs(along[knee + 1:] - lengths[2] * scale)))
                if abs(along[k] - lengths[2] * scale) < 0.25 * lengths[2] * scale:
                    ankle = k
            for k in range(len(chain)):
                kinds[k] = order[0] if k < knee else (order[1] if ankle is None or k < ankle else order[2])
        for group, part in zip(chain, kinds):
            parts[names[group]] = part
        fill(members, order[0])

    # The middle: torso up to the shoulders, then the neck, then the head.
    shoulder_height = np.mean([point[2] for point in shoulders]) if shoulders else None
    middle = sorted((g for g in range(len(names)) if central[g]), key=lambda g: heights[g])
    above = [g for g in middle if shoulder_height is not None and heights[g] > shoulder_height]
    for group in middle:
        parts[names[group]] = TORSO
    if above:
        parts[names[above[0]]] = NECK
        for group in above[1:]:
            parts[names[group]] = HEAD
    # Bits (breasts, ears...) go with what they hang from; anything else left (wings, say) with the torso.
    for members, _root, attach, _side, _base, _lowest, _extent in bits:
        for group in members:
            parts[names[group]] = parts.get(names[attach], TORSO) if attach >= 0 else TORSO
    for name in names:
        parts.setdefault(name, TORSO)

    # Feet point forward: if they point the other way, the model faces +X (or -Y) and left is right.
    feet = [part_name("foot", side) for side in SIDES]
    shins = [part_name("shin", side) for side in SIDES]
    part_weights = weights.by_part(parts)
    forward = np.array((lateral[1], -lateral[0]))  # left x up: -Y with the left on +X
    toes = []
    for foot, shin in zip(feet, shins):
        column = part_weights[:, PART_INDEX[foot]]
        if column.sum() > 0.0:
            ankle = boundary(points, part_weights[:, PART_INDEX[shin]], column)
            if ankle is not None:
                toes.append(((points * column[:, None]).sum(axis=0) / column.sum() - ankle)[:2])
    if toes and np.dot(np.mean(toes, axis=0), forward) < 0.0:
        swap = {part: part[:-1] + ("r" if part.endswith("l") else "l") for part in PARTS if part[-2:] in ("_l", "_r")}
        parts = {name: swap.get(part, part) for name, part in parts.items()}
    return parts


# -----------------------------------------------------------------------------
# Solving

def _unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-12 else vector


def swing(a, b):
    """The smallest rotation (3x3) turning unit vector ``a`` onto unit vector ``b``."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:
        # Half a turn about any axis square to a.
        axis = np.cross(a, (1.0, 0.0, 0.0))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, (0.0, 1.0, 0.0))
        axis = _unit(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = np.array(((0.0, -v[2], v[1]), (v[2], 0.0, -v[0]), (-v[1], v[0], 0.0)))
    return np.eye(3) + k + k @ k / (1.0 + c)


def affine(pivot, target, rotation, scale):
    """4x4 matrix of x -> target + scale * rotation (x - pivot): turned, scaled and moved from ``pivot``
    to ``target``."""
    linear = scale * rotation
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = target - linear @ pivot
    return matrix


def apply_matrix(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _frame(up, lateral):
    """Rotation whose columns are the up, left and forward axes of a body."""
    up = _unit(up)
    lateral = _unit(lateral - up * np.dot(lateral, up))
    return np.column_stack((up, lateral, np.cross(lateral, up)))


def _mid(joints, a, b):
    if a in joints and b in joints:
        return (joints[a] + joints[b]) / 2.0
    return None


class Solution:
    """How each part moves: it turns and scales about its joint (``transforms``: part -> 4x4 world matrix,
    whose turn is in ``rotations``: part -> 3x3) and, stretched, slides along its length (``ramps``: part
    -> (joint, axis, correction), see `move`). And what it took: the ``scale`` of the whole model, each
    stretched segment's length factor (``stretches``), how far the torso turned about the vertical
    (``turn``, degrees), how many fingers turned to point like the body's (``fingers``), the parts only one
    side has (``missing``), and which half of a body the model is when it's only that ("upper" or "lower",
    ``half``; see `solve`)."""

    def __init__(self):
        self.transforms = {}
        self.rotations = {}
        self.ramps = {}
        self.stretches = {}
        self.scale = 1.0
        self.turn = 0.0
        self.fingers = 0
        self.missing = []
        self.half = None
        self.torso_length = 0.0

    def move(self, part, points):
        """``points`` (world, one or n x 3) moved by ``part``: turned and scaled by its transform, then, if
        stretched, slid by its correction as far as they lie along the part (`ramp`): not at all at its
        joint, fully at the next part's. So its end lands where the next part starts, points past it slide
        along instead of stretching on, and where the weights of two parts blend, the stretch doesn't
        change abruptly."""
        points = np.asarray(points, dtype=np.float64)
        moved = apply_matrix(self.transforms[part], points)
        stretch = self.ramps.get(part)
        if stretch is not None:
            joint, axis, correction = stretch
            moved = moved + np.multiply.outer(ramp((points - joint) @ axis / np.dot(axis, axis)), correction)
        return moved


def ramp(along):
    """Share of a stretched segment's correction a point gets, by how far along the segment it lies (0 at
    its joint, 1 at the next part's): none before, all beyond, and in between easing in and out over
    RAMP_EASE of the length at each end. The segment then stretches evenly in its middle and not at all
    at its joints, so a squashed thigh doesn't crease against a stretched shin."""
    along = np.clip(along, 0.0, 1.0)
    ease = RAMP_EASE
    curve = 1.0 / (2.0 * ease * (1.0 - ease))
    middle = (along - ease / 2.0) / (1.0 - ease)
    return np.where(along < ease, along * along * curve,
                    np.where(along > 1.0 - ease, 1.0 - (1.0 - along) ** 2 * curve, middle))


# The top of the torso: between the upper arms' joints, else the clavicles', else the neck's.
_TOPS = (("upperarm_l", "upperarm_r"), ("clavicle_l", "clavicle_r"), (NECK, NECK))


def torso_ends(joints, other=None):
    """(hips, top) of a skeleton: the middle between the thighs' joints, and the top of the torso (see
    _TOPS), using only joints ``other`` has too when given. Either can be None."""
    hips = _mid(joints, "thigh_l", "thigh_r")
    for a, b in _TOPS:
        if other is None or (a in other and b in other):
            top = _mid(joints, a, b)
            if top is not None:
                return hips, top
    return hips, None


def _aim(joints, part, tips=None, other=None):
    """Where ``part`` of a skeleton (``joints``) points, as a vector from its joint, or None: at the next
    part's joint, else at its tip (``tips``: part -> point); a hand at its knuckles (the middle of its
    fingers' first joints, thumb left out, of the fingers ``other`` has too); a finger's last segment
    without a tip on along the segment before it."""
    joint = joints[part]
    after = NEXT.get(part)
    if after in joints:
        return joints[after] - joint
    if tips is not None and part in tips:
        return tips[part] - joint
    if part in (part_name("hand", side) for side in SIDES):
        firsts = [digit_name(finger, 1, part[-1]) for finger in FINGERS[1:]]
        knuckles = [joints[first] for first in firsts if first in joints and (other is None or first in other)]
        return np.mean(knuckles, axis=0) - joint if len(knuckles) >= 2 else None
    if part in DIGIT_PARTS and PARENT[part] in joints:
        return joint - joints[PARENT[part]]
    return None


def _stretch(result, part, joint, end, goal):
    """Stretch ``part`` (its joint and the next part's, ``joint`` and ``end``, in the model) so its end
    lands on ``goal``, or as close as MAX_STRETCH and MAX_SHEAR let it."""
    matrix = result.transforms[part]
    start, reach = apply_matrix(matrix, joint), apply_matrix(matrix, end)
    length = max(np.linalg.norm(reach - start), 1e-12)
    correction = goal - reach

    def fits(share):
        wanted = reach + share * correction - start
        size = np.linalg.norm(wanted)
        if not 1.0 / MAX_STRETCH <= size / length <= MAX_STRETCH:
            return False
        cosine = np.dot(wanted, reach - start) / max(size * length, 1e-24)
        return cosine >= np.cos(np.radians(MAX_SHEAR)) - 1e-9

    share = 1.0
    if not fits(share):
        low, high = 0.0, 1.0
        for _step in range(30):
            middle = (low + high) / 2.0
            low, high = (middle, high) if fits(middle) else (low, middle)
        share = low
    correction = share * correction
    result.ramps[part] = (np.array(joint, dtype=np.float64), end - joint, correction)
    result.stretches[part] = float(np.linalg.norm(reach + correction - start) / length)


# Half a body is as big as its arms (upper arms and forearms) or its legs (thighs) say: over whole bodies the
# arms follow the torso's size within a few percent, far closer than the shoulders' or hips' width do.
_ARM_SEGMENTS = (("upperarm", "forearm"), ("forearm", "hand"))
_LEG_SEGMENTS = (("thigh", "shin"),)


def _limb_scale(source, target, segments):
    """How much bigger the body's limb segments (``segments``: pairs of part kinds, joint to joint) are than
    the model's, over those both have, or None."""
    model = body = 0.0
    for side in SIDES:
        for a, b in segments:
            a, b = part_name(a, side), part_name(b, side)
            if all(part in source and part in target for part in (a, b)):
                model += np.linalg.norm(source[b] - source[a])
                body += np.linalg.norm(target[b] - target[a])
    return body / model if model > 1e-9 else None


def solve(source, target, stretch=True, tips=None, level=False):
    """How to move each part of a model whose joints are ``source`` (part -> world position) so it lines
    up with a body whose joints are ``target``; ``tips`` (part -> point) are where the model's segments
    end that it lacks the next part of (see `segment_tips`). A model with shoulders but no hips (a top), or
    hips but no shoulders (a bottom), is taken to stand upright like the body and sized by its arms or legs.
    Raises LineUpError with neither, or without the arms or legs to size half a body by.

    Each part starts where the part above puts its joint, and turns the least it takes to point the way
    the body's does. Stretching then slides the end of each limb segment onto the body's next joint (see
    `Solution.move`); one whose end the model lacks (a leg without a foot) stretches like the limb
    segment above it. The neck, head and feet keep their angle to the torso, and clavicles turn with it.

    With ``level``, the feet only turn about the vertical with the torso, as long as it tips by less than
    FEET_TILT: joints estimated from weights tip an upright model's torso by a few degrees, and its feet
    would tip along."""
    result = Solution()
    (hips_s, top_s), (hips_t, top_t) = torso_ends(source, target), torso_ends(target, source)
    if top_t is None:
        top_t = torso_ends(target)[1]  # the model has no shoulders or neck at all (a bottom)
    if hips_t is None:
        raise LineUpError("Found no hips (thigh bones or groups) in the body")
    if top_t is None:
        raise LineUpError("Found no shoulders or neck in the body")
    scale = None
    if hips_s is None or top_s is None:
        # Half a body (a top without hips, or a bottom without shoulders) stands upright like the body, as big as
        # its arms or legs say, and lines up by the end it has.
        if top_s is not None:
            scale, result.half = _limb_scale(source, target, _ARM_SEGMENTS), "upper"
        elif hips_s is not None:
            scale, result.half = _limb_scale(source, target, _LEG_SEGMENTS), "lower"
        if scale is None:
            raise LineUpError("Found no hips (thigh bones or groups) in the model" if hips_s is None else
                              "Found no shoulders or neck in the model")
        if hips_s is None:
            hips_s = top_s - (top_t - hips_t) / scale
        else:
            top_s = hips_s + (top_t - hips_t) / scale
    frames = []
    shoulders = next(((a, b) for a, b in (("upperarm_l", "upperarm_r"), ("clavicle_l", "clavicle_r"))
                      if all(part in source and part in target for part in (a, b))), None)
    for joints, hips, top in ((source, hips_s, top_s), (target, hips_t, top_t)):
        lateral = np.zeros(3)
        for pair in (("thigh_l", "thigh_r"), shoulders):
            if pair is not None and all(part in source and part in target for part in pair):
                lateral = lateral + _unit(joints[pair[0]] - joints[pair[1]])
        if np.linalg.norm(lateral) < 1e-9:
            raise LineUpError("Found no left and right in the model")
        frames.append(_frame(top - hips, lateral))
    torso_rotation = frames[1] @ frames[0].T
    if scale is None:
        scale = np.linalg.norm(top_t - hips_t) / max(np.linalg.norm(top_s - hips_s), 1e-12)
    result.scale = float(scale)
    result.torso_length = float(np.linalg.norm(top_t - hips_t))
    forward = frames[0][:, 2]
    turned = torso_rotation @ forward
    result.turn = float(np.degrees(np.arctan2(forward[0] * turned[1] - forward[1] * turned[0],
                                              forward[0] * turned[0] + forward[1] * turned[1])))
    transforms, rotations, ramps = result.transforms, result.rotations, result.ramps
    transforms[TORSO] = affine(hips_s, hips_t, torso_rotation, scale)
    rotations[TORSO] = torso_rotation
    feet_rotation = torso_rotation
    if level:
        up = np.array((0.0, 0.0, 1.0))
        tipped = torso_rotation @ up
        if tipped[2] > np.cos(np.radians(FEET_TILT)):
            feet_rotation = swing(tipped, up) @ torso_rotation

    for part in PARTS[1:]:
        parent = PARENT[part]
        straight = None
        if part in DIGIT_PARTS and part in source and part not in target:
            # A finger segment the body doesn't have (FFXIV's thumbs have two) goes on along the body's finger;
            # of a finger the body has none of, along the finger's first segment.
            above = parent
            while above in DIGIT_PARTS and above not in target:
                above = PARENT[above]
            if above in DIGIT_PARTS:
                straight = _aim(target, above, None, source)
            elif parent in DIGIT_PARTS:
                finger, _segment, side = DIGIT_PARTS[part]
                first = digit_name(finger, 1, side)
                aim = _aim(source, first, tips) if first in source else None
                if aim is not None:
                    straight = rotations[first] @ _unit(aim)
        if (part not in source or part not in target) and straight is None:
            if part in source or part in target:
                result.missing.append(part)
            # Missing on either side: it moves with the part above it.
            transforms[part] = transforms[parent]
            rotations[part] = rotations[parent]
            if parent in ramps:
                ramps[part] = ramps[parent]
            continue
        pivot = source[part]
        after = NEXT.get(part)
        stretched = stretch and part in STRETCHED and after in source and after in target
        if stretch and part in STRETCHED and parent != TORSO and (parent not in source or parent not in target):
            base = target[part]  # nothing above stretched to it (no clavicle): it starts at the body's joint
        else:
            base = result.move(parent, pivot)
        rotation = rotations[parent]
        if part in UPRIGHT:
            rotation = torso_rotation
            if part in FEET:
                rotation = feet_rotation
        elif part not in SHOULDERS:
            aim = _aim(source, part, tips, target)
            wanted = straight if straight is not None else _aim(target, part, None, source)
            if stretched:
                wanted = target[after] - base  # from where it starts, at the body's next joint
            if aim is not None and wanted is not None:
                rotation = swing(rotations[parent] @ _unit(aim), _unit(wanted)) @ rotations[parent]
                if DIGIT_PARTS.get(part, (None, 0))[1] == 1:
                    result.fingers += 1
        transforms[part] = affine(pivot, base, rotation, scale)
        rotations[part] = rotation
        if stretched:
            _stretch(result, part, pivot, source[after], target[after])
        elif (stretch and part in STRETCHED and after in target and tips is not None and part in tips and
              parent in result.stretches and parent not in SHOULDERS):
            start, reach = apply_matrix(transforms[part], pivot), apply_matrix(transforms[part], tips[part])
            _stretch(result, part, pivot, tips[part], start + result.stretches[parent] * (reach - start))
    return result


def deform(points, part_weights, solution):
    """``points`` (world) moved by their parts (`Solution.move`), blended by ``part_weights`` (points x
    PARTS; unweighted points move with the torso)."""
    weights = part_weights.copy()
    weights[weights.sum(axis=1) <= 0.0, PART_INDEX[TORSO]] = 1.0
    result = np.zeros_like(points)
    for index, part in enumerate(PARTS):
        column = weights[:, index]
        used = column > 0.0
        if used.any():
            result[used] += column[used, None] * solution.move(part, points[used])
    return result


def _surface_offset(pairs):
    """How far a model's surface sits off the body's, from (body point, nearest model point, model normal)
    ``pairs``: the shift that best moves the body's points onto the model's surface planes (least squares,
    point to plane), in the directions they pin down; a tube can't tell a shift along itself."""
    body, model, normals = (np.array(column) for column in zip(*pairs))
    gaps = np.einsum("ij,ij->i", model - body, normals)
    keep = np.ones(len(gaps), dtype=bool)
    shift = np.zeros(3)
    for _round in range(2):
        # Least squares, then again without the worst fitting fifth (other parts, folds).
        n, g = normals[keep], gaps[keep]
        values, vectors = np.linalg.eigh(n.T @ n)
        pinned = values > 0.05 * values.max()
        shift = vectors[:, pinned] @ ((vectors[:, pinned].T @ (n.T @ g)) / values[pinned])
        residuals = np.abs(gaps - normals @ shift)
        keep = residuals <= np.percentile(residuals, 80)
    return shift


def refine_joints(source, target, points, tris, part_weights, body_points, rounds=REFINE_ROUNDS):
    """Correct joints estimated from weights (``source``) against the body's surface: line the model
    (``points``, triangles ``tris``, ``part_weights``) up with its joints on the body's (``target``), then
    wherever the model's surface around a body joint sits off the body's (``body_points``) as a whole,
    move that joint by as much. Only where the model covers the body closely around the joint (it's a
    body, or skin tight there), and only if that makes the offset go away: blending the parts reshapes a
    model around its joints a little, which moving a joint doesn't undo. Returns the corrected joints and
    how many were corrected."""
    joints = dict(source)
    hips, top = torso_ends(target)
    if hips is None or top is None or len(tris) == 0:
        return joints, 0
    size = np.linalg.norm(top - hips)
    radius, reach, slack = REFINE_RADIUS * size, REFINE_REACH * size, REFINE_SLACK * size
    samples = {}
    for part, joint in target.items():
        if part not in REFINED or part not in joints:
            continue
        near = np.flatnonzero(np.linalg.norm(body_points - joint, axis=1) < radius)
        if len(near) > REFINE_SAMPLES:
            near = near[np.linspace(0, len(near) - 1, REFINE_SAMPLES).astype(np.int64)]
        if len(near) >= 20:
            samples[part] = body_points[near]
    settled, last = set(), {}
    # The last round only checks the moves of the one before.
    for round_ in range(rounds + 1):
        solution = solve(joints, target, stretch=True, level=True)
        moved = deform(points, part_weights, solution)
        tree = BVHTree.FromPolygons(moved.tolist(), tris.tolist(), all_triangles=True)
        changed = dict(joints)
        for part, near in samples.items():
            if part in settled:
                continue
            pairs = []
            for point in near:
                location, normal, _index, _distance = tree.find_nearest(point, reach)
                if location is not None:
                    pairs.append((point, np.array(location), np.array(normal)))
            if len(pairs) < REFINE_COVERAGE * len(near):
                continue
            offset = _surface_offset(pairs)
            length = np.linalg.norm(offset)
            if part in last:
                before, previous = last.pop(part)
                if length > REFINE_SHRINK * previous:
                    # Moving the joint didn't take the offset away: it isn't the joint's. Put it back.
                    changed[part] = before
                    settled.add(part)
                    continue
            if round_ == rounds or length <= slack:
                continue
            # The model's point that ended up where its joint should be.
            goal = target[part] + offset * (length - slack) / length
            matrix = solution.transforms[part]
            last[part] = (joints[part], length)
            changed[part] = np.linalg.solve(matrix[:3, :3], goal - matrix[:3, 3])
        joints = changed
    corrected = [part for part in joints if np.linalg.norm(joints[part] - source[part]) > 1e-6]
    return joints, len(corrected)


# -----------------------------------------------------------------------------
# Placing the feet

# Rigs put the ankle's joint anywhere between the heel and the instep, and whatever is under a foot (a sole, a
# platform) comes on top: with the ankles' joints on the body's, a model's feet and shoes end up above or
# below the body's feet. So with Stretch Limbs the feet are laid on the body's feet as displayed
# (`place_feet`), and the shins stretch to where that puts the ankles. Both feet move alike, one the mirror
# image of the other: where a rig has its ankles is the same on both sides, and one answer from two feet is
# steadier than an answer each. Sizes are in torso lengths.
#
# The place is where the most of the body's foot lies on the model's (its skin, sock or shoe): a point on it
# counts fully, one FEET_CLOSE off it (5 mm on the Mannequin) three eighths and one twice as far not at all,
# read off a grid of FEET_CELL (3 mm) cells...
FEET_CELL = 0.007
FEET_CLOSE = 0.0115
# ...over moves this far sideways, front to back and up or down (4, 5 and 11 cm). The foot isn't turned: how
# much of the body's foot lies on it hardly changes over a few degrees, so the best turn is mostly chance.
FEET_REACH = (0.10, 0.12, 0.25)
# Points of the body's foot looked at, those of them for the first pass over all moves, and points of the
# model's foot at most.
FEET_SAMPLES = 800
FEET_COARSE = 300
FEET_MOST = 500000
# The first pass's best moves, up to FEET_PEAKS of them at least FEET_APART apart that lay FEET_RIVAL of what
# the best does on the feet, are each worked out, and the best of those wins. A foot smaller than the sock or
# shoe it goes in lies as well pushed up against its instep and heel as standing in it, and anywhere in
# between: so how much of the feet's soles lies on the model counts on top, FEET_STAND times. A foot's sole
# is where its skin faces more than 30° down (FEET_SOLE: how far down its normal points).
FEET_PEAKS = 5
FEET_APART = 0.03
FEET_RIVAL = 0.7
FEET_STAND = 0.2
FEET_SOLE = 0.5
# The feet move only if at least this share of the body's feet then lies on them, this much more than where
# the joints put them (feet that fit stay), and by at least FEET_LEAST (9 mm). What covers less doesn't say
# where it belongs by that: an anklet or a hem isn't a foot, shoes without a foot, sock or stocking in them cover a
# third of a foot (0.29 to 0.39) as well standing on their soles as pushed up under their uppers or sunk into
# them, and feet thinner or thicker than the body's lie on the most of it pushed against one side (which
# gains them 0.12 at most; the stockinged feet of outfits cover 0.42 to 0.66 and gain 0.18 or more).
FEET_COVERED = 0.40
FEET_GAIN = 0.15
FEET_LEAST = 0.02
# Shoes are placed by where the feet stand in them instead, when nothing covers FEET_COVERED. A foot stands on
# the lowest FEET_TREAD (15 mm) of its sole: the ball and toes in a heeled pose, most of the sole flat. At
# every place front to back the feet go to the height where the most of that lies on faces of the model that
# face up (an insole, the top of a platform: more than 30° up by the way its triangles wind). Nothing moves
# sideways: the joints put shoes within 7 mm there, and an empty shoe doesn't say more. It takes FEET_STANDING
# of it standing at the best of those places, FEET_GAIN more than stands as they are: heeled shoes reach 0.53
# to 0.73 under feet raised to a quarter of the Mannequin's heel pose or more and 0.31 to 0.43 under flat
# feet, where they mostly stay; socks and fishnets without shoes 0.30 at most.
FEET_TREAD = 0.035
FEET_STANDING = 0.40
# A foot stands on top of a closed shoe as well as in an open one. So a place counts only if the shoes hold
# the feet there: if at least this share of the feet's skin that faces level or up lies on the model (a
# strap, an upper, a heel's counter: 0.08 to 0.42 in the shoes measured, nothing on top of the closed shapes
# of the tests). Socks hold feet too, but feet don't stand in them (FEET_STANDING): those go by FEET_SOCK.
FEET_HELD = 0.03
# Of those places the one worth the most wins, as above, but together with its neighbours up to FEET_LOOSE
# (15 mm) either way. Front to back a shoe holds a foot loosely: what a place is worth is nearly the same along
# a stretch of them, sometimes at a rival elsewhere too, and which is best by a hair changes with the points
# looked at (by 2 and 6 cm on two shoes of nineteen). The middle of where the feet fit doesn't: 2 to 6 mm,
# 12 mm on one. It lies 0 to 9 mm front to back from where a stocking in the same shoe puts the feet as a
# rule, 14 mm at worst, the height within 5 mm.
FEET_LOOSE = 0.035
# What the feet don't stand in may be socks or stockings worn without shoes, made for feet posed another way
# than the body's: they cover 0.27 to 0.40 of feet whose heels are raised up to the whole heel pose more or less
# than theirs. Those go where the most of the feet lies on them after all, if at least FEET_SOCK of the feet's
# soles does, not counting what lies on faces that face up (an insole: where feet stand, the rule above
# decides), and as much of their skin that faces level or up. Socks reach 0.30 of both on feet half the heel
# pose off theirs and 0.25 at three quarters; off by all of it they reach 0.22 and stay. An anklet, a cuff or a
# hem reaches 0.15, feet thinner or thicker than the body's lie on it by their soles alone (0.05 of their tops),
# and what's left of the soles of flat feet in heeled shoes beside their insoles is 0.17 at most.
# A closed shoe with no insole to stand on reads like a sock, though: a flat forefoot lies in a high heel's
# toe box as well (0.30), 6 to 7 cm in front of where the joints put the shoe, and the shin would lean after
# it. Working the place out can lead that far, past the moves looked at (FEET_REACH: 5 cm front to back),
# which a third of the feet isn't enough to go by; socks go 2 to 3 cm. So their place has to be in reach.
FEET_SOCK = 0.25


def _surface_samples(points, tris, spacing, most, normals=False):
    """Points spread evenly over the triangles ``tris`` of ``points``, ``spacing`` apart and ``most`` at most,
    the same ones every time; none for triangles without area. With ``normals``, also the unit normal of the
    triangle each lies on."""
    a, b, c = (points[tris[:, k]] for k in range(3))
    facing = np.cross(b - a, c - a)
    area = np.cumsum(0.5 * np.linalg.norm(facing, axis=1))
    if not len(area) or area[-1] <= 0.0:
        return (np.zeros((0, 3)), np.zeros((0, 3))) if normals else np.zeros((0, 3))
    count = int(min(np.ceil(area[-1] / (spacing * spacing)), most))
    k = np.arange(count)
    which = np.minimum(np.searchsorted(area, (k + 0.5) * area[-1] / count), len(tris) - 1)
    # A low discrepancy sequence over the unit square, folded onto the triangle.
    u, v = (0.5 + k * 0.7548776662466927) % 1.0, (0.5 + k * 0.5698402909980532) % 1.0
    flip = u + v > 1.0
    u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
    samples = a[which] + u[:, None] * (b[which] - a[which]) + v[:, None] * (c[which] - a[which])
    if not normals:
        return samples
    return samples, facing[which] / np.maximum(np.linalg.norm(facing[which], axis=1), 1e-12)[:, None]


def _closeness(samples, low, shape, cell, soft):
    """How close the middle of each cell of a grid (``shape`` cells of size ``cell``, from its corner ``low``)
    lies to the nearest of ``samples``: 1 on it, falling to 0 at twice ``soft`` away."""
    index = np.floor((samples - low) / cell).astype(np.int64)
    inside = ((index >= 0) & (index < shape)).all(axis=1)
    index, samples = index[inside], samples[inside]
    # One sample a cell is enough.
    _cells, first = np.unique(np.ravel_multi_index(index.T, shape), return_index=True)
    index, samples = index[first], samples[first]
    span = int(np.ceil(2.0 * soft / cell))
    padded = tuple(int(n) + 2 * span for n in shape)
    squared = np.full(int(np.prod(padded)), np.inf)
    flat = np.ravel_multi_index((index + span).T, padded)
    off = low + (index + 0.5) * cell - samples
    steps = range(-span, span + 1)
    for i, j, k in ((i, j, k) for i in steps for j in steps for k in steps):
        if i * i + j * j + k * k <= (span + 0.5) ** 2:
            at = flat + (i * padded[1] + j) * padded[2] + k
            squared[at] = np.minimum(squared[at], ((off + np.array((i, j, k)) * cell) ** 2).sum(axis=1))
    squared = squared.reshape(padded)[span:-span, span:-span, span:-span]
    # 1 / (1 + (distance / soft)^2), lowered so it reaches 0 at twice soft.
    return np.maximum((1.0 / (1.0 + squared / (soft * soft)) - 0.2) / 0.8, 0.0)


def _lying_on(points, tris, foot, size):
    """A function telling how much each of some points (... x 3) lies on a model's foot (triangles ``tris`` of
    ``points``: the surface of its foot, sock or shoe): 1 on it, falling to 0 at twice FEET_CLOSE off it. It
    reads a grid holding ``foot`` (points of the body's foot) moved as far as the reach (FEET_REACH), a cell
    to spare, and tells 0 outside it: the model's foot moving one way is the body's moving the other.
    ``size`` is the body's torso length."""
    cell, soft = FEET_CELL * size, FEET_CLOSE * size
    steps = np.ceil(np.array(FEET_REACH) * size / cell).astype(np.int64)
    low = foot.min(axis=0) - (steps + 1) * cell
    shape = np.ceil((foot.max(axis=0) - low) / cell).astype(np.int64) + steps + 2
    field = _closeness(_surface_samples(points, tris, cell / np.sqrt(2.0), FEET_MOST), low, shape, cell, soft)

    def lying(queries):
        index = np.floor((queries - low) / cell).astype(np.int64)
        inside = ((index >= 0) & (index < shape)).all(axis=-1)
        index[~inside] = 0
        return field[index[..., 0], index[..., 1], index[..., 2]] * inside

    return lying


def place_feet(points, tris, part_weights, body_points, body_tris, body_labels, target, size, feet=FEET):
    """Where the ``feet`` of a lined-up model (``points``, ``tris``, ``part_weights``) belong on those of the
    body as displayed (``body_points``, ``body_tris``; ``body_labels``: part index of each body point; its
    joints ``target``, its torso length ``size``). Returns foot -> (shift, covered): the move of the model's
    foot, the second foot's being the first's mirrored, and how much of the body's foot then lies on it (0 to
    1, see FEET_CLOSE). It's the move that lays the most of them on it, their soles counting more
    (FEET_STAND). Empty when the feet lie on the model's (FEET_COVERED) no more than as they are (FEET_GAIN),
    and when the move is too small to mean anything (FEET_LEAST). Where no move in reach (FEET_REACH) lays
    enough of them on it, shoes with no foot in them are placed by where the body's feet stand in them, not
    sideways (covered is then how much of what the foot stands on does; FEET_TREAD, FEET_STANDING,
    FEET_HELD, FEET_LOOSE), and socks worn without shoes by that first move after all, if it's in reach and
    lays enough of the feet's soles and tops alike on them (FEET_SOCK); anything else stays. A model's foot
    is what's weighted most to its foot bones, of all its meshes together."""
    cell = FEET_CELL * size
    labels = np.argmax(part_weights, axis=1)
    sides = []
    for part in feet:
        index = PART_INDEX[part]
        own = tris[(labels[tris] == index).all(axis=1)]
        foot, out = _surface_samples(body_points, body_tris[(body_labels[body_tris] == index).all(axis=1)],
                                     cell / 4.0, FEET_SAMPLES, normals=True)
        if not len(own) or not len(foot):
            continue
        # Out of the foot, whichever way its triangles wind.
        if ((foot - foot.mean(axis=0)) * out).sum() < 0.0:
            out = -out
        # The second foot's moves are the first's, mirrored in the upright plane between the two ankles.
        mirror = np.eye(3)
        if sides:
            across = (target[part] - target[sides[0]["part"]]) * (1.0, 1.0, 0.0)
            across /= max(np.linalg.norm(across), 1e-12)
            mirror -= 2.0 * np.outer(across, across)
        sole = foot[out[:, 2] < -FEET_SOLE]
        sides.append({"part": part, "mirror": mirror, "own": own, "lying": _lying_on(points, own, foot, size),
                      "all": foot, "few": _evenly(foot, FEET_COARSE), "sole": sole if len(sole) else foot,
                      "top": foot[out[:, 2] > 0.0]})
    if not sides:
        return {}

    def covered(shifts, what, on="lying"):
        """For each foot (a row) and each of ``shifts`` (moves of the first foot): how much of its points
        ``what`` lies on the model's foot once that has moved (``on`` "standing": on its faces that face
        up)."""
        rows = []
        for side in sides:
            chunks = np.array_split(shifts @ side["mirror"], max(len(shifts) // 512, 1))
            rows.append(np.concatenate([side[on](side[what][None] - chunk[:, None]).mean(axis=1)
                                        for chunk in chunks]))
        return np.array(rows)

    def worth(shifts):
        """What each of ``shifts`` is worth: how much of the feet then lies on the model's, and FEET_STAND
        times how much of their soles."""
        return (covered(shifts, "all") + FEET_STAND * covered(shifts, "sole")).mean(axis=0)

    def climb(value, shift, ways):
        """From ``shift`` to the best move near it by ``value``: by steps of a cell along ``ways``, halved
        whenever none makes it better, down to a quarter. Returns (its value, the move)."""
        step, most = cell, float(value(shift[None])[0])
        while step >= cell / 4.0:
            shifts = shift + ways * step
            found = value(shifts)
            top = int(np.argmax(found))
            if found[top] > most + 1e-9:
                most, shift = float(found[top]), shifts[top]
            else:
                step /= 2.0
        return most, shift

    # The first pass: every move by whole cells, two at a time, with a few points of each foot.
    steps = np.ceil(np.array(FEET_REACH) * size / cell).astype(np.int64)
    grid = np.stack(np.meshgrid(*[np.arange(-(n // 2) * 2, n + 1, 2) for n in steps], indexing="ij"),
                    axis=-1).reshape(-1, 3) * cell
    shares = covered(grid, "few").mean(axis=0)
    rival = FEET_RIVAL * shares.max()
    neighbours = np.stack(np.meshgrid(*(np.arange(-1, 2),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    peaks = []
    for _peak in range(FEET_PEAKS):
        start = int(np.argmax(shares))
        if shares[start] <= 0.0 or shares[start] < rival:
            break
        shares[np.abs(grid - grid[start]).max(axis=1) <= FEET_APART * size] = -1.0
        peaks.append(climb(worth, grid[start], neighbours))
    if not peaks:
        return {}
    _most, shift = max(peaks, key=lambda peak: peak[0])
    # Per foot: how much of it lies on the model's after the move, and as they are.
    shares = covered(np.stack((shift, np.zeros(3))), "all")
    share, before = shares.mean(axis=0)
    laid = {side["part"]: (shift @ side["mirror"], float(each)) for side, each in zip(sides, shares[:, 0])}
    if np.linalg.norm(shift) < FEET_LEAST * size or share - before < FEET_GAIN:
        laid = {}
    if share >= FEET_COVERED:
        return laid

    # Shoes with no foot in them: where the feet stand.
    for side in sides:
        a, b, c = (points[side["own"][:, k]] for k in range(3))
        facing = np.cross(b - a, c - a)
        up = side["own"][facing[:, 2] > FEET_SOLE * np.linalg.norm(facing, axis=1)]
        side["standing"] = _lying_on(points, up, side["all"], size)
        side["tread"] = side["sole"][side["sole"][:, 2] <= side["sole"][:, 2].min() + FEET_TREAD * size]

    def stood(shifts):
        """How much of what the feet stand on lies on faces of the model that face up, for each of ``shifts``."""
        return covered(shifts, "tread", "standing").mean(axis=0)

    # Places front to back (rows), a cell apart, and heights (columns), two apart, none sideways: at every
    # place the height the feet stand best at, worked out to a quarter of a cell.
    ahead = np.arange(-steps[1], steps[1] + 1) * cell
    above = np.arange(-(steps[2] // 2) * 2, steps[2] + 1, 2) * cell
    line = np.stack(np.meshgrid((0.0,), ahead, above, indexing="ij"), axis=-1)[0]
    heights = np.argmax(stood(line.reshape(-1, 3)).reshape(line.shape[:2]), axis=1)
    upward = np.array(((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)))
    places = np.array([climb(stood, place, upward)[1] for place in line[np.arange(len(line)), heights]])
    # Places where the model doesn't hold the feet at that height don't count.
    standing = stood(places) * (covered(places, "top").mean(axis=0) >= FEET_HELD)
    most = float(standing.max())
    if most < FEET_STANDING or most - float(stood(np.zeros((1, 3)))[0]) < FEET_GAIN:
        # Nothing the feet stand in. Socks go where the most of the feet lies on them, as worked out above,
        # if that's in reach.
        sole, top, under = (float(covered(shift[None], *what).mean())
                            for what in (("sole",), ("top",), ("sole", "standing")))
        within = (np.abs(shift) <= np.array(FEET_REACH) * size).all()
        return laid if within and min(sole - under, top) >= FEET_SOCK else {}
    near = np.ones(2 * int(round(FEET_LOOSE * size / cell)) + 1)
    valued = np.convolve(np.where(standing > 0.0, worth(places), 0.0), near, mode="same")
    shift = places[int(np.argmax(np.where(standing > 0.0, valued, -1.0)))]
    if np.linalg.norm(shift) < FEET_LEAST * size:
        return {}
    shares = covered(shift[None], "tread", "standing")
    return {side["part"]: (shift @ side["mirror"], float(each)) for side, each in zip(sides, shares[:, 0])}


# -----------------------------------------------------------------------------
# Fitting the shape

# Fit Shape matches the model's surface with the body's where they're this close (in torso lengths: 5 cm on
# the Mannequin)...
FIT_REACH = 0.12
# ...pulling the less the farther apart they are. Where the model lies outside the body, a gap this wide
# (1 cm) pulls a quarter as hard as a small one, so what hangs loose (a skirt, a puffy sleeve) hardly pulls
# in...
FIT_SOFT = 0.025
# ...while where it's inside the body, or the body pokes out of it, a gap this wide (3 cm) does, and
# FIT_INSIDE times harder: the model ends up around the body, not in it.
FIT_SOFT_INSIDE = 0.07
FIT_INSIDE = 3.0
# Matched surfaces face the same way within 60°, and lie off each other mostly along their normals (a point
# past an open edge, like a sleeve's end, lies off sideways).
FIT_FACING = 0.5
FIT_ALONG = 0.6
# Points of the model, and of the body, matched per round at most; rounds of matching and moving, unless no
# point moves more than FIT_SETTLED (in torso lengths) in one.
FIT_SAMPLES = 8000
FIT_ROUNDS = 4
FIT_SETTLED = 0.001
# Parts left out of the matching: the model's face isn't the body's neck, and heels aren't flat feet. Each
# moves as one piece, keeping its size, as the parts it joins pull it.
FIT_SKIPPED = (HEAD, "foot_l", "foot_r")
# What a bone's change costs, against how far it moves the bone's points (see `fit_shape`): lengthening is
# dear, since the joints already set the lengths; turning, moving and a thicker or thinner girth are
# cheap...
FIT_LENGTH = 3.0
FIT_TURN = 0.05
FIT_SHIFT = 0.05
FIT_GIRTH = 0.05
# ...and where weights change along an edge, its ends move by different blends of the bones' changes, so the
# edge stretches by the difference: stretching by a share of its length costs as much as a gap of that share
# of FIT_BLEND torso lengths (4 cm). Bones meeting at a sharp seam then move alike, so the mesh doesn't
# crease or tear there, while bones blending over a wide band can move apart a little.
FIT_BLEND = 0.1
# A bone matched at fewer points than this costs as much to change as if it were matched at this many, and
# one shorter or thinner than this (in torso lengths: 2 cm) as if it were this big, so small bones (jiggle
# bones, fingers) don't swing about.
FIT_LEAST = 5.0
FIT_LEVER = 0.05
# Past these, changes cost more and more (as the square of how far past they are), and past half again as
# much they stop: lengthening (a share), girth (a share), turns (radians: 6°) and moves (torso lengths:
# 3.4 cm). A finger's bone in a loop around the body's finger doesn't grow to twice its girth.
FIT_LIMITS = (0.1, 0.3, 0.1, 0.08)
# Loose parts no bigger than this across (in torso lengths: 4 cm) keep their shape, as with Resize: gems,
# studs, buttons and rings move the rigid way closest to how their bones changed.
FIT_RIGID = 0.1

# Parts whose points a part's points may match on the other mesh: itself, the part it hangs from, and those
# hanging from it.
_NEAR = {PART_INDEX[part]: {PART_INDEX[part]} for part in PARTS}
for _child, _parent in PARENT.items():
    _NEAR[PART_INDEX[_child]].add(PART_INDEX[_parent])
    _NEAR[PART_INDEX[_parent]].add(PART_INDEX[_child])


class ShapeFit:
    """How Fit Shape changes a model: each fitted vertex group (``names``), a bone, turns about the middle of
    its points on the body (``centers``), scales from there along and across its part's axes (``axes``:
    columns along, across, and the third way), and moves: ``changes`` holds per group the three scales
    (less one), three turns (radians, about the axes) and the move. Scaling across reaches only as far as the
    body does around the middle (``reach``, both ways across): points farther out, like a skirt around the
    hips, move out as far as the body's surface does instead of further. The model's points move by the
    blend of their groups' changes, weighted as an armature bends them. ``before`` and ``after`` are how far
    apart the matched surfaces were and are (median, in metres)."""

    def __init__(self, names, centers, axes, reach):
        self.names = list(names)
        self.index = {name: k for k, name in enumerate(self.names)}
        self.centers, self.axes, self.reach = centers, axes, reach
        self.changes = np.zeros((len(self.names), 9))
        self.before = self.after = 0.0

    def offsets(self, groups, points):
        """How far each of ``points`` moves with its group (``groups``: index of each point's)."""
        axes, changes = self.axes[groups], self.changes[groups]
        local = np.einsum("nji,nj->ni", axes, points - self.centers[groups])
        # Past the body's reach around the middle, scaling across moves points as far as it moves those there.
        past = np.sqrt(((local[:, 1:] / self.reach[groups]) ** 2).sum(axis=1))
        reached = local.copy()
        reached[:, 1:] /= np.maximum(past, 1.0)[:, None]
        local = changes[:, :3] * reached + np.cross(changes[:, 3:6], local)
        return np.einsum("nij,nj->ni", axes, local) + changes[:, 6:]

    def move(self, points, weights):
        """``points`` moved by their groups' changes (``weights``: a Weights of them, over any groups)."""
        column = np.array([self.index.get(name, -1) for name in weights.names], dtype=np.int64)
        group = column[weights.group] if len(column) else np.zeros(0, dtype=np.int64)
        used = group >= 0
        vertex, group, weight = weights.vertex[used], group[used], weights.weight[used]
        offsets = self.offsets(group, np.asarray(points, dtype=np.float64)[vertex])
        result = np.array(points, dtype=np.float64)
        for axis in range(3):
            result[:, axis] += np.bincount(vertex, weight * offsets[:, axis], minlength=len(result))
        return result

    def move_point(self, name, point):
        """``point`` (a bone's head or tail) moved by group ``name``'s change, if it has one."""
        k = self.index.get(name)
        if k is None:
            return point
        return point + self.offsets(np.array([k]), np.asarray(point, dtype=np.float64)[None])[0]

    def rotation(self, name):
        """The turn in group ``name``'s change (3x3), for its bone's roll."""
        k = self.index.get(name)
        if k is None:
            return np.eye(3)
        axes, changes = self.axes[k], self.changes[k]
        linear = axes @ (np.diag(changes[:3]) + _skew(changes[3:6])) @ axes.T
        u, _values, vt = np.linalg.svd(np.eye(3) + linear)
        if np.linalg.det(u @ vt) < 0.0:
            u[:, -1] = -u[:, -1]
        return u @ vt


def _skew(vector):
    return np.array(((0.0, -vector[2], vector[1]), (vector[2], 0.0, -vector[0]), (-vector[1], vector[0], 0.0)))


def _fit_frames(target):
    """Axes of each part (part index -> 3x3; columns along the part, across it, and the third way), as the
    body's joints point it. The torso's axes (up, left, forward) serve the torso, neck, head and feet."""
    hips, top = torso_ends(target)
    lateral = np.zeros(3)
    for a, b in (("thigh_l", "thigh_r"), ("upperarm_l", "upperarm_r")):
        if a in target and b in target:
            lateral = lateral + _unit(target[a] - target[b])
    torso = _frame(top - hips, lateral)
    axes, frames = {}, {}
    for part in PARTS:
        aim = None
        if part not in UPRIGHT:
            aim = _aim(target, part) if part in target else None
            if aim is None or np.linalg.norm(aim) < 1e-9:
                aim = axes.get(PARENT.get(part))  # a segment the body lacks: along the one before
        axes[part] = None if aim is None or np.linalg.norm(aim) < 1e-9 else _unit(aim)
        a = axes[part]
        if a is None:
            frames[PART_INDEX[part]] = torso
            continue
        b = lateral - a * np.dot(lateral, a)
        if np.linalg.norm(b) < 1e-6:
            b = torso[:, 2] - a * np.dot(torso[:, 2], a)
        b = _unit(b)
        frames[PART_INDEX[part]] = np.column_stack((a, b, np.cross(a, b)))
    return frames


def _triangle_parts(tris, labels):
    """Part of each triangle: its first corner's, unless the other two share another."""
    a, b, c = labels[tris[:, 0]], labels[tris[:, 1]], labels[tris[:, 2]]
    return np.where((b == c) & (a != b), b, a)


def _evenly(indices, count):
    """At most ``count`` of ``indices``, evenly spread."""
    if len(indices) <= count:
        return indices
    return indices[np.linspace(0, len(indices) - 1, count).astype(np.int64)]


class _PartTrees:
    """Nearest points on a mesh (``tris``; ``usable``: which triangles count) for points of given parts: per
    part a BVH tree of the triangles of the parts it may match (``labels``: part of each triangle), or one tree
    for all when the parts aren't known (``labels`` None, parts -1). The triangles are chosen once; `build`
    makes the trees on the mesh's points, again whenever they move."""

    def __init__(self, tris, labels, parts, usable):
        self.trees, self.faces, self.polygons = {}, {}, {}
        for part in ([-1] if labels is None else parts):
            chosen = usable if labels is None else usable & np.isin(labels, list(_NEAR[part]))
            chosen = np.flatnonzero(chosen)
            if len(chosen):
                self.faces[part] = chosen
                self.polygons[part] = tris[chosen].tolist()

    def build(self, points):
        """The trees on the mesh's ``points`` (a list: every point, so the triangles keep their numbers; the
        points they don't use change nothing). Returns itself."""
        self.trees = {part: BVHTree.FromPolygons(points, polygons, all_triangles=True)
                      for part, polygons in self.polygons.items()}
        return self

    def nearest(self, queries, parts, reach):
        """The nearest point within ``reach`` to each of ``queries`` (whose parts are ``parts``): (location,
        triangle; -1 where there's none)."""
        location = np.zeros((len(queries), 3))
        face = np.full(len(queries), -1, dtype=np.int64)
        for part in np.unique(parts):
            tree = self.trees.get(int(part))
            if tree is None:
                continue
            faces = self.faces[int(part)]
            for index in np.flatnonzero(parts == part):
                hit, _normal, triangle, _distance = tree.find_nearest(queries[index], reach)
                if hit is not None:
                    location[index] = hit
                    face[index] = faces[triangle]
        return location, face


def _match(trees, points, tris, normals, queries, parts, query_normals, reach, size):
    """Match ``queries`` (of ``parts``, facing ``query_normals``) with the nearest points of a mesh
    (``points``, ``tris``, ``normals``; searched by ``trees``) that face the same way and lie off them along
    the mesh's normal. Returns the matched queries' indices, their triangles' corners, the barycentric
    coordinates in them, the mesh's normal there, and how far the mesh lies out from each query along it."""
    location, face = trees.nearest(queries, parts, reach)
    found = np.flatnonzero(face >= 0)
    corners = tris[face[found]]
    bary = fitting._barycentric(location[found], *(points[corners[:, k]] for k in range(3)))
    normal = (bary[:, :, None] * normals[corners]).sum(axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    offset = location[found] - queries[found]
    gap = (offset * normal).sum(axis=1)
    good = ((query_normals[found] * normal).sum(axis=1) > FIT_FACING) & (
        np.abs(gap) >= FIT_ALONG * np.linalg.norm(offset, axis=1) - 1e-4 * size)
    return found[good], corners[good], bary[good], normal[good], gap[good]


def _conjugate_gradient(rows, columns, blocks, rhs, start, iterations=400, tolerance=1e-7):
    """Solve a symmetric block sparse system (``blocks``: n x 9 x 9 at ``rows``, ``columns``, sorted by row;
    every row with its diagonal block) for ``rhs`` (groups x 9), from ``start``, preconditioned by the
    diagonal blocks."""
    firsts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    owners = rows[firsts]
    diagonal = np.linalg.inv(blocks[rows == columns][np.argsort(rows[rows == columns])])

    def times(vector):
        result = np.zeros_like(vector)
        result[owners] = np.add.reduceat(np.einsum("nij,nj->ni", blocks, vector[columns]), firsts, axis=0)
        return result

    solution = start.copy()
    residual = rhs - times(solution)
    step = np.einsum("gij,gj->gi", diagonal, residual)
    direction = step.copy()
    product = (residual * step).sum()
    scale = max(np.sqrt((rhs * rhs).sum()), 1e-30)
    for _iteration in range(iterations):
        if np.sqrt((residual * residual).sum()) < tolerance * scale:
            break
        change = times(direction)
        alpha = product / max((direction * change).sum(), 1e-300)
        solution += alpha * direction
        residual -= alpha * change
        step = np.einsum("gij,gj->gi", diagonal, residual)
        product, before = (residual * step).sum(), product
        direction = step + (product / max(before, 1e-300)) * direction
    return solution


def fit_shape(points, tris, weights, group_parts, body_points, body_tris, body_labels, target, size, placed=()):
    """Fit Shape: change each vertex group of a lined-up model (``points``, triangles ``tris``, ``weights``;
    ``group_parts``: group name -> part) a little, so its surface lies closer on the body's (``body_points``,
    ``body_tris``; ``body_labels``: part index of each body point, or None) without bending its details. Each
    group, a bone, scales along and across its part (the way the body's joints ``target`` point it), turns and
    moves, and its points follow, blended by their weights like an armature bends them. ``size`` is the body's
    torso length; ``placed`` are the feet laid on the body's (`place_feet`), which stay where they are. Returns
    a ShapeFit, or None without groups to fit.

    Surfaces are matched both ways, each point of the model with the nearest point of the body and each point
    of the body with the nearest of the model, within reach and only between the same or neighbouring parts
    (a thigh's inside never matches the other thigh). A point of the model outside the body is matched only
    where no other layer of the model lies between them, so a jacket isn't pulled into the shirt under it. The
    changes are then those that best close the gaps along the surfaces' normals (least squares, the gaps
    weighted as FIT_SOFT and FIT_INSIDE say), against what each change costs (FIT_LENGTH to FIT_GIRTH,
    FIT_LEAST to FIT_LIMITS) and how much the changes of neighbouring bones stretch the edges between them
    (FIT_BLEND). Rounds of matching and solving repeat as the surfaces close in.

    Each group's change is 9 numbers: how much it lengthens, and widens across its part both ways; how much it
    twists about its part and bends to either side; and how far it moves. They're solved together for all
    groups, in the few rounds, by conjugate gradients over the groups' 9 x 9 blocks."""
    names = weights.names
    mass = weights.mass()
    fitted = np.array([k for k, name in enumerate(names) if name in group_parts and mass[k] > 0.0], dtype=np.int64)
    count = len(fitted)
    if count == 0 or len(tris) == 0 or len(body_tris) == 0 or len(points) == 0:
        return None
    column = np.full(len(names), -1, dtype=np.int64)
    column[fitted] = np.arange(count)
    # Each point's fitted groups and weights, side by side.
    group = column[weights.group]
    kept = group >= 0
    vertex, group, weight = weights.vertex[kept], group[kept], weights.weight[kept]
    order = np.argsort(vertex, kind="stable")
    vertex, group, weight = vertex[order], group[order], weight[order]
    slot = np.arange(len(vertex)) - np.searchsorted(vertex, vertex)
    slots = int(slot.max()) + 1 if len(slot) else 1
    slot_group = np.full((len(points), slots), -1, dtype=np.int64)
    slot_weight = np.zeros((len(points), slots))
    slot_group[vertex, slot] = group
    slot_weight[vertex, slot] = weight
    part_weights = weights.by_part(group_parts)
    labels = np.where(part_weights.sum(axis=1) > 0.0, np.argmax(part_weights, axis=1), -1)

    # Each group turns about the middle of its own points that lie within the body's reach around its part
    # (95 % of the body's points of the part, across the part's axis), scales from there along and across
    # the part's axes, across only as far as the body reaches around that middle, and moves. A skirt weighted
    # to a thigh then neither pulls the thigh's middle out to it nor grows with the thigh. Groups of parts the
    # body has no points of go by all their points, reaching twice as far as those spread.
    frames = _fit_frames(target)
    part_of = np.array([PART_INDEX[group_parts[names[k]]] for k in fitted])
    axes = np.array([frames[part] for part in part_of])
    total = np.maximum(np.bincount(group, weight, minlength=count), 1e-12)
    centers = np.column_stack([np.bincount(group, weight * points[vertex, k], minlength=count)
                               for k in range(3)]) / total[:, None]
    local = np.einsum("nji,nj->ni", axes[group], points[vertex] - centers[group])
    extent = np.column_stack([2.0 * np.sqrt(np.bincount(group, weight * local[:, k] ** 2, minlength=count) / total)
                              for k in (1, 2)])
    by_group = np.argsort(group, kind="stable")
    bounds = np.searchsorted(group[by_group], np.arange(count + 1))
    for part in np.unique(part_of):
        own = body_points[body_labels == part] if body_labels is not None else ()
        if len(own) < 20:
            continue
        members = np.flatnonzero(part_of == part)
        frame = axes[members[0]][:, 1:]
        body_across = own @ frame
        middle = body_across.mean(axis=0)
        reach = np.maximum(np.percentile(np.abs(body_across - middle), 95, axis=0), 1e-6)
        for g in members:
            entries = by_group[bounds[g]:bounds[g + 1]]
            held, share = points[vertex[entries]], weight[entries]
            inside = (((held @ frame - middle) / reach) ** 2).sum(axis=1) <= 1.0
            if share[inside].sum() >= 0.1 * share.sum():
                centers[g] = (share[inside, None] * held[inside]).sum(axis=0) / share[inside].sum()
            extent[g] = np.percentile(np.abs(body_across - centers[g] @ frame), 95, axis=0)
    # The groups of a part that isn't matched (the head, a foot) change together, as one piece about the
    # middle of all their points (``shared``: the variable each group's change is): the parts they join pull
    # them along, and nothing within them stretches, say where a shoe's toes meet its heel.
    shared = np.arange(count)
    for part in (PART_INDEX[name] for name in FIT_SKIPPED):
        members = np.flatnonzero(part_of == part)
        if len(members) > 1:
            held = np.isin(group, members)
            centers[members] = (weight[held, None] * points[vertex[held]]).sum(axis=0) / weight[held].sum()
            extent[members] = extent[members].max(axis=0)
            shared[members] = members[0]
    kinds, shared = np.unique(shared, return_inverse=True)
    least = FIT_LEVER * size
    extent = np.maximum(extent, least)
    # What each change costs per matched point: how far it moves the group's own points on average, a
    # lengthening by how far along they lie, a girth change by how far across (as far as it reaches), a twist
    # by that unreached, a bend by how far off the middle. So a long chain hanging from a small bone (a silk
    # drape off a wrist) doesn't swing about it for a millimetre at its top.
    local = np.einsum("nji,nj->ni", axes[group], points[vertex] - centers[group])
    reached = local[:, 1:] / np.maximum(np.sqrt(((local[:, 1:] / extent[group]) ** 2).sum(axis=1)), 1.0)[:, None]

    def spread(values):
        return np.maximum(np.sqrt(np.bincount(group, weight * values, minlength=count) / total), least) ** 2

    costs = np.column_stack((FIT_LENGTH * spread(local[:, 0] ** 2), FIT_GIRTH * spread(reached[:, 0] ** 2),
                             FIT_GIRTH * spread(reached[:, 1] ** 2),
                             FIT_TURN * spread(local[:, 1] ** 2 + local[:, 2] ** 2),
                             FIT_TURN * spread(local[:, 0] ** 2 + local[:, 2] ** 2),
                             FIT_TURN * spread(local[:, 0] ** 2 + local[:, 1] ** 2), np.full((count, 3), FIT_SHIFT)))
    # Parts that aren't matched keep their size: a shoe follows the ankle without swelling with the calf.
    costs[np.isin(part_of, [PART_INDEX[name] for name in FIT_SKIPPED]), :3] *= 1000.0
    # Feet don't turn with what pulls them along either (a shin twisting onto the body's calf), and those laid on
    # the body's feet stay there.
    costs[np.isin(part_of, [PART_INDEX[name] for name in FEET]), 3:6] *= 1000.0
    costs[np.isin(part_of, [PART_INDEX[name] for name in placed]), 6:] *= 1000.0
    limits = np.array((FIT_LIMITS[0], FIT_LIMITS[1], FIT_LIMITS[1], FIT_LIMITS[2], FIT_LIMITS[2], FIT_LIMITS[2],
                       FIT_LIMITS[3] * size, FIT_LIMITS[3] * size, FIT_LIMITS[3] * size))
    # From a group's 9 numbers to its change as a matrix about the origin, x -> x + M x + u (12 numbers: M row
    # by row, then u): M = axes (scales + twist and bends) axes^T, u = move - M middle.
    to_affine = np.zeros((count, 12, 9))
    for k in range(3):
        to_affine[:, :9, k] = np.einsum("gi,gj->gij", axes[:, :, k], axes[:, :, k]).reshape(count, 9)
        to_affine[:, :9, 3 + k] = np.einsum("gik,kl,gjl->gij", axes, _skew(np.eye(3)[k]), axes).reshape(count, 9)
    to_affine[:, 9:, 6:] = np.eye(3)
    for r in range(3):
        to_affine[:, 9 + r, :6] -= np.einsum("gs,gsk->gk", centers, to_affine[:, 3 * r:3 * r + 3, :6])

    # Blending: where weights change along an edge, its ends move by different blends of the groups' changes,
    # and it stretches by the groups' changes at its middle times how much each group's weight changes along
    # it (their sum). Per pair of groups changing along the same edges, the sum over those edges of the
    # products (12 x 12, about the origin): the edges' stretch, squared and summed, is then a sum over pairs.
    ends = np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1)
    edges = np.unique(ends[:, 0] * len(points) + ends[:, 1])
    edges = np.column_stack((edges // len(points), edges % len(points)))
    entry_edge = np.tile(np.arange(len(edges)), 2 * slots)
    entry_group = np.concatenate([slot_group[edges[:, end], s] for end in (0, 1) for s in range(slots)])
    entry_change = np.concatenate([(1.0 - 2.0 * end) * slot_weight[edges[:, end], s]
                                   for end in (0, 1) for s in range(slots)])
    valid = entry_group >= 0
    keys, key_of = np.unique(entry_edge[valid] * count + entry_group[valid], return_inverse=True)
    change = np.bincount(key_of, entry_change[valid], minlength=len(keys))
    changing = np.abs(change) > 1e-4
    edge_of, group_of, change = keys[changing] // count, keys[changing] % count, change[changing]
    starts = np.flatnonzero(np.r_[True, edge_of[1:] != edge_of[:-1]]) if len(edge_of) else np.zeros(0, np.int64)
    sizes = np.diff(np.r_[starts, len(edge_of)])
    repeat = np.repeat(sizes, sizes)
    one = np.repeat(np.arange(len(edge_of)), repeat)
    other = (np.repeat(np.repeat(starts, sizes), repeat) + np.arange(len(one)) -
             np.repeat(np.cumsum(repeat) - repeat, repeat))
    product = change[one] * change[other]
    middle = (points[edges[edge_of[one], 0]] + points[edges[edge_of[one], 1]]) / 2.0
    blend_pairs, pair_of = np.unique(group_of[one] * count + group_of[other], return_inverse=True)
    s0 = np.bincount(pair_of, product, minlength=len(blend_pairs))
    s1 = np.column_stack([np.bincount(pair_of, product * middle[:, k], minlength=len(blend_pairs)) for k in range(3)])
    s2 = np.stack([np.column_stack([np.bincount(pair_of, product * middle[:, k] * middle[:, m],
                                                minlength=len(blend_pairs)) for m in range(3)]) for k in range(3)],
                  axis=1)
    blend = np.zeros((len(blend_pairs), 12, 12))
    for r in range(3):
        blend[:, 3 * r:3 * r + 3, 3 * r:3 * r + 3] = s2
        blend[:, 3 * r:3 * r + 3, 9 + r] = s1
        blend[:, 9 + r, 3 * r:3 * r + 3] = s1
        blend[:, 9 + r, 9 + r] = s0
    blend_a, blend_b = blend_pairs // count, blend_pairs % count
    blend = np.transpose(to_affine[blend_a], (0, 2, 1)) @ blend @ to_affine[blend_b]
    # The stretch weighs per unit of the model's area, like the gaps (see below).
    triangles = points[tris]
    area = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
                                axis=1).sum()

    # What's matched: the model's parts that aren't skipped, and the body's parts the model has.
    skipped = [PART_INDEX[part] for part in FIT_SKIPPED]
    model_parts = [int(part) for part in np.unique(labels[labels >= 0])]
    model_rows = _evenly(np.flatnonzero((labels >= 0) & ~np.isin(labels, skipped)), FIT_SAMPLES)
    triangle_labels = _triangle_parts(tris, np.maximum(labels, 0))
    model_usable = ~np.isin(triangle_labels, skipped)
    body_normals = straighten.vertex_normals(body_points, body_tris)
    if body_labels is None:
        body_rows = _evenly(np.arange(len(body_points)), FIT_SAMPLES)
        body_triangle_labels, body_usable = None, np.ones(len(body_tris), dtype=bool)
        model_query, body_query = np.full(len(model_rows), -1), np.full(len(body_rows), -1)
    else:
        body_rows = _evenly(np.flatnonzero(np.isin(body_labels, model_parts) & ~np.isin(body_labels, skipped)),
                            FIT_SAMPLES)
        body_triangle_labels = _triangle_parts(body_tris, np.maximum(body_labels, 0))
        body_usable = ~np.isin(body_triangle_labels, skipped)
        model_query, body_query = labels[model_rows], body_labels[body_rows]
    body_trees = _PartTrees(body_tris, body_triangle_labels, model_parts, body_usable).build(body_points.tolist())
    body_parts = [int(part) for part in np.unique(body_query)]
    # The model's trees are made anew each round, on its points as they've moved: the triangles stay.
    model_trees = _PartTrees(tris, None if body_labels is None else triangle_labels, body_parts, model_usable)
    polygons = tris.tolist()
    reach = FIT_REACH * size

    changes = np.zeros((count, 9))
    solution = np.zeros((len(kinds), 9))
    current = np.array(points, dtype=np.float64)
    result = ShapeFit([names[k] for k in fitted], centers, axes, extent)
    for round_ in range(FIT_ROUNDS):
        listed = current.tolist()
        normals = straighten.vertex_normals(current, tris)
        # The model's points onto the body: its normal, and the gap as how far the model lies out from it.
        found, corners, bary, normal, gap = _match(body_trees, body_points, body_tris, body_normals,
                                                   current[model_rows], model_query, normals[model_rows], reach,
                                                   size)
        rows_m, normal_m, gap_m = model_rows[found], normal, -gap
        target_m = (bary[:, :, None] * body_points[corners]).sum(axis=1)
        outside = np.flatnonzero(gap_m > 0.0)
        if len(outside):
            # Only the innermost layer: nothing of the model between the body and the point.
            whole = BVHTree.FromPolygons(listed, polygons, all_triangles=True)
            ways = current[rows_m[outside]] - target_m[outside]
            distances = np.linalg.norm(ways, axis=1)
            ways /= np.maximum(distances, 1e-12)[:, None]
            origins = (target_m[outside] + ways * 1e-6 * size).tolist()
            nearer = distances - np.maximum(0.0025 * size, 0.2 * distances)
            keep = np.ones(len(rows_m), dtype=bool)
            for index, origin, way, distance, layer in zip(outside, origins, ways.tolist(), distances, nearer):
                hit = whole.ray_cast(origin, way, distance)
                if hit[0] is not None and hit[3] < layer:
                    keep[index] = False
            rows_m, normal_m, gap_m, target_m = rows_m[keep], normal_m[keep], gap_m[keep], target_m[keep]
        # The body's points onto the model: the model's normal, and how far it lies out from the body.
        found, corners_b, bary_b, normal_b, gap_b = _match(model_trees.build(listed), current, tris, normals,
                                                           body_points[body_rows], body_query,
                                                           body_normals[body_rows], reach, size)
        rows_b = body_rows[found]
        # Rows: the normal, the model's point at rest, how far it must move along the normal, the row's weight
        # (each side half), and its groups' weights.
        rest_b = (bary_b[:, :, None] * points[corners_b]).sum(axis=1)
        normal_rows = np.concatenate((normal_m, normal_b))
        at_rows = np.concatenate((points[rows_m], rest_b))
        wanted = np.concatenate(((normal_m * (target_m - points[rows_m])).sum(axis=1),
                                 (normal_b * (body_points[rows_b] - rest_b)).sum(axis=1)))
        gaps = np.concatenate((gap_m, gap_b))
        # Each side weighs half (``share``), and each row as hard as its gap pulls.
        share = np.concatenate((np.full(len(gap_m), 0.5 / max(len(gap_m), 1)),
                                np.full(len(gap_b), 0.5 / max(len(gap_b), 1)))) * len(gaps)
        inside = gaps < 0.0
        soft = np.where(inside, FIT_SOFT_INSIDE, FIT_SOFT) * size
        pull = share / (1.0 + (gaps / soft) ** 2) ** 2 * np.where(inside, FIT_INSIDE, 1.0)
        if round_ == 0:
            before = float(np.median(np.abs(gaps))) if len(gaps) else 0.0
            result.before = result.after = before
        if not len(gaps):
            break
        row_weights = np.zeros((len(gaps), count))
        for s in range(slots):
            chosen = slot_group[rows_m, s] >= 0
            row_weights[np.flatnonzero(chosen), slot_group[rows_m[chosen], s]] += slot_weight[rows_m[chosen], s]
            for c in range(3):
                corner = corners_b[:, c]
                chosen = slot_group[corner, s] >= 0
                np.add.at(row_weights, (len(rows_m) + np.flatnonzero(chosen), slot_group[corner[chosen], s]),
                          bary_b[chosen, c] * slot_weight[corner[chosen], s])
        row_weights[row_weights < 1e-3] = 0.0
        # Least squares about the origin (12 numbers per group), per pair of groups a row weighs, then in the
        # groups' 9 numbers.
        lifted = np.concatenate((np.einsum("ri,rj->rij", normal_rows, at_rows).reshape(-1, 9), normal_rows), axis=1)
        squares = (pull[:, None, None] * lifted[:, :, None] * lifted[:, None, :]).reshape(len(gaps), 144)
        firsts, seconds, sums = [], [], []
        for g in range(count):
            rows = np.flatnonzero(row_weights[:, g] > 0.0)
            if len(rows):
                others = np.flatnonzero(row_weights[rows].max(axis=0) > 0.0)
                firsts.append(others)
                seconds.append(np.full(len(others), g))
                sums.append(row_weights[np.ix_(rows, others)].T @ (row_weights[rows, g, None] * squares[rows]))
        if not sums:
            break
        firsts, seconds = np.concatenate(firsts), np.concatenate(seconds)
        data = (np.transpose(to_affine[firsts], (0, 2, 1)) @ np.concatenate(sums).reshape(-1, 12, 12) @
                to_affine[seconds])
        rhs = np.einsum("gji,gj->gi", to_affine, row_weights.T @ ((pull * wanted)[:, None] * lifted))
        # What the changes cost, per point each group is matched at (at least FIT_LEAST), however hard those pull:
        # a group whose points all hang loose (a puffy sleeve) hardly changes...
        matched = np.maximum(row_weights.T @ share, FIT_LEAST * share.mean())
        stiffness = np.zeros((count, 9, 9))
        stiffness[:, np.arange(9), np.arange(9)] = matched[:, None] * costs * np.maximum(
            (np.abs(changes) / limits) ** 2, 1.0)
        # ...and the stretch, which weighs per unit of area as the rows do: they sample the surfaces.
        strength = (FIT_BLEND * size) ** 2 * share.sum() / max(area, 1e-12)
        # Solved per variable: groups changing together (see ``shared``) add up.
        variables = len(kinds)
        keys, key_of = np.unique(shared[np.concatenate((firsts, np.arange(count), blend_a))] * variables +
                                 shared[np.concatenate((seconds, np.arange(count), blend_b))], return_inverse=True)
        blocks = np.zeros((len(keys), 9, 9))
        np.add.at(blocks, key_of, np.concatenate((data, stiffness, strength * blend)))
        totals = np.zeros((variables, 9))
        np.add.at(totals, shared, rhs)
        solution = _conjugate_gradient(keys // variables, keys % variables, blocks, totals, solution)
        changes = solution[shared]
        result.changes = np.clip(changes, -1.5 * limits, 1.5 * limits)
        # How far apart the matched surfaces are now, as far as this round's matches tell.
        affine = np.einsum("gkl,gl->gk", to_affine, result.changes)
        moved = (row_weights * (lifted @ affine.T)).sum(axis=1)
        result.after = float(np.median(np.abs(wanted - moved)))
        updated = result.move(points, weights)
        settled = np.abs(updated - current).max() < FIT_SETTLED * size
        current = updated
        if settled:
            break
    return result


# -----------------------------------------------------------------------------
# Blender objects

def _matrix(obj):
    return np.array(obj.matrix_world, dtype=np.float64)


def armature_of(obj):
    """The armature object bending mesh ``obj``: that of its first Armature modifier with one, or None."""
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE' and modifier.object is not None and modifier.object.type == 'ARMATURE':
            return modifier.object
    return None


def lost_armature(obj):
    """Name of the Armature modifier of mesh ``obj`` whose armature is gone (deleted after importing, like
    ``CH_P_EVE_InnerSuit_LOD0_Skeleton``), or None. Meshes sharing it came in as one model."""
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE':
            return modifier.name if modifier.object is None else None
    return None


def is_posed(armature):
    """Whether ``armature`` shows a pose (any bone moved from its rest position)."""
    if armature.data.pose_position != 'POSE' or armature.pose is None:
        return False
    # In one read: Line Up's panel asks on every redraw (450 bones: 8.8 ms one by one, 0.07 ms so).
    bones = armature.pose.bones
    basis = np.empty(len(bones) * 16, dtype=np.float32)
    bones.foreach_get("matrix_basis", basis)
    return not np.allclose(basis.reshape(-1, 4, 4), np.identity(4), atol=POSE_SLACK)


def _deform_bones(armature):
    names = [bone.name for bone in armature.data.bones if bone.use_deform]
    return names or [bone.name for bone in armature.data.bones]


def rig_parts(armature):
    """Parts of an armature's bones, by its hierarchy, or without one by where its bones are (see
    `flat_parts`). Returns (part of every bone, part of each deform bone, main deform bone of each part, the
    bones whose part was only guessed from their place)."""
    bones = armature.data.bones
    names = [bone.name for bone in bones]
    parents = {bone.name: bone.parent.name if bone.parent is not None else None for bone in bones}
    heads = {bone.name: np.array(bone.head_local, dtype=np.float64) for bone in bones}
    spot = np.array(list(heads.values())).reshape(-1, 3)
    # Bones all at one spot (The Sims') say nothing by their places: their names alone do.
    if is_flat(parents) and np.ptp(spot, axis=0).max() > 1e-6 * (1.0 + np.abs(spot).max()):
        deforming = _deform_bones(armature)
        parts, main, guessed = flat_parts(deforming, heads)
        if len(deforming) < len(names):
            others, _main, unsure = flat_parts(names, heads)
            parts = dict(others, **parts)
            guessed |= unsure - set(deforming)
        return parts, {name: parts[name] for name in deforming}, main, guessed
    parts = bone_parts(names, parents)
    deform = {name: parts[name] for name in _deform_bones(armature)}
    return parts, deform, main_bones(deform, parents), set()


def same_rig(first, second):
    """Whether two armatures are copies of one rig: the same bones, hanging from the same bones, with their
    heads and tails in the same places at rest. Importers give each mesh of some games its own copy
    (Cyberpunk 2077's), and their meshes line up as one model."""
    bones, others = first.data.bones, second.data.bones
    if {bone.name for bone in bones} != {bone.name for bone in others}:
        return False
    pairs = [(bone, others[bone.name]) for bone in bones]
    if not pairs:
        return True

    def parent(bone):
        return bone.parent.name if bone.parent is not None else None

    if any(parent(a) != parent(b) for a, b in pairs):
        return False
    ends = apply_matrix(_matrix(first), np.array([(a.head_local, a.tail_local) for a, _b in pairs]).reshape(-1, 3))
    copies = apply_matrix(_matrix(second), np.array([(b.head_local, b.tail_local) for _a, b in pairs]).reshape(-1, 3))
    size = max(float(np.ptp(ends, axis=0).max()), 1e-9)
    return float(np.abs(ends - copies).max()) <= 1e-4 * size


def armature_rig(armature, depsgraph=None, rig=None):
    """Parts of an armature's bones and joints of its parts. Returns (part of every bone, part of each
    deform bone, part -> joint in world space). The joints are the heads of the parts' main deform bones:
    as posed with a ``depsgraph``, else at rest. ``rig`` is what `rig_parts` gives for it, if worked out
    already."""
    bones = armature.data.bones
    parts, deform, main, _guessed = rig_parts(armature) if rig is None else rig
    matrix = _matrix(armature)
    pose = armature.evaluated_get(depsgraph).pose if depsgraph is not None else None
    joints = {}
    for part, name in main.items():
        head = np.array(pose.bones[name].head if pose is not None else bones[name].head_local)
        joints[part] = matrix[:3, :3] @ head + matrix[:3, 3]
    return parts, deform, joints


def spread_out(joints):
    """Whether joints are at distinct places (an armature whose bones all sit at one spot has none)."""
    points = [joints[part] for part in KEY_PARTS + (NECK,) + tuple(part_name(kind, side) for side in SIDES
                                                                   for kind in ("forearm", "shin"))
              if part in joints]
    return len(points) >= 3 and np.ptp(np.array(points), axis=0).max() > 0.05


def _key_positions(block):
    # Through ``points``: ``data`` gives the same values about 100 times slower.
    co = np.empty(len(block.points) * 3, dtype=np.float32)
    block.points.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def mesh_positions(obj):
    """World positions of mesh ``obj``: as its shape keys show it (before modifiers), or its basis when
    they're absolute (`resizing.rest_shape` can't mix those, and Line Up moves every key the same way)."""
    keys = obj.data.shape_keys
    if keys is not None and not keys.use_relative:
        return apply_matrix(_matrix(obj), _key_positions(keys.reference_key))
    return apply_matrix(_matrix(obj), resizing.rest_shape(obj))


def mesh_weights(obj, names):
    """Weights of the vertices of mesh ``obj`` in the groups ``names`` (rows normalized)."""
    index = {name: k for k, name in enumerate(names)}
    # Each vertex group's place in ``names``, -1 for the others and (the last) for groups no longer there.
    local = np.array([index.get(group.name, -1) for group in obj.vertex_groups] + [-1], dtype=np.int64)
    sizes, groups, values = hairing.deform_weights(obj)
    group = local[np.minimum(groups, len(local) - 1)]
    kept = (group >= 0) & (values > 0.0)
    vertex = np.repeat(np.arange(len(sizes)), sizes)
    return Weights(len(sizes), names, vertex[kept], group[kept], values[kept])


def _fill_unweighted(weights, points):
    """``weights`` (a Weights of ``points``) with each point that has none given those of the nearest point that
    has some; ``weights`` itself when every point has some, or none has."""
    weighted = np.bincount(weights.vertex, minlength=weights.count) > 0
    empty = np.flatnonzero(~weighted)
    if not len(empty) or not weighted.any():
        return weights
    have = np.flatnonzero(weighted)
    tree = KDTree(len(have))
    for k, index in enumerate(have):
        tree.insert(points[index], k)
    tree.balance()
    nearest = have[[tree.find(points[index])[1] for index in empty]]
    order = np.argsort(weights.vertex, kind="stable")
    start = np.searchsorted(weights.vertex[order], nearest, side="left")
    stop = np.searchsorted(weights.vertex[order], nearest, side="right")
    picks = order[np.concatenate([np.arange(a, b) for a, b in zip(start, stop)])]
    return Weights(weights.count, weights.names, np.concatenate((weights.vertex, np.repeat(empty, stop - start))),
                   np.concatenate((weights.group, weights.group[picks])),
                   np.concatenate((weights.weight, weights.weight[picks])))


def mesh_tris(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


def body_rig(body, depsgraph):
    """Joints of the body (part -> world position), from its armature as posed, else estimated from its
    vertex groups' names and weights. Raises LineUpError when neither tells where its limbs are."""
    armature = armature_of(body)
    if armature is not None:
        _parts, deform, joints = armature_rig(armature, depsgraph)
        if has_key_parts(deform, 4) and spread_out(joints):
            return joints, armature
    names = [group.name for group in body.vertex_groups]
    weights = mesh_weights(body, names)
    parts, _named = group_parts_by_name(names, weights)
    if not has_key_parts(parts, 4):
        raise LineUpError("Can't tell the joints of '{:s}': it needs an armature, or vertex groups named after "
                          "the bones of its thighs and arms".format(body.name))
    points = mesh_positions(body)
    parts = split_finger_groups(parts, points, weights)
    return joints_from_weights(points, weights.by_part(parts)), None


def body_surface(body, depsgraph):
    """World positions of the body's vertices, and its triangles, as displayed."""
    evaluated = body.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        evaluated.to_mesh_clear()
    return apply_matrix(_matrix(body), co.reshape(-1, 3)), tris.reshape(-1, 3)


def body_labels(body, armature, count):
    """Part (index into PARTS) of each of the ``count`` points of the body as displayed, by its weights (-1
    for none), or None when modifiers changed its points, so its weights don't say."""
    if len(body.data.vertices) != count:
        return None
    if armature is not None:
        _parts, deform, _joints = armature_rig(armature)
        names = [group.name for group in body.vertex_groups if group.name in deform]
        parts = {name: deform[name] for name in names}
        weights = mesh_weights(body, names)
    else:
        names = [group.name for group in body.vertex_groups]
        weights = mesh_weights(body, names)
        parts, _named = group_parts_by_name(names, weights)
    part_weights = weights.by_part(parts)
    return np.where(part_weights.sum(axis=1) > 0.0, np.argmax(part_weights, axis=1), -1)


class Plan:
    """How Line Up moves a model (``meshes`` and ``armature``, which can be None) onto a body: the
    ``solution``, each mesh's part weights (``mesh_parts``), each bone's part (``bone_parts``, for an
    armature whose rest pose moves along), where to put the bones of an armature whose bones all sit at
    one spot (``bone_places``: bone name -> world head and tail), and how the joints were found (``how``:
    "bones", "weights", "unnamed"). With Fit Shape, how its groups then change (``shape``, a ShapeFit),
    with each mesh's group weights (``mesh_weights``) and small loose parts that keep their shape
    (``mesh_rigid``: a label per point, -1 for none). After `ease`, an extra move per mesh that
    `write_meshes` adds after the plan's own (``mesh_shift``: a row per point, in world space; empty for
    none), and what the easing decided (``eased``, an easing.Settled). A ``reference`` mesh (a source body),
    if given, is planned after ``meshes`` (its rows of ``mesh_parts``, ``mesh_weights`` and ``mesh_rigid`` at
    index ``len(meshes)``) but never written or eased. ``feet`` are the feet laid on the body's instead of
    where their joints put them (foot -> (shift, covered), see `place_feet`)."""

    def __init__(self):
        self.meshes = []
        self.reference = None
        self.armature = None
        self.move_armature = False
        self.mesh_parts = []
        self.mesh_weights = []
        self.mesh_rigid = []
        self.mesh_shift = []
        self.eased = None
        self.bone_parts = {}
        self.bone_places = {}
        self.solution = None
        self.shape = None
        self.how = ""
        self.refined = 0
        self.feet = {}
        self.source_joints = {}
        self.target_joints = {}


def plan(meshes, armature, body, depsgraph, stretch=True, fit=False, reference=None):
    """Work out how to line up a model (``meshes`` bent by ``armature``, which can be None) with
    ``body``, and with ``fit`` how to fit its shape (`fit_shape`). A ``reference`` mesh standing where the
    model stands (the body it was made on) joins the plan as if it were the last of ``meshes``, but isn't
    one of them, and its vertices without weight in the model's groups take the weights of the nearest that
    have some: see `reference_positions`. Raises LineUpError when it can't."""
    result = Plan()
    result.meshes, result.armature, result.reference = list(meshes), armature, reference
    every = list(meshes) + ([reference] if reference is not None else [])
    target, body_armature = body_rig(body, depsgraph)
    result.target_joints = target
    surface = None

    all_parts, deforming, guessed = {}, None, set()
    bone_joints = {}
    if armature is not None:
        rig = rig_parts(armature)
        all_parts, deforming, bone_joints = armature_rig(armature, rig=rig)
        guessed = rig[3]
    named_bones = deforming is not None and has_half(deforming)
    if named_bones:
        names = sorted({group.name for obj in every for group in obj.vertex_groups if group.name in deforming})
    else:
        names = sorted({group.name for obj in every for group in obj.vertex_groups})
    sets, positions, tris, first = [], [], [], 0
    for obj in every:
        sets.append(mesh_weights(obj, names))
        points = mesh_positions(obj)
        positions.append(points)
        tris.append(mesh_tris(obj) + first)
        first += len(points)
    if reference is not None:
        # Its vertices weighted only to bones the model's rig lacks would stay behind with the torso.
        sets[-1] = _fill_unweighted(sets[-1], positions[-1])
    weights = Weights.stack(names, sets)
    points = np.concatenate(positions) if positions else np.zeros((0, 3))
    tris = np.concatenate(tris) if tris else np.zeros((0, 3), dtype=np.int64)

    if named_bones:
        group_parts = {name: deforming[name] for name in names}
        result.how = "bones"
        if guessed:
            # A rig without a hierarchy: bones whose names and places say nothing go where their weights do.
            settled = settle_guessed(group_parts, guessed, weights)
            group_parts.update(settled)
            all_parts = dict(all_parts, **settled)
        if not spread_out(bone_joints):
            # Bones at one spot (The Sims') may not hang from each other either: number each finger's segments
            # by where their groups lie instead.
            hands = {name: part_name("hand", DIGIT_PARTS[part][2]) if part in DIGIT_PARTS else part
                     for name, part in group_parts.items()}
            group_parts = split_finger_groups(hands, points, weights)
    else:
        group_parts, _named = group_parts_by_name(names, weights)
        result.how = "weights"
        if has_half(group_parts):
            group_parts = split_finger_groups(group_parts, points, weights)
        else:
            group_parts = label_anonymous(points, weights, target)
            result.how = "unnamed"
    part_weights = weights.by_part(group_parts)
    if named_bones and spread_out(bone_joints):
        source = bone_joints
        result.move_armature = True
        result.bone_parts = all_parts
    else:
        if result.how == "bones":
            result.how = "weights"  # named bones, all at one spot: joints from the weights
        source = joints_from_weights(points, part_weights)
        if not has_half({part: part for part in source}):
            raise LineUpError("Found too few joints in the model: it needs an armature, or vertex groups for "
                              "its thighs or arms")
        # Refining finds where the model's own joints are: it puts them on the body's, so with stretching
        # whatever the setting.
        try:
            surface = body_surface(body, depsgraph)
            source, result.refined = refine_joints(source, target, points, tris, part_weights, surface[0])
        except LineUpError:
            pass
    result.source_joints = source
    tips = segment_tips(points, part_weights, source)
    # Estimated joints tip the torso a little, which the feet don't follow.
    level = source is not bone_joints
    result.solution = solve(source, target, stretch=stretch, tips=tips, level=level)
    if result.solution.half is not None and len(points) and not _half_fits(result.solution, source, target, points):
        raise LineUpError("Found only part of a body in the model, and it isn't shaped like a top or a bottom: "
                          "it needs both arms or both legs, and the body around them")
    offsets = np.cumsum([0] + [len(p) for p in positions])
    result.mesh_parts = [part_weights[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    result.mesh_weights = sets
    lined_up = labels = None
    # The feet whose shins stretch to the body's ankles can be laid on the body's feet instead.
    feet = [part for part in FEET if PARENT[part] in result.solution.stretches]
    if len(tris) and (fit or feet):
        if surface is None:
            surface = body_surface(body, depsgraph)
        labels = body_labels(body, body_armature, len(surface[0]))
    if feet and labels is not None:
        lined_up = deform(points, part_weights, result.solution)
        result.feet = place_feet(lined_up, tris, part_weights, surface[0], surface[1], labels, target,
                                 result.solution.torso_length, feet)
        if result.feet:
            goals = dict(target)
            goals.update((part, target[part] + shift) for part, (shift, _covered) in result.feet.items())
            result.solution = solve(source, goals, stretch=stretch, tips=tips, level=level)
            lined_up = None
    if fit and len(points):
        if lined_up is None:
            lined_up = deform(points, part_weights, result.solution)
        if surface is None:
            surface = body_surface(body, depsgraph)
        body_points, body_tris = surface
        if labels is None:
            labels = body_labels(body, body_armature, len(body_points))
        result.shape = fit_shape(lined_up, tris, weights, group_parts, body_points, body_tris, labels, target,
                                 result.solution.torso_length, placed=tuple(result.feet))
        if result.shape is not None:
            fitted = result.shape.move(lined_up, weights)
            # Small loose parts keep their shape (see FIT_RIGID).
            edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
            loose, count = resizing.loose_parts(lined_up, edges)
            small = resizing.part_sizes(lined_up, loose, count) <= FIT_RIGID * result.solution.torso_length
            rigid = np.where(small[loose], loose, -1)
            resizing.keep_rigid(lined_up, fitted, rigid)
            result.mesh_rigid = [rigid[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
            lined_up = fitted
    if armature is not None and not result.move_armature and len(points):
        bones = armature.data.bones
        heads = apply_matrix(_matrix(armature), np.array([bone.head_local for bone in bones]).reshape(-1, 3))
        if not len(heads) or np.ptp(heads, axis=0).max() <= BONE_SPOT * np.ptp(points, axis=0).max():
            # Its bones sit at one spot: they go where their groups end up.
            if lined_up is None:
                lined_up = deform(points, part_weights, result.solution)
            places = group_bones(lined_up, weights, group_parts, BONE_LEAST * result.solution.torso_length)
            result.bone_places = {name: place for name, place in places.items() if name in bones}
        else:
            # Bones in places of their own, but named so they say nothing: each moves with its group's part,
            # a bone without a group with the nearest bone above it that has one.
            def part_of(bone):
                while bone is not None and bone.name not in group_parts:
                    bone = bone.parent
                return group_parts[bone.name] if bone is not None else TORSO

            result.bone_parts = {bone.name: part_of(bone) for bone in bones}
            result.move_armature = True
    return result


def _half_fits(solution, source, target, points):
    """Whether a model lined up as half a body (``solution.half``) is shaped like one, as sized: a bottom
    reaches up past its hips, but not to a head; a top hangs from its shoulders no further than a torso and
    a quarter (arms in an A-pose, a long top). Pieces cut out of a garment (a skirt starting at the knees, a
    bodice whose hanging bits looked like legs) aren't: sized by limbs they don't have, they would come out
    far too big or small."""
    hips, top = torso_ends(source, target)
    torso = solution.torso_length
    if solution.half == "lower":
        above = (points[:, 2].max() - hips[2]) * solution.scale
        return HALF_ABOVE[0] * torso <= above <= HALF_ABOVE[1] * torso
    below = (top[2] - points[:, 2].min()) * solution.scale
    return below <= HALF_BELOW * torso


def group_bones(points, weights, parts, least):
    """Rest positions (group name -> (head, tail)) for bones named after the vertex groups of ``points``
    (``weights``; ``parts``: group name -> part), for an armature whose bones say nothing about where they
    are (all at one spot, like The Sims' exports). Each bone starts where its group's weight hands over
    from the group it shares the most with toward the torso (along the tree of what the groups share, see
    `_GroupTree`), and ends where the heaviest group hanging from it starts, or as far past its group's
    middle. Bones are at least ``least`` long."""
    tree = _GroupTree(points, weights)
    torso = [group for group, name in enumerate(weights.names) if parts.get(name) == TORSO and tree.alive[group]]
    if not torso:
        return {}
    tree.grow(max(torso, key=lambda group: tree.mass[group]))
    places = {}
    for group, name in enumerate(weights.names):
        if not tree.alive[group]:
            continue
        parent = tree.parent[group]
        head = tree.handover(parent, group) if parent >= 0 else tree.centroids[group]
        children = [child for child in tree.children[group] if tree.alive[child]]
        if children:
            tail = tree.handover(group, max(children, key=lambda child: tree.mass[child]))
        else:
            tail = 2.0 * tree.centroids[group] - head
        if np.linalg.norm(tail - head) < least:
            direction = _unit(tail - head) if np.linalg.norm(tail - head) > 1e-12 else np.array((0.0, 0.0, 1.0))
            tail = head + least * direction
        places[name] = (head, tail)
    return places


def place_bones(result):
    """Put the bones of the Plan's armature named after its vertex groups where the groups lie as lined up
    (``bone_places``, see `group_bones`). At rest, where they are doesn't change the meshes. The armature
    must be in Edit Mode."""
    inverse = np.linalg.inv(_matrix(result.armature))
    edit_bones = result.armature.data.edit_bones
    for name, (head, tail) in result.bone_places.items():
        bone = edit_bones.get(name)
        if bone is not None:
            bone.use_connect = False
            bone.head, bone.tail = apply_matrix(inverse, head).tolist(), apply_matrix(inverse, tail).tolist()


def segment_tips(points, part_weights, joints):
    """Where a model's segments end that it lacks the next part of (part -> point), which its joints
    (``joints``) alone can't tell: the last segments of its fingers, or a shin without a foot. Each points
    at the middle of the points weighted to it, and reaches as far along as nearly all of them."""
    tips = {}
    for part in PARTS:
        if part not in joints or (part not in NEXT and part not in DIGIT_PARTS) or NEXT.get(part) in joints:
            continue
        column = part_weights[:, PART_INDEX[part]]
        total = column.sum()
        if total <= 0.0:
            continue
        direction = (points * column[:, None]).sum(axis=0) / total - joints[part]
        length = np.linalg.norm(direction)
        if length <= 1e-12:
            continue
        direction /= length
        own = column >= 0.5
        reach = np.percentile((points[own] - joints[part]) @ direction, 95) if own.any() else length
        tips[part] = joints[part] + direction * max(reach, length)
    return tips


def _moved(world, part_weights, solution, shape=None, weights=None, rigid=None):
    """World positions ``world`` moved by the parts' moves, blended by ``part_weights``, then by the changes
    of the groups (``shape``, a ShapeFit, blended by ``weights``) if given, parts labelled in ``rigid``
    keeping their shape."""
    world = deform(world, part_weights, solution)
    if shape is not None:
        fitted = shape.move(world, weights)
        if rigid is not None:
            resizing.keep_rigid(world, fitted, rigid)
        world = fitted
    return world


def _mesh_move(result, k):
    """How the Plan moves its mesh ``k``: the arguments of `_moved` after the positions."""
    weights = result.mesh_weights[k] if k < len(result.mesh_weights) else None
    rigid = result.mesh_rigid[k] if k < len(result.mesh_rigid) else None
    return result.mesh_parts[k], result.solution, result.shape if weights is not None else None, weights, rigid


def moved_positions(result):
    """Where the Plan's own move puts each of its meshes as shown (`mesh_positions`), in world space: before
    any extra move (``mesh_shift``)."""
    return [_moved(mesh_positions(obj), *_mesh_move(result, k)) for k, obj in enumerate(result.meshes)]


def reference_positions(result):
    """Where the Plan's own move puts its ``reference`` as shown (`mesh_positions`), in world space."""
    return _moved(mesh_positions(result.reference), *_mesh_move(result, len(result.meshes)))


def ease(result, body, depsgraph, fitted=None):
    """Work out the Plan's extra move: its meshes as lined up, with rows that came out stretched or squashed
    eased back toward the shape they had as made (`easing.settle`), their vertices sliding along the skin of
    ``body``. Sets ``mesh_shift``, which `write_meshes` then adds, and ``eased``, an easing.Settled, which
    it returns. Needs SciPy (`easing.unavailable`). With ``fitted`` (stacked positions in the Plan's order),
    the pass eases those instead of where the bones stage put the meshes; ``mesh_shift`` is still from there."""
    original = [mesh_positions(obj) for obj in result.meshes]
    moved = [_moved(points, *_mesh_move(result, k)) for k, points in enumerate(original)]
    sizes = [len(points) for points in original]
    offsets = np.cumsum([0] + sizes)
    tris = [mesh_tris(obj) + offsets[k] for k, obj in enumerate(result.meshes)]

    def stacked(arrays, empty):
        return np.concatenate(arrays) if arrays else empty

    body_points, body_tris = body_surface(body, depsgraph)
    if fitted is None:
        fitted = stacked(moved, np.zeros((0, 3)))
    settled = easing.settle(stacked(original, np.zeros((0, 3))), fitted,
                            stacked(tris, np.zeros((0, 3), dtype=np.int64)), sizes, result.solution.scale,
                            body_points, easing.vertex_normals(body_points, body_tris))
    result.mesh_shift = [settled.positions[a:b] - moved[k] for k, (a, b) in enumerate(zip(offsets[:-1], offsets[1:]))]
    result.eased = settled
    return settled


def _write_mesh(obj, part_weights, solution, shape=None, weights=None, rigid=None, shift=None):
    """Move mesh ``obj`` (every shape key) by the parts' moves, blended by its ``part_weights``, then by the
    changes of its groups (``shape``, a ShapeFit, blended by ``weights``) if given, parts labelled in
    ``rigid`` keeping their shape; then by ``shift`` (a row per point, in world space) if given."""
    mesh = obj.data
    matrix = _matrix(obj)
    inverse = np.linalg.inv(matrix)

    def moved(local, rows=None):
        """``local`` moved: the mesh's points, or only its ``rows`` (indices, ascending)."""
        if rows is None:
            world = _moved(apply_matrix(matrix, local), part_weights, solution, shape, weights, rigid)
            return apply_matrix(inverse, world if shift is None else world + shift)
        world = _moved(apply_matrix(matrix, local), part_weights[rows], solution, shape,
                       None if weights is None else weights.rows(rows), None if rigid is None else rigid[rows])
        return apply_matrix(inverse, world if shift is None else world + shift[rows])

    keys = mesh.shape_keys
    if keys is None:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        mesh.vertices.foreach_set("co", moved(co.reshape(-1, 3).astype(np.float64)).astype(np.float32).ravel())
    else:
        # A key moves each point as the basis does, but for the points it moves (and every rigid part they're in,
        # which turns as a whole): only those are worked out again.
        basis = _key_positions(keys.reference_key)
        done = moved(basis)
        for block in keys.key_blocks:
            if block == keys.reference_key:
                result = done
            else:
                local = _key_positions(block)
                changed = (local != basis).any(axis=1)
                if rigid is not None:
                    changed |= np.isin(rigid, rigid[changed & (rigid >= 0)])
                rows = np.flatnonzero(changed)
                result = done.copy()
                if len(rows):
                    result[rows] = moved(local[rows], rows)
            result = result.astype(np.float32).ravel()
            block.data.foreach_set("co", result)
            if block == keys.reference_key:
                mesh.vertices.foreach_set("co", result)
    mesh.update()


def move_rest_pose(result):
    """Move the rest pose of the Plan's armature along with its parts: every bone's head and tail by its
    part's move, its roll turned with it; with Fit Shape, then by its group's change (or that of the nearest
    bone above it with one). The armature must be in Edit Mode."""
    armature, solution, shape = result.armature, result.solution, result.shape
    matrix = _matrix(armature)
    inverse = np.linalg.inv(matrix)
    axes = matrix[:3, :3]
    edit_bones = armature.data.edit_bones
    connected = {bone.name for bone in edit_bones if bone.use_connect}
    changed = {}
    for bone in edit_bones:
        above = bone
        while shape is not None and above is not None and above.name not in shape.index:
            above = above.parent
        changed[bone.name] = above.name if shape is not None and above is not None else None
    for bone in edit_bones:
        bone.use_connect = False
    for bone in edit_bones:
        part = result.bone_parts.get(bone.name, TORSO)
        head, tail = (solution.move(part, apply_matrix(matrix, np.array(point))) for point in (bone.head, bone.tail))
        turn = solution.rotations[part]
        group = changed[bone.name]
        if group is not None:
            head, tail = shape.move_point(group, head), shape.move_point(group, tail)
            turn = shape.rotation(group) @ turn
        z_axis = np.linalg.solve(axes, turn @ (axes @ np.array(bone.z_axis)))
        bone.head, bone.tail = apply_matrix(inverse, head).tolist(), apply_matrix(inverse, tail).tolist()
        bone.align_roll(z_axis.tolist())
    for bone in edit_bones:
        if bone.name in connected:
            bone.use_connect = True


def write_meshes(result):
    """Move the Plan's meshes (every shape key) onto the body, then by its extra move (``mesh_shift``, see
    `ease`) if it has one."""
    for k, obj in enumerate(result.meshes[:len(result.mesh_parts)]):
        shift = result.mesh_shift[k] if k < len(result.mesh_shift) else None
        _write_mesh(obj, *_mesh_move(result, k), shift=shift)
