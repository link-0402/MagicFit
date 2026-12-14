"""A test scene for Line Up: a body with an FFXIV armature, and models in other poses, sizes and rigs.

Humanoids are built from tubes along their skeletons: the torso (hips to head), and per side a leg (hip,
knee, ankle, toe) and an arm (clavicle, shoulder, elbow, wrist, hand), each one tube whose weights blend
from one bone to the next over a few centimetres around each joint, as painted weights do. The tubes of
the limbs start a little inside the torso, where they blend from its bone into their first one. A marker
vertex sits at every joint, weighted fully to the bone starting there, so it lands exactly on the body's
joint when the model is lined up (with Stretch Limbs on).

- The body, "Body", stands in FFXIV's A-pose with the Mannequin's joints, on an armature with FFXIV's
  bone names (j_kosi, j_asi_a_l, j_ude_a_l...).
- "VRC" is a VRChat-style model (Hips, Leg_L, Knee_L, Arm_L, Elbow_L...) in a T-pose, 85 % of the body's
  size with longer legs, on its own armature, with a shape key moving its hands, a jiggle bone and a
  breast bone.
- "Biped" is a 3ds Max Biped model (Bip001-L-UpperArm...) without an armature (it was deleted: its meshes'
  Armature modifier has no object), facing +X with its arms hanging, 110 % of the body's size, in two
  meshes.
- "Anon" is a model whose vertex groups say nothing (bone_00, bone_01..., shuffled), like The Sims'
  exports, on an armature whose bones all sit at the origin, without feet, in an A-pose of its own.
- "CP" (`build_cyberpunk`, not in `build`) is a Cyberpunk 2077 import: Mixamo's bone names (LeftUpLeg,
  LeftLeg, LeftForeArm...) on an armature without a hierarchy, facing +Y, with twist bones along the upper
  arms and forearms (l_SHL_0_JNT, l_Wrist_0_JNT) and muscle bones on the back and buttocks; optionally in
  two meshes, each on its own copy of the armature, as the game's importer makes them.

Humanoids can have fingers (`build_humanoid(fingers=...)`): five tubes off the end of each hand, spread
across it with the thumb forward, three bones each (Thumb1_L... Little3_L), bent by a given curl.
"""

import math

import bpy
import numpy as np

# The Mannequin's joints (FFXIV female, rest pose).
BODY_JOINTS = {
    "hips": (0.0, 0.0, 1.037),
    "spine_b": (0.0, 0.012, 1.158),
    "spine_c": (0.0, 0.015, 1.284),
    "neck": (0.0, 0.01, 1.399),
    "head": (0.0, -0.04, 1.494),
    "head_top": (0.0, -0.04, 1.65),
    "hip_l": (0.086, -0.017, 0.922),
    "knee_l": (0.086, -0.028, 0.555),
    "ankle_l": (0.086, 0.013, 0.087),
    "toe_l": (0.086, -0.088, 0.014),
    "clavicle_l": (0.025, 0.02, 1.314),
    "shoulder_l": (0.128, 0.014, 1.345),
    "elbow_l": (0.309, 0.04, 1.163),
    "wrist_l": (0.47, 0.014, 1.003),
    "hand_end_l": (0.56, 0.007, 0.915),
}
# The part (Line Up's) whose joint each skeleton joint is.
JOINT_PART = {
    "neck": "neck", "head": "head",
    "hip_l": "thigh_l", "knee_l": "shin_l", "ankle_l": "foot_l",
    "clavicle_l": "clavicle_l", "shoulder_l": "upperarm_l", "elbow_l": "forearm_l", "wrist_l": "hand_l",
}
for _name, _part in list(JOINT_PART.items()):
    if _name.endswith("_l"):
        JOINT_PART[_name[:-2] + "_r"] = _part[:-2] + "_r"

# Bone names per rig, for each segment starting at a joint (the torso's bones by the joint they start at).
XIV_BONES = {
    "hips": "j_kosi", "spine_b": "j_sebo_b", "spine_c": "j_sebo_c", "neck": "j_kubi", "head": "j_kao",
    "hip": "j_asi_a_{s}", "knee": "j_asi_b_{s}", "ankle": "j_asi_d_{s}", "toe": "j_asi_e_{s}",
    "clavicle": "j_sako_{s}", "shoulder": "j_ude_a_{s}", "elbow": "j_ude_b_{s}", "wrist": "j_te_{s}",
}
VRC_BONES = {
    "hips": "Hips", "spine_b": "Spine", "spine_c": "Chest", "neck": "Neck", "head": "Head",
    "hip": "Leg_{S}", "knee": "Knee_{S}", "ankle": "Foot_{S}", "toe": "Toe_{S}",
    "clavicle": "Shoulder_{S}", "shoulder": "Arm_{S}", "elbow": "Elbow_{S}", "wrist": "Wrist_{S}",
}
BIPED_BONES = {
    "hips": "Bip001-Pelvis", "spine_b": "Bip001-Spine", "spine_c": "Bip001-Spine2", "neck": "Bip001-Neck",
    "head": "Bip001-Head",
    "hip": "Bip001-{S}-Thigh", "knee": "Bip001-{S}-Calf", "ankle": "Bip001-{S}-Foot", "toe": "Bip001-{S}-Toe0",
    "clavicle": "Bip001-{S}-Clavicle", "shoulder": "Bip001-{S}-UpperArm", "elbow": "Bip001-{S}-Forearm",
    "wrist": "Bip001-{S}-Hand",
}
CP_BONES = {
    "hips": "Hips", "spine_b": "Spine1", "spine_c": "Spine3", "neck": "Neck", "head": "Head",
    "hip": "{Side}UpLeg", "knee": "{Side}Leg", "ankle": "{Side}Foot", "toe": "{Side}ToeBase",
    "clavicle": "{Side}Shoulder", "shoulder": "{Side}Arm", "elbow": "{Side}ForeArm", "wrist": "{Side}Hand",
}
PIECE_BONES = {
    "hips": "mPelvis", "spine_b": "mTorso", "spine_c": "mChest", "neck": "mNeck", "head": "mHead",
    "hip": "mHip{Side}", "knee": "mKnee{Side}", "ankle": "mAnkle{Side}", "toe": "mFoot{Side}",
    "clavicle": "mCollar{Side}", "shoulder": "mShoulder{Side}", "elbow": "mElbow{Side}", "wrist": "mWrist{Side}",
}
TORSO_CHAIN = ("hips", "spine_b", "spine_c", "neck", "head")
LEG_CHAIN = ("hip", "knee", "ankle", "toe")
ARM_CHAIN = ("clavicle", "shoulder", "elbow", "wrist")
# Tube radii (at size 1) of the segment starting at each joint.
RADII = {"hips": 0.12, "spine_b": 0.11, "spine_c": 0.13, "neck": 0.045, "head": 0.08,
         "hip": 0.075, "knee": 0.05, "ankle": 0.035, "toe": 0.03,
         "clavicle": 0.05, "shoulder": 0.045, "elbow": 0.035, "wrist": 0.025}
BLEND = 0.02  # half the width over which weights hand over at a joint
RING_STEP = 0.01
SEGMENTS = 12


def rotate_z(points, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    points = np.asarray(points, dtype=np.float64)
    return points @ np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))


def mirror(joints):
    """Add the right side's joints, mirrored from the left side's."""
    result = dict(joints)
    for name, point in joints.items():
        if name.endswith("_l"):
            result[name[:-2] + "_r"] = (-point[0], point[1], point[2])
    return result


def sided(name, side):
    """Bone name ``name`` for ``side``: "{s}" stands for "l" or "r", "{S}" for "L" or "R", "{Side}" for "Left" or
    "Right"."""
    if side is None:
        return name
    return name.replace("{s}", side).replace("{S}", side.upper()).replace("{Side}", "Left" if side == "l" else "Right")


def model_joints(scale=1.0, leg_scale=1.0, arm_angle=45.0, offset=(0.0, 0.0, 0.0), turn=0.0, feet=True):
    """A skeleton like the body's: ``scale`` times its size, legs ``leg_scale`` times longer, arms hanging
    ``arm_angle`` degrees below the horizontal (T-pose: 0), turned ``turn`` degrees about Z, moved."""
    body = {name: np.array(point) for name, point in BODY_JOINTS.items()}
    hip_height = body["hip_l"][2]
    joints = {}
    for name, point in body.items():
        p = point.copy()
        if name in ("knee_l", "ankle_l", "toe_l"):
            p[2] = hip_height - (hip_height - p[2]) * leg_scale
        joints[name] = p
    # Straight arms at the given angle, keeping each segment's length.
    shoulder = joints["shoulder_l"]
    direction = np.array((math.cos(math.radians(arm_angle)), 0.0, -math.sin(math.radians(arm_angle))))
    run = 0.0
    for a, b in (("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"), ("wrist_l", "hand_end_l")):
        run += np.linalg.norm(body[b] - body[a])
        joints[b] = shoulder + direction * run
    # Everything below the hips moves down so the feet stay on the ground.
    drop = (leg_scale - 1.0) * hip_height
    for name in joints:
        joints[name] = joints[name] + np.array((0.0, 0.0, drop))
    if not feet:
        joints.pop("toe_l")
    joints = mirror({name: tuple(point) for name, point in joints.items()})
    result = {}
    for name, point in joints.items():
        p = np.array(point) * scale
        p = rotate_z(p[None], turn)[0] + np.array(offset)
        result[name] = p
    return result


def _ring(center, direction, radius, segments=SEGMENTS):
    direction = direction / np.linalg.norm(direction)
    helper = np.array((0.0, 0.0, 1.0)) if abs(direction[2]) < 0.9 else np.array((1.0, 0.0, 0.0))
    u = np.cross(direction, helper)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    return center + radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)


def tube(points, bones, radii, before_bone, lead=0.03):
    """A tube along the polyline ``points`` (joint positions), segment k weighted to ``bones[k]``, starting
    ``lead`` before the first joint (weighted to ``before_bone``, blending into the first bone). Returns
    (vertices, faces, weights: list of {bone: weight} per vertex)."""
    points = [np.asarray(p, dtype=np.float64) for p in points]
    first_direction = points[1] - points[0]
    first_direction /= np.linalg.norm(first_direction)
    polyline = [points[0] - first_direction * lead] + points
    cumulative = np.concatenate(([0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(polyline, polyline[1:])])))
    joints_at = cumulative[1:-1]  # arc positions of the joints (first joint included, last point excluded)
    total = cumulative[-1]
    count = max(int(total / RING_STEP), 2)
    vertices, weights, faces = [], [], []
    chain = [before_bone] + list(bones)
    for i in range(count + 1):
        t = total * i / count
        k = int(np.searchsorted(cumulative, t, side="right") - 1)
        k = min(k, len(polyline) - 2)
        a, b = polyline[k], polyline[k + 1]
        f = (t - cumulative[k]) / max(cumulative[k + 1] - cumulative[k], 1e-12)
        center = a + (b - a) * f
        direction = b - a
        # Weights: the segment's bone, blending with the neighbour within BLEND of a joint.
        segment = min(int(np.searchsorted(joints_at, t, side="right")), len(chain) - 1)
        weight = {chain[segment]: 1.0}
        for j, position in enumerate(joints_at):
            if abs(t - position) < BLEND:
                share = 0.5 + 0.5 * (t - position) / BLEND  # 0 before the joint, 1 after
                weight = {chain[j]: 1.0 - share, chain[j + 1]: share}
                break
        radius = radii[max(segment - 1, 0)]
        start = len(vertices)
        vertices.extend(_ring(center, direction, radius))
        weights.extend([weight] * SEGMENTS)
        if i > 0:
            previous = start - SEGMENTS
            for s in range(SEGMENTS):
                faces.append((previous + s, previous + (s + 1) % SEGMENTS, start + (s + 1) % SEGMENTS, start + s))
    return vertices, faces, weights


FINGERS = ("thumb", "index", "middle", "ring", "little")
FINGER_RADIUS = 0.008


def finger_bone(finger, segment, side):
    return "{:s}{:d}_{:s}".format(finger.capitalize(), segment, side.upper())


def _turn(vector, axis, degrees):
    """``vector`` turned ``degrees`` about unit ``axis`` (Rodrigues)."""
    angle = math.radians(degrees)
    return (vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle) +
            axis * np.dot(axis, vector) * (1.0 - math.cos(angle)))


def finger_chains(joints, side, curl=0.0, forward=(0.0, -1.0, 0.0)):
    """Each finger of a hand (finger -> its 3 joints and tip): spread across the end of the hand (wrist to
    hand_end), the thumb ``forward`` (the way the model faces) and starting near the wrist, every segment
    bent ``curl`` degrees more than the one before, about the line across the knuckles: both hands curl
    the same way, mirrored."""
    wrist, end = np.asarray(joints["wrist_" + side], float), np.asarray(joints["hand_end_" + side], float)
    along = (end - wrist) / np.linalg.norm(end - wrist)
    across = np.asarray(forward, float) - along * np.dot(forward, along)
    across /= np.linalg.norm(across)
    bend = across if side == "l" else -across
    size = np.linalg.norm(end - wrist) / 0.126
    thumb = (along + 0.9 * across) / np.linalg.norm(along + 0.9 * across)
    chains = {}
    for finger, base, direction, lengths in (
            ("thumb", wrist + size * (0.03 * along + 0.022 * across), thumb, (0.03, 0.025, 0.02)),
            ("index", end + size * 0.021 * across, along, (0.035, 0.022, 0.018)),
            ("middle", end + size * 0.007 * across, along, (0.038, 0.024, 0.019)),
            ("ring", end - size * 0.007 * across, along, (0.035, 0.022, 0.018)),
            ("little", end - size * 0.021 * across, along, (0.028, 0.018, 0.016))):
        points = [base]
        for k, length in enumerate(lengths):
            points.append(points[-1] + _turn(direction, bend, curl * (k + 1)) * length * size)
        chains[finger] = points
    return chains


def build_humanoid(joints, bone_names, sides=("l", "r"), torso_only_head=False, fingers=None, thickness=1.0):
    """Vertices, faces and weights of a humanoid built from tubes, and its markers (vertex index -> joint
    name). ``bone_names`` maps the chain joint names (hips, hip, knee...) to bone names, "{s}"/"{S}"
    standing for the side. With ``fingers`` (a curl in degrees, see `finger_chains`), each hand gets
    finger tubes weighted to Thumb1_L... Little3_L, blending in from the hand's bone. ``thickness`` scales
    every tube's radius."""
    radii = {key: radius * thickness for key, radius in RADII.items()}
    def bone(key, side=None):
        return sided(bone_names[key], side)

    vertices, faces, weights, markers = [], [], [], {}

    def add(part):
        v, f, w = part
        first = len(vertices)
        vertices.extend(v)
        faces.extend(tuple(i + first for i in face) for face in f)
        weights.extend(w)

    torso_points = [joints["hips"] - np.array((0.0, 0.0, 0.12))] + [joints[k] for k in TORSO_CHAIN] + [joints["head_top"]]
    add(tube(torso_points[1:], [bone(k) for k in TORSO_CHAIN], [radii[k] for k in TORSO_CHAIN],
             bone("hips"), lead=0.12))
    for side in sides:
        feet = "toe_" + side in joints
        if feet:
            # Down to the toes' tips, the ankle to the toes and the toes weighted to their bones.
            keys = LEG_CHAIN
            names = [n + "_" + side for n in keys]
            end = joints[names[-1]] + (joints[names[-1]] - joints[names[-2]]) * 0.4
        else:
            # No feet (a body cut at the ankles): the shin ends there.
            keys = LEG_CHAIN[:2]
            names = [n + "_" + side for n in ("hip", "knee")]
            end = joints["ankle_" + side]
        add(tube([joints[n] for n in names] + [end], [bone(k, side) for k in keys], [radii[k] for k in keys],
                 bone("hips")))
        arm = [joints[n + "_" + side] for n in ("clavicle", "shoulder", "elbow", "wrist", "hand_end")]
        add(tube(arm, [bone(k, side) for k in ARM_CHAIN], [radii[k] for k in ARM_CHAIN], bone("spine_c")))
        if fingers is not None:
            for finger, points in finger_chains(joints, side, fingers).items():
                add(tube(points, [finger_bone(finger, k, side) for k in (1, 2, 3)], [FINGER_RADIUS * thickness] * 3,
                         bone("wrist", side), lead=0.012))
        # Markers: one vertex per joint, weighted to the bone starting there.
        for key, joint in (("hip", "hip"), ("knee", "knee"), ("ankle", "ankle"), ("clavicle", "clavicle"),
                           ("shoulder", "shoulder"), ("elbow", "elbow"), ("wrist", "wrist")):
            name = joint + "_" + side
            if name in joints and (key != "ankle" or feet):
                markers[len(vertices)] = name
                vertices.append(np.array(joints[name]))
                weights.append({bone(key, side): 1.0})
        if fingers is not None:
            # Finger markers: each joint, and the tip (on the last bone), named like "index2_l", "indextip_l".
            for finger, points in finger_chains(joints, side, fingers).items():
                for k, point in enumerate(points):
                    markers[len(vertices)] = "{:s}{:s}_{:s}".format(finger, str(k + 1) if k < 3 else "tip", side)
                    vertices.append(np.array(point))
                    weights.append({finger_bone(finger, min(k + 1, 3), side): 1.0})
    for key in ("neck", "head"):
        markers[len(vertices)] = key
        vertices.append(np.array(joints[key]))
        weights.append({bone(key): 1.0})
    return np.array(vertices), faces, weights, markers


def mesh_object(name, vertices, faces, weights, collection=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in vertices], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    groups = {}
    for index, weight in enumerate(weights):
        for group, value in weight.items():
            if value <= 0.0:
                continue
            if group not in groups:
                groups[group] = obj.vertex_groups.new(name=group)
            groups[group].add([index], value, 'REPLACE')
    return obj


def armature_object(name, joints, bone_names, bone_list, collection=None, at_origin=False):
    """An armature with ``bone_list`` bones: (key, side, parent key/side or None, head joint, tail joint)."""
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(obj)
    view_layer = bpy.context.view_layer
    for other in view_layer.objects:
        if other is not None:
            other.select_set(False)
    view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    edit = {}
    for bone_name, parent, head, tail in bone_list:
        eb = data.edit_bones.new(bone_name)
        if at_origin:
            eb.head, eb.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        else:
            eb.head, eb.tail = tuple(head), tuple(tail)
            if np.linalg.norm(np.array(tail) - np.array(head)) < 1e-4:
                eb.tail = tuple(np.array(head) + np.array((0.0, 0.0, 0.03)))
        if parent is not None and parent in edit and not at_origin:
            eb.parent = edit[parent]
        edit[bone_name] = eb
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.select_set(False)
    return obj


def bone_list(joints, names, sides=("l", "r"), extra=()):
    """Bones of a humanoid: (name, parent name, head, tail) in hierarchy order."""
    def bone(key, side=None):
        return sided(names[key], side)

    result = []
    torso = list(TORSO_CHAIN)
    for k, key in enumerate(torso):
        tail = joints[torso[k + 1]] if k + 1 < len(torso) else joints["head_top"]
        result.append((bone(key), bone(torso[k - 1]) if k else None, joints[key], tail))
    for side in sides:
        keys = LEG_CHAIN if "toe_" + side in joints else LEG_CHAIN[:2]
        chain = [(key, key + "_" + side) for key in keys]
        parent = bone("hips")
        for k, (key, joint) in enumerate(chain):
            if k + 1 < len(chain):
                tail = joints[chain[k + 1][1]]
            elif "toe_" + side in joints:
                tail = joints[joint] + np.array((0.0, -0.04, 0.0))
            else:
                tail = joints["ankle_" + side]
            result.append((bone(key, side), parent, joints[joint], tail))
            parent = bone(key, side)
        chain = [(key, key + "_" + side) for key in ARM_CHAIN] + [(None, "hand_end_" + side)]
        parent = bone("spine_c")
        for k, (key, joint) in enumerate(chain[:-1]):
            result.append((bone(key, side), parent, joints[joint], joints[chain[k + 1][1]]))
            parent = bone(key, side)
    result.extend(extra)
    return result


def clear():
    if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)
    for data in list(bpy.data.meshes) + list(bpy.data.armatures):
        if data.users == 0:
            (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.armatures).remove(data)
    bpy.context.view_layer.update()


def build_body(fingers=False):
    """The body: FFXIV joints and bone names, A-pose, on its armature "Skeleton"; with ``fingers``,
    straight ones (named Thumb1_L..., under j_te_l)."""
    joints = {name: np.array(point) for name, point in mirror(BODY_JOINTS).items()}
    vertices, faces, weights, markers = build_humanoid(joints, XIV_BONES, fingers=0.0 if fingers else None)
    body = mesh_object("Body", vertices, faces, weights)
    extra = [("n_root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.2))]
    if fingers:
        extra += finger_bones(joints, wrist="j_te_{s}")
    skeleton = armature_object("Skeleton", joints, XIV_BONES, bone_list(joints, XIV_BONES, extra=extra))
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    modifier.object = skeleton
    body.parent = skeleton
    return body, skeleton, joints


VRC_JOINTS = dict(scale=0.85, leg_scale=1.12, arm_angle=0.0)
BIPED_JOINTS = dict(scale=1.1, leg_scale=0.95, arm_angle=70.0, turn=90.0)
ANON_JOINTS = dict(scale=1.2, leg_scale=1.0, arm_angle=30.0, feet=False)
PIECE_JOINTS = dict(scale=1.1, leg_scale=1.05, arm_angle=45.0, turn=90.0)  # faces +X, like a real devkit's body
# Garment pieces cut from the pieces' body: the vertex groups each covers.
PIECE_REGIONS = {
    "top": ("mTorso", "mChest", "mCollarLeft", "mCollarRight", "mShoulderLeft", "mShoulderRight"),
    "skirt": ("mPelvis", "mHipLeft", "mHipRight"),
    "boot_l": ("mKneeLeft", "mAnkleLeft", "mFootLeft"),
    "boot_r": ("mKneeRight", "mAnkleRight", "mFootRight"),
}


def build_piece_body(legs_in=0.0):
    """A body that unrigged pieces are made for, like a real devkit's: "Piece Body", bent by "Piece Rig" with bone
    names like mPelvis and mHipLeft; with ``legs_in`` (degrees), its legs turned that much towards the middle about
    the hips, as that devkit body's are."""
    joints = model_joints(**PIECE_JOINTS)
    if legs_in:
        for side in ("l", "r"):
            hip = np.asarray(joints["hip_" + side], dtype=np.float64)
            # The body faces +X: turning about X tips the leg sideways; take the way that brings the knee in.
            turned = [_turn(np.asarray(joints["knee_" + side]) - hip, np.array((1.0, 0.0, 0.0)), sign * legs_in)
                      for sign in (1.0, -1.0)]
            sign = 1.0 if abs((hip + turned[0])[1]) < abs((hip + turned[1])[1]) else -1.0
            for name in ("knee", "ankle", "toe"):
                key = name + "_" + side
                joints[key] = hip + _turn(np.asarray(joints[key]) - hip, np.array((1.0, 0.0, 0.0)), sign * legs_in)
    vertices, faces, weights, _markers = build_humanoid(joints, PIECE_BONES)
    # Tube legs are mirror images of one another, so a boot would fit either: bulge each shin out at the
    # outer ankle, as real ankles do.
    vertices = np.array(vertices, dtype=np.float64)
    for side, sign in (("l", 1.0), ("r", -1.0)):
        axis = joints["ankle_" + side]
        for index, weight in enumerate(weights):
            if weight.get(sided(PIECE_BONES["knee"], side), 0.0) <= 0.5:
                continue
            out = (vertices[index, 1] - axis[1]) * sign
            if out > 0.0:
                height = np.exp(-((vertices[index, 2] - axis[2] - 0.1) / 0.06) ** 2)
                vertices[index, 1] += sign * out * 0.4 * height
    body = mesh_object("Piece Body", vertices, faces, weights)
    rig = armature_object("Piece Rig", joints, PIECE_BONES, bone_list(joints, PIECE_BONES))
    body.modifiers.new("Armature", 'ARMATURE').object = rig
    return body, rig, joints


def _prim(name, points, faces, at):
    """A prim as a .dae export of unrigged pieces holds it: the mesh fills the -0.5..0.5 cube, the object scales it
    to its size."""
    low, high = points.min(axis=0), points.max(axis=0)
    obj = mesh_object(name, (points - (low + high) / 2.0) / (high - low), faces, [])
    obj.scale = tuple(high - low)
    obj.location = tuple(at)
    bpy.context.view_layer.update()  # matrix_world, as an import leaves it
    return obj, (low + high) / 2.0


def prims_from(body, regions, shared, out=0.003, turn=0.0):
    """A prim per region (name, vertex group names) of ``body``: its vertices in those groups (most weight),
    ``out`` (m) out along their normals, turned ``turn`` degrees about Z (as a maker may upload a piece), at the
    point ``shared``. Returns (prim, the region's true centre) each."""
    mesh = body.data
    count = len(mesh.vertices)
    co = np.empty(count * 3)
    mesh.vertices.foreach_get("co", co)
    normals = np.array([tuple(v.normal) for v in mesh.vertices])
    points = co.reshape(-1, 3) + out * normals
    names = [group.name for group in body.vertex_groups]
    best = np.full(count, -1)
    most = np.zeros(count)
    for vert in mesh.vertices:
        for element in vert.groups:
            if element.weight > most[vert.index]:
                most[vert.index], best[vert.index] = element.weight, element.group
    result = []
    for name, groups in regions:
        wanted = {names.index(group) for group in groups if group in names}
        keep = np.flatnonzero([b in wanted for b in best])
        remap = {int(old): new for new, old in enumerate(keep)}
        faces = [tuple(remap[i] for i in poly.vertices) for poly in mesh.polygons
                 if all(i in remap for i in poly.vertices)]
        piece = points[keep]
        if turn:
            middle = (piece.min(axis=0) + piece.max(axis=0)) / 2.0
            piece = middle + (piece - middle) @ _turn_z(turn).T
        result.append(_prim(name, piece, faces, shared))
    return result


def halves_from(body, name, groups, shared, out=0.003, axis=1, turn=0.0):
    """The faces of ``body`` whose vertices are all in the vertex groups ``groups`` (most weight), cut in two along
    the plane across ``axis`` through their middle (the body faces +X: by default y, a left and a right half, "<name>
    Left" and "<name> Right"; axis 0: "<name> Front" and "<name> Back"). Each half keeps every vertex of its faces, so
    the two share those along the cut, ``out`` (m) out along their normals, turned ``turn`` degrees about Z (as a
    maker may upload a piece), and is a prim at the point ``shared``, as the export centres every piece on one spot.
    Returns (prim, the half's true centre, its vertices' indices in ``body``) each."""
    mesh = body.data
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    points = co.reshape(-1, 3) + out * np.array([tuple(v.normal) for v in mesh.vertices])
    wanted = {body.vertex_groups[group].index for group in groups if group in body.vertex_groups}
    best = [max(vert.groups, key=lambda element: element.weight).group if len(vert.groups) else -1
            for vert in mesh.vertices]
    faces = [tuple(poly.vertices) for poly in mesh.polygons if all(best[i] in wanted for i in poly.vertices)]
    used = np.unique(np.concatenate([np.array(face) for face in faces]))
    middle = (points[used, axis].min() + points[used, axis].max()) / 2.0
    result = []
    for side, sign in (("Left", 1.0), ("Right", -1.0)) if axis == 1 else (("Front", 1.0), ("Back", -1.0)):
        half = [face for face in faces if sign * (points[list(face), axis].mean() - middle) > 0.0]
        keep = np.unique(np.concatenate([np.array(face) for face in half]))
        remap = {int(old): new for new, old in enumerate(keep)}
        piece = points[keep]
        if turn:
            centre = (piece.min(axis=0) + piece.max(axis=0)) / 2.0
            piece = centre + (piece - centre) @ _turn_z(turn).T
        prim, centre = _prim("{:s} {:s}".format(name, side), piece,
                             [tuple(remap[i] for i in face) for face in half], shared)
        result.append((prim, centre, keep))
    return result


def shaft_prims(shared, radius=0.05, height=0.3, rings=31, segments=16, bulge=0.015):
    """A left and a right boot shaft as prims at the point ``shared``: open tubes of round rings along Z, the left one
    bulging out (+Y) above its middle and in (-Y) below it, as far each way, the right one its mirror image in Y. Their
    end rings are round and alike, so the ends of one lie on the other's after no move, and little else does.
    Returns (left, right)."""
    angles = 2.0 * math.pi * np.arange(segments) / segments
    points = []
    for ring in range(rings):
        z = height * ring / (rings - 1)
        swell = bulge * math.sin(math.pi * z / height) ** 2
        outer, inner = swell * (1.0 + 0.5 * math.sin(2.0 * math.pi * z / height)), \
            swell * (1.0 - 0.5 * math.sin(2.0 * math.pi * z / height))
        reach = radius + outer * np.maximum(np.sin(angles), 0.0) + inner * np.maximum(-np.sin(angles), 0.0)
        points.extend(zip(reach * np.cos(angles), reach * np.sin(angles), np.full(segments, z)))
    faces = [(ring * segments + s, ring * segments + (s + 1) % segments, (ring + 1) * segments + (s + 1) % segments,
              (ring + 1) * segments + s) for ring in range(rings - 1) for s in range(segments)]
    points = np.array(points)
    mirrored = points * (1.0, -1.0, 1.0)
    return (_prim("Shaft Left", points, faces, shared)[0],
            _prim("Shaft Right", mirrored, [face[::-1] for face in faces], shared)[0])


def ring_tube(radius, top_radius, bottom, top, rings, segments=96):
    """An open tube of ``rings`` round rings along Z from ``bottom`` to ``top``, its radius going from ``radius`` to
    ``top_radius``, a mirror image of itself in Y. Returns (points, triangles)."""
    angles = 2.0 * math.pi * np.arange(segments) / segments
    points = np.array([(r * math.cos(a), r * math.sin(a), z) for z, r in zip(np.linspace(bottom, top, rings),
                                                                              np.linspace(radius, top_radius, rings))
                       for a in angles])
    tris = []
    for ring in range(rings - 1):
        for s in range(segments):
            a, b = ring * segments + s, ring * segments + (s + 1) % segments
            tris += [(a, b, a + segments), (b, b + segments, a + segments)]
    return points, np.array(tris)


def _turn_z(degrees):
    angle = np.radians(degrees)
    return np.array(((np.cos(angle), -np.sin(angle), 0.0), (np.sin(angle), np.cos(angle), 0.0), (0.0, 0.0, 1.0)))


def box_prim(name, size, shared):
    """A box of ``size`` (x, y, z) as a prim at ``shared``: 24 vertices, each face its own four."""
    corners = []
    faces = []
    for axis in range(3):
        for sign in (-0.5, 0.5):
            first = len(corners)
            a, b = [k for k in range(3) if k != axis]
            for u, v in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                point = [0.0, 0.0, 0.0]
                point[axis], point[a], point[b] = sign, u, v
                corners.append(point)
            faces.append(tuple(range(first, first + 4)))
    return _prim(name, np.array(corners) * np.array(size), faces, shared)[0]


def dress_prim(joints, shared, out=0.004, step=0.01):
    """A tube dress around both legs of a pieces' body with ``joints`` (facing +X), from just under the hips to
    a little under the knees, ``out`` (m) off the thighs and shins, with flat panels across the gap between the
    legs in front and behind, rings and points about ``step`` apart, as a prim at ``shared``. Returns (prim, its
    true centre)."""
    def centre(side, z):
        chain = [np.asarray(joints[name + "_" + side], dtype=np.float64) for name in ("hip", "knee", "ankle")]
        for a, b in zip(chain, chain[1:]):
            if b[2] <= z <= a[2]:
                return a + (b - a) * (a[2] - z) / (a[2] - b[2])
        return chain[-1]

    top = min(joints["hip_l"][2], joints["hip_r"][2]) - 0.02
    bottom = joints["knee_l"][2] - 0.12
    heights = np.linspace(top, bottom, int(round((top - bottom) / step)) + 1)
    widest = max(abs(centre("l", z)[1] - centre("r", z)[1]) for z in heights)
    across = max(int(round(widest / step)), 2)
    arc = 16
    rings = []
    for z in heights:
        left, right = centre("l", z), centre("r", z)
        if left[1] < right[1]:
            left, right = right, left
        radius = (RADII["hip"] if z > joints["knee_l"][2] else RADII["knee"]) + out
        ring = []
        for t in np.linspace(0.0, 1.0, across, endpoint=False):  # front panel, right to left
            ring.append(right + (left - right) * t + np.array((radius, 0.0, 0.0)))
        for a in np.linspace(0.0, np.pi, arc, endpoint=False):  # around the left leg's outside
            ring.append(left + radius * np.array((np.cos(a), np.sin(a), 0.0)))
        for t in np.linspace(0.0, 1.0, across, endpoint=False):  # back panel, left to right
            ring.append(left + (right - left) * t - np.array((radius, 0.0, 0.0)))
        for a in np.linspace(np.pi, 2.0 * np.pi, arc, endpoint=False):  # around the right leg's outside
            ring.append(right + radius * np.array((np.cos(a), np.sin(a), 0.0)))
        rings.append(ring)
    count = len(rings[0])
    points = np.array([point for ring in rings for point in ring])
    faces = [(k * count + s, k * count + (s + 1) % count, (k + 1) * count + (s + 1) % count, (k + 1) * count + s)
             for k in range(len(rings) - 1) for s in range(count)]
    return _prim("Dress", points, faces, shared)


def write_piece_body_blend(path, legs_in=0.0, turn=0.0):
    """Save a stand-in for a real body devkit of unrigged pieces to ``path``: "Piece Body" bent by "Piece Rig" (legs
    ``legs_in`` degrees in, see `build_piece_body`), feet "Piece Feet" under it, a 40 m decoy bent by the rig and two
    stray prims; then remove them from the open file. With ``turn``, the body, its rig and feet are turned that many
    degrees about Z (as objects), as a devkit whose body faces -Y instead of +X."""
    body, rig, joints = build_piece_body(legs_in)
    feet = box_prim("Piece Feet", (0.3, 0.3, 0.06), (0.05, 0.0, 0.03))
    feet.data.transform(feet.matrix_world)
    feet.matrix_world = feet.matrix_world.Identity(4)
    if turn:
        for obj in (body, rig, feet):
            obj.matrix_world = obj.matrix_world.Rotation(math.radians(turn), 4, 'Z') @ obj.matrix_world
        bpy.context.view_layer.update()
    decoy = box_prim("Decoy", (40.0, 1.0, 40.0), (0.0, 0.0, 0.0))
    decoy.data.transform(decoy.matrix_world)
    decoy.matrix_world = decoy.matrix_world.Identity(4)
    # Like the devkit's nails and raised feet: unplaced pieces about 0.9 m across, over the ankles.
    nails = box_prim("Unplaced Nails", (0.9, 0.9, 0.8), (0.0, 0.0, 0.2))
    nails.data.transform(nails.matrix_world)
    nails.matrix_world = nails.matrix_world.Identity(4)
    for obj in (feet, decoy, nails):
        obj.modifiers.new("Armature", 'ARMATURE').object = rig
    strays = [box_prim("Stray", (0.1, 0.2, 0.3), (0.5, 0.5, 0.5)), box_prim("Stray", (0.2, 0.1, 0.1), (0.5, 0.5, 0.5))]
    # Like the devkit's own unplaced pieces: a rigged prim with more vertices than the body.
    count = len(body.data.vertices)
    co = np.empty(count * 3)
    body.data.vertices.foreach_get("co", co)
    co = np.concatenate([co.reshape(-1, 3), co.reshape(-1, 3) * 0.99])
    rigged = _prim("Rigged Prim", co, [], (0.0, 0.0, 1.0))[0]
    rigged.scale = (1.0, 1.0, 1.2)
    rigged.vertex_groups.new(name="mPelvis").add(list(range(len(co))), 1.0, 'REPLACE')
    rigged.modifiers.new("Armature", 'ARMATURE').object = rig
    # Like the devkit's Marvelous Designer stand-in: a body with more vertices on a rig of its own.
    other_rig = armature_object("Other Rig", joints, PIECE_BONES, bone_list(joints, PIECE_BONES))
    stand_in = mesh_object("Stand-in", co, [], [{"mPelvis": 1.0}] * len(co))
    stand_in.modifiers.new("Armature", 'ARMATURE').object = other_rig
    objects = [body, rig, feet, decoy, nails, rigged, other_rig, stand_in] + strays
    bpy.data.libraries.write(path, set(objects), fake_user=True)
    datas = [obj.data for obj in objects]
    for obj in objects:
        bpy.data.objects.remove(obj)
    for data in datas:
        (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)


def prims_only_blend(path):
    """Save a .blend holding only two prims to ``path``, then remove them from the open file."""
    objects = [box_prim("Stray", (0.1, 0.2, 0.3), (0.5, 0.5, 0.5)), box_prim("Stray", (0.2, 0.1, 0.1), (0.5, 0.5, 0.5))]
    bpy.data.libraries.write(path, set(objects), fake_user=True)
    datas = [obj.data for obj in objects]
    for obj in objects:
        bpy.data.objects.remove(obj)
    for data in datas:
        bpy.data.meshes.remove(data)


def window_manager_driver(obj):
    """Give ``obj`` a driver reading the window manager, as Yet Another Devkit's bodies have: appending it crashes
    Blender."""
    var = obj.driver_add("location", 0).driver.variables.new()
    var.type = 'SINGLE_PROP'
    var.targets[0].id_type = 'WINDOWMANAGER'
    var.targets[0].id = bpy.context.window_manager
    var.targets[0].data_path = "is_interface_locked"


def unsafe_copy(source, path, owners=(), extra=False):
    """Save to ``path`` the objects of the .blend ``source`` in a clean scene (the whole open file, as a user saves
    one), those named ``owners`` with a driver reading the window manager; with ``extra``, an empty "WM Reader" with
    one too. Then remove all that again."""
    clear()
    before = {item.as_pointer() for item in bpy.data.all_ids}
    try:
        with bpy.data.libraries.load(source, link=False) as (found, loaded):
            loaded.objects = list(found.objects)
        for obj in loaded.objects:
            if obj is not None:
                bpy.context.scene.collection.objects.link(obj)
                if obj.name in owners:
                    window_manager_driver(obj)
        if extra:
            reader = bpy.data.objects.new("WM Reader", None)
            bpy.context.scene.collection.objects.link(reader)
            window_manager_driver(reader)
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, check_existing=False)
    finally:
        made = [item for item in bpy.data.all_ids if item.as_pointer() not in before]
        if made:
            bpy.data.batch_remove(made)


BASE_THICKNESS = 0.95     # the base body's tubes against the FFXIV body's
JACKET_THICKNESS = 1.045  # an outfit made on it: 10 % looser than the base


def base_joints(lift=0.0, offset=(0.0, 0.0, 0.0), turn=0.0):
    """Joints of a base body and of outfits made on it: the body's own size and pose, ``lift`` higher (a heeled
    base), moved by ``offset`` and turned ``turn`` degrees about Z."""
    return model_joints(offset=(offset[0], offset[1], offset[2] + lift), turn=turn)


def _remove(objects):
    datas = [obj.data for obj in objects]
    for obj in objects:
        bpy.data.objects.remove(obj)
    for data in datas:
        (bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)


HAND_END_BONES = ("Hand End_L", "Hand End_R")  # bones of a base's rig that outfits made on it lack
HAND_END = 0.015  # m: see `at_hand_end`


def at_hand_end(points, joints, side):
    """Which of ``points`` lie within HAND_END of the end of the hand of ``joints`` on ``side``, along the hand."""
    end, wrist = np.asarray(joints["hand_end_" + side]), np.asarray(joints["wrist_" + side])
    along = (end - wrist) / np.linalg.norm(end - wrist)
    points = np.asarray(points, dtype=np.float64)
    return (np.linalg.norm(points - end, axis=1) < 0.05) & ((end - points) @ along < HAND_END)


def write_source_body_blend(path, lift=0.0, body_name="Base Body", posed=False, hand_ends=False):
    """Save a stand-in for a VRChat base to ``path``: ``body_name`` (tubes BASE_THICKNESS as thick as the body's)
    bent by and parented to "Armature", with a shape key at 0, and an outfit "Loose Outfit" on the same armature
    that has more vertices than the body; with ``posed``, the armature saved with an arm bone turned; with
    ``hand_ends``, a bone of HAND_END_BONES below each hand, which `build_on_base`'s rig lacks, with the body's
    vertices at the hand's end (`at_hand_end`) weighted to it alone. Then remove them from the open file. Returns
    the body's world positions and its faces, as made."""
    joints = base_joints(lift)
    vertices, faces, weights, _markers = build_humanoid(joints, VRC_BONES, thickness=BASE_THICKNESS)
    extra = []
    if hand_ends:
        for side, name in zip(("l", "r"), HAND_END_BONES):
            end, wrist = joints["hand_end_" + side], sided(VRC_BONES["wrist"], side)
            extra.append((name, wrist, end, end + 0.3 * (end - joints["wrist_" + side])))
            for index in np.flatnonzero(at_hand_end(vertices, joints, side)):
                if set(weights[index]) == {wrist}:
                    weights[index] = {name: 1.0}
    body = mesh_object(body_name, vertices, faces, weights)
    rig = armature_object("Armature", joints, VRC_BONES, bone_list(joints, VRC_BONES, extra=extra))
    body.modifiers.new("Armature", 'ARMATURE').object = rig
    body.parent = rig
    body.shape_key_add(name="Basis", from_mix=False)
    body.shape_key_add(name="Thicker", from_mix=False).value = 0.0
    loose, loose_faces, loose_weights, _m = build_humanoid(joints, VRC_BONES, thickness=1.0)
    wide, wide_faces, wide_weights, _m = build_humanoid(joints, VRC_BONES, thickness=1.05)
    count = len(loose)
    outfit = mesh_object("Loose Outfit", np.concatenate((loose, wide)),
                         loose_faces + [tuple(i + count for i in face) for face in wide_faces],
                         loose_weights + wide_weights)
    outfit.modifiers.new("Armature", 'ARMATURE').object = rig
    outfit.parent = rig
    if posed:
        rig.pose.bones["Arm_L"].rotation_mode = 'XYZ'
        rig.pose.bones["Arm_L"].rotation_euler = (0.0, 0.6, 0.0)
    bpy.data.libraries.write(path, {body, rig, outfit}, fake_user=True)
    made = np.array(vertices, dtype=np.float64)
    _remove([body, outfit, rig])
    return made, faces


def build_on_base(lift=0.0, offset=(0.0, 0.0, 0.0), turn=0.0, thickness=JACKET_THICKNESS, name="Jacket"):
    """An outfit made on the base of `write_source_body_blend`: ``name`` (tubes ``thickness`` as thick as the
    body's) on "<name> Armature", which has the base's bones at the base's places and a jiggle bone of its
    own. Returns (model, armature, joints, markers, weights)."""
    joints = base_joints(lift, offset, turn)
    vertices, faces, weights, markers = build_humanoid(joints, VRC_BONES, thickness=thickness)
    model = mesh_object(name, vertices, faces, weights)
    extra = [("Skirt Jiggle", "Hips", joints["hips"] + np.array((0.0, -0.1, -0.1)),
              joints["hips"] + np.array((0.0, -0.1, -0.25)))]
    armature = armature_object(name + " Armature", joints, VRC_BONES, bone_list(joints, VRC_BONES, extra=extra))
    model.modifiers.new("Armature", 'ARMATURE').object = armature
    model.parent = armature
    return model, armature, joints, markers, weights


def root_prim(at=(0.0, 0.0, 0.0)):
    """The root prim of an export of unrigged pieces: a 2 cm cube at the origin."""
    return box_prim("Piece Root", (0.02, 0.02, 0.02), at)


def build_vrc(fingers=None):
    """The VRChat-style model on its armature "VRC Armature", with a shape key "Wave" (the hands 2 cm up);
    with ``fingers`` (a curl in degrees), fingers too."""
    collection = bpy.data.collections.new("VRC")
    bpy.context.scene.collection.children.link(collection)
    joints = model_joints(**VRC_JOINTS)
    vertices, faces, weights, markers = build_humanoid(joints, VRC_BONES, fingers=fingers)
    # A jiggle bone on the left thigh and a breast bone on the chest take some weight.
    for index, weight in enumerate(weights):
        if weight.get("Leg_L", 0.0) == 1.0 and vertices[index][2] < joints["hip_l"][2] - 0.1:
            weights[index] = {"Leg_L": 0.7, "Thigh Jiggle_L": 0.3}
        if weight.get("Chest", 0.0) == 1.0 and vertices[index][1] < -0.05:
            weights[index] = {"Chest": 0.5, "Boob_L": 0.5}
    model = mesh_object("VRC Suit", vertices, faces, weights, collection)
    extra = [("Thigh Jiggle_L", "Leg_L", joints["hip_l"] + np.array((0.0, -0.05, -0.1)),
              joints["hip_l"] + np.array((0.0, -0.05, -0.2))),
             ("Boob_L", "Chest", joints["spine_c"] + np.array((0.05, -0.08, 0.0)),
              joints["spine_c"] + np.array((0.05, -0.14, 0.0)))]
    if fingers is not None:
        extra += finger_bones(joints, curl=fingers)
    armature = armature_object("VRC Armature", joints, VRC_BONES, bone_list(joints, VRC_BONES, extra=extra),
                               collection)
    modifier = model.modifiers.new("Armature", 'ARMATURE')
    modifier.object = armature
    model.parent = armature
    model.shape_key_add(name="Basis", from_mix=False)
    key = model.shape_key_add(name="Wave", from_mix=False)
    key.value = 0.0
    co = np.empty(len(key.data) * 3)
    key.data.foreach_get("co", co)
    co = co.reshape(-1, 3)
    hands = np.array([("Wrist_L" in w or "Wrist_R" in w) for w in weights])
    co[hands, 2] += 0.02
    key.data.foreach_set("co", co.ravel())
    return model, armature, joints, markers


def build_biped():
    """The Biped model, without its armature, in two meshes ("Biped Body", "Biped Arms")."""
    collection = bpy.data.collections.new("Biped")
    bpy.context.scene.collection.children.link(collection)
    joints = model_joints(**BIPED_JOINTS)
    vertices, faces, weights, markers = build_humanoid(joints, BIPED_BONES)
    # Split: the arm tubes (and their markers) go to a second mesh.
    arm_vertex = np.array([any("Clavicle" in g or "Arm" in g or "Forearm" in g or "Hand" in g for g in w)
                           for w in weights])
    objects = []
    for name, keep in (("Biped Body", ~arm_vertex), ("Biped Arms", arm_vertex)):
        index = np.flatnonzero(keep)
        remap = {int(old): new for new, old in enumerate(index)}
        part_faces = [tuple(remap[i] for i in face) for face in faces if all(i in remap for i in face)]
        obj = mesh_object(name, vertices[index], part_faces, [weights[i] for i in index], collection)
        obj.modifiers.new("Biped_Skeleton", 'ARMATURE')  # its armature was deleted
        objects.append(obj)
    part_markers = []
    for obj, keep in zip(objects, (~arm_vertex, arm_vertex)):
        index = np.flatnonzero(keep)
        remap = {int(old): new for new, old in enumerate(index)}
        part_markers.append({remap[v]: joint for v, joint in markers.items() if v in remap})
    return objects, joints, part_markers


def skirt(joints, bias=0.0, bones=VRC_BONES):
    """A long skirt, flaring from the hips to below the knees, weighted like the legs under it: the hips'
    bone near the waist, below it both thighs' bones, each more on its own side, and ``bias`` of the right
    thigh's weight given to the left one instead (skirts are often weighted unevenly). Returns (vertices,
    faces, weights)."""
    hips = np.asarray(joints["hips"], dtype=np.float64)
    knee = (np.asarray(joints["knee_l"]) + np.asarray(joints["knee_r"])) / 2.0
    top, bottom = hips[2] - 0.02, knee[2] - 0.15
    left, right = bones["hip"].replace("{S}", "L"), bones["hip"].replace("{S}", "R")
    vertices, faces, weights = [], [], []
    rings = 30
    for i in range(rings + 1):
        t = i / rings
        z = top + (bottom - top) * t
        radius = 0.19 + 0.12 * t
        start = len(vertices)
        for k in range(24):
            angle = 2.0 * math.pi * k / 24
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            vertices.append(np.array((hips[0] + x, hips[1] + y, z)))
            waist = max(0.0, 1.0 - t / 0.25)  # the hips' bone near the waist only
            side = 0.5 + 0.5 * x / radius  # 1 on the left, 0 on the right
            w_left, w_right = (1.0 - waist) * side, (1.0 - waist) * (1.0 - side)
            w_left, w_right = w_left + bias * w_right, (1.0 - bias) * w_right
            weights.append({bones["hips"]: waist, left: w_left, right: w_right})
        if i > 0:
            previous = start - 24
            for k in range(24):
                faces.append((previous + k, previous + (k + 1) % 24, start + (k + 1) % 24, start + k))
    return vertices, faces, weights


def half_body(vertices, faces, weights, markers, keep_upper):
    """Only the upper body (no legs, torso from the waist up) or the lower one (no arms or fingers, torso up
    to the waist) of a humanoid from `build_humanoid`: its vertices, faces, weights and markers."""
    joints_upper = ("Shoulder", "Arm", "Elbow", "Wrist", "Thumb", "Index", "Middle", "Ring", "Little", "Chest",
                    "Neck", "Head")
    keep = []
    for weight in weights:
        upper = any(name.startswith(joints_upper) for name in weight)
        lower = any(name.startswith(("Leg", "Knee", "Foot", "Toe")) for name in weight)
        keep.append(upper if keep_upper else lower or not upper and not lower)
    keep = np.array(keep)
    index = np.flatnonzero(keep)
    remap = {int(old): new for new, old in enumerate(index)}
    part_faces = [tuple(remap[i] for i in face) for face in faces if all(i in remap for i in face)]
    part_markers = {remap[v]: joint for v, joint in markers.items() if v in remap}
    return vertices[index], part_faces, [weights[i] for i in index], part_markers


def build_anon(seed=3, fingers=None, skirt_bias=None, half=None):
    """The anonymous model: groups bone_00.. in random order, on an armature with every bone at the origin;
    with ``fingers`` (a curl in degrees), fingers too; with ``skirt_bias``, a long skirt (see `skirt`);
    with ``half`` ("upper" or "lower"), only that half of the body."""
    collection = bpy.data.collections.new("Anon")
    bpy.context.scene.collection.children.link(collection)
    joints = model_joints(**ANON_JOINTS)
    vertices, faces, weights, markers = build_humanoid(joints, VRC_BONES, fingers=fingers)
    if half is not None:
        vertices, faces, weights, markers = half_body(vertices, faces, weights, markers, half == "upper")
    if skirt_bias is not None:
        v, f, w = skirt(joints, skirt_bias)
        first = len(vertices)
        vertices = np.concatenate([vertices, np.array(v)])
        faces = faces + [tuple(i + first for i in face) for face in f]
        weights = weights + w
    real = sorted({g for w in weights for g in w})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(real))
    rename = {name: "bone_{:02d}".format(int(k)) for name, k in zip(real, order)}
    anon_weights = [{rename[g]: v for g, v in w.items()} for w in weights]
    model = mesh_object("Anon Body", vertices, faces, anon_weights, collection)
    names = sorted(rename.values())
    armature = armature_object("Anon Armature", joints, {}, [(n, None, (0, 0, 0), (0, 0, 1)) for n in names],
                               collection, at_origin=True)
    modifier = model.modifiers.new("Armature", 'ARMATURE')
    modifier.object = armature
    model.parent = armature
    # The part each anonymous group really is, from its original bone name (and a finger's bones' order).
    from magic_fit import lineup
    parents = {name: None for name in real}
    for side in ("l", "r"):
        for finger in FINGERS:
            for k in (1, 2, 3):
                if finger_bone(finger, k, side) in parents:
                    parents[finger_bone(finger, k, side)] = (finger_bone(finger, k - 1, side) if k > 1 else
                                                            VRC_BONES["wrist"].replace("{S}", side.upper()))
    real_parts = lineup.bone_parts(real, parents)
    truth = {rename[name]: real_parts[name] for name in real}
    return model, armature, joints, markers, truth


CP_JOINTS = dict(scale=1.08, leg_scale=1.05, arm_angle=30.0, turn=180.0)


def build_cyberpunk(copies=False):
    """The Cyberpunk 2077 import "CP Body" on armature "CP Armature", whose bones hang from none (see the
    module's notes); with ``copies``, its arms are a second mesh "CP Arms" on a copy of the armature, "CP
    Armature Copy". Returns (meshes, armatures, joints, markers per mesh)."""
    collection = bpy.data.collections.new("CP")
    bpy.context.scene.collection.children.link(collection)
    joints = model_joints(**CP_JOINTS)
    vertices, faces, weights, markers = build_humanoid(joints, CP_BONES)
    halfway = {}
    for side in ("l", "r"):
        for start, end, segment, twist in (("shoulder", "elbow", "{Side}Arm", "{s}_SHL_0_JNT"),
                                           ("elbow", "wrist", "{Side}ForeArm", "{s}_Wrist_0_JNT")):
            halfway[sided(twist, side)] = (sided(segment, side), joints[start + "_" + side], joints[end + "_" + side])
    muscles = {}
    for side in ("l", "r"):
        # On the back below the shoulder blade (the model faces +Y), and on the buttock.
        outward = np.sign(joints["shoulder_" + side][0])
        muscles[sided("{s}_latissimusDorsi_mscl_JNT", side)] = joints["spine_c"] + np.array((outward * 0.08, -0.1, 0.0))
        muscles[sided("{s}_leg_buttock_mscl_JNT", side)] = joints["hip_" + side] + np.array((0.0, -0.08, 0.03))
    torso = {sided(CP_BONES[key], None) for key in TORSO_CHAIN}
    for index, weight in enumerate(weights):
        point = vertices[index]
        for twist, (segment, start, end) in halfway.items():
            along = np.dot(point - start, end - start) / np.dot(end - start, end - start)
            if weight.get(segment, 0.0) == 1.0 and 0.5 < along < 1.0 - 0.03 / np.linalg.norm(end - start):
                weights[index] = {segment: 0.5, twist: 0.5}
        for muscle, place in muscles.items():
            bone = next(iter(weight))
            if len(weight) == 1 and bone in torso and np.linalg.norm(point - place) < 0.06:
                weights[index] = {bone: 0.6, muscle: 0.4}
    extra = [(twist, None, (start + end) / 2.0, end) for twist, (_segment, start, end) in halfway.items()]
    extra += [(muscle, None, place, place + np.array((0.0, -0.03, 0.0))) for muscle, place in muscles.items()]
    bones = [(name, None, head, tail) for name, _parent, head, tail in bone_list(joints, CP_BONES, extra=extra)]
    parts = [(vertices, faces, weights, markers)]
    if copies:
        arm = np.array([any(name.endswith(("Arm", "ForeArm", "Hand", "Shoulder", "_JNT")) and "latissimus" not in name
                            and "buttock" not in name for name in w) for w in weights])
        parts = []
        for keep in (~arm, arm):
            index = np.flatnonzero(keep)
            remap = {int(old): new for new, old in enumerate(index)}
            kept = [tuple(remap[i] for i in face) for face in faces if all(i in remap for i in face)]
            parts.append((vertices[index], kept, [weights[i] for i in index],
                          {remap[v]: joint for v, joint in markers.items() if v in remap}))
    meshes, armatures = [], []
    for (v, f, w, _m), name, rig in zip(parts, ("CP Body", "CP Arms"), ("CP Armature", "CP Armature Copy")):
        model = mesh_object(name, v, f, w, collection)
        armature = armature_object(rig, joints, CP_BONES, bones, collection)
        modifier = model.modifiers.new("Armature", 'ARMATURE')
        modifier.object = armature
        meshes.append(model)
        armatures.append(armature)
    return meshes, armatures, joints, [m for _v, _f, _w, m in parts]


def build():
    """Everything: returns a dict of the objects."""
    clear()
    body, skeleton, body_joints = build_body()
    vrc, vrc_armature, vrc_joints, vrc_markers = build_vrc()
    bipeds, biped_joints, biped_markers = build_biped()
    anon, anon_armature, anon_joints, anon_markers, anon_truth = build_anon()
    bpy.context.scene.magic_fit.target = body
    return {
        "body": body, "skeleton": skeleton, "body_joints": body_joints,
        "vrc": vrc, "vrc_armature": vrc_armature, "vrc_joints": vrc_joints, "vrc_markers": vrc_markers,
        "bipeds": bipeds, "biped_joints": biped_joints, "biped_markers": biped_markers,
        "anon": anon, "anon_armature": anon_armature, "anon_joints": anon_joints, "anon_markers": anon_markers,
        "anon_truth": anon_truth,
    }


def select(objects, active=None):
    view_layer = bpy.context.view_layer
    for obj in view_layer.objects:
        if obj is not None:
            obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    view_layer.objects.active = active or (objects[0] if objects else None)


def world_positions(obj, key=None):
    """World positions of mesh ``obj``: its vertices, or shape key ``key``'s."""
    data = obj.data.shape_keys.key_blocks[key].data if key is not None else obj.data.vertices
    co = np.empty(len(data) * 3)
    data.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def displayed_positions(obj):
    """World positions of mesh ``obj`` as displayed (shape keys, armature...)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    evaluated.to_mesh_clear()
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def marker_errors(obj, markers, body_joints):
    """Distance of each marker (vertex -> joint name) of ``obj`` from the body's joint of the same name
    (markers the body has no joint for are left out)."""
    co = world_positions(obj)
    return {joint: float(np.linalg.norm(co[v] - body_joints[joint])) for v, joint in markers.items()
            if joint in body_joints}


def finger_bones(joints, sides=("l", "r"), wrist="Wrist_{S}", curl=0.0):
    """Finger bones for `armature_object` (name, parent, head, tail) along the fingers of `finger_chains`,
    under the hand bone ``wrist``."""
    result = []
    for side in sides:
        for finger, points in finger_chains(joints, side, curl).items():
            parent = wrist.replace("{S}", side.upper()).replace("{s}", side)
            for k in (1, 2, 3):
                name = finger_bone(finger, k, side)
                result.append((name, parent, points[k - 1], points[k]))
                parent = name
    return result


# -----------------------------------------------------------------------------
# Hair (Line Up's Hair mode)

# The head: an ellipsoid about as wide, deep and tall as the game's, open at the neck.
HEAD_CENTRE = np.array((0.0, -0.01, 1.56))
HEAD_AXES = np.array((0.075, 0.095, 0.11))
# The hair's two layers lie this far off the head it was made on.
HAIR_LAYERS = (0.002, 0.009)
# Where the hair comes from: this much bigger, moved this far.
HAIR_SCALE = 1.25
HAIR_OFFSET = np.array((0.02, -0.03, 0.2))


def ellipsoid(axes, centre=HEAD_CENTRE, rings=28, segments=56, lowest=math.pi, keep=None):
    """Vertices and faces of an ellipsoid of ``axes`` around ``centre``: rings from the top (a pole, then quads)
    down to the polar angle ``lowest``, leaving it open below. ``keep(point)`` can leave quads out. Returns
    (vertices, faces, (ring, segment) of each vertex)."""
    vertices = [tuple(centre + (0.0, 0.0, axes[2]))]
    grid = [(0, 0)]
    count = max(2, int(round(rings * lowest / math.pi)))
    for i in range(1, count + 1):
        theta = lowest * i / count
        for j in range(segments):
            phi = 2.0 * math.pi * j / segments
            unit = np.array((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)))
            vertices.append(tuple(centre + axes * unit))
            grid.append((i, j))

    def index(i, j):
        return 1 + (i - 1) * segments + j % segments

    faces = []
    for j in range(segments):
        faces.append((0, index(1, j), index(1, j + 1)))
    for i in range(1, count):
        for j in range(segments):
            quad = (index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1))
            middle = np.mean([vertices[k] for k in quad], axis=0)
            if keep is None or keep(middle):
                faces.append(quad)
    return np.array(vertices), faces, grid


def build_head():
    """The head, as the face model's 0.0 mesh would be: a skull open at the neck."""
    vertices, faces, _grid = ellipsoid(HEAD_AXES, lowest=0.8 * math.pi)
    return mesh_object("c0201f0001_fac Part 0.0", vertices, faces, [])


def hair_parts(narrower=0.0, junk=False, long=False):
    """Hair made on the head (``narrower``: on one that much narrower), as it would sit on it: two layers over
    the skull but the face, three locks hanging at the back (``long``: down to the hips) and, with ``junk``, a
    sheet through the skull (as the game's hair has). Returns (vertices, faces, which part each vertex is: 0 inner layer, 1 outer, 2 locks, 3
    sheet), with the layers' vertices in the same order."""
    axes = HEAD_AXES - (narrower, 0.0, 0.0)
    centre = HEAD_CENTRE

    def not_face(point):
        # Down to the nape at the back, to the ears at the sides, to the brow in front.
        front = point[1] < centre[1] - 0.03 and point[2] < centre[2] + 0.015
        sides = point[1] < centre[1] + 0.03 and point[2] < centre[2] - 0.03
        return not (front or sides)

    vertices, faces, part = [], [], []
    for k, gap in enumerate(HAIR_LAYERS):
        v, f, _grid = ellipsoid(axes + gap, lowest=0.75 * math.pi, keep=not_face)
        first = len(vertices)
        vertices.extend(v.tolist())
        faces.extend(tuple(i + first for i in face) for face in f)
        part.extend([k] * len(v))
    rows = 40 if long else 12
    for x in (-0.04, 0.0, 0.04):
        first = len(vertices)
        for row in range(rows):
            z = centre[2] - 0.02 - 0.02 * row
            for dx in (-0.01, 0.01):
                vertices.append((x + dx, centre[1] + axes[1] + 0.012, z))
        faces.extend((first + 2 * r, first + 2 * r + 1, first + 2 * r + 3, first + 2 * r + 2) for r in range(rows - 1))
        part.extend([2] * 2 * rows)
    if junk:
        first = len(vertices)
        for row in range(5):
            for column in range(5):
                vertices.append((-0.03 + 0.015 * column, centre[1], centre[2] - 0.03 + 0.015 * row))
        faces.extend((first + 5 * r + c, first + 5 * r + c + 1, first + 5 * (r + 1) + c + 1, first + 5 * (r + 1) + c)
                     for r in range(4) for c in range(4))
        part.extend([3] * 25)
    return np.array(vertices), faces, np.array(part)


def from_elsewhere(points):
    """Hair as it comes from elsewhere: HAIR_SCALE bigger about the head's centre, moved by HAIR_OFFSET."""
    return (points - HEAD_CENTRE) * HAIR_SCALE + HEAD_CENTRE + HAIR_OFFSET


def build_hair(narrower=0.0, junk=False, armature=False, long=False):
    """The hair as imported from elsewhere, as one mesh "Hair" (with "Hair Bone" bending it all with
    ``armature``). Returns (mesh, part of each vertex, armature or None)."""
    vertices, faces, part = hair_parts(narrower, junk, long)
    rig = None
    if armature:
        head = from_elsewhere(HEAD_CENTRE[None])[0]
        rig = armature_object("Hair Armature", {}, {}, [("Hair Bone", None, head, head + (0.0, 0.0, 0.1))])
    obj = mesh_object("Hair", from_elsewhere(vertices), faces, [{"Hair Bone": 1.0}] * len(vertices) if armature else [])
    if rig is not None:
        modifier = obj.modifiers.new("Armature", 'ARMATURE')
        modifier.object = rig
    return obj, part, rig
