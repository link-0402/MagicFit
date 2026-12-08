"""Headless tests for Line Up (the Body Fit panel's Line Up section).

Run from the repository root:
    blender -b --factory-startup --python tests/test_lineup_core.py
"""

import math
import os
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

ROOT =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "deps")
if os.path.isdir(DEPS):
    sys.path.insert(0, DEPS)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import lineup as fixture  # noqa: E402
import magic_fit  # noqa: E402
from magic_fit import easing, hairlineup, lineup, operators  # noqa: E402
from magic_fit.robust_transfer import dependencies  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("ok:   " if condition else "FAIL: ") + message)
    if not condition:
        FAILURES.append(message)


def mm(value):
    return "{:.2f} mm".format(1000.0 * value)


# -----------------------------------------------------------------------------
# Names

def test_classify():
    cases = {
        # 3ds Max Biped, Valve
        "Bip001-L-UpperArm": ("upperarm", "l"), "Bip001 R Forearm": ("forearm", "r"), "Bip01_L_Thigh": ("thigh", "l"),
        "Bip001-R-Calf": ("shin", "r"), "Bip001-L-Toe0": ("foot", "l"), "Bip001-L-Finger12": ("hand", "l"),
        "Bip001-Spine2": ("torso", None), "Bip001-Neck": ("neck", None), "Bip001-L-Clavicle": ("clavicle", "l"),
        "ValveBiped.Bip01_L_Forearm": ("forearm", "l"), "Ab-L-UpperArm-Tw0": ("upperarm", "l"),
        "Ab-L-Becep": ("upperarm", "l"), "Ab-R-Calf-Tw1": ("shin", "r"), "Ab-NeckSub": ("neck", None),
        # Mixamo
        "mixamorig:Hips": ("torso", None), "mixamorig:LeftUpLeg": ("thigh", "l"), "mixamorig:LeftLeg": ("leg", "l"),
        "mixamorig:RightForeArm": ("forearm", "r"), "mixamorig:LeftShoulder": ("clavicle", "l"),
        "mixamorig:LeftHandIndex1": ("hand", "l"), "mixamorig:RightToeBase": ("foot", "r"),
        "mixamorig:HeadTop_End": ("head", None),
        # Unreal
        "pelvis": ("torso", None), "spine_03": ("torso", None), "neck_01": ("neck", None), "clavicle_l": ("clavicle", "l"),
        "upperarm_twist_01_l": ("upperarm", "l"), "lowerarm_r": ("forearm", "r"), "calf_l": ("shin", "l"),
        "ball_r": ("foot", "r"), "thigh_twist_01_r": ("thigh", "r"),
        # Unity / VRChat / CATS / VRoid
        "Hips": ("torso", None), "Chest": ("torso", None), "Arm_L": ("upperarm", "l"), "Elbow_R": ("forearm", "r"),
        "Leg_L": ("leg", "l"), "Knee_R": ("shin", "r"), "Left elbow": ("forearm", "l"), "Right knee": ("shin", "r"),
        "Left ankle": ("foot", "l"), "Left wrist": ("hand", "l"), "Left shoulder": ("clavicle", "l"),
        "Left arm": ("upperarm", "l"), "UpperArm.L": ("upperarm", "l"), "LowerLeg.R": ("shin", "r"),
        "J_Bip_C_Hips": ("torso", None), "J_Bip_L_UpperArm": ("upperarm", "l"), "J_Bip_R_LowerLeg": ("shin", "r"),
        "J_Bip_L_ToeBase": ("foot", "l"), "Middle Finger 02_L": ("hand", "l"), "Thigh Jiggle_L": ("thigh", "l"),
        # Rigify, DAZ
        "DEF-upper_arm.L": ("upperarm", "l"), "DEF-forearm.R": ("forearm", "r"), "DEF-thigh.L": ("thigh", "l"),
        "DEF-shin.R": ("shin", "r"), "DEF-spine.003": ("torso", None), "DEF-breast.L": ("torso", "l"),
        "lShldrBend": ("upperarm", "l"), "rForearmTwist": ("forearm", "r"), "lThighBend": ("thigh", "l"),
        "rShin": ("shin", "r"), "lCollar": ("clavicle", "l"), "chestUpper": ("torso", None), "neckLower": ("neck", None),
        "lthigh": ("thigh", "l"),
        # The Sims (named), FFXIV
        "b__L_UpperArm__": ("upperarm", "l"), "b__R_Calf__": ("shin", "r"), "b__Spine1__": ("torso", None),
        "b__L_ShoulderTwist__": ("upperarm", "l"), "b__R_ForearmTwist__": ("forearm", "r"),
        "b__L_Mid1__": ("hand", "l"), "b__CAS_R_Breast__": ("torso", "r"), "b__R_ThighTwist__": ("thigh", "r"),
        "j_kosi": ("torso", None), "j_sebo_c": ("torso", None), "j_kubi": ("neck", None), "j_kao": ("head", None),
        "j_sako_l": ("clavicle", "l"), "j_ude_a_l": ("upperarm", "l"), "j_ude_b_r": ("forearm", "r"),
        "j_te_l": ("hand", "l"), "j_oya_a_r": ("hand", "r"), "j_asi_a_l": ("thigh", "l"), "j_asi_c_r": ("shin", "r"),
        "j_asi_d_l": ("foot", "l"), "j_asi_e_r": ("foot", "r"), "n_hizasoubi_l": ("shin", "l"),
        # MMD
        "左腕": ("upperarm", "l"), "右ひじ": ("forearm", "r"), "左足首": ("foot", "l"), "右足": ("thigh", "r"),
        "左ひざ": ("shin", "l"), "左肩": ("clavicle", "l"), "首": ("neck", None), "上半身": ("torso", None),
        # Sides written as hips, and names saying nothing
        "LeftHip": ("thigh", "l"), "Tail_root": (None, None), "bone_07": (None, None), "n_root": (None, None),
    }
    wrong = {name: (lineup.classify(name), want) for name, want in cases.items() if lineup.classify(name) != want}
    check(not wrong, "names: {:d} bone names of 10 naming schemes classified ({})".format(
        len(cases), wrong if wrong else "all right"))


def test_second_life_names():
    names = ["mPelvis", "mTorso", "mChest", "mNeck", "mHead", "mCollarLeft", "mShoulderLeft", "mElbowLeft",
             "mWristLeft", "mHipLeft", "mKneeLeft", "mAnkleLeft", "L_UPPER_ARM"]
    parents = {"mPelvis": None, "mTorso": "mPelvis", "mChest": "mTorso", "mNeck": "mChest", "mHead": "mNeck",
               "mCollarLeft": "mChest", "mShoulderLeft": "mCollarLeft", "mElbowLeft": "mShoulderLeft",
               "mWristLeft": "mElbowLeft", "mHipLeft": "mPelvis", "mKneeLeft": "mHipLeft",
               "mAnkleLeft": "mKneeLeft", "L_UPPER_ARM": "mShoulderLeft"}
    parts = lineup.bone_parts(names, parents)
    check(parts["mCollarLeft"] == "clavicle_l", "Second Life: mCollar is the clavicle")
    check(parts["mShoulderLeft"] == "upperarm_l", "Second Life: mShoulder is the upper arm")
    check(parts["mElbowLeft"] == "forearm_l" and parts["mHipLeft"] == "thigh_l",
          "Second Life: mElbow is the forearm, mHip the thigh")
    handles = dict(parents, LEFT_HANDLE="mChest", L_HAND="mWristLeft")
    parts = lineup.bone_parts(list(handles), handles)
    check(parts["LEFT_HANDLE"] == "torso" and parts["L_HAND"] == "hand_l",
          "Second Life: an attachment handle on the chest is not a hand ({:s})".format(parts["LEFT_HANDLE"]))
    no_collar = {name: parent for name, parent in parents.items() if name != "mCollarLeft"}
    no_collar["mShoulderLeft"] = "mChest"
    parts = lineup.bone_parts(list(no_collar), no_collar)
    check(parts["mShoulderLeft"] == "clavicle_l", "a shoulder bone without a collar stays a clavicle")


def test_leg_bones():
    # Mixamo: LeftUpLeg (thigh) > LeftLeg (shin). VRChat: Leg_L (thigh) > Knee_L, with a jiggle bone.
    parents = {"Hips": None, "LeftUpLeg": "Hips", "LeftLeg": "LeftUpLeg", "LeftFoot": "LeftLeg"}
    parts = lineup.bone_parts(list(parents), parents)
    check(parts["LeftUpLeg"] == "thigh_l" and parts["LeftLeg"] == "shin_l" and parts["LeftFoot"] == "foot_l",
          "legs: Mixamo's Leg is the shin")
    parents = {"Hips": None, "Leg_L": "Hips", "Knee_L": "Leg_L", "Thigh Jiggle_L": "Leg_L", "Skirt_L": "Leg_L",
               "Foot_L": "Knee_L"}
    parts = lineup.bone_parts(list(parents), parents)
    check(parts["Leg_L"] == "thigh_l" and parts["Knee_L"] == "shin_l" and parts["Skirt_L"] == "thigh_l",
          "legs: VRChat's Leg is the thigh, a skirt bone below it goes with it")
    parts, named = lineup.group_parts_by_name(["LeftUpLeg", "LeftLeg", "Leg_R", "Knee_R"])
    check(parts["LeftLeg"] == "shin_l" and parts["Leg_R"] == "thigh_r" and named == 4,
          "legs: settled by the other groups without an armature")


def test_main_bones():
    # 3ds Max Biped hangs the clavicles from the neck; helpers beside them hang from the spine, higher up.
    parents = {"Bip001-Pelvis": None, "Bip001-Spine": "Bip001-Pelvis", "Bip001-Spine2": "Bip001-Spine",
               "Bip001-Neck": "Bip001-Spine2", "Bip001-L-Clavicle": "Bip001-Neck",
               "Bip001-L-UpperArm": "Bip001-L-Clavicle", "Bip001-L-Forearm": "Bip001-L-UpperArm",
               "Ab-L-Trape0": "Bip001-Spine2", "Ab-L-Shoulder0": "Bip001-Spine2",
               "Ab-L-UpperArm-Tw0": "Bip001-L-UpperArm"}
    parts = lineup.bone_parts(list(parents), parents)
    mains = lineup.main_bones(parts, parents)
    check(mains["clavicle_l"] == "Bip001-L-Clavicle" and mains["upperarm_l"] == "Bip001-L-UpperArm",
          "main bones: the clavicle the arm hangs from, not a helper beside it ({})".format(mains["clavicle_l"]))
    check(mains["torso"] == "Bip001-Pelvis" and mains["neck"] == "Bip001-Neck", "main bones: pelvis and neck")


def test_finger_names():
    cases = {
        # 3ds Max Biped (Finger0 is the thumb), Mixamo, Unreal
        "Bip001-L-Finger0": "thumb", "Bip001-L-Finger12": "index", "Bip001-R-Finger21": "middle",
        "Bip001-L-Finger3": "ring", "Bip001-L-Finger42": "little", "mixamorig:LeftHandIndex1": "index",
        "mixamorig:RightHandPinky3": "little", "mixamorig:LeftHandThumb2": "thumb", "thumb_01_l": "thumb",
        "index_02_r": "index", "middle_03_l": "middle", "ring_01_r": "ring", "pinky_02_l": "little",
        "index_metacarpal_l": None,
        # VRChat, VRoid, Unity, Rigify, DAZ
        "Index Finger 02_L": "index", "Little Finger_R": "little", "Thumb 03_L": "thumb", "Ring Finger _L": "ring",
        "J_Bip_L_Little1": "little", "Left Middle Intermediate": "middle", "DEF-f_index.01.L": "index",
        "DEF-thumb.02.R": "thumb", "DEF-palm.01.L": None, "lIndex1": "index", "rMid2": "middle", "lCarpal1": None,
        # The Sims, FFXIV, MMD
        "b__L_Thumb0__": "thumb", "b__R_Mid2__": "middle", "b__L_Pinky1__": "little", "j_oya_a_l": "thumb",
        "j_hito_b_r": "index", "iv_naka_c_l": "middle", "j_kusu_a_l": "ring", "j_ko_b_r": "little", "j_te_l": None,
        "Wrist_L": None, "左親指１": "thumb", "右人指２": "index", "左中指３": "middle", "左薬指１": "ring", "右小指２": "little",
    }
    wrong = {name: (lineup.finger_of(name), want) for name, want in cases.items() if lineup.finger_of(name) != want}
    check(not wrong, "fingers: {:d} finger bone names of 11 naming schemes ({})".format(
        len(cases), wrong if wrong else "all right"))


def test_finger_segments():
    # Biped: Finger0 > Finger01 > Finger02 > Finger0Nub, numbered from the hand out (the nub joins the third);
    # a helper on the hand stays with it.
    parents = {"Bip001-Pelvis": None, "Bip001-L-Clavicle": "Bip001-Pelvis", "Bip001-L-UpperArm": "Bip001-L-Clavicle",
               "Bip001-L-Forearm": "Bip001-L-UpperArm", "Bip001-L-Hand": "Bip001-L-Forearm",
               "Bip001-L-Finger0": "Bip001-L-Hand", "Bip001-L-Finger01": "Bip001-L-Finger0",
               "Bip001-L-Finger02": "Bip001-L-Finger01", "Bip001-L-Finger0Nub": "Bip001-L-Finger02",
               "Bip001-L-Finger1": "Bip001-L-Hand", "Bip001-L-Finger11": "Bip001-L-Finger1",
               "SC_Weapon": "Bip001-L-Hand"}
    parts = lineup.bone_parts(list(parents), parents)
    want = {"Bip001-L-Finger0": "thumb1_l", "Bip001-L-Finger01": "thumb2_l", "Bip001-L-Finger02": "thumb3_l",
            "Bip001-L-Finger0Nub": "thumb3_l", "Bip001-L-Finger1": "index1_l", "Bip001-L-Finger11": "index2_l",
            "SC_Weapon": "hand_l", "Bip001-L-Hand": "hand_l"}
    wrong = {name: (parts[name], part) for name, part in want.items() if parts[name] != part}
    check(not wrong, "finger segments: numbered from the hand out ({})".format(wrong or "all right"))
    # Unreal 5: a metacarpal named after its finger is the palm's; the finger starts after it.
    parents = {"pelvis": None, "clavicle_r": "pelvis", "upperarm_r": "clavicle_r", "lowerarm_r": "upperarm_r",
               "hand_r": "lowerarm_r", "index_metacarpal_r": "hand_r", "index_01_r": "index_metacarpal_r",
               "index_02_r": "index_01_r", "thumb_01_r": "hand_r"}
    parts = lineup.bone_parts(list(parents), parents)
    check(parts["index_metacarpal_r"] == "hand_r" and parts["index_01_r"] == "index1_r" and
          parts["index_02_r"] == "index2_r" and parts["thumb_01_r"] == "thumb1_r",
          "finger segments: metacarpals stay with the palm")


# -----------------------------------------------------------------------------
# Weights

def test_weights():
    rng = np.random.default_rng(1)
    count, groups = 50, 6
    vertex = np.repeat(np.arange(count), 3)
    group = np.concatenate([rng.choice(groups, 3, replace=False) for _ in range(count)])
    weight = rng.random(len(vertex)) + 0.1
    weights = lineup.Weights(count, ["g{:d}".format(k) for k in range(groups)], vertex, group, weight)
    dense = np.zeros((count, groups))
    np.add.at(dense, (vertex, group), weight)
    dense /= dense.sum(axis=1, keepdims=True)
    overlap = dense.T @ dense
    np.fill_diagonal(overlap, 0.0)
    check(np.allclose(weights.overlap(), overlap), "weights: shared weight between groups (sparse = dense)")
    check(np.allclose(weights.column(2), dense[:, 2]) and np.allclose(weights.mass(), dense.sum(axis=0)),
          "weights: columns and masses")
    points = rng.random((count, 3))
    check(np.allclose(weights.centroids(points), (dense.T @ points) / dense.sum(axis=0)[:, None]), "weights: centroids")
    parts = {"g0": "torso", "g1": "thigh_l", "g2": "thigh_l"}
    by_part = weights.by_part(parts)
    check(np.allclose(by_part[:, lineup.PART_INDEX["thigh_l"]], dense[:, 1] + dense[:, 2]) and
          np.allclose(by_part.sum(axis=1), dense[:, :3].sum(axis=1)), "weights: summed per part, unknown groups left out")
    stacked = lineup.Weights.stack(weights.names, [weights, weights])
    check(stacked.count == 2 * count and np.allclose(stacked.column(4)[count:], dense[:, 4]), "weights: stacked")


def test_joints_from_weights():
    # A straight tube along X, its weight handing over from one part to the next around x = 0.3.
    x = np.repeat(np.linspace(0.0, 0.6, 61), 8)
    angles = np.tile(np.linspace(0.0, 2 * math.pi, 8, endpoint=False), 61)
    points = np.column_stack((x, 0.05 * np.cos(angles), 1.0 + 0.05 * np.sin(angles)))
    share = np.clip((x - 0.28) / 0.04, 0.0, 1.0)
    part_weights = np.zeros((len(x), len(lineup.PARTS)))
    part_weights[:, lineup.PART_INDEX["upperarm_l"]] = 1.0 - share
    part_weights[:, lineup.PART_INDEX["forearm_l"]] = share
    joints = lineup.joints_from_weights(points, part_weights)
    check("forearm_l" in joints and np.linalg.norm(joints["forearm_l"] - (0.3, 0.0, 1.0)) < 1e-6,
          "joints: the handover of a tube's weights is its joint")


# -----------------------------------------------------------------------------
# Solving

def skeleton(joints):
    """Line Up's joints (part -> position) of a fixture skeleton."""
    return {part: np.asarray(joints[name]) for name, part in fixture.JOINT_PART.items() if name in joints}


def test_solve_lines_up_joints():
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=0.8, leg_scale=1.15, arm_angle=5.0, turn=90.0, offset=(0.3, -0.2, 0.1)))
    solution = lineup.solve(model, body)
    worst = 0.0
    for part, joint in model.items():
        worst = max(worst, np.linalg.norm(solution.move(part, joint) - body[part]))
        after = lineup.NEXT.get(part)
        if after in model:
            worst = max(worst, np.linalg.norm(solution.move(part, model[after]) - body[after]))
    check(worst < 1e-9, "solve: every joint and segment end lands on the body's ({:.1e} m)".format(worst))
    check(abs(abs(solution.turn) - 90.0) < 1e-6 and abs(solution.scale - 1.0 / 0.8) < 1e-6,
          "solve: turned {:.1f} degrees, scaled {:.3f}".format(solution.turn, solution.scale))
    for part in ("foot_l", "head"):
        check(np.allclose(solution.rotations[part], solution.rotations["torso"]),
              "solve: the {:s} keeps its angle to the torso".format(part.split("_")[0]))
    check(np.allclose(solution.rotations["hand_l"], solution.rotations["forearm_l"]), "solve: hands follow the forearms")
    for matrix in solution.transforms.values():
        if not np.isfinite(matrix).all():
            check(False, "solve: finite transforms")
            break


def test_solve_level_feet():
    # A skeleton tipped forward: its feet tip along with the torso, unless they are to stay level.
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    up = np.array((0.0, 0.0, 1.0))

    def tipped(degrees):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        tip = np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))
        return {part: tip @ joint for part, joint in
                skeleton(fixture.model_joints(scale=0.8, turn=90.0, offset=(0.3, -0.2, 0.1))).items()}

    solution = lineup.solve(tipped(5.0), body)
    torso = solution.rotations["torso"]
    check(np.allclose(solution.rotations["foot_l"], torso) and abs((torso @ up)[2] - math.cos(math.radians(5.0))) < 1e-6,
          "level: the feet tip with the torso")
    solution = lineup.solve(tipped(5.0), body, level=True)
    foot = solution.rotations["foot_l"]
    heading = np.degrees(np.arctan2(foot[1, 0], foot[0, 0]))
    check(np.allclose(foot @ up, up) and np.allclose(foot, solution.rotations["foot_r"]) and abs(abs(heading) - 90.0) < 1.0,
          "level: asked to, they only turn about the vertical ({:.1f} degrees)".format(heading))
    check(np.allclose(solution.rotations["head"], solution.rotations["torso"]), "level: the head still tips along")
    solution = lineup.solve(tipped(30.0), body, level=True)
    check(np.allclose(solution.rotations["foot_l"], solution.rotations["torso"]),
          "level: with a torso tipped 30 degrees the feet tip along")


def test_solve_without_stretching():
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=0.9, leg_scale=1.2, arm_angle=0.0))
    solution = lineup.solve(model, body, stretch=False)
    check(not solution.stretches, "no stretch: no segment stretched")
    worst_angle, worst_length, worst_gap = 0.0, 0.0, 0.0
    for part, after in lineup.NEXT.items():
        if part not in model or after not in model or part in lineup.UPRIGHT | lineup.SHOULDERS:
            continue
        start, end = (solution.move(part, model[p]) for p in (part, after))
        wanted = body[after] - body[part]
        cosine = np.dot(end - start, wanted) / np.linalg.norm(end - start) / np.linalg.norm(wanted)
        worst_angle = max(worst_angle, math.degrees(math.acos(min(1.0, cosine))))
        worst_length = max(worst_length, abs(np.linalg.norm(end - start) -
                                             solution.scale * np.linalg.norm(model[after] - model[part])))
        # Segments stay joined: each starts where the one above put its joint.
        parent = lineup.PARENT[part]
        worst_gap = max(worst_gap, np.linalg.norm(start - solution.move(parent, model[part])))
    check(worst_angle < 1e-4, "no stretch: every segment points the body's way ({:.1e} deg)".format(worst_angle))
    check(worst_length < 1e-9 and worst_gap < 1e-9, "no stretch: lengths kept, scaled with the torso, joined up")
    hips = (lineup.apply_matrix(solution.transforms["torso"], (model["thigh_l"] + model["thigh_r"]) / 2.0))
    check(np.allclose(hips, (body["thigh_l"] + body["thigh_r"]) / 2.0), "no stretch: the hips land on the body's")


def test_solve_missing_parts():
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=1.1, feet=False))
    model.pop("foot_l", None)
    model.pop("foot_r", None)
    solution = lineup.solve(model, body)
    check(np.allclose(solution.transforms["foot_l"], solution.transforms["shin_l"]) and "foot_l" in solution.missing,
          "missing: a model without feet moves them with the shins")
    del model["thigh_l"]
    check(lineup.solve(model, body).half == "upper", "missing: a model without hips lines up as an upper body")
    for part in ("upperarm_l", "upperarm_r", "clavicle_l", "clavicle_r", "neck"):
        model.pop(part, None)
    try:
        lineup.solve(model, body)
        check(False, "missing: refuses a model without hips or shoulders")
    except lineup.LineUpError as error:
        check("hips" in str(error), "missing: refuses a model without hips or shoulders ({})".format(error))


def test_solve_leg_without_foot():
    # A body cut above the ankles (The Sims): its shins, whose ends it doesn't have, turn toward the body's
    # ankles by where their points lie (their tips, here its ankles) and stretch as much as the thighs, so
    # a leg as long as the body's in proportion reaches the body's ankle.
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=0.9, arm_angle=10.0))
    tips = {}
    for side in lineup.SIDES:
        hip = model["thigh_" + side]
        model["shin_" + side] = hip + 0.85 * (model["shin_" + side] - hip)  # shorter legs, in proportion
        tips["shin_" + side] = hip + 0.85 * (model.pop("foot_" + side) - hip)
    solution = lineup.solve(model, body, tips=tips)
    same = all(abs(solution.stretches["shin_" + side] - solution.stretches["thigh_" + side]) < 1e-9
               for side in lineup.SIDES)
    reach = max(np.linalg.norm(solution.move("shin_" + side, tips["shin_" + side]) - body["foot_" + side])
                for side in lineup.SIDES)
    check(same and solution.stretches["thigh_l"] > 1.1 and reach < 1e-9,
          "no foot: the shins stretch like the thighs (x{:.2f}) and reach the body's ankles".format(
              solution.stretches["shin_l"]))


def with_fingers(joints, curl, thumb=3, forward=(0.0, -1.0, 0.0)):
    """Line Up's joints of a fixture skeleton and its fingers (`fixture.finger_chains`, the thumb with
    ``thumb`` segments), and the tips of the fingers' last segments."""
    result, tips = skeleton(joints), {}
    for side in lineup.SIDES:
        for finger, points in fixture.finger_chains(joints, side, curl, forward).items():
            count = thumb if finger == "thumb" else 3
            for k in range(count):
                result[lineup.digit_name(finger, k + 1, side)] = np.asarray(points[k])
            tips[lineup.digit_name(finger, count, side)] = np.asarray(points[count])
    return result, tips


def test_solve_fingers():
    # The body's fingers are straight, the model's (turned 90 degrees, T-pose) bent 30 degrees more at every
    # joint, and its thumb has three segments to the body's two: lined up, every segment of the model's
    # fingers points along the body's finger, keeps its length and stays joined.
    body_joints = fixture.mirror(fixture.BODY_JOINTS)
    body, _tips = with_fingers(body_joints, 0.0, thumb=2)
    turned = fixture.model_joints(scale=0.9, arm_angle=0.0, turn=90.0)
    model, tips = with_fingers(turned, 30.0, forward=fixture.rotate_z([(0.0, -1.0, 0.0)], 90.0)[0])
    for stretch in (True, False):
        solution = lineup.solve(model, body, stretch=stretch, tips=tips)
        worst_angle, worst_length, worst_gap = 0.0, 0.0, 0.0
        for side in lineup.SIDES:
            for finger in fixture.FINGERS:
                straight = fixture.finger_chains(body_joints, side)[finger]
                wanted = straight[1] - straight[0]
                for k in (1, 2, 3):
                    part = lineup.digit_name(finger, k, side)
                    end = model.get(lineup.digit_name(finger, k + 1, side), tips.get(part))
                    start, stop = solution.move(part, model[part]), solution.move(part, end)
                    cosine = np.dot(stop - start, wanted) / np.linalg.norm(stop - start) / np.linalg.norm(wanted)
                    worst_angle = max(worst_angle, math.degrees(math.acos(min(1.0, cosine))))
                    worst_length = max(worst_length, abs(np.linalg.norm(stop - start) -
                                                         solution.scale * np.linalg.norm(end - model[part])))
                    worst_gap = max(worst_gap, np.linalg.norm(start - solution.move(lineup.PARENT[part], model[part])))
        check(worst_angle < 0.01 and worst_length < 1e-9 and worst_gap < 1e-9,
              "fingers ({:s}): curled fingers straighten along the body's ({:.1e} deg), keep their lengths and "
              "stay joined".format("stretched" if stretch else "not stretched", worst_angle))
    # A body without finger bones: the model's fingers at least straighten, along their first segments.
    plain = skeleton(body_joints)
    solution = lineup.solve(model, plain, tips=tips)
    worst = 0.0
    for part, (finger, segment, side) in lineup.DIGIT_PARTS.items():
        if segment == 1:
            continue
        first = lineup.digit_name(finger, 1, side)
        end = model.get(lineup.digit_name(finger, segment + 1, side), tips.get(part))
        along = solution.move(part, end) - solution.move(part, model[part])
        wanted = solution.move(first, model[lineup.digit_name(finger, 2, side)]) - solution.move(first, model[first])
        worst = max(worst, math.degrees(math.acos(min(1.0, np.dot(along, wanted) / np.linalg.norm(along) /
                                                        np.linalg.norm(wanted)))))
    check(worst < 0.01 and solution.fingers == 0,
          "fingers: without the body's, straightened along their first segments ({:.1e} deg)".format(worst))


def test_solve_neck_and_shoulders():
    # Rigs put the head joint anywhere from the skull's base to the jaw: a model whose head joint sits 4 cm
    # lower keeps its neck as it is, with the head, turned and moved with the torso, stretching or not.
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=0.8, arm_angle=0.0, turn=90.0))
    model["head"] = model["head"] - 0.04 * 0.8 * (model["head"] - model["neck"]) / np.linalg.norm(
        model["head"] - model["neck"])
    for stretch in (True, False):
        solution = lineup.solve(model, body, stretch=stretch)
        rigid = all(np.allclose(solution.transforms[part], solution.transforms["torso"]) for part in ("neck", "head"))
        check(rigid and "neck" not in solution.stretches,
              "neck: moves with the torso, unstretched ({:s})".format("stretched" if stretch else "not stretched"))
    # Clavicles turn with the torso. A model with narrower shoulders and clavicles starting further out:
    # stretched, its shoulders land on the body's, and the clavicles' other ends (toward the neck) move with
    # the torso instead of being lifted like a hood.
    model = skeleton(fixture.model_joints(scale=0.9, arm_angle=0.0))
    for side, sign in (("l", 1.0), ("r", -1.0)):
        model["upperarm_" + side] = model["upperarm_" + side] - np.array((sign * 0.02, 0.0, 0.0))
        model["clavicle_" + side] = model["clavicle_" + side] + np.array((sign * 0.03, 0.0, -0.02))
    solution = lineup.solve(model, body)
    shoulder = solution.move("clavicle_l", model["upperarm_l"])
    inside = model["clavicle_l"] + np.array((-0.05, 0.0, 0.03))
    moved = np.linalg.norm(solution.move("clavicle_l", model["upperarm_l"]) -
                           lineup.apply_matrix(solution.transforms["torso"], model["upperarm_l"]))
    check(np.allclose(solution.rotations["clavicle_l"], solution.rotations["torso"]) and moved > 0.01 and
          np.linalg.norm(shoulder - body["upperarm_l"]) < 1e-9 and
          np.allclose(solution.move("clavicle_l", inside), lineup.apply_matrix(solution.transforms["torso"], inside)),
          "clavicle: turns with the torso, reaches the body's shoulder ({:.0f} mm out), leaves the neck side where "
          "it was".format(1000 * moved))


def test_stretch_is_smooth():
    # A thigh squashed and a shin stretched (the model's knee lower than the body's): along the leg,
    # through points weighted to both around the knee, the leg never folds and its stretch changes gradually.
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=1.0))
    model["shin_l"] = model["shin_l"] + 0.1 * (model["foot_l"] - model["shin_l"])
    solution = lineup.solve(model, body)
    factors = solution.stretches["thigh_l"], solution.stretches["shin_l"]
    hip, knee, ankle = model["thigh_l"], model["shin_l"], model["foot_l"]
    line = np.concatenate([hip + np.outer(np.linspace(0.0, 1.0, 200, endpoint=False), knee - hip),
                           knee + np.outer(np.linspace(0.0, 1.0, 201), ankle - knee)])
    weights = np.zeros((len(line), len(lineup.PARTS)))
    share = np.clip((np.linalg.norm(line - hip, axis=1) - np.linalg.norm(knee - hip) + 0.02) / 0.04, 0.0, 1.0)
    weights[:, lineup.PART_INDEX["thigh_l"]] = 1.0 - share
    weights[:, lineup.PART_INDEX["shin_l"]] = share
    moved = lineup.deform(line, weights, solution)
    steps = np.linalg.norm(np.diff(moved, axis=0), axis=1) / np.linalg.norm(np.diff(line, axis=0), axis=1)
    top = max(factors) / (1.0 - lineup.RAMP_EASE)
    check(factors[0] < 0.95 < 1.05 < factors[1] and steps.min() > 0.5 and steps.max() < top + 1e-6 and
          np.abs(np.diff(steps)).max() < 0.05,
          "stretch: thigh x{:.2f}, shin x{:.2f}, the leg stretched x{:.2f} to x{:.2f} along it, gradually".format(
              factors[0], factors[1], steps.min(), steps.max()))
    ramp = lineup.ramp(np.array((-0.5, 0.0, 1e-4, 0.5, 1.0 - 1e-4, 1.0, 1.5)))
    check(np.allclose(ramp[[0, 1, 5, 6]], (0.0, 0.0, 1.0, 1.0)) and abs(ramp[3] - 0.5) < 1e-12 and
          ramp[2] < 1e-6 and ramp[4] > 1.0 - 1e-6, "stretch: eases in from each joint")


def test_deform():
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=0.9, arm_angle=10.0))
    solution = lineup.solve(model, body, stretch=False)
    rng = np.random.default_rng(4)
    points = rng.random((20, 3))
    weights = np.zeros((20, len(lineup.PARTS)))
    weights[:10, lineup.PART_INDEX["forearm_l"]] = 1.0
    moved = lineup.deform(points, weights, solution)
    before = np.linalg.norm(points[:10, None] - points[None, :10], axis=2)
    after = np.linalg.norm(moved[:10, None] - moved[None, :10], axis=2)
    check(np.allclose(after, solution.scale * before), "deform: a part without stretching moves rigidly (and scales)")
    check(np.allclose(moved[10:], lineup.apply_matrix(solution.transforms["torso"], points[10:])),
          "deform: unweighted points move with the torso")


# -----------------------------------------------------------------------------
# The operator on the fixture

def fresh(fit=False):
    scene = fixture.build()
    bpy.context.scene.body_fit_brush.lineup_stretch = True
    # The joints land exactly on the body's without Fit Shape, which reshapes the model after (see test_fit_*).
    bpy.context.scene.body_fit_brush.lineup_fit_shape = fit
    return scene


def test_armature_model():
    scene = fresh()
    model, armature = scene["vrc"], scene["vrc_armature"]
    wave_before = fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis")
    fixture.select([model])
    check(operators.check_lineup_ready(bpy.context) is None, "armature: ready with one mesh of the model selected")
    meshes, armatures = operators.lineup_model(bpy.context)
    check(meshes == [model] and armatures == [armature], "armature: the model is the mesh and its armature")
    result = bpy.ops.magic_fit.line_up()
    check(result == {'FINISHED'}, "armature: lined up")
    errors = fixture.marker_errors(model, scene["vrc_markers"], scene["body_joints"])
    check(max(errors.values()) < 1e-5, "armature: every joint on the body's ({:s} at most)".format(mm(max(errors.values()))))
    # The rest pose moved along: bones on the body's joints, and the armature leaves the mesh as it is.
    armature = bpy.data.objects["VRC Armature"]
    heads = {name: np.array(armature.matrix_world @ bone.head_local) for name, bone in armature.data.bones.items()}
    body_joints = scene["body_joints"]
    bone_errors = [np.linalg.norm(heads[name] - body_joints[joint]) for name, joint in
                   (("Arm_L", "shoulder_l"), ("Elbow_R", "elbow_r"), ("Knee_L", "knee_l"), ("Foot_R", "ankle_r"),
                    ("Neck", "neck"))]
    check(max(bone_errors) < 1e-5, "armature: its bones moved onto the body's joints ({:s})".format(mm(max(bone_errors))))
    shown = fixture.displayed_positions(model)
    data = fixture.world_positions(model)
    check(np.abs(shown - data).max() < 1e-5, "armature: at rest it leaves the lined up mesh where it is")
    # The shape key turned with the hands: still 2 cm across the arm (scaled), now hanging down with it.
    wave = fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis")
    hands = np.linalg.norm(wave_before, axis=1) > 1e-6
    forearm = body_joints["wrist_l"] - body_joints["elbow_l"]
    left = hands & (data[:, 0] > 0.3)
    lengths = np.linalg.norm(wave[left], axis=1)
    across = np.abs(wave[left] @ forearm) / np.linalg.norm(forearm) / lengths
    scale = 1.0 / fixture.VRC_JOINTS["scale"]
    check(np.allclose(lengths, 0.02 * scale, atol=1e-5) and across.max() < 1e-4,
          "armature: the shape key's offsets turned with the hands ({:.1f} mm, square to the forearm)".format(
              1000 * lengths.mean()))
    # Lining up again changes nothing.
    fixture.select([model])
    before = fixture.world_positions(model)
    bpy.ops.magic_fit.line_up()
    check(np.abs(fixture.world_positions(model) - before).max() < 1e-5, "armature: lining up again changes nothing")


def test_absolute_shape_keys():
    # Absolute shape keys can't be mixed: the basis stands for the mesh, and every key moves along.
    scene = fresh()
    model = scene["vrc"]
    model.data.shape_keys.use_relative = False
    check(np.allclose(lineup.mesh_positions(model), fixture.world_positions(model)),
          "absolute keys: the mesh is where its basis is")
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, scene["vrc_markers"], scene["body_joints"])
    check(result == {'FINISHED'} and max(errors.values()) < 1e-5,
          "absolute keys: lined up, every joint on the body's ({:s} at most)".format(mm(max(errors.values()))))


def test_no_stretch_operator():
    scene = fresh()
    bpy.context.scene.body_fit_brush.lineup_stretch = False
    model = scene["vrc"]
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, scene["vrc_markers"], scene["body_joints"])
    co = fixture.world_positions(model)
    markers = {joint: co[v] for v, joint in scene["vrc_markers"].items()}
    hips = (markers["hip_l"] + markers["hip_r"]) / 2.0
    body = scene["body_joints"]
    check(np.linalg.norm(hips - (body["hip_l"] + body["hip_r"]) / 2.0) < 1e-5,
          "no stretch: the hips land on the body's")
    # The model's legs are longer: its knees end up lower than the body's, on the line of its thighs.
    thigh = markers["knee_l"] - markers["hip_l"]
    wanted = body["knee_l"] - body["hip_l"]
    cosine = np.dot(thigh, wanted) / np.linalg.norm(thigh) / np.linalg.norm(wanted)
    check(cosine > 0.9999 and errors["knee_l"] > 0.01,
          "no stretch: the thighs point the body's way, the knees are {:s} off".format(mm(errors["knee_l"])))
    check(bpy.context.scene.body_fit_brush.lineup_stretch is False, "no stretch: the setting stays off")


def test_model_without_armature():
    scene = fresh()
    body_mesh, arms = scene["bipeds"]
    fixture.select([arms])
    meshes, armatures = operators.lineup_model(bpy.context)
    check(set(meshes) == {body_mesh, arms} and not armatures,
          "no armature: both meshes that lost the same armature come along")
    result = bpy.ops.magic_fit.line_up()
    check(result == {'FINISHED'}, "no armature: lined up")
    errors = {}
    for obj, markers in zip(scene["bipeds"], scene["biped_markers"]):
        errors.update(fixture.marker_errors(obj, markers, scene["body_joints"]))
    check(max(errors.values()) < 0.006, "no armature: joints from the weights land within {:s}".format(
        mm(max(errors.values()))))
    heights = fixture.world_positions(body_mesh)[:, 2]
    check(heights.max() < 1.8 and heights.min() > -0.2, "no armature: turned upright and in place")


def test_unnamed_groups():
    scene = fresh()
    model, armature = scene["anon"], scene["anon_armature"]
    names = [group.name for group in model.vertex_groups]
    weights = lineup.mesh_weights(model, names)
    target, _armature = lineup.body_rig(scene["body"], bpy.context.evaluated_depsgraph_get())
    parts = lineup.label_anonymous(lineup.mesh_positions(model), weights, target)
    wrong = {name: (parts[name], want) for name, want in scene["anon_truth"].items() if parts[name] != want}
    check(not wrong, "unnamed: {:d} groups sorted into their parts ({})".format(len(names), wrong or "all right"))
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, scene["anon_markers"], scene["body_joints"])
    check(result == {'FINISHED'} and max(errors.values()) < 0.006,
          "unnamed: joints land within {:s}".format(mm(max(errors.values()))))
    # Its bones, all at the origin, are put where their groups are: the knee's bone starts at the knee.
    bones = bpy.data.objects["Anon Armature"].data.bones
    co = fixture.world_positions(model)
    knee = next(v for v, joint in scene["anon_markers"].items() if joint == "knee_l")
    group = model.vertex_groups[model.data.vertices[knee].groups[0].group].name
    off = np.linalg.norm(np.array(bones[group].head_local) - co[knee])
    heads = np.array([bone.head_local for bone in bones])
    shown = fixture.displayed_positions(model)
    check(np.ptp(heads, axis=0).max() > 0.5 and off < 0.01 and np.abs(shown - co).max() < 1e-5,
          "unnamed: bones all at one spot are put where their groups are (knee {:s} off), the mesh stays".format(
              mm(off)))


def test_unnamed_bones_in_place():
    # Bones where they belong, but named so they say nothing: the rest pose moves along with their groups.
    scene = fresh()
    model, armature = scene["vrc"], scene["vrc_armature"]
    original = {bone.name: "bone_{:02d}".format(k) for k, bone in enumerate(armature.data.bones)}
    for bone in armature.data.bones:
        bone.name = original[bone.name]  # renames the vertex groups too
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    heads = {name: np.array(armature.matrix_world @ armature.data.bones[anon].head_local)
             for name, anon in original.items()}
    body = scene["body_joints"]
    errors = [np.linalg.norm(heads[name] - body[joint]) for name, joint in
              (("Knee_L", "knee_l"), ("Elbow_R", "elbow_r"), ("Wrist_L", "wrist_l"), ("Foot_R", "ankle_r"))]
    still = np.abs(fixture.displayed_positions(model) - fixture.world_positions(model)).max() < 1e-5
    check(result == {'FINISHED'} and max(errors) < 0.006 and still,
          "unnamed bones in place: the rest pose moves along ({:s} off at most), the mesh stays".format(
              mm(max(errors))))


def test_unnamed_mirrored():
    # The same model facing +X, arms hanging: left and right come from where the feet point.
    fixture.clear()
    body, _skeleton, body_joints = fixture.build_body()
    joints = fixture.model_joints(scale=1.0, arm_angle=60.0, turn=90.0)
    vertices, faces, weights, markers = fixture.build_humanoid(joints, fixture.VRC_BONES)
    real = sorted({g for w in weights for g in w})
    rename = {name: "bone_{:02d}".format(k) for k, name in enumerate(real)}
    model = fixture.mesh_object("Turned", vertices, faces, [{rename[g]: v for g, v in w.items()} for w in weights])
    names = [group.name for group in model.vertex_groups]
    target = skeleton(body_joints)
    parts = lineup.label_anonymous(lineup.mesh_positions(model), lineup.mesh_weights(model, names), target)
    truth = lineup.bone_parts(real, {name: None for name in real})
    wrong = {rename[name]: (parts[rename[name]], truth[name]) for name in real if parts[rename[name]] != truth[name]}
    check(not wrong, "unnamed: a model facing +X with its arms down sorted too ({})".format(wrong or "all right"))


def test_fingers_line_up():
    # A VRChat-style model whose fingers curl 35 degrees at every joint, and a body with straight fingers:
    # lined up, each of the model's fingers lies straight along the body's, and its finger bones with it.
    fixture.clear()
    body, _skeleton, body_joints = fixture.build_body(fingers=True)
    model, armature, _joints, markers = fixture.build_vrc(fingers=35.0)
    bpy.context.scene.magic_fit.target = body
    bpy.context.scene.body_fit_brush.lineup_stretch = True
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    co = fixture.world_positions(model)
    at = {name: co[vertex] for vertex, name in markers.items()}
    matrix = np.array(armature.matrix_world)
    worst, worst_bone = 0.0, 0.0
    for side in lineup.SIDES:
        for finger in fixture.FINGERS:
            straight = fixture.finger_chains(body_joints, side)[finger]
            wanted = (straight[1] - straight[0]) / np.linalg.norm(straight[1] - straight[0])
            points = [at["{:s}{:s}_{:s}".format(finger, k, side)] for k in ("1", "2", "3", "tip")]
            for a, b in zip(points, points[1:]):
                worst = max(worst, math.degrees(math.acos(min(1.0, np.dot(b - a, wanted) / np.linalg.norm(b - a)))))
            bone = armature.data.bones[fixture.finger_bone(finger, 2, side)]
            direction = matrix[:3, :3] @ (np.array(bone.tail_local) - np.array(bone.head_local))
            worst_bone = max(worst_bone, math.degrees(math.acos(min(1.0, np.dot(direction, wanted) /
                                                                     np.linalg.norm(direction)))))
    check(result == {'FINISHED'} and worst < 0.5 and worst_bone < 0.5,
          "fingers: curled 35 degrees, lined up straight along the body's ({:.2f} deg off), bones too ({:.2f} "
          "deg)".format(worst, worst_bone))


def test_unnamed_fingers():
    # Fingers on groups that say nothing: each branch off the hand is a finger, the thumb the one starting
    # nearest the wrist, the others named across the knuckles from it.
    fixture.clear()
    body, _skeleton, _body_joints = fixture.build_body()
    model, _armature, _joints, _markers, truth = fixture.build_anon(fingers=20.0)
    names = [group.name for group in model.vertex_groups]
    target, _armature = lineup.body_rig(body, bpy.context.evaluated_depsgraph_get())
    parts = lineup.label_anonymous(lineup.mesh_positions(model), lineup.mesh_weights(model, names), target)
    wrong = {name: (parts[name], want) for name, want in truth.items() if parts[name] != want}
    fingers = sum(part in lineup.DIGIT_PARTS for part in truth.values())
    check(not wrong and fingers == 30, "unnamed fingers: {:d} groups sorted, {:d} of them fingers' ({})".format(
        len(names), fingers, wrong or "all right"))


def test_unnamed_skirt():
    # A long skirt over the legs, weighted to both thighs and more to the left one: the legs stay two, the
    # pelvis stays in the middle, and the model still lines up.
    fixture.clear()
    body, _skeleton, body_joints = fixture.build_body()
    model, _armature, _joints, markers, truth = fixture.build_anon(skirt_bias=0.3)
    names = [group.name for group in model.vertex_groups]
    target, _armature = lineup.body_rig(body, bpy.context.evaluated_depsgraph_get())
    parts = lineup.label_anonymous(lineup.mesh_positions(model), lineup.mesh_weights(model, names), target)
    wrong = {name: (parts[name], want) for name, want in truth.items() if parts[name] != want}
    check(not wrong, "skirt: {:d} groups sorted into their parts ({})".format(len(names), wrong or "all right"))
    bpy.context.scene.magic_fit.target = body
    bpy.context.scene.body_fit_brush.lineup_stretch = True
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, markers, body_joints)
    # The skirt's weights, blending from the hips' bone to the thighs', pull the hips' joints a little.
    check(result == {'FINISHED'} and max(errors.values()) < 0.03,
          "skirt: joints land within {:s}".format(mm(max(errors.values()))))


SIMS_NAMES = {"Hips": "b__Pelvis__", "Spine": "b__Spine0__", "Chest": "b__Spine2__", "Neck": "b__Neck__",
              "Head": "b__Head__", "Leg": "b__{S}_Thigh__", "Knee": "b__{S}_Calf__", "Shoulder": "b__{S}_Clavicle__",
              "Arm": "b__{S}_UpperArm__", "Elbow": "b__{S}_ForeArm__", "Wrist": "b__{S}_Hand__",
              "Thumb": "b__{S}_Thumb{K}__", "Index": "b__{S}_Index{K}__", "Middle": "b__{S}_Mid{K}__",
              "Ring": "b__{S}_Ring{K}__", "Little": "b__{S}_Pinky{K}__"}


def sims_hash_name(name):
    """The group name a Sims export gives the bone of the fixture's VRChat-style bone ``name``: "bone_" and
    the FNV-1 hash of the Sims bone's name."""
    base, side = (name[:-2], name[-1]) if name[-2:] in ("_L", "_R") else (name, "")
    digit = base[-1] if base[-1].isdigit() else ""
    sims = SIMS_NAMES[base.rstrip("0123456789")].replace("{S}", side)
    sims = sims.replace("{K}", str(int(digit) - 1)) if digit else sims
    return "bone_{:08X}".format(lineup._fnv1(sims.lower()))


def test_sims_hashed_names():
    # Groups named after the hashes of The Sims' bone names, on bones all at the origin that don't hang from each
    # other: sorted by the names the hashes stand for, the fingers' segments numbered by where they lie.
    check(lineup.classify(sims_hash_name("Arm_L")) == ("upperarm", "l") and
          lineup.classify(sims_hash_name("Knee_R")) == ("shin", "r") and
          lineup.finger_of(sims_hash_name("Index2_L")) == "index" and
          lineup.classify("bone_0DE2936B")[0] == lineup.TORSO and lineup.classify("bone_12345678") == (None, None),
          "Sims hashes: known bone names read, breasts and unknown hashes aside")
    fixture.clear()
    body, _skeleton, body_joints = fixture.build_body()
    joints = fixture.model_joints(**fixture.ANON_JOINTS)
    vertices, faces, weights, markers = fixture.build_humanoid(joints, fixture.VRC_BONES, fingers=20.0)
    hashed = [{sims_hash_name(group): value for group, value in weight.items()} for weight in weights]
    model = fixture.mesh_object("Sims Body", vertices, faces, hashed)
    names = sorted({group for weight in hashed for group in weight})
    armature = fixture.armature_object("Sims_Armature", joints, {}, [(n, None, (0, 0, 0), (0, 0, 1)) for n in names],
                                       at_origin=True)
    model.modifiers.new("Armature", 'ARMATURE').object = armature
    model.parent = armature
    bpy.context.scene.magic_fit.target = body
    bpy.context.scene.body_fit_brush.lineup_stretch = True
    result = lineup.plan([model], armature, body, bpy.context.evaluated_depsgraph_get())
    segments = sum(part in result.source_joints for part in lineup.DIGIT_PARTS)
    check(result.how == "weights" and segments == 30,
          "Sims hashes: joints from the weights of named groups ({:s}), all {:d} finger segments".format(
              result.how, segments))
    fixture.select([model])
    outcome = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, markers, body_joints)
    check(outcome == {'FINISHED'} and max(errors.values()) < 0.006,
          "Sims hashes: joints land within {:s}".format(mm(max(errors.values()))))


# Bones of a Cyberpunk 2077 import (left side and middle, heads as the game's female body has them), which hang
# from none: Mixamo's names, twist bones along the limbs, muscle bones.
CP_HEADS = {
    "Hips": (0.0, -0.041, 1.013), "Spine": (0.0, -0.054, 1.082), "Spine1": (0.0, -0.039, 1.16),
    "Spine2": (0.0, -0.041, 1.247), "Spine3": (0.0, -0.072, 1.364), "Neck": (0.0, -0.076, 1.509),
    "Neck1": (0.0, -0.055, 1.568), "Head": (0.0, -0.04, 1.64),
    "LeftShoulder": (-0.018, -0.009, 1.492), "LeftArm": (-0.142, -0.062, 1.477), "l_SHL_0_JNT": (-0.205, -0.049, 1.413),
    "l_SHL_1_JNT": (-0.267, -0.036, 1.349), "LeftForeArm": (-0.33, -0.023, 1.286),
    "l_Wrist_0_JNT": (-0.363, 0.04, 1.238), "l_Wrist_1_JNT": (-0.397, 0.102, 1.19),
    "l_Wrist_2_JNT": (-0.428, 0.161, 1.146), "LeftHand": (-0.43, 0.165, 1.143),
    "LeftInHandThumb": (-0.418, 0.188, 1.128), "LeftHandThumb1": (-0.404, 0.224, 1.115),
    "LeftHandThumb2": (-0.4, 0.246, 1.087), "LeftInHandIndex": (-0.429, 0.189, 1.139),
    "LeftHandIndex1": (-0.452, 0.238, 1.103), "LeftHandIndex2": (-0.457, 0.264, 1.073),
    "LeftHandIndex3": (-0.449, 0.271, 1.052), "LeftInHandMiddle": (-0.437, 0.184, 1.136),
    "LeftHandMiddle1": (-0.467, 0.222, 1.097), "LeftHandMiddle2": (-0.477, 0.248, 1.061),
    "LeftHandMiddle3": (-0.465, 0.255, 1.037), "LeftHandRing1": (-0.473, 0.203, 1.09),
    "LeftHandRing2": (-0.482, 0.221, 1.056), "l_ring_knuckle_top_mscl_JNT": (-0.486, 0.204, 1.098),
    "LeftUpLeg": (-0.077, -0.041, 1.013), "LeftLeg": (-0.115, -0.053, 0.584), "LeftFoot": (-0.157, -0.086, 0.118),
    "LeftToeBase": (-0.16, 0.022, 0.018), "l_thigh_0_JNT": (-0.089, -0.045, 0.87),
    "l_calf_0_JNT": (-0.146, -0.078, 0.234),
    "l_leg_buttock_mscl_JNT": (-0.07, -0.098, 1.027), "l_leg_back_A_mscl_JNT": (-0.139, -0.063, 0.706),
    "l_lowLeg_back_A_mscl_JNT": (-0.163, -0.117, 0.38), "l_knee_mscl_JNT": (-0.114, 0.017, 0.58),
    "l_deltoid_top_top_out_JNT": (-0.136, -0.059, 1.507), "l_triceps_mscl_JNT": (-0.267, -0.046, 1.352),
    "l_elbow_bend_A_mscl_JNT": (-0.323, 0.005, 1.301), "l_wrist_A_mscl_JNT": (-0.435, 0.182, 1.165),
    "l_scapula_A_bot_out_JNT": (-0.14, -0.111, 1.43), "l_chest_front_C_top_out_JNT": (-0.047, 0.044, 1.37),
    "l_latissimusDorsi_mscl_JNT": (-0.127, -0.107, 1.409), "l_butterfly_top_CRV_bot_out_JNT": (-0.102, -0.064, 1.524),
}


def test_flat_rig():
    # A rig whose bones hang from none (Cyberpunk 2077's imports): main bones by the plainest names, the thigh's
    # nearest the hips; twist and muscle bones with the segment they lie along; fingers numbered from the hand.
    check(lineup.is_flat({"a": None, "b": None, "c": None}) and lineup.is_flat({"root": None, "a": "root", "b": "root"})
          and not lineup.is_flat({"a": None, "b": "a", "c": "b"}), "flat: rigs without a hierarchy told apart")
    check(lineup.finger_of("LeftInHandIndex") is None and lineup.finger_of("LeftInHandThumb") == "thumb" and
          lineup.finger_of("LeftHandIndex2") == "index",
          "flat: Cyberpunk's in-hand bones are the palm's, but the thumb's")
    heads = {name: np.array(head) for name, head in CP_HEADS.items()}
    heads.update({name.replace("Left", "Right").replace("l_", "r_", 1): head * (-1.0, 1.0, 1.0)
                  for name, head in list(heads.items()) if name.startswith(("Left", "l_"))})
    parts, main, guessed = lineup.flat_parts(list(heads), heads)
    wanted = {"torso": "Hips", "neck": "Neck", "head": "Head", "clavicle_l": "LeftShoulder", "upperarm_l": "LeftArm",
              "forearm_l": "LeftForeArm", "hand_l": "LeftHand", "thigh_l": "LeftUpLeg", "shin_l": "LeftLeg",
              "foot_l": "LeftFoot", "thigh_r": "RightUpLeg", "shin_r": "RightLeg", "thumb1_l": "LeftInHandThumb",
              "thumb2_l": "LeftHandThumb1", "index1_l": "LeftHandIndex1", "index3_l": "LeftHandIndex3",
              "middle2_l": "LeftHandMiddle2"}
    wrong = {part: main.get(part) for part, name in wanted.items() if main.get(part) != name}
    check(not wrong, "flat: main bones by their plainest names ({})".format(wrong or "all right"))
    wanted = {"l_SHL_0_JNT": "upperarm_l", "l_SHL_1_JNT": "upperarm_l", "l_Wrist_0_JNT": "forearm_l",
              "l_Wrist_1_JNT": "forearm_l", "l_thigh_0_JNT": "thigh_l", "l_calf_0_JNT": "shin_l",
              "l_leg_buttock_mscl_JNT": "thigh_l", "l_leg_back_A_mscl_JNT": "thigh_l",
              "l_lowLeg_back_A_mscl_JNT": "shin_l", "l_knee_mscl_JNT": "shin_l", "LeftToeBase": "foot_l",
              "LeftInHandIndex": "hand_l", "l_wrist_A_mscl_JNT": "hand_l", "l_deltoid_top_top_out_JNT": "upperarm_l",
              "l_triceps_mscl_JNT": "upperarm_l",
              "l_elbow_bend_A_mscl_JNT": "forearm_l", "l_scapula_A_bot_out_JNT": "clavicle_l",
              "l_chest_front_C_top_out_JNT": "torso", "Neck1": "neck", "Spine3": "torso",
              "r_Wrist_0_JNT": "forearm_r", "r_SHL_0_JNT": "upperarm_r"}
    wrong = {name: parts.get(name) for name, part in wanted.items() if parts.get(name) != part}
    check(not wrong, "flat: twist and muscle bones go with the segment they lie along ({})".format(
        wrong or "all right"))
    check(parts["l_ring_knuckle_top_mscl_JNT"] in ("hand_l", "ring1_l") and main.get("ring1_l") == "LeftHandRing1" and
          {"l_latissimusDorsi_mscl_JNT", "l_butterfly_top_CRV_bot_out_JNT"} <= guessed and "l_SHL_0_JNT" not in guessed,
          "flat: a finger's other bones near the hand, bones whose names say nothing only guessed off the segments")
    # Guessed groups go where their weights do: the back muscle with the torso it shares its weight with.
    weights = lineup.Weights(3, ["Spine3", "l_latissimusDorsi_mscl_JNT", "LeftArm"], [0, 0, 1, 1, 2], [0, 1, 0, 1, 2],
                             [0.6, 0.4, 0.7, 0.3, 1.0])
    guesses = {"Spine3": "torso", "l_latissimusDorsi_mscl_JNT": "upperarm_l", "LeftArm": "upperarm_l"}
    settled = lineup.settle_guessed(guesses, {"l_latissimusDorsi_mscl_JNT"}, weights)
    check(settled == {"l_latissimusDorsi_mscl_JNT": "torso"}, "flat: a guessed group takes the part its weights share")


def test_flat_armature():
    # A Cyberpunk 2077 import, facing +Y on an armature without a hierarchy: lined up by its bones, every joint
    # lands on the body's, and its forearms' twist bones carry their weight along the forearm, not the hand.
    scene = fresh()
    (model,), (armature,), joints, (markers,) = fixture.build_cyberpunk()
    twist = model.vertex_groups["l_Wrist_0_JNT"].index
    twisted = np.array([any(g.group == twist and g.weight > 0.0 for g in vert.groups) for vert in model.data.vertices])
    before = fixture.world_positions(model)[twisted]
    elbow, wrist = joints["elbow_l"], joints["wrist_l"]
    axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    off_before = np.linalg.norm(np.cross(before - elbow, axis), axis=1)
    fixture.select([model])
    check(operators.check_lineup_ready(bpy.context) is None, "flat armature: ready")
    result = lineup.plan([model], armature, scene["body"], bpy.context.evaluated_depsgraph_get())
    check(result.how == "bones" and abs(abs(result.solution.turn) - 180.0) < 1.0 and
          result.bone_parts.get("l_latissimusDorsi_mscl_JNT") == "torso",
          "flat armature: joints from its bones, turned {:.0f}°, the back muscle with the torso".format(
              result.solution.turn))
    outcome = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, markers, scene["body_joints"])
    check(outcome == {'FINISHED'} and max(errors.values()) < 1e-5,
          "flat armature: every joint on the body's ({:s} at most)".format(mm(max(errors.values()))))
    body = scene["body_joints"]
    elbow, wrist = body["elbow_l"], body["wrist_l"]
    axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    after = fixture.world_positions(model)[twisted]
    off_after = np.linalg.norm(np.cross(after - elbow, axis), axis=1)
    along = (after - elbow) @ axis / np.linalg.norm(wrist - elbow)
    scale = 1.0 / fixture.CP_JOINTS["scale"]
    check(np.abs(off_after - off_before * scale).max() < 1e-3 and along.min() > 0.4 and along.max() < 1.0,
          "flat armature: the forearm's twist weights stay on the forearm ({:s} off its girth)".format(
              mm(np.abs(off_after - off_before * scale).max())))
    heads = {name: np.array(armature.matrix_world @ bone.head_local) for name, bone in armature.data.bones.items()}
    bone_errors = [np.linalg.norm(heads[name] - body[joint]) for name, joint in
                   (("LeftArm", "shoulder_l"), ("RightForeArm", "elbow_r"), ("LeftLeg", "knee_l"),
                    ("RightFoot", "ankle_r"))]
    check(max(bone_errors) < 1e-5, "flat armature: its bones moved onto the body's joints ({:s})".format(
        mm(max(bone_errors))))


def test_rig_copies():
    # Meshes on copies of one rig (Cyberpunk's importer gives each its own) line up together, as one model; two
    # different rigs are still refused.
    scene = fresh()
    meshes, armatures, _joints, markers = fixture.build_cyberpunk(copies=True)
    check(lineup.same_rig(*armatures) and not lineup.same_rig(armatures[0], scene["vrc_armature"]),
          "copies: told from another rig")
    fixture.select(meshes)
    check(operators.check_lineup_ready(bpy.context) is None and
          operators.lineup_summary(bpy.context) == "2 meshes of 'CP Armature' and 'CP Armature Copy'",
          "copies: ready, and named ({})".format(operators.lineup_summary(bpy.context)))
    fixture.select([meshes[0], scene["vrc"]])
    check("one model at a time" in (operators.check_lineup_ready(bpy.context) or ""),
          "copies: other rigs still refused")
    fixture.select([meshes[1]])
    check(operators.lineup_model(bpy.context)[0] == [meshes[1]], "copies: one mesh alone is still a model")
    fixture.select(meshes)
    outcome = bpy.ops.magic_fit.line_up()
    errors = [max(fixture.marker_errors(mesh, marks, scene["body_joints"]).values())
              for mesh, marks in zip(meshes, markers)]
    check(outcome == {'FINISHED'} and max(errors) < 1e-5,
          "copies: every joint of both meshes on the body's ({:s} at most)".format(mm(max(errors))))
    check(lineup.same_rig(*armatures), "copies: both armatures moved alike")
    shown = [np.abs(fixture.displayed_positions(mesh) - fixture.world_positions(mesh)).max() for mesh in meshes]
    check(max(shown) < 1e-5, "copies: at rest each armature leaves its mesh where it is")


def test_half_shapes():
    # Half a body must be shaped like one: a bottom reaches up past its hips, a top doesn't hang far below its
    # shoulders. A skirt piece starting below the hips, or a bodice whose hanging bits looked like legs, isn't.
    body = skeleton(fixture.mirror(fixture.BODY_JOINTS))
    model = skeleton(fixture.model_joints(scale=1.2, feet=False))
    legs = {part: joint for part, joint in model.items() if part.startswith(("thigh", "shin"))}
    solution = lineup.solve(legs, body)
    hips = (legs["thigh_l"] + legs["thigh_r"]) / 2.0
    reach = solution.torso_length / solution.scale  # the body's torso length, in the model's size
    bottom = np.array(((0.0, 0.0, hips[2] + 0.3 * reach), (0.0, 0.0, 0.1)))
    piece = np.array(((0.0, 0.0, hips[2] - 0.2 * reach), (0.0, 0.0, 0.1)))
    gown = np.array(((0.0, 0.0, hips[2] + 1.2 * reach), (0.0, 0.0, 0.1)))
    headed = np.array(((0.0, 0.0, hips[2] + 1.7 * reach), (0.0, 0.0, 0.1)))
    check(solution.half == "lower" and lineup._half_fits(solution, legs, body, bottom) and
          lineup._half_fits(solution, legs, body, gown) and not lineup._half_fits(solution, legs, body, piece) and
          not lineup._half_fits(solution, legs, body, headed),
          "half shapes: a bottom up to its waist or collar fits, a piece below its hips or up to a head doesn't")
    arms = {part: joint for part, joint in model.items() if not part.startswith(("thigh", "shin"))}
    solution = lineup.solve(arms, body)
    top = (arms["upperarm_l"] + arms["upperarm_r"]) / 2.0
    shirt = np.array(((0.0, 0.0, top[2] - 0.9 * reach), (0.0, 0.0, top[2] + 0.2)))
    gown = np.array(((0.0, 0.0, top[2] - 2.0 * reach), (0.0, 0.0, top[2] + 0.2)))
    check(solution.half == "upper" and lineup._half_fits(solution, arms, body, shirt) and
          not lineup._half_fits(solution, arms, body, gown),
          "half shapes: a top down to its hips fits, one hanging two torsos below its shoulders doesn't")


def test_arm_cuts():
    # An arm's groups hand over at these distances along it (the last at the wrist): a sleeve weighted to the
    # shoulder's first group pulls the second handover in, so the clavicle's share of the arm no longer tells
    # which ends it. The elbow and the upper arm's length for the forearm still do.
    body = np.array((0.0, 0.107, 0.366, 0.594))  # the body's: upper arm, forearm and hand joints
    for along, name in (((0.0, 0.113, 0.324, 0.595, 0.815, 1.0), "painted like the body"),
                        ((0.0, 0.101, 0.26, 0.583, 0.81, 1.0), "with a sleeve on the shoulder")):
        cuts = lineup._arm_cuts(np.array(along), body)
        check(cuts == [1, 3], "arm cuts {:s}: shoulder and elbow where they belong ({})".format(name, cuts))


def test_mirror_axis():
    # Two legs close together and a seat: the points spread more front to back than across, but the model is
    # mirrored across.
    rng = np.random.default_rng(1)
    points = []
    for x in (-0.04, 0.04):
        angle = rng.uniform(0.0, 2.0 * math.pi, 3000)
        points.append(np.column_stack((x + 0.06 * np.cos(angle), 0.06 * np.sin(angle), rng.uniform(0.1, 0.9, 3000))))
    seat = rng.uniform(-1.0, 1.0, (3000, 2))
    points.append(np.column_stack((0.1 * seat[:, 0], 0.06 + 0.2 * (1.0 - seat[:, 0] ** 2) * (seat[:, 1] + 1.0) / 2.0,
                                   rng.uniform(0.8, 1.0, 3000))))
    points = np.concatenate(points)
    flat = points[:, :2] - points[:, :2].mean(axis=0)
    widest = np.linalg.eigh(np.cov(flat.T))[1][:, -1]
    axis, midline = lineup._mirror_axis(points)
    check(abs(widest[1]) > abs(widest[0]) and abs(axis[0]) > 0.99 and abs(midline) < 0.01,
          "mirror axis: across the legs ({}), though they spread most front to back".format(np.round(axis, 3)))


def test_half_bodies():
    # A top (no legs) and a bottom (no arms) with groups that say nothing, and a top on bones named like
    # VRChat's: each lines up by the end it has, sized by its arms or legs.
    fixture.clear()
    body, _skeleton, body_joints = fixture.build_body()
    bpy.context.scene.magic_fit.target = body
    bpy.context.scene.body_fit_brush.lineup_stretch = True
    target, _armature = lineup.body_rig(body, bpy.context.evaluated_depsgraph_get())
    for half in ("upper", "lower"):
        model, armature, _joints, markers, truth = fixture.build_anon(half=half)
        names = [group.name for group in model.vertex_groups]
        parts = lineup.label_anonymous(lineup.mesh_positions(model), lineup.mesh_weights(model, names), target)
        wrong = {name: (parts[name], want) for name, want in truth.items() if parts[name] != want}
        fixture.select([model])
        result = bpy.ops.magic_fit.line_up()
        errors = fixture.marker_errors(model, markers, body_joints)
        check(not wrong and result == {'FINISHED'} and max(errors.values()) < 0.008,
              "half body, {:s}, unnamed: sorted ({}), joints land within {:s}".format(
                  half, wrong or "all right", mm(max(errors.values()))))
        for obj in (model, armature):
            bpy.data.objects.remove(obj)
    joints = fixture.model_joints(**fixture.VRC_JOINTS)
    vertices, faces, weights, markers = fixture.build_humanoid(joints, fixture.VRC_BONES)
    vertices, faces, weights, markers = fixture.half_body(vertices, faces, weights, markers, True)
    model = fixture.mesh_object("Top", vertices, faces, weights)
    bones = [bone for bone in fixture.bone_list(joints, fixture.VRC_BONES)
             if not bone[0].startswith(("Leg", "Knee", "Foot", "Toe"))]
    armature = fixture.armature_object("Top Armature", joints, fixture.VRC_BONES, bones)
    model.modifiers.new("Armature", 'ARMATURE').object = armature
    model.parent = armature
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, markers, body_joints)
    check(result == {'FINISHED'} and max(errors.values()) < 1e-4,
          "half body, a top on named bones: its joints on the body's ({:s} at most)".format(mm(max(errors.values()))))
    _parts, _deforming, rig = lineup.armature_rig(armature)
    check(lineup.solve(rig, target, stretch=False).half == "upper", "half body: the solution says it's an upper body")


def test_refine_joints():
    # Joints estimated a few centimetres off, sideways from the limbs: the body's shape puts them back.
    scene = fresh()
    meshes = scene["bipeds"]
    names = sorted({group.name for mesh in meshes for group in mesh.vertex_groups})
    weights = lineup.Weights.stack(names, [lineup.mesh_weights(mesh, names) for mesh in meshes])
    points = np.concatenate([lineup.mesh_positions(mesh) for mesh in meshes])
    tris, first = [], 0
    for mesh in meshes:
        tris.append(lineup.mesh_tris(mesh) + first)
        first += len(mesh.data.vertices)
    parts, _named = lineup.group_parts_by_name(names, weights)
    part_weights = weights.by_part(parts)
    exact = lineup.joints_from_weights(points, part_weights)
    target, _armature = lineup.body_rig(scene["body"], bpy.context.evaluated_depsgraph_get())
    off = dict(exact)
    for part, shift in (("thigh_l", (0.03, 0.0, 0.0)), ("thigh_r", (0.03, 0.0, 0.0)),
                        ("upperarm_l", (-0.025, 0.0, 0.0))):
        off[part] = exact[part] + np.array(shift)  # the model faces +X: this is forward / back
    refined, count = lineup.refine_joints(off, target, points, np.concatenate(tris), part_weights,
                                          lineup.body_surface(scene["body"], bpy.context.evaluated_depsgraph_get())[0])
    before = max(np.linalg.norm(off[p] - exact[p]) for p in ("thigh_l", "thigh_r", "upperarm_l"))
    after = max(np.linalg.norm(refined[p] - exact[p]) for p in ("thigh_l", "thigh_r", "upperarm_l"))
    check(after < 0.4 * before and count >= 3,
          "refine: joints {:s} off move back to within {:s}".format(mm(before), mm(after)))


# -----------------------------------------------------------------------------
# Placing the feet

def body_feet(scene):
    """The fixture's body as `lineup.place_feet` takes it (points, triangles, labels, joints, torso length), and
    how far along its foot, from the ankle towards the toes, each point lies."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points, tris = lineup.body_surface(scene["body"], depsgraph)
    labels = lineup.body_labels(scene["body"], scene["skeleton"], len(points))
    target, _armature = lineup.body_rig(scene["body"], depsgraph)
    ankle, toe = (np.array(fixture.BODY_JOINTS[name]) for name in ("ankle_l", "toe_l"))
    along = (np.abs(points * (1.0, 0.0, 0.0)) + points * (0.0, 1.0, 1.0) - ankle) @ (toe - ankle) / np.linalg.norm(toe - ankle)
    return points, tris, labels, target, lineup.solve(target, target).torso_length, along


def foot_tris(tris, labels, keep=None):
    """The triangles of the body's feet; with ``keep`` (per point), those with all their corners kept."""
    feet = np.isin(labels, [lineup.PART_INDEX[part] for part in lineup.FEET])
    if keep is not None:
        feet &= keep
    return tris[feet[tris].all(axis=1)]


def mirrored(points, offset):
    """``points`` moved by ``offset`` on the left (+X), by its mirror image on the right."""
    return points + np.where(points[:, :1] < 0.0, np.array(offset) * (-1.0, 1.0, 1.0), np.array(offset))


def one_hot(labels):
    weights = np.zeros((len(labels), len(lineup.PARTS)))
    weights[np.flatnonzero(labels >= 0), labels[labels >= 0]] = 1.0
    return weights


def from_foot_line(points):
    """How far, and which way, each point lies from the line through its side's foot (ankle to toes)."""
    ankle, toe = (np.array(fixture.BODY_JOINTS[name]) for name in ("ankle_l", "toe_l"))
    axis = (toe - ankle) / np.linalg.norm(toe - ankle)
    folded = np.abs(points * (1.0, 0.0, 0.0)) + points * (0.0, 1.0, 1.0) - ankle
    return (folded - np.outer(folded @ axis, axis)) * np.where(points[:, :1] < 0.0, (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0))


def test_place_feet():
    # A model whose feet are the body's own, 4 cm lower and a little off sideways and backward.
    scene = fresh()
    points, tris, labels, target, size, along = body_feet(scene)
    weights = one_hot(labels)
    offset = np.array((0.004, 0.008, -0.04))
    body = (points, tris, labels, target, size)
    placed = lineup.place_feet(mirrored(points, offset), foot_tris(tris, labels), weights, *body)
    check(set(placed) == set(lineup.FEET), "feet: both found ({!s})".format(sorted(placed)))
    if len(placed) == 2:
        (left, on_left), (right, on_right) = placed["foot_l"], placed["foot_r"]
        check(np.linalg.norm(left + offset) < 0.004, "feet: moved back onto the body's (within {:s})".format(
            mm(np.linalg.norm(left + offset))))
        check(np.allclose(right, left * (-1.0, 1.0, 1.0)), "feet: the right foot's move is the left's, mirrored")
        check(min(on_left, on_right) > 0.8, "feet: nearly all of the body's feet then lies on them ({:.2f}, {:.2f})".format(
            on_left, on_right))
    only = lineup.place_feet(mirrored(points, offset), foot_tris(tris, labels), weights, *body, feet=("foot_r",))
    check(set(only) == {"foot_r"} and np.linalg.norm(only["foot_r"][0] + offset * (-1.0, 1.0, 1.0)) < 0.004,
          "feet: one foot alone is placed as well")
    check(lineup.place_feet(points, foot_tris(tris, labels), weights, *body) == {}, "feet: feet that fit stay")
    # Feet thinner or thicker than the body's would lie on the most of it pushed against one side of it.
    out = from_foot_line(points)
    for by, what in ((-0.15, "15 % thinner"), (0.15, "15 % thicker"), (0.35, "35 % thicker")):
        check(lineup.place_feet(points + by * out, foot_tris(tris, labels), weights, *body) == {},
              "feet: feet {:s} stay in the middle".format(what))
    # An anklet: a ring 2.5 cm wide, weighted to the foot like a shoe.
    ring = foot_tris(tris, labels, along < 0.025)
    check(len(ring) > 20 and lineup.place_feet(mirrored(points, offset), ring, weights, *body) == {},
          "feet: an anklet isn't a foot ({:d} triangles)".format(len(ring)))
    # What's under the feet alone, a quarter of the way round them and facing down as a sock's sole does.
    under = foot_tris(tris, labels, -out[:, 2] > 0.57 * np.linalg.norm(out, axis=1))
    check(len(under) > 20 and lineup.place_feet(mirrored(points, offset), under, weights, *body) == {},
          "feet: the underside of a sole alone doesn't say where the feet belong ({:d} triangles)".format(len(under)))


def test_place_feet_rivals():
    # A model with the body's own feet twice: one pair 3 cm under the body's, one 8 cm under and 2 cm back.
    scene = fresh()
    points, tris, labels, target, size, _along = body_feet(scene)
    near, far = np.array((0.0, 0.0, -0.03)), np.array((0.0, 0.02, -0.08))
    model = np.concatenate((mirrored(points, near), mirrored(points, far)))
    weights = np.concatenate((one_hot(labels), one_hot(labels)))
    body = (points, tris, labels, target, size)

    def off(placed, offset):
        return np.linalg.norm(placed["foot_l"][0] + offset) if set(placed) == set(lineup.FEET) else np.inf

    # Of the nearer pair only what faces up or sideways, of the farther only what faces down or sideways: as
    # much of a foot lies on either, but it stands on the farther.
    out = from_foot_line(points)
    up = out[:, 2] / np.maximum(np.linalg.norm(out, axis=1), 1e-9)
    top, bottom = foot_tris(tris, labels, up > -0.4), foot_tris(tris, labels, up < 0.4) + len(points)
    alone = [lineup.place_feet(model, piece, weights, *body) for piece in (top, bottom)]
    on = [placed["foot_l"][1] if placed else 0.0 for placed in alone]
    check(off(alone[0], near) < 0.004 and off(alone[1], far) < 0.004 and abs(on[0] - on[1]) < 0.02,
          "rivals: either is found alone ({:.3f}, {:.3f} of the body's feet on it)".format(*on))
    placed = lineup.place_feet(model, np.concatenate((top, bottom)), weights, *body)
    check(off(placed, far) < 0.004, "rivals: of two places as good as each other, the one the feet stand on ({!s} mm)".format(
        {part: np.round(1000.0 * shift, 1).tolist() for part, (shift, _on) in placed.items()}))
    # Whole feet, the nearer pair 15 % thinner: it lays less of the body's feet on it.
    whole = np.concatenate((foot_tris(tris, labels), foot_tris(tris, labels) + len(points)))
    thin = points - 0.15 * from_foot_line(points)
    placed = lineup.place_feet(np.concatenate((mirrored(thin, near), mirrored(points, far))), whole, weights, *body)
    check(off(placed, far) < 0.004, "rivals: a place that lays clearly more of the body's feet on the model's wins")


def test_place_shoes():
    # Sandals with no foot in them: insoles (what's under the body's feet, turned to face up) and a strap over
    # each instep, 4 cm lower and a little off sideways and backward. Too little of a foot to lie on.
    scene = fresh()
    points, tris, labels, target, size, along = body_feet(scene)
    weights = one_hot(labels)
    body = (points, tris, labels, target, size)
    offset = np.array((0.004, 0.008, -0.04))
    out = from_foot_line(points)
    up = out[:, 2] / np.maximum(np.linalg.norm(out, axis=1), 1e-9)
    under = foot_tris(tris, labels, up < -0.57)
    insole = under[:, ::-1]
    sandal = np.concatenate((insole, foot_tris(tris, labels, (along > 0.03) & (along < 0.07) & (up > 0.3))))
    moved = mirrored(points, offset)

    def off(placed):
        """How far the left shoe ends from where the body's foot stands in it, front to back and in height."""
        return np.linalg.norm((placed["foot_l"][0] + offset)[1:]) if "foot_l" in placed else np.inf

    placed = lineup.place_feet(moved, sandal, weights, *body)
    check(set(placed) == set(lineup.FEET) and off(placed) < 0.004,
          "shoes: sandals are moved to where the body's feet stand in them ({!s} mm)".format(
              {part: np.round(1000.0 * shift, 1).tolist() for part, (shift, _on) in placed.items()}))
    if len(placed) == 2:
        (left, on_left), (right, on_right) = placed["foot_l"], placed["foot_r"]
        check(abs(left[0]) < 1e-9 and np.allclose(right, left * (-1.0, 1.0, 1.0)),
              "shoes: not sideways, the right one's move the left's mirrored")
        check(min(on_left, on_right) > 0.5, "shoes: the feet then stand in them ({:.2f}, {:.2f})".format(on_left, on_right))
    check(lineup.place_feet(points, sandal, weights, *body) == {}, "shoes: sandals the feet stand in stay")
    # Platforms: the same with an underside 3 cm lower, facing down.
    platform = np.concatenate((sandal, under + len(points)))
    raised = lineup.place_feet(np.concatenate((moved, moved - (0.0, 0.0, 0.03))), platform,
                               np.concatenate((weights, weights)), *body)
    check(off(raised) < 0.004, "shoes: the feet stand on a platform's top, not in it")
    # Nothing over the feet: they'd stand on top of a closed shoe as well as in an open one.
    check(lineup.place_feet(moved, insole, weights, *body) == {}, "shoes: insoles with nothing over the feet stay")
    for by, lower in ((0.35, 0.06), (1.0, 0.0), (1.0, 0.06)):
        closed = mirrored(points + by * out, (0.0, 0.0, -lower))
        check(lineup.place_feet(closed, foot_tris(tris, labels), weights, *body) == {},
              "shoes: the feet don't stand on top of closed shoes {:.0f} % thicker, {:.0f} cm lower".format(
                  100.0 * by, 100.0 * lower))
    tops = foot_tris(tris, labels, up > 0.57)
    check(lineup.place_feet(mirrored(points, (0.0, 0.0, -0.06)), tops, weights, *body) == {},
          "shoes: nor on uppers without soles")
    # Sandals a third longer hold the feet loosely: what a place is worth alone is nearly the same along a
    # stretch of them. Where the feet go doesn't hang on which points of them are looked at (the body's
    # triangles in other orders).
    feet = np.isin(labels, [lineup.PART_INDEX[part] for part in lineup.FEET])
    middle = 0.5 * (points[feet, 1].min() + points[feet, 1].max())
    long = mirrored(points * (1.0, 1.3, 1.0) - (0.0, 0.3 * middle, 0.0), offset)
    random = np.random.default_rng(3)
    orders = [np.arange(len(tris))] + [random.permutation(len(tris)) for _run in range(4)]
    picks = [lineup.place_feet(long, sandal, weights, points, tris[order], labels, target, size) for order in orders]
    apart = (max(np.linalg.norm(a["foot_l"][0] - b["foot_l"][0]) for a in picks for b in picks)
             if all("foot_l" in pick for pick in picks) else np.inf)
    check(apart < 0.003,
          "shoes: where the feet go in longer sandals doesn't hang on the points looked at ({:s} apart)".format(mm(apart)))


def test_place_socks():
    # Socks made for feet that point another way: the body's own feet, each turned 25° outward about its middle,
    # 4 cm lower and a little off sideways and backward. A third of the body's feet lies on them at best, too
    # little for feet as such, but of their soles and tops alike, and nothing of them faces up under the soles.
    scene = fresh()
    points, tris, labels, target, size, along = body_feet(scene)
    weights = one_hot(labels)
    body = (points, tris, labels, target, size)
    offset = np.array((0.004, 0.008, -0.04))
    turned = points.copy()
    c, s = np.cos(np.radians(25.0)), np.sin(np.radians(25.0))
    for part, way in (("foot_l", 1.0), ("foot_r", -1.0)):
        mine = labels == lineup.PART_INDEX[part]
        middle = 0.5 * (points[mine].min(axis=0) + points[mine].max(axis=0))
        turned[mine] = middle + (points[mine] - middle) @ np.array(((c, way * s, 0.0), (-way * s, c, 0.0), (0.0, 0.0, 1.0)))
    socks, moved = foot_tris(tris, labels), mirrored(turned, offset)

    def off(placed):
        return np.linalg.norm(placed["foot_l"][0] + offset) if set(placed) == set(lineup.FEET) else np.inf

    placed = lineup.place_feet(moved, socks, weights, *body)
    check(off(placed) < 0.012, "socks: socks made for feet that point another way go back on the feet (within {:s})".format(
        mm(off(placed))))
    if len(placed) == 2:
        (left, on_left), (right, on_right) = placed["foot_l"], placed["foot_r"]
        check(np.allclose(right, left * (-1.0, 1.0, 1.0)), "socks: the right one's move is the left's, mirrored")
        check(lineup.FEET_SOCK < min(on_left, on_right) and max(on_left, on_right) < lineup.FEET_COVERED,
              "socks: with less of the feet on them than feet take ({:.2f}, {:.2f})".format(on_left, on_right))
    check(lineup.place_feet(turned, socks, weights, *body) == {}, "socks: socks on the feet stay")
    # A third of the feet isn't enough to go by farther than feet are looked for (5 cm front to back).
    check(lineup.place_feet(mirrored(turned, offset + (0.0, 0.055, 0.0)), socks, weights, *body) == {},
          "socks: socks farther off front to back than feet are looked for stay")
    # What's left of them above the instep covers too little of the feet.
    check(lineup.place_feet(moved, foot_tris(tris, labels, along < 0.05), weights, *body) == {},
          "socks: the half of a sock around the heel isn't one")
    # Where they go doesn't hang on which points of the feet are looked at (the body's triangles in other orders).
    random = np.random.default_rng(3)
    picks = [placed] + [lineup.place_feet(moved, socks, weights, points, tris[random.permutation(len(tris))], labels,
                                          target, size) for _run in range(3)]
    apart = (max(np.linalg.norm(a["foot_l"][0] - b["foot_l"][0]) for a in picks for b in picks)
             if all("foot_l" in pick for pick in picks) else np.inf)
    check(apart < 0.008, "socks: where they go doesn't hang on the points looked at ({:s} apart)".format(mm(apart)))


def test_feet_laid_on_the_bodys():
    # A rig whose ankle bones sit 4 cm above its ankles: with the bones on the body's joints its feet hang 4 cm
    # under the body's. Line Up lays them on the body's feet instead, and the shins end where that puts them.
    scene = fresh()
    joints = {joint: np.array(point) for joint, point in fixture.mirror(fixture.BODY_JOINTS).items()}
    vertices, faces, weights, markers = fixture.build_humanoid(joints, fixture.VRC_BONES)
    model = fixture.mesh_object("High Ankles", vertices, faces, weights)
    rig = dict(joints)
    for side in ("l", "r"):
        rig["ankle_" + side] = joints["ankle_" + side] + np.array((0.0, 0.0, 0.04))
    armature = fixture.armature_object("High Ankles Armature", rig, fixture.VRC_BONES,
                                       fixture.bone_list(rig, fixture.VRC_BONES))
    model.modifiers.new("Armature", 'ARMATURE').object = armature
    model.parent = armature
    plan = lineup.plan([model], armature, scene["body"], bpy.context.evaluated_depsgraph_get())
    check(set(plan.feet) == set(lineup.FEET) and all(abs(shift[2] - 0.04) < 0.004 for shift, _on in plan.feet.values()),
          "feet: the plan moves both up 4 cm ({!s} mm)".format(
              {part: np.round(1000.0 * shift, 1).tolist() for part, (shift, _on) in plan.feet.items()}))
    unstretched = lineup.plan([model], armature, scene["body"], bpy.context.evaluated_depsgraph_get(), stretch=False)
    check(not unstretched.feet, "feet: not without Stretch Limbs")
    subdivision = scene["body"].modifiers.new("Subdivision", 'SUBSURF')
    blind = lineup.plan([model], armature, scene["body"], bpy.context.evaluated_depsgraph_get())
    check(not blind.feet, "feet: not on a body whose modifiers add points, so that its weights don't say where its feet are")
    scene["body"].modifiers.remove(subdivision)
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(model, markers, scene["body_joints"])
    ankles = max(errors["ankle_l"], errors["ankle_r"])
    others = max(error for joint, error in errors.items() if not joint.startswith("ankle"))
    check(result == {'FINISHED'} and ankles < 0.004,
          "feet: lined up, the model's ankles are on the body's (within {:s}, not 4 cm under)".format(mm(ankles)))
    check(others < 1e-5, "feet: every other joint on the body's ({:s} at most)".format(mm(others)))


# -----------------------------------------------------------------------------
# Fit Shape

def fit_scene(thickness, extra=None, name="Slim"):
    """The fixture, with Fit Shape on, and a model like the body: VRChat bones at the body's own joints, its
    tubes ``thickness`` times the body's, and ``extra`` (vertices, faces, weights) added to its mesh (a
    skirt, a jacket). Returns (scene, model, markers, index of the first extra vertex)."""
    scene = fresh(fit=True)
    joints = {joint: np.array(point) for joint, point in fixture.mirror(fixture.BODY_JOINTS).items()}
    vertices, faces, weights, markers = fixture.build_humanoid(joints, fixture.VRC_BONES, thickness=thickness)
    first = len(vertices)
    if extra is not None:
        more, more_faces, more_weights = extra(joints)
        vertices = np.concatenate((vertices, np.array(more)))
        faces = faces + [tuple(i + first for i in face) for face in more_faces]
        weights = weights + list(more_weights)
    model = fixture.mesh_object(name, vertices, faces, weights)
    armature = fixture.armature_object(name + " Armature", joints, fixture.VRC_BONES,
                                       fixture.bone_list(joints, fixture.VRC_BONES))
    modifier = model.modifiers.new("Armature", 'ARMATURE')
    modifier.object = armature
    model.parent = armature
    return scene, model, markers, first


def body_gaps(scene, points):
    """How far ``points`` lie out from the body's surface (negative: inside it)."""
    positions, tris = lineup.body_surface(scene["body"], bpy.context.evaluated_depsgraph_get())
    tree = BVHTree.FromPolygons(positions.tolist(), tris.tolist(), all_triangles=True)
    gaps = []
    for point in points:
        location, normal, _index, _distance = tree.find_nearest(point)
        gaps.append(np.dot(point - np.array(location), np.array(normal)))
    return np.array(gaps)


def skin_of(points, markers):
    """The points of a fixture humanoid that Fit Shape fits: not its markers, head or feet."""
    joints = fixture.BODY_JOINTS
    skin = (points[:, 2] < joints["head"][2]) & (points[:, 2] > joints["ankle_l"][2] + 0.02)
    skin[list(markers)] = False
    return skin


def edge_ratios(model, before, after):
    edges = np.array([edge.vertices[:] for edge in model.data.edges])
    return (np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) /
            np.linalg.norm(before[edges[:, 0]] - before[edges[:, 1]], axis=1))


def test_fit_shape_slim():
    # 15 % slimmer than the body and lined up joint on joint, the model sits inside it: Fit Shape brings its
    # surface out onto the body's, keeps its joints on the body's and its mesh even.
    scene, model, markers, _first = fit_scene(0.85)
    before = fixture.world_positions(model)
    skin = skin_of(before, markers)
    gaps_before = body_gaps(scene, before[skin])
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    after = fixture.world_positions(model)
    gaps = body_gaps(scene, after[skin])
    check(result == {'FINISHED'} and np.median(np.abs(gaps)) < 0.3 * np.median(np.abs(gaps_before)),
          "fit: a slim model's surface moves out onto the body's (typically {:s} off, from {:s})".format(
              mm(np.median(np.abs(gaps))), mm(np.median(np.abs(gaps_before)))))
    check((gaps < -0.003).mean() < 0.05, "fit: hardly any of it stays inside ({:.1f} % over 3 mm)".format(
        100.0 * (gaps < -0.003).mean()))
    errors = fixture.marker_errors(model, markers, scene["body_joints"])
    check(max(errors.values()) < 0.01, "fit: its joints stay on the body's ({:s} at most)".format(
        mm(max(errors.values()))))
    # The limbs' tubes start inside the torso's (hidden), where they blend into it: those edges shorten a little.
    ratios = edge_ratios(model, before, after)
    check(ratios.min() > 0.85 and ratios.max() < 1.25, "fit: its edges stretch evenly ({:.2f} to {:.2f})".format(
        ratios.min(), ratios.max()))


def test_fit_shape_thick():
    # 15 % thicker, the model sits around the body, a centimetre off: it closes in some, never into the body.
    scene, model, markers, _first = fit_scene(1.15)
    before = fixture.world_positions(model)
    skin = skin_of(before, markers)
    gaps_before = body_gaps(scene, before[skin])
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    gaps = body_gaps(scene, fixture.world_positions(model)[skin])
    check(np.median(gaps) < 0.9 * np.median(gaps_before) and (gaps < -0.002).mean() < 0.02,
          "fit: a thick model closes in ({:s} off, from {:s}), staying out of the body".format(
              mm(np.median(gaps)), mm(np.median(gaps_before))))


def test_fit_shape_feet_heading():
    # A model like the body, a little slimmer, its feet turned 8° toes out about its ankles. Fit Shape fits its
    # legs and hardly turns the feet back onto the body's (5° if it turned feet like other parts): a turn swings
    # heels and soles sideways, and a shin that twists onto the body's calf would take its foot along.
    scene, model, _markers, _first = fit_scene(0.9)
    points = fixture.world_positions(model)
    ankle = np.array(fixture.BODY_JOINTS["ankle_l"])
    sides = [(points[:, 2] < ankle[2] + 0.02) & (points[:, 0] * side > 0.0) for side in (1.0, -1.0)]
    for own, side in zip(sides, (1.0, -1.0)):
        c, s = np.cos(np.radians(8.0) * side), np.sin(np.radians(8.0) * side)
        pivot = ankle * (side, 1.0, 1.0)
        points[own] = pivot + (points[own] - pivot) @ np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))).T
    model.data.vertices.foreach_set("co", (points - np.array(model.matrix_world.translation)).ravel())
    model.data.update()
    before = fixture.world_positions(model)
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    after = fixture.world_positions(model)
    turns = []
    for own in sides:
        # The turn in the rigid move closest to what happened to the foot (Kabsch).
        u, _s, vt = np.linalg.svd((before[own] - before[own].mean(axis=0)).T @ (after[own] - after[own].mean(axis=0)))
        rotation = (u @ np.diag((1.0, 1.0, np.sign(np.linalg.det(u @ vt)))) @ vt).T
        turns.append(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
    check(result == {'FINISHED'} and np.allclose(before, points, atol=1e-6) and max(abs(turn) for turn in turns) < 2.5,
          "fit: feet turned 8° out keep their heading ({:+.2f}°, {:+.2f}°)".format(*turns))


def test_fit_shape_skirt():
    # A long skirt weighted to the hips and thighs hangs well off them. They thicken 18 % to fit the body, and
    # the skirt moves out about as far as their surface does (2 cm), not 18 % of its own width.
    def extra(joints):
        return fixture.skirt(joints)

    scene, model, markers, first = fit_scene(0.85, extra)
    before = fixture.world_positions(model)
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    after = fixture.world_positions(model)
    moved = np.linalg.norm(after[first:] - before[first:], axis=1)
    edges = np.array([edge.vertices[:] for edge in model.data.edges])
    edges = edges[(edges >= first).all(axis=1)]
    ratios = (np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) /
              np.linalg.norm(before[edges[:, 0]] - before[edges[:, 1]], axis=1))
    check(moved.max() < 0.03 and ratios.min() > 0.95 and ratios.max() < 1.15,
          "fit: a skirt moves out with the hips, keeping its shape (moved {:s} at most, edges {:.2f} to "
          "{:.2f})".format(mm(moved.max()), ratios.min(), ratios.max()))


def test_fit_shape_layers():
    # A jacket over the torso, a centimetre off the body, weighted like the torso: the torso under it still
    # fits the body, and the jacket stays around it.
    def extra(joints):
        points = [joints[key] for key in fixture.TORSO_CHAIN] + [joints["head_top"]]
        radii = [fixture.RADII[key] * 1.1 for key in fixture.TORSO_CHAIN]
        vertices, faces, weights = fixture.tube(points, [fixture.VRC_BONES[k] for k in fixture.TORSO_CHAIN], radii,
                                                fixture.VRC_BONES["hips"], lead=0.12)
        return vertices, faces, weights

    scene, model, markers, first = fit_scene(0.9, extra)
    before = fixture.world_positions(model)
    torso = np.zeros(len(before), dtype=bool)
    torso[:first] = skin_of(before[:first], markers)
    torso[:first] &= np.abs(before[:first, 0]) < 0.06  # the torso tube's middle, off the limbs
    torso[:first] &= (before[:first, 2] > 1.05) & (before[:first, 2] < 1.3)
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    after = fixture.world_positions(model)
    gaps = body_gaps(scene, after[torso])
    jacket = body_gaps(scene, after[first:][(after[first:, 2] > 1.05) & (after[first:, 2] < 1.3)])
    check(np.median(np.abs(gaps)) < 0.004 and np.median(jacket) > 0.006,
          "fit: under a jacket the torso fits ({:s} off), the jacket stays around it ({:s} off)".format(
              mm(np.median(np.abs(gaps))), mm(np.median(jacket))))


def test_fit_shape_rigid_parts():
    # A stud on the chest, weighted half to the chest and half to the shoulder, keeps its shape: it moves the
    # rigid way closest to how the two change.
    def extra(joints):
        center = np.array(joints["spine_c"]) + np.array((0.06, -0.14, 0.0))
        corners = [center + 0.006 * np.array((x, y, z)) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return corners, faces, [{"Chest": 0.5, "Shoulder_L": 0.5}] * 8

    scene, model, markers, first = fit_scene(0.85, extra)
    before = fixture.world_positions(model)[first:]
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    after = fixture.world_positions(model)[first:]
    sides = [np.linalg.norm(points[:, None] - points[None], axis=2) for points in (before, after)]
    check(np.abs(sides[1] - sides[0]).max() < 1e-6 and np.linalg.norm(after - before, axis=1).max() > 1e-3,
          "fit: a small loose part keeps its shape as it moves ({:s})".format(mm(np.abs(sides[1] - sides[0]).max())))


def test_fit_shape_keys_and_bones():
    # Shape keys change with the groups, and bones move exactly like the points at their heads.
    scene = fresh(fit=True)
    model, armature = scene["vrc"], scene["vrc_armature"]
    wave_before = fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis")
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    wave = fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis")
    hands = np.linalg.norm(wave_before, axis=1) > 1e-6
    lengths = np.linalg.norm(wave[hands], axis=1) / (0.02 / fixture.VRC_JOINTS["scale"])
    check(result == {'FINISHED'} and 0.8 < lengths.min() and lengths.max() < 1.25,
          "fit: shape keys change with their groups ({:.2f} to {:.2f} of their length)".format(
              lengths.min(), lengths.max()))
    co = fixture.world_positions(model)
    markers = {joint: co[v] for v, joint in scene["vrc_markers"].items()}
    armature = bpy.data.objects["VRC Armature"]
    heads = {name: np.array(armature.matrix_world @ bone.head_local) for name, bone in armature.data.bones.items()}
    errors = [np.linalg.norm(heads[name] - markers[joint]) for name, joint in
              (("Arm_L", "shoulder_l"), ("Elbow_R", "elbow_r"), ("Knee_L", "knee_l"), ("Leg_R", "hip_r"))]
    check(max(errors) < 1e-5, "fit: bones move like the points at their joints ({:s})".format(mm(max(errors))))
    shown = fixture.displayed_positions(model)
    check(np.abs(shown - co).max() < 1e-5, "fit: at rest the armature leaves the fitted mesh where it is")


def test_fit_shape_again():
    # Lined up and fitted once, a second time changes little.
    scene, model, _markers, _first = fit_scene(0.85)
    start = fixture.world_positions(model)
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    once = fixture.world_positions(model)
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    twice = fixture.world_positions(model)
    first, second = np.abs(once - start).max(), np.abs(twice - once).max()
    check(second < 0.3 * first, "fit: fitting again changes little ({:s}, after {:s})".format(mm(second), mm(first)))


# -----------------------------------------------------------------------------
# Easing

def eased_vrc(ease=True, prepare=None, fit=False):
    """The VRChat fixture planned, eased (or not) and written. Returns (scene, model, as made, moved, settled,
    plan)."""
    scene = fresh(fit)
    model, armature = scene["vrc"], scene["vrc_armature"]
    if prepare is not None:
        prepare(model)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    original = lineup.mesh_positions(model)
    result = lineup.plan([model], armature, scene["body"], depsgraph, fit=fit)
    moved = lineup.moved_positions(result)[0]
    settled = lineup.ease(result, scene["body"], depsgraph) if ease else None
    lineup.write_meshes(result)
    return scene, model, original, moved, settled, result


def test_ease_plan():
    check(easing.unavailable() is None, "ease: SciPy is there for these tests")
    scene, model, original, moved, settled, result = eased_vrc()
    surface = easing.Surface(original, lineup.mesh_tris(model))
    scale = result.solution.scale
    before = easing.worst_edge(surface, original, moved, scale)
    after = easing.worst_edge(surface, original, settled.positions, scale)
    check(before > 2.0 and after < 1.6, "ease: the fixture's worst edge goes from {:.2f} to {:.2f}".format(before, after))
    uneven = [int((easing.ring_shares(surface, original, points) > easing.UNEVEN).sum()) for points in (moved, settled.positions)]
    check(uneven[1] < uneven[0], "ease: fewer uneven patches ({:d}, from {:d})".format(uneven[1], uneven[0]))
    check(settled.kept == [True] and result.eased is settled and
          np.allclose(result.mesh_shift[0], settled.positions - moved), "ease: the plan carries the extra move")
    check(np.abs(lineup.mesh_positions(model) - settled.positions).max() < 2e-5, "ease: the mesh shows what was worked out")
    check(np.linalg.norm(settled.positions - moved, axis=1).max() <= easing.LIMIT + 1e-9, "ease: no vertex moves over 2 cm")
    errors = fixture.marker_errors(model, scene["vrc_markers"], scene["body_joints"])
    check(max(errors.values()) < 1e-5, "ease: the joints stay on the body's ({:s} at most)".format(mm(max(errors.values()))))
    plain = eased_vrc(ease=False)
    check(plain[5].mesh_shift == [] and np.abs(lineup.mesh_positions(plain[1]) - plain[3]).max() < 2e-5,
          "ease: without it the plan writes what it wrote before")


def test_ease_shape_keys():
    def half_wave(model):
        model.data.shape_keys.key_blocks["Wave"].value = 0.5

    def absolute(model):
        model.data.shape_keys.use_relative = False

    for prepare, what in ((half_wave, "a key at 0.5"), (absolute, "absolute keys")):
        results = []
        for ease in (False, True):
            _scene, model, _original, _moved, _settled, _result = eased_vrc(ease, prepare)
            results.append((fixture.world_positions(model, "Wave") - fixture.world_positions(model, "Basis"),
                            lineup.mesh_positions(model), [block.name for block in model.data.shape_keys.key_blocks]))
        (plain, shown_plain, names), (eased, shown, names_eased) = results
        check(np.abs(eased - plain).max() < 1e-6, "ease, {:s}: each key's difference from the basis is the bones stage's".format(what))
        check(names == names_eased == ["Basis", "Wave"], "ease, {:s}: the same keys".format(what))
        check(np.abs(shown - shown_plain).max() > 1e-3, "ease, {:s}: the shown shape moved".format(what))


def test_ease_object_transform():
    reference = fixture.world_positions(eased_vrc()[1]).copy()

    def turned(model):
        matrix = Matrix.Rotation(math.radians(90.0), 4, 'Z') @ Matrix.Scale(0.5, 4)
        model.data.transform(matrix.inverted(), shape_keys=True)
        model.matrix_world = model.matrix_world @ matrix

    model = eased_vrc(prepare=turned)[1]
    check(np.abs(fixture.world_positions(model) - reference).max() < 1e-4,
          "ease: a mesh object with its own scale and turn ends in the same place")


def test_ease_import_size():
    # Imported 10 times too small or 100 times too large, a model is eased as at its own size: the pass takes
    # its lengths at Line Up's scale.
    moves = {}
    for size in (1.0, 0.1, 100.0):
        def resized(model, size=size):
            model.parent.scale = (size, size, size)

        _scene, _model, _original, moved, settled, _result = eased_vrc(prepare=resized)
        moves[size] = np.linalg.norm(settled.positions - moved, axis=1)
    for size in (0.1, 100.0):
        apart = np.abs(moves[size] - moves[1.0]).max()
        check(moves[1.0].max() > 5e-3 and apart < 5e-4,
              "ease: imported {:g} times its size, the model is eased as at its own size (moves within {:s} of each "
              "other, {:s} at most)".format(size, mm(apart), mm(moves[size].max())))


def unlike(made, now):
    """How far the points ``now`` are, at most, from the nearest turned, evenly scaled copy of ``made``."""
    p, q = made - made.mean(axis=0), now - now.mean(axis=0)
    u, s, vt = np.linalg.svd(q.T @ p)
    if np.linalg.det(u @ vt) < 0.0:
        u[:, 2] *= -1.0
        s[2] *= -1.0
    return float(np.linalg.norm(q - (s.sum() / (p * p).sum()) * p @ (u @ vt).T, axis=1).max())


def test_ease_loose_parts():
    # A stud in front of the left shoulder, half on the chest and half on the upper arm. The arm turns down 45
    # degrees, so the bones stage squashes the stud, and Fit Shape keeps it as it finds it. The pass eases it
    # back toward its own shape, like the rest of the mesh.
    scene = fresh(fit=True)
    joints = fixture.model_joints(**fixture.VRC_JOINTS)
    vertices, faces, weights, _markers = fixture.build_humanoid(joints, fixture.VRC_BONES)
    first = len(vertices)
    center = joints["shoulder_l"] + np.array((0.0, -0.07, 0.0))
    corners = [center + 0.006 * np.array((x, y, z)) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = faces + [tuple(first + i for i in face) for face in
                     ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    model = fixture.mesh_object("Studded", np.concatenate((vertices, corners)), faces,
                                weights + [{"Chest": 0.5, "Arm_L": 0.5}] * 8)
    armature = fixture.armature_object("Studded Armature", joints, fixture.VRC_BONES,
                                       fixture.bone_list(joints, fixture.VRC_BONES))
    modifier = model.modifiers.new("Armature", 'ARMATURE')
    modifier.object = armature
    model.parent = armature
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    made = lineup.mesh_positions(model)[first:]
    result = lineup.plan([model], armature, scene["body"], depsgraph, fit=True)
    check(len(result.mesh_rigid) == 1 and bool((result.mesh_rigid[0][first:] >= 0).all()),
          "ease: Fit Shape counts the stud as a small loose part")
    lined_up = lineup.moved_positions(result)[0][first:]
    eased = lineup.ease(result, scene["body"], depsgraph).positions[first:]
    before, after = unlike(made, lined_up), unlike(made, eased)
    check(before > 2e-4 and after < 0.8 * before,
          "ease: a small loose part the bones stage squashed is eased back toward its shape ({:s} off it, from {:s})".format(
              mm(after), mm(before)))


def operator_run():
    scene = fresh()
    model = scene["vrc"]
    original = lineup.mesh_positions(model)
    fixture.select([model])
    result = bpy.ops.magic_fit.line_up()
    model = bpy.data.objects["VRC Suit"]
    return result, model, original


def topology(model):
    mesh = model.data
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    return (len(mesh.vertices), [tuple(polygon.vertices) for polygon in mesh.polygons],
            [group.name for group in model.vertex_groups],
            [[(element.group, round(element.weight, 6)) for element in vertex.groups] for vertex in mesh.vertices],
            uv.tolist(), [block.name for block in mesh.shape_keys.key_blocks])


def test_operator_eases():
    result, model, original = operator_run()
    surface = easing.Surface(original, lineup.mesh_tris(model))
    worst = easing.worst_edge(surface, original, lineup.mesh_positions(model), 1.0 / fixture.VRC_JOINTS["scale"])
    check(result == {'FINISHED'} and worst < 1.6, "operator: Line Up eases the model (worst edge {:.2f})".format(worst))
    scene = fresh()
    model = scene["vrc"]
    model.data.uv_layers.new(name="UVMap")
    before = topology(model)
    fixture.select([model])
    bpy.ops.magic_fit.line_up()
    check(topology(bpy.data.objects["VRC Suit"]) == before, "operator: vertices, faces, UVs, weights and keys are the same after")


def test_operator_falls_back():
    expected = fixture.world_positions(eased_vrc(ease=False)[1]).copy()
    eased = fixture.world_positions(operator_run()[1]).copy()
    check(np.abs(eased - expected).max() > 1e-3, "operator: the pass moves the mesh")
    dependencies.missing()
    saved = dependencies._missing
    dependencies._missing = ["SciPy"]
    try:
        result, model, _original = operator_run()
    finally:
        dependencies._missing = saved
    check(result == {'FINISHED'} and np.abs(fixture.world_positions(model) - expected).max() < 1e-6,
          "operator: without SciPy the model is lined up as before the pass existed")


def test_operator_pass_fails():
    expected = fixture.world_positions(eased_vrc(ease=False)[1]).copy()
    real = easing.settle

    def broken(*args, **kwargs):
        raise RuntimeError("singular")

    easing.settle = broken
    try:
        result, model, _original = operator_run()
    finally:
        easing.settle = real
    check(result == {'FINISHED'} and np.abs(fixture.world_positions(model) - expected).max() < 1e-6,
          "operator: when the pass fails the model is lined up as before the pass existed")


def test_ease_notes():
    empty = np.zeros((0, 3))
    settled = easing.Settled(empty, [True, False, False, True], [0, 0, 0, 100], [1000, 1000, 1000, 1000], 0.0)
    notes = operators.ease_notes(settled, ["Top", "Heels", "Pumps", "Dress"])
    check(notes == [('INFO', "Left as lined up, easing would not have improved it: 'Heels', 'Pumps'"),
                    ('WARNING', "Uneven patches left on 'Dress'")], "notes: the meshes left as they were, then the uneven ones")
    limit = int(easing.UNEVEN_WARN * 1000)
    settled = easing.Settled(empty, [True, True], [limit, 5], [1000, 0], 0.0)
    check(operators.ease_notes(settled, ["Top", "Wire"]) == [], "notes: nothing to say at the limit, or for a mesh without rings")


def test_conjugate_gradient():
    rng = np.random.default_rng(5)
    count = 12
    pairs = [(g, g) for g in range(count)] + [(g, g + 1) for g in range(count - 1)] + [(g + 1, g) for g in range(count - 1)]
    dense = np.zeros((count * 9, count * 9))
    blocks = {}
    for a, b in pairs:
        if a <= b:
            block = rng.standard_normal((9, 9)) * 0.3
            if a == b:
                block = block @ block.T + 9.0 * np.eye(9)
            blocks[(a, b)] = block
            blocks[(b, a)] = block.T
    for (a, b), block in blocks.items():
        dense[9 * a:9 * a + 9, 9 * b:9 * b + 9] = block
    rhs = rng.standard_normal((count, 9))
    keys = sorted(blocks)
    solution = lineup._conjugate_gradient(np.array([k[0] for k in keys]), np.array([k[1] for k in keys]),
                                          np.array([blocks[k] for k in keys]), rhs, np.zeros((count, 9)))
    exact = np.linalg.solve(dense, rhs.ravel()).reshape(count, 9)
    check(np.abs(solution - exact).max() < 1e-6, "fit: conjugate gradients solve the block system")


def test_readiness():
    scene = fresh()
    settings = bpy.context.scene.magic_fit
    fixture.select([])
    check("Select the model" in operators.check_lineup_ready(bpy.context), "ready: something must be selected")
    fixture.select([scene["body"]])
    check("Select the model" in operators.check_lineup_ready(bpy.context), "ready: the body isn't a model")
    fixture.select([scene["vrc"], scene["anon"]])
    check("one model at a time" in operators.check_lineup_ready(bpy.context), "ready: one armature at a time")
    fixture.select([scene["vrc"]])
    bone = bpy.data.objects["VRC Armature"].pose.bones["Arm_L"]
    bone.rotation_mode = 'XYZ'
    bone.rotation_euler = (0.0, 0.0, 0.5)
    check("posed" in operators.check_lineup_ready(bpy.context), "ready: refuses a posed armature")
    bone.rotation_euler = (0.0, 0.0, 0.0)
    settings.target = None
    check("Pick the body" in operators.check_lineup_ready(bpy.context), "ready: needs the body")
    settings.target = scene["body"]
    fixture.select([scene["vrc"]])
    bpy.ops.object.mode_set(mode='EDIT')
    check("Object Mode" in operators.check_lineup_ready(bpy.context), "ready: Object Mode only")
    bpy.ops.object.mode_set(mode='OBJECT')
    check(operators.check_lineup_ready(bpy.context) is None, "ready: with a model and the body")
    check(operators.lineup_summary(bpy.context) == "'VRC Suit' of 'VRC Armature'", "ready: summary names the model")


def test_is_posed():
    # is_posed reads every bone at once; it answers as comparing them one by one did.
    fresh()
    armature = bpy.data.objects["VRC Armature"]
    bone = armature.pose.bones["Arm_L"]
    bone.rotation_mode = 'QUATERNION'

    def one_by_one():
        return any(not np.allclose(np.array(b.matrix_basis), np.identity(4), atol=lineup.POSE_SLACK)
                   for b in armature.pose.bones)

    # An imported FBX leaves bones some 1e-5 off their rest position: that's rounding, not a pose.
    poses = [("rest", "location", (0.0, 0.0, 0.0)), ("moved", "location", (0.0, 0.01, 0.0)),
             ("moved 10 um", "location", (1e-5, 0.0, 0.0)), ("moved 0.2 mm", "location", (2e-4, 0.0, 0.0)),
             ("turned", "rotation_quaternion", (0.99, 0.1, 0.0, 0.0)), ("scaled", "scale", (1.0, 1.2, 1.0)),
             ("scaled 1 + 2e-5", "scale", (1.0 + 2e-5, 1.0, 1.0)), ("scaled 1 + 3e-4", "scale", (1.0 + 3e-4, 1.0, 1.0))]
    found = []
    for label, name, value in poses:
        rest = tuple(getattr(bone, name))
        setattr(bone, name, value)
        found.append((label, lineup.is_posed(armature), one_by_one()))
        setattr(bone, name, rest)
    check(all(new == old for _label, new, old in found) and [new for _label, new, _old in found] ==
          [False, True, False, True, True, True, False, True], "posed: as bone by bone ({!s})".format(found))
    armature.data.pose_position = 'REST'
    bone.location = (0.0, 0.01, 0.0)
    check(not lineup.is_posed(armature), "posed: not at the rest position")
    bone.location = (0.0, 0.0, 0.0)
    armature.data.pose_position = 'POSE'


def test_body_without_armature():
    scene = fresh()
    body = scene["body"]
    body.modifiers.clear()
    fixture.select([scene["vrc"]])
    result = bpy.ops.magic_fit.line_up()
    errors = fixture.marker_errors(scene["vrc"], scene["vrc_markers"], scene["body_joints"])
    check(result == {'FINISHED'} and max(errors.values()) < 0.006,
          "body: without an armature, its joints come from its weights ({:s})".format(mm(max(errors.values()))))


# -----------------------------------------------------------------------------
# Hair

def hair_scene(narrower=0.0, junk=False, armature=False, long=False):
    """The head and hair from elsewhere, the head picked, the hair selected, in Hair mode."""
    fixture.clear()
    head = fixture.build_head()
    hair, part, rig = fixture.build_hair(narrower, junk, armature, long)
    settings = bpy.context.scene.body_fit_brush
    settings.lineup_mode = 'HAIR'
    settings.lineup_head = head
    settings.lineup_push_out = True
    settings.lineup_distance = 0.002
    fixture.select([hair])
    return head, hair, part, rig


def head_of(head):
    points, tris = lineup.body_surface(head, bpy.context.evaluated_depsgraph_get())
    return hairlineup.Head(points, tris)


def layer_gaps(head, points):
    """Distance of ``points`` from the head's surface (negative inside)."""
    return head.surface.nearest(points).distance


def test_hair_head_middle():
    head_object, _hair, _part, _rig = hair_scene()
    head = head_of(head_object)
    centre, radius = head.centre, head.radius
    check(0.06 < radius <= fixture.HEAD_AXES[0] + 1e-3 and abs(centre[0]) < 0.003 and
          abs(centre[1] - fixture.HEAD_CENTRE[1]) < 0.01 and -0.02 < centre[2] - fixture.HEAD_CENTRE[2] < 0.05,
          "hair: the head's middle is inside its skull under the crown (radius {:s}, {:s} over the centre)".format(
              mm(radius), mm(centre[2] - fixture.HEAD_CENTRE[2])))
    at_face = (head.directions[:, 1] < -0.8) & (head.directions[:, 2] < 0.15)
    check(len(head.directions) == hairlineup.DIRECTIONS and not at_face.any(),
          "hair: it's matched where hair grows, not the face")


def test_hair_place():
    head_object, hair, part, _rig = hair_scene()
    head = head_of(head_object)
    points = lineup.mesh_positions(hair)
    tris = lineup.mesh_tris(hair)
    started = time.perf_counter()
    placement = hairlineup.place(points, tris, head, 0.002)
    took = time.perf_counter() - started
    made, _faces, _part = fixture.hair_parts()
    placed = placement.move(points)
    off = np.linalg.norm(placed - made, axis=1)
    inner = np.median(layer_gaps(head, placed[part == 0]))
    check(abs(placement.scale * fixture.HAIR_SCALE - 1.0) < 0.02,
          "hair: scaled back to the head's size ({:.1f} % of its size)".format(100.0 * placement.scale))
    check(np.median(off) < 0.003 and 0.0005 < inner < 0.0035,
          "hair: put back where it was made ({:s} off), its inner layer resting {:s} off the scalp".format(
              mm(np.median(off)), mm(inner)))
    print("      hair: placed in {:.2f} s".format(took))
    again = hairlineup.place(placed, tris, head, 0.002)
    check(abs(again.scale - 1.0) < 0.005 and np.linalg.norm(again.offset - (1.0 - again.scale) * head.centre) < 0.002,
          "hair: placed again, it stays")


def test_hair_place_long():
    head_object, hair, _part, _rig = hair_scene(long=True)
    head = head_of(head_object)
    points = lineup.mesh_positions(hair)
    placement = hairlineup.place(points, lineup.mesh_tris(hair), head, 0.002)
    made = fixture.hair_parts(long=True)[0]
    off = np.linalg.norm(placement.move(points) - made, axis=1)
    check(abs(placement.scale * fixture.HAIR_SCALE - 1.0) < 0.02 and np.median(off) < 0.003,
          "hair: long hair, hanging far below the head, is found on it too ({:.1f} % of its size, {:s} off)".format(
              100.0 * placement.scale, mm(np.median(off))))


def test_hair_push():
    head_object, hair, part, _rig = hair_scene(narrower=0.012, junk=True)
    head = head_of(head_object)
    points = lineup.mesh_positions(hair)
    placement = hairlineup.place(points, lineup.mesh_tris(hair), head, 0.002)
    placed = placement.move(points)
    push = hairlineup.push_out(placed, head, 0.002)
    pushed = placed + push.moves
    before = layer_gaps(head, placed[part == 0])
    after = layer_gaps(head, pushed[part == 0])
    check((before < -0.001).sum() > 20 and (after < -0.0005).sum() == 0 and after.min() > 0.0015,
          "push: hair made on a narrower head clipped ({:d} points, up to {:s}), and is out ({:s} off the scalp at "
          "least)".format(int((before < -0.001).sum()), mm(-before.min()), mm(after.min())))
    inner, outer = pushed[part == 0], pushed[part == 1]
    middle = head.centre
    order = np.linalg.norm(outer - middle, axis=1) - np.linalg.norm(inner - middle, axis=1)
    spacing = fixture.HAIR_LAYERS[1] - fixture.HAIR_LAYERS[0]
    outer_rise = np.linalg.norm(push.moves[part == 1], axis=1)
    check(order.min() > 0.5 * spacing and outer_rise.max() > 0.001,
          "push: the outer layer rose with the inner one, staying over it ({:s} farther out at least, from {:s}; "
          "risen up to {:s})".format(mm(order.min()), mm(spacing), mm(outer_rise.max())))
    out_of = layer_gaps(head, placed)
    far = np.linalg.norm(push.moves[out_of > 0.03], axis=1)
    check(len(far) > 0 and far.max() < 1e-4,
          "push: hair farther than 3 cm off the head stays where it is ({:d} points, up to {:s})".format(
              len(far), mm(far.max() if len(far) else 0.0)))
    sheet = np.linalg.norm(push.moves[part == 3], axis=1)
    check(sheet.max() < 1e-4, "push: a sheet through the skull stays where it is ({:s})".format(mm(sheet.max())))
    locks = np.linalg.norm(push.moves[part == 2], axis=1)
    faces = fixture.hair_parts(0.012, True)[1]
    edges = np.array([(a, b) for face in faces for a, b in zip(face, face[1:] + face[:1])])
    stretch = (np.linalg.norm(pushed[edges[:, 0]] - pushed[edges[:, 1]], axis=1) /
               np.linalg.norm(placed[edges[:, 0]] - placed[edges[:, 1]], axis=1))
    check(stretch.max() < 1.5 and stretch.min() > 0.67,
          "push: nothing tears or folds (edges {:.2f}x to {:.2f}x; locks moved up to {:s})".format(
              stretch.min(), stretch.max(), mm(locks.max())))
    again = hairlineup.push_out(pushed, head, 0.002)
    check(again.most < 0.0005, "push: pushed again, it barely moves ({:s})".format(mm(again.most)))


def test_hair_operator():
    head_object, hair, part, rig = hair_scene(narrower=0.01, armature=True)
    hair.shape_key_add(name="Basis")
    key = hair.shape_key_add(name="Longer")
    co = np.empty(len(key.data) * 3)
    key.data.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] -= 0.01
    key.data.foreach_set("co", co.ravel())
    key.value = 0.0
    check(operators.check_hair_lineup_ready(bpy.context) is None and
          operators.hair_lineup_summary(bpy.context) == "'Hair'", "operator: ready, and names the hair")
    locks = np.flatnonzero(part == 2)
    ends = locks[[1, -1]]  # the bottom corners of the first and the last lock

    def spans(co):
        return np.linalg.norm(co[ends[0]] - co[ends[1]]), np.array(rig.data.bones["Hair Bone"].head_local)

    lock_span, bone_head = spans(fixture.world_positions(hair))
    bone_length = rig.data.bones["Hair Bone"].length
    result = bpy.ops.magic_fit.line_up_hair()
    check(result == {'FINISHED'}, "operator: lined up")
    head = head_of(head_object)
    shown = fixture.world_positions(hair)
    gaps = layer_gaps(head, shown[part == 0])
    check(gaps.min() > 0.0015 and np.median(gaps) < 0.006,
          "operator: the hair rests on the head, out of it (inner layer {:s} to {:s} off, {:s} typically)".format(
              mm(gaps.min()), mm(gaps.max()), mm(np.median(gaps))))
    longer = fixture.world_positions(hair, "Longer")
    drop = shown[:, 2] - longer[:, 2]
    check(np.abs(drop - 0.01 / fixture.HAIR_SCALE).max() < 0.0005,
          "operator: shape keys move alike ({:s} lower, from 10 mm scaled)".format(mm(np.median(drop))))
    bone = rig.data.bones["Hair Bone"]
    span, head_now = spans(shown)
    scale = span / lock_span
    where = np.array(rig.matrix_world) @ np.append(head_now, 1.0)
    check(abs(bone.length / bone_length - scale) < 0.005 and np.linalg.norm(where[:3] - fixture.HEAD_CENTRE) < 0.012
          and rig.mode == 'OBJECT' and hair.select_get(),
          "operator: the armature bending only the hair moved along (scaled {:.1f} %, like the hair's {:.1f} %; "
          "{:s} from the head's centre)".format(100.0 * bone.length / bone_length, 100.0 * scale,
                                                mm(np.linalg.norm(where[:3] - fixture.HEAD_CENTRE))))
    check(np.abs(fixture.displayed_positions(hair) - shown).max() < 1e-5, "operator: displayed as lined up")
    result = bpy.ops.magic_fit.line_up_hair()
    check(result == {'FINISHED'} and np.abs(fixture.world_positions(hair) - shown).max() < 1e-7,
          "operator: clicked again, the hair stays where it is")
    bpy.context.scene.body_fit_brush.lineup_distance = 0.004
    result = bpy.ops.magic_fit.line_up_hair()
    gaps = layer_gaps(head, fixture.world_positions(hair)[part == 0])
    check(result == {'FINISHED'} and gaps.min() > 0.0035,
          "operator: again with a larger Distance, it's only pushed out further ({:s} off at least)".format(
              mm(gaps.min())))


def test_hair_without_push():
    head_object, hair, part, _rig = hair_scene()
    result = bpy.ops.magic_fit.line_up_hair(push_out=False, distance=0.003)
    settings = bpy.context.scene.body_fit_brush
    head = head_of(head_object)
    gaps = layer_gaps(head, fixture.world_positions(hair)[part == 0])
    check(result == {'FINISHED'} and settings.lineup_push_out is False and abs(settings.lineup_distance - 0.003) < 1e-6
          and abs(np.median(gaps) - 0.003) < 0.0015,
          "operator: Push Out and Distance from Adjust Last Operation, written back to the panel's settings "
          "(resting {:s} off)".format(mm(np.median(gaps))))
    settings.lineup_push_out = True
    settings.lineup_distance = 0.002


def test_hair_second_life():
    """A Second Life export's hair faces +X as imported (a prim: the mesh fills the -0.5..0.5 cube, the object
    carries its size): it's turned to face the front. Turned by hand (the object, not applied), it isn't turned
    again."""
    made = fixture.hair_parts()[0]
    for turned_by_hand in (False, True):
        head_object, hair, _part, _rig = hair_scene()
        # Facing +X: turned +90 degrees about Z, as Second Life's forward is.
        points = fixture.world_positions(hair) @ hairlineup.turn_about_z(90.0).T
        low, high = points.min(axis=0), points.max(axis=0)
        middle, size = 0.5 * (low + high), high - low
        hair.data.vertices.foreach_set("co", ((points - middle) / size).ravel())
        hair.data.update()
        hair.matrix_world = Matrix.Translation(middle) @ Matrix.Diagonal((*size, 1.0))
        if turned_by_hand:
            hair.matrix_world = Matrix.Rotation(math.radians(-90.0), 4, 'Z') @ hair.matrix_world
        check(abs(hairlineup.second_life_turn([hair]) - (0.0 if turned_by_hand else -90.0)) < 1e-4,
              "hair: a Second Life prim {:s} turned {:.0f} degrees".format(
                  "turned by hand is" if turned_by_hand else "is", hairlineup.second_life_turn([hair])))
        result = bpy.ops.magic_fit.line_up_hair(push_out=False)
        off = np.linalg.norm(fixture.world_positions(hair) - made, axis=1)
        check(result == {'FINISHED'} and np.median(off) < 0.003,
              "hair: a Second Life prim{:s} lands where it was made ({:s} off)".format(
                  " turned by hand" if turned_by_hand else "", mm(np.median(off))))
    head_object, hair, _part, _rig = hair_scene()
    check(hairlineup.second_life_turn([hair]) == 0.0, "hair: hair that isn't a Second Life prim isn't turned")


def test_hair_readiness():
    head_object, hair, _part, rig = hair_scene(armature=True)
    settings = bpy.context.scene.body_fit_brush
    ready = operators.check_hair_lineup_ready
    fixture.select([head_object])
    check(ready(bpy.context) == "Select the hair to line up", "readiness: the head isn't the hair")
    fixture.select([rig])
    check(ready(bpy.context) is None and operators.hair_lineup_model(bpy.context)[0] == [hair],
          "readiness: a selected armature brings the hair it bends")
    fixture.select([hair])
    settings.lineup_head = None
    check(ready(bpy.context) == "Pick the head: the face model's 0.0 mesh", "readiness: asks for the head")
    settings.lineup_head = head_object
    rig.pose.bones["Hair Bone"].location = (0.0, 0.01, 0.0)
    check(ready(bpy.context) == "'Hair Armature' is posed: clear its pose first", "readiness: refuses a posed armature")
    rig.pose.bones["Hair Bone"].location = (0.0, 0.0, 0.0)
    bpy.ops.object.mode_set(mode='EDIT')
    check(ready(bpy.context) == "Line up in Object Mode", "readiness: only in Object Mode")
    bpy.ops.object.mode_set(mode='OBJECT')
    other = fixture.mesh_object("Body Part", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)], [{"Hair Bone": 1.0}] * 3)
    other.modifiers.new("Armature", 'ARMATURE').object = rig
    meshes, armatures = operators.hair_lineup_model(bpy.context)
    check(operators.hair_lineup_armatures(bpy.context, meshes, armatures) == [],
          "readiness: an armature bending more than the hair stays as it is")


def test_registered():
    check(hasattr(bpy.ops.magic_fit, "line_up"), "the Line Up operator is registered")
    properties = bpy.context.scene.body_fit_brush.bl_rna.properties
    check("lineup_stretch" in properties and properties["lineup_stretch"].default is False,
          "setting: lineup_stretch, off by default")
    check("lineup_fit_shape" in properties and properties["lineup_fit_shape"].default is True,
          "setting: lineup_fit_shape, on by default")
    panel = getattr(bpy.types, "VIEW3D_PT_line_up_sidebar", None)
    check(panel is not None and panel.tab == 'LINE_UP', "panel: on the Line Up tab")
    check(hasattr(bpy.ops.magic_fit, "line_up_hair"), "the Line Up Hair operator is registered")
    check(properties["lineup_mode"].default == 'OUTFIT' and properties["lineup_push_out"].default is True and
          abs(properties["lineup_distance"].default - 0.002) < 1e-9 and "lineup_head" in properties,
          "settings: Line Up's mode (Outfit by default), the head, Push Out (on) and Distance (2 mm)")


def main():
    magic_fit.register()
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        try:
            test()
        except Exception:
            FAILURES.append(test.__name__ + " raised")
            traceback.print_exc()
        finally:
            if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
    print("RESULT:", "FAILED" if FAILURES else "OK", len(FAILURES), "failure(s)")
    sys.exit(1 if FAILURES else 0)


main()
