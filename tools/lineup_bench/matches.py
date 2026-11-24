"""Which body file the rigs of a folder of outfits match: for every .fbx under ``"rigs"`` of models.json, the body
file of ``"bodies"`` its joints match (`sourcebody.match`, whole rig or not), and whether Line Up would fit the
model around a source body (`sourcebody.model_joints`). Run by run.ps1 -Matches, inside Blender:

    matches.py -- <models.json> [--checkout PATH] [--deps PATH]

Opens the scene of models.json again for every file and imports it there. Saves no .blend.
"""

import argparse
import json
import os
import sys
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("models")
    parser.add_argument("--checkout", default=os.path.dirname(os.path.dirname(HERE)))
    parser.add_argument("--deps", default=None)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


ARGS = arguments()
for folder in (ARGS.deps or os.path.join(ARGS.checkout, "deps"), ARGS.checkout):
    sys.path.insert(0, folder)

import magic_fit  # noqa: E402
from magic_fit import sourcebody  # noqa: E402


def say(*parts):
    print(*parts, flush=True)


def load_scene(path):
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')


def import_armature(path):
    """Import the .fbx ``path``; returns the first armature it brought, or None."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    bpy.context.view_layer.update()
    return next((obj for obj in bpy.data.objects if obj not in before and obj.type == 'ARMATURE'), None)


def best(joints, bodies):
    """The body file (a sourcebody.Listed) whose joints lie closest to ``joints``, the first of equals, and its
    Match; (None, None) when none matches. As `sourcebody.choose` takes it."""
    picked, placed = None, None
    for item in bodies:
        found = sourcebody.match(joints, item.found)
        if found is not None and (placed is None or found.worst < placed.worst):
            picked, placed = item, found
    return picked, placed


def main():
    with open(ARGS.models, encoding="utf-8") as handle:
        data = json.load(handle)
    try:
        magic_fit.register()
    except ValueError:
        pass
    load_scene(data["scene"])
    bodies = [sourcebody.Listed(item["file"], item.get("mesh", ""),
                                sourcebody.read_file(item["file"], item.get("mesh", "")))
              for item in data.get("bodies", ())]
    for item in bodies:
        say("body file {:s}: {:s}".format(os.path.basename(item.path), item.found.text))
    rigs = data["rigs"]
    files = sorted(os.path.join(folder, name) for folder, _folders, names in os.walk(rigs)
                   for name in names if name.lower().endswith(".fbx"))
    say("{:d} .fbx files under {:s}\n".format(len(files), rigs))
    counts = {os.path.basename(item.path): [0, 0] for item in bodies}  # file -> [matched, of them used]
    unmatched = failed = 0
    for path in files:
        shown = os.path.relpath(path, rigs)
        load_scene(data["scene"])
        # One rig that raises, in the import or in matching, is counted and the scan goes on.
        try:
            armature = import_armature(path)
            bones = len(armature.data.bones) if armature is not None else 0
            joints = sourcebody.model_joints(armature, whole=False)
            whole = sourcebody.model_joints(armature)
            picked, placed = best(joints, bodies) if joints is not None else (None, None)
        except Exception as error:
            failed += 1
            say("{:s}: failed ({:s})".format(shown, str(error) or type(error).__name__))
            continue
        if picked is None:
            unmatched += 1
            matched = "no match"
        else:
            file = os.path.basename(picked.path)
            counts[file][0] += 1
            matched = "joints match {:s} ({:.2f} mm at worst)".format(file, 1000.0 * placed.worst)
        if whole is not None:
            used = "Line Up would use it" if picked is not None else "Line Up has no body for it"
            if picked is not None:
                counts[file][1] += 1
        else:
            used = "Line Up wouldn't: {:s}".format("a top or a bottom" if joints is not None else "no joints of its own")
        say("{:s}: {:d} bones, {:s}; {:s}".format(shown, bones, matched, used))
    say("\nSummary")
    for file, (matched, used) in counts.items():
        say("  {:s}: matched by {:d}, Line Up would use {:d} of them".format(file, matched, used))
    say("  no match: {:d}{:s}".format(unmatched, ", failed: {:d}".format(failed) if failed else ""))
    return 0


try:
    CODE = main()
except Exception:
    traceback.print_exc()
    CODE = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(CODE)
