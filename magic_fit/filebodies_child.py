# SPDX-License-Identifier: GPL-3.0-or-later

"""Run by filebodies.run_child in a Blender that only opened the file to read (--factory-startup, user folders of
its own): writes what the survey of KIND finds to the JSON file given after "--" (KIND 'resize':
filebodies.survey_here, Auto Resize's bodies; 'lineup': sourcebody.survey_here, Line Up's source body). The add-on
imports its package here without registering it. No module of the add-on imports this file.

    blender --background --factory-startup FILE --python filebodies_child.py -- OUT.json FILE [KIND]
"""

import importlib
import json
import os
import sys
import traceback

import bpy

# The module whose survey_here each kind of survey runs.
KINDS = {"resize": "filebodies", "lineup": "sourcebody"}


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    out, path = args[:2]
    kind = args[2] if len(args) > 2 else "resize"
    here = os.path.dirname(os.path.abspath(__file__))
    result = {"found": None, "error": "", "unopened": False}
    if not bpy.data.filepath or (os.path.normcase(os.path.normpath(bpy.data.filepath))
                                 != os.path.normcase(os.path.normpath(path))):
        # Blender opens an empty scene for a file it can't read.
        result["error"] = "it isn't a .blend file this Blender can open"
        result["unopened"] = True
    elif kind not in KINDS:
        result["error"] = "no survey '{:s}'".format(kind)
    else:
        sys.path.insert(0, os.path.dirname(here))
        try:
            module = importlib.import_module(os.path.basename(here) + "." + KINDS[kind])
            result["found"] = module.survey_here()
        except Exception:  # noqa: BLE001 - told as the file's error
            result["error"] = traceback.format_exc().strip().splitlines()[-1]
            traceback.print_exc()
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(result, handle)


main()
