# SPDX-License-Identifier: GPL-3.0-or-later

"""Run by filebodies.survey_file in a Blender that only opened the file to read (--factory-startup, user folders of
its own): writes what filebodies.survey_here finds to the JSON file given after "--". The add-on imports its package
here without registering it. No module of the add-on imports this file.

    blender --background --factory-startup FILE --python filebodies_child.py -- OUT.json FILE
"""

import importlib
import json
import os
import sys
import traceback

import bpy


def main():
    out, path = sys.argv[sys.argv.index("--") + 1:][:2]
    here = os.path.dirname(os.path.abspath(__file__))
    result = {"bodies": [], "error": ""}
    if not bpy.data.filepath or (os.path.normcase(os.path.normpath(bpy.data.filepath))
                                 != os.path.normcase(os.path.normpath(path))):
        # Blender opens an empty scene for a file it can't read.
        result["error"] = "it isn't a .blend file this Blender can open"
    else:
        sys.path.insert(0, os.path.dirname(here))
        try:
            filebodies = importlib.import_module(os.path.basename(here) + ".filebodies")
            result["bodies"] = filebodies.survey_here()
        except Exception:  # noqa: BLE001 - told as the file's error
            result["error"] = traceback.format_exc().strip().splitlines()[-1]
            traceback.print_exc()
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(result, handle)


main()
