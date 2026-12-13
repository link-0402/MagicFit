# Line Up bench

Measures what Line Up's easing pass (`magic_fit/easing.py`) does to real models: it lines each one up with a
body as the operator does, and compares the result before the pass with the result after it. It prints
numbers and marks each limit as `inside` or `OVER`.

Everything runs headless with `--factory-startup` and a Blender profile of its own. No `.blend` is saved.

## Data

The bench names no model. Which models it runs, and where they are, is in `bench_data/lineup/models.json`
at the repository root (ignored by git). `models.example.json` shows the layout:

- `scene`: a `.blend` with the body to line up with, `body` the body's object name, and `unhide` the
  collections to show first (the body's armature has to be visible to the view layer).
- `models`: a name for each model, with its `file` (`.fbx` or `.glb`). With `only`, just the mesh of that
  name is taken. With `drop_armature`, the mesh is unparented where it stands and the imported armatures are
  removed, for a model that should line up by its vertex groups.
- `spike` (optional): numbers kept from an earlier run, as `[before, after]` for Fit Shape `on` and `off`.
  They are printed beside this run's numbers, and the limit on uneven patches leans on them.
- `plain` (optional, `true` when left out): `false` skips the runs without a source body.
- `source` (optional): the model also takes the route with a source body (see below). `expect` is the file
  name of the body file it has to match; `limits` the limits of that route (left out: its rows are numbers
  only); `spike` and `emulated_70d6089` numbers kept from earlier runs, printed beside this run's;
  `report_only` makes a model that gets no body, a body pair Resize refuses, or a miss of the tear or the
  written check, a result rather than a miss; any other failure of the route is a miss for every model, and
  its traceback is printed. A model with `"plain": false` and no `source` block has nothing to run,
  which counts as a miss.
- `bodies`: the body files the source rows read, as the preferences list them (`file`, and `mesh`: the
  body mesh's name in the file, or empty to have it picked). `rigs`: a folder of outfits for `-Matches`.
- `pieces` (optional, for `-Pieces`): `body` the body file the pieces were made for (as Source Bodies in the
  preferences would list it), `exports` a folder of `.dae` exports of unrigged pieces, `collada` the folder
  of the Collada Support extension (its wheels and module are loaded from there), `keys` shape keys of the
  scene's body set to 1 (their drivers removed, unmuted).

`bench_data/lineup/baseline/after_<model>_<stretch>_<fit>.npy` (optional) holds a kept Line Up result. The
bench prints how far its own result before the pass is from it: within 0.02 mm means Line Up itself hasn't
changed since the kept numbers were taken. `source_<model>_bones.npy` and `source_<model>_field.npy` hold
the bones stage and the field of a kept route with a source body; the source row prints how far its own
bones stage and field (seams closed) are from them (information only: no limit). The kept field array
predates the seam closing, so "the field is X mm from the kept array" includes it.

## Running

```
.\tools\lineup_bench\run.ps1
.\tools\lineup_bench\run.ps1 -Only first,second -Stretch
.\tools\lineup_bench\run.ps1 -Checkout <worktree>
.\tools\lineup_bench\run.ps1 -Matches
.\tools\lineup_bench\run.ps1 -Pieces -Only Dress
```

Each model runs in its own Blender, with Fit Shape off and then on (Stretch Limbs off), then, with a
`source` block, with its source body. The tables go to the console, to `<Out>\<model>.log` and, as numbers,
to `<Out>\<model>.json` (`-Out`, by default `bench_data\lineup\runs\<time>`). `run.ps1` exits with 1 when a
model is over a limit.

`-Matches` runs `matches.py` instead: it imports every `.fbx` under `rigs` and prints, per file, its bone
count, the body file of `bodies` its joints match (with the worst joint's distance) or "no match", and
whether Line Up would use it or why not (a top or a bottom, or a rig without joints of its own), then how
many matched each file.

`-Pieces` runs `pieces.py` instead, once per `.dae` under `pieces.exports` (`-Only`: those whose file name
contains one of the words), each in its own Blender: it imports the export, takes `pieces.body` as the body
file and lines the pieces up through the operator with Fit Shape on (`-NoFit`: off; `-NoAround`: on, without
carrying the pieces from that body). It prints the turn the pieces took and how far past facing that body's
way (`turn`, `extra_turn` in the JSON), and per planned piece it
prints, by region (all, each material, below the hips, the chest front), the gap to the pieces' body as
the piece was made and to the scene's body after (median, share over 20 mm, share inside, inside by over
1 mm, deepest), how much of it kept its gap within 2 and 5 mm (scaled), the structure numbers and the
vertices with finger weights. Numbers only, no limits; a piece not planned (left out as a copy, or put at
the torso) has no row. The operator's report is in the log.

## What it measures

On the clothes without footwear (meshes named like heels, shoes, pumps, boots or sandals are left out), with
coincident vertices welded and Line Up's scale taken out:

| Row | Meaning |
|---|---|
| edges over 1.5x, over 2x, under 0.67x | Edges at least 3 mm long as made, by how long they ended up |
| worst edge | The longest of them, as a factor of its length as made |
| uneven patches | Vertices whose ring of edges is over 0.25 off a turned, evenly scaled copy of what it was |
| bends over 30 deg | Edges whose two faces' angle changed by more than 30 degrees |
| flipped folds | Edges whose fold changed sides by more than 30 degrees (reported only) |
| tear | The farthest two vertices that shared a spot ended up from their middle, in mm |
| gap to the body | The median distance of up to 20,000 points from the body's surface, in mm |
| share over 5 mm inside | The share of those points lying over 5 mm under the skin |

The measures are written out in `metrics.py`, apart from the add-on's own, so the two check each other
(`tests/test_easing_core.py` compares them). They take "3 mm long as made" at the size the model was imported
at, as the limits were set. The add-on's own check takes it at Line Up's scale, so on a model whose scale
isn't 1 the two count slightly different edges.

## Limits

After the pass: no edge over 2x; the worst edge at most 1.65; uneven patches at most 10 % over the kept
number, or 5 more; the gap to the body within 0.05 mm of the input's; the share inside the body within 0.3
points of the input's; the tear at most 0.1 mm over the input's; the meshes showing what the pass worked out;
and the pass taking at most 6 s, its check included.

Below the limits, one line per mesh says whether it kept the eased result (`eased`), and how many of its
rings are uneven.

With `-Stretch`, a third run has Stretch Limbs on. Its rows are printed without limits, which were set with
Stretch Limbs off; only the tear, and the meshes showing what was worked out, are held to theirs. For every
arm and leg the stretch made at least 5 mm longer, it prints how much of that the pass took back: at most
5 %.

## With a source body

The `source` row does what Line Up does with Use Source Body: it reads every file of `bodies`, matches the
model's rig against each and takes the closest, as Line Up does (it prints every file's worst joint, and
fails when the file taken isn't `expect`), loads and places that body, plans with it, carries the clothes
with the field and eases them, and writes them. `seconds` is all of that from the load to the write. A model
whose rig has no legs or no arms (a top or a bottom) gets no source body, and the row says so. With
`-Stretch`, a `source_stretch` row takes the same route with Stretch Limbs on. It prints the model's limits
beside its numbers but doesn't hold them, since they were set with Stretch Limbs off: only the tear, and the
meshes showing what was worked out, are held to theirs.

On the clothes without footwear it prints the rows above (no gap rows) at three stages: the bones stage with
the body, the field (seams closed) and after the pass, and after the pass two fit measures:

| Row | Meaning |
|---|---|
| looseness kept within 2 mm | Of the points within 5 cm of the source body as made, the share whose distance to the FFXIV body differs from their distance to the source body (times Line Up's scale) by at most 2 mm |
| chest front covered | Of the source body's vertices the clothes covered as made, taken to the FFXIV body's chest front (1.13 to 1.32 m high, within 17 cm of the middle, facing forward), the share the clothes still cover |

Limits, from the model's `limits` (with Stretch Limbs off): each count and the worst edge at most its limit,
the two fit measures at least theirs, and `seconds` at most its limit. A key under `limits` that is none of
these is a miss, also for a model that gets no body. Every row, with `limits` or without, is also held to two checks: the meshes showing what was
worked out, and the tear at most 0.1 mm over the bones stage's (for a `report_only` model a miss of these is
printed but is a result). Below them, the table per mesh and the meshes the never-worse check dropped
(they keep the field's result). The `source` row also prints the time of the line Line Up's panel shows
under Use Source Body, first call and after, with every file of `bodies` listed.
