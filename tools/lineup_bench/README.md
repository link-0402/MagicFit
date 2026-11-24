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

`bench_data/lineup/baseline/after_<model>_<stretch>_<fit>.npy` (optional) holds a kept Line Up result. The
bench prints how far its own result before the pass is from it: within 0.02 mm means Line Up itself hasn't
changed since the kept numbers were taken.

## Running

```
.\tools\lineup_bench\run.ps1
.\tools\lineup_bench\run.ps1 -Only first,second -Stretch
.\tools\lineup_bench\run.ps1 -Checkout <worktree>
```

Each model runs in its own Blender, with Fit Shape off and then on (Stretch Limbs off). The tables go to the
console, to `<Out>\<model>.log` and, as numbers, to `<Out>\<model>.json` (`-Out`, by default
`bench_data\lineup\runs\<time>`). `run.ps1` exits with 1 when a model is over a limit.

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
