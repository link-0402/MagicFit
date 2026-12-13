# Resize bench

Measures how Resize moves real clothing between body sizes, so a change to the engine (`magic_fit/resizing.py`)
can be compared with what it replaces. Not a test: it prints numbers, not pass or fail.

Everything runs headless with `--factory-startup`. The data lives in `bench_data/` at the repository root
(ignored by git).

## Data

`bench_data/body.npz` is a devkit body at every size of the grid Chest (Large, Medium, Small) x Lavabod x Rue x
Buff, its other settings as they are in the scene. `bench_data/garments/<tag>.npz` are garments, each fitted to
one of those sizes. Make them once:

```
blender -b --factory-startup --python tools/resize_bench/dump_body.py -- SCENE.blend bench_data --clothing "XIV Instant Edit"
blender -b --factory-startup --python tools/resize_bench/dump_garments.py -- ITEMS.tsv bench_data --blend wip2.blend
```

- `dump_body.py` takes the From Body of the scene's Auto Resize panel. With `--clothing`, the meshes of that
  collection, hidden ones too, become the garment `snapshot`, fitted to the size the body shows. The scene used
  so far is an Instant Edit export's snapshot: the YAB 4.2 Mannequin, at Medium Rue, with a backless sleeve top,
  its skin and its piercings.
- `dump_garments.py` reads a list of garments: game models (`.mdl`, every submesh a mesh, skin ones too) and
  objects of .blend files. They're resized from the size they were made on: read from their skin as Magic Fit's
  Detect From Size reads it (the size 90 % of the skin lies closest to; the body's own size among those fitting
  alike), or for garments without skin, the size their points fit best over the parts of the body the sizes change.
  Each result's `from_by` says which.

## Running

```
.\tools\resize_bench\run.ps1 -Out bench_data\runs\base
.\tools\resize_bench\run.ps1 -Checkout <worktree> -Ref bench_data\runs\base
```

`run.ps1` runs `bench.py` in 8 Blenders (`-Shards`) and prints the totals. With `-Ref`, it also prints the
reference run's totals, their ratio and how many garment sizes got better or worse. Each garment goes to Small
and to Omoi (Large Lavabod) from its own size, keeping its Rue and Buff, and back (`-Targets all` takes every
size). `bench.py` sets the meshes up with the checkout's own `api._Sizes`, as the add-on does (skin, rigid
parts, Keep Close's edges), and moves them with `resizing.ShapeChange`. So the measured checkout must keep
those.

A run into an `-Out` folder that already holds a run replaces it: the earlier results are removed first. With
`-Only` such a folder is refused (it would leave only those tags of a whole run), and so is a folder with
`.json` files but no `run.json`.

`summarize.py RUN [--ref REF] [--rows] [--worst K]` prints the same from saved runs, and with `--ref` how many
garment sizes are in only one of the two runs. `--rows` lists every
garment and size, and `--worst` lists the worst vertices with their positions.

## Metrics

`metrics.py` measures every checkout the same way, with numpy and mathutils only. Lower is better for all of
them.

| Metric | What it is |
|---|---|
| tight / near / mid | Mean change of the distance from the skin, for cloth 0-3, 3-6 and 6-15 mm off it (mm, area weighted) |
| clip_out | Vertices that were outside the skin and end up more than 1 mm inside |
| poke, poke_2mm, poke_max | Body vertices that come out through the clothing's faces (between its vertices) by more than 0.5 mm, 2 mm, and the farthest: each body vertex's line out meets the clothing's first triangle within 2 cm on the From shape, and that spot is measured again |
| rpoke, rpoke_2mm, rpoke_max | Body vertices the clothing covered on the From shape (the line out meets cloth before the body itself) that come out through it by more than 0.5 mm, 2 mm, and the farthest, cast again on the To shape: cloth along the line out, before the body, covers; else the first cloth along the line in, facing it and before the body, is how far out |
| rlost | Those vertices with no cloth either way on the To shape |
| rigid_max, rigid_1mm | Clearance change of rigid parts worn on the skin (piercings, studs), per part |
| thick_p95, thick_1mm | Change of the distance between layers (a vertex and the next sheet along its normal, within 6 mm) |
| gap_p95, gap_1mm | The same pairs' change of distance from the plane of the next sheet's triangle, so layers sliding sideways over each other don't count |
| detail_p95, detail_max | Change of each vertex's Laplacian along its normal, in its own frame: bumps and folds flattened or exaggerated. The body's own change under the garment is in the JSON as `body_floor_mm` |
| flipped | Triangles turned over |
| inverted | Of the flipped triangles, those turned over against the body: they face it the other way than before, against the body's normal at the spot nearest their centroid on the From shape, read at that spot on both shapes (within 2 cm, not edge-on). The rest turned with the body under them |
| rt_p95, rt_max | How far vertices land from where they were after going to the size and back |

`poke`, `flipped` and `thick_*` are kept for comparison with older runs; read `rpoke`, `inverted` and `gap_*`
instead. The old ones follow a fixed spot of the cloth, or turns in world space, so cloth sliding along the body
or turning with it counts as a fault: most of the old pokes and flips are that, and the old poke misses most real
ones.

Skin meshes (most faces with the game's skin material, mt_cNNNNbNNNN_bibo/_b/_a/_eve, or one named skin) are
measured apart (`skin` in the JSON), the same way for every checkout. Every garment's JSON also holds the clearance
per body region and the 10 worst vertices of each metric.

## Run time

About 5 s per garment and size, round trip included; the 61 garments, each to two sizes and back, take about 2 minutes in 8 shards.
