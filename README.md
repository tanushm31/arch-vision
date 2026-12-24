# Home Renovation AI — Geometry POC

## Step 3/4 — Get a room preview from photos

Use the prepared Python environment from the project root. Supply a folder of overlapping JPEG, PNG or WebP photos of one room. The function reads only working photos from the folder and starts a new local job every time.

```python
from src.reconstruction import reconstruct_room

room = reconstruct_room("data/runs/room_001/input/images")
print(room.preview)              # Open this local HTML file in a browser
print(room.geometry["nodes"])    # Relative-scale solids and attachments
print(room.report["decision"])   # Camera validation verdict
print(room.report["rejected"])   # Boundaries that failed validation
```

The geometry is **for review only**. Check each node's status, `room.report["provisional"]`, `room.report["deferred"]` and `room.report["excluded"]`. The default ceiling is illustrative. A completed run can return `revise`. The current builder needs a rectangular envelope and does not establish measured dimensions.

The job keeps its results beside the HTML file in `data/runs/<run-id>/output_try4/`. See `result.json` for the report, `integrated_preview.json` for geometry, `job/manifest.json` for source names and `job/status.json` for progress. The CLI below supports resuming interrupted work. Omit `--stop-after` and use the same interpreter settings as the original run.

If the photos fail the minimum count or the camera or plane evidence fails validation, the function raises `InsufficientEvidence`. Catch its parent `ReconstructionError` for other runner failures. Both expose `stage` and `output` for diagnosis. See the [end-to-end verification](docs/verification/try5_phase_c.md).

## Step 2/4 — fresh alignment from photos

On the prepared Mac, run `sh scripts/setup_try5_alignment.sh` once to cache the pinned Apache model and inference libraries. The setup uses uv and the existing Try 4 Python environment. Allow about 5 GB for the download. Subsequent inference runs locally.

```bash
.venv-try4/bin/python scripts/reconstruct.py --fresh \
  --input data/runs/room_001/input/images \
  --geometry-python /opt/homebrew/bin/python3 \
  --stop-after cameras
```

Replace the input directory with a folder of working JPEG, PNG or WebP photos. The CLI prints a new run ID. Look in `data/runs/<run-id>/output_try4/` for the dense maps and camera metadata under `alignment/`, then inspect `pixel_review.html` and `correspondence_review.html`. A successful stop at the camera checkpoint records `paused`. A failed coverage check blocks further reconstruction. See [fresh alignment verification](docs/verification/try5_phase_b.md).

## Try 5 Phase A — replay a recorded alignment

Run from the repository root on the prepared Mac. This example uses the development photos and their recorded MapAnything alignment. The command creates a new run ID and prints its location.

```bash
.venv-try4/bin/python scripts/reconstruct.py \
  --input data/runs/room_001/input/images \
  --replay data/runs/room_001/output_try3 \
  --geometry-python /opt/homebrew/bin/python3
```

The photo contents must match the recording exactly. Names and folder order may change. The job stages only the matching photos, transport images, manifest fields, points, confidence and camera data. It regenerates learned masks, wall and feature estimates, diagnostic geometry and camera comparisons. The command runs locally with CPU inference by default.

Open `data/runs/<run-id>/output_try4/integrated_review.html` offline. Read `result.json` there for the camera verdict, rejected boundaries, deferred features and links to the evidence. The approximate model is for review only. The development room still receives **revise**.

- To resume, repeat the command with `--run-id <printed-id> --resume`. Check `job/status.json` for progress and `job/logs/` for stage failures.
- To pause at a checkpoint, add e.g. `--stop-after pixels`. Remove that option when resuming.
- For a new job, omit the ID or supply an unused one. New or changed photos require fresh alignment, planned for Phase B.

The local job requires a POSIX environment, the packages in `requirements-try4.txt`, pinned model files in `.try4-models/` (prepared with `scripts/try4_weights.py`) and the local recording. The optional second interpreter reproduces the earlier geometry environment. By default all stages use the invoking Python. See the [verification notes](docs/verification/try5_phase_a.md) for versions, tests and limitations.

## Historical experiments

### Try 2 structured room geometry

The Try 2 script builds a simplified, editable room shell from the frozen room photo bundle. It records line evidence overlays and exports a browser viewer with walls, floor, ceiling, openings, and approximate features.

```bash
python3 scripts/build_room_model.py \
  data/runs/room_001/input \
  data/runs/room_001/output_try2
```

Open `data/runs/room_001/output_try2/viewer.html` in a browser. The model is an approximate relative-scale hypothesis and explicitly records evidence and uncertainty in `room_model.json`.

The previous VGGT raw point-cloud attempt is retained under `data/runs/room_001/output_vggt/` as a failed geometry experiment. It is not used as the structured model source.

This first executable slice proves the core geometry loop locally:

```text
room photographs → feature matching → camera poses → sparse 3D point cloud → browser viewer
```

The original baseline used OpenCV sparse structure from motion with arbitrary relative scale.

### Run the sparse baseline with the supplied room photos

```bash
python3 scripts/run_room_poc.py "/Users/axstormx/Downloads/Room Angles"
```

Then open:

```text
data/runs/room_001/output/viewer.html
```

The preparation step creates JPEG working copies and a manifest. It does not modify the original HEIC photographs.

### Sparse baseline outputs

- `point_cloud.ply`: colored sparse 3D point cloud.
- `camera_poses.json`: estimated relative camera poses.
- `reconstruction_metadata.json`: engine, coordinate convention, runtime, statistics, and limitations.
- `point_cloud_preview.png`: static front/top/side inspection preview.
- `viewer.html`: self-contained interactive orbit/zoom/pan viewer.

### Sparse baseline limitations

- Geometry is sparse and relative-scale, not a dimensionally accurate architectural model.
- Textureless walls, glossy surfaces, and occlusions can produce holes or outliers.
- Camera intrinsics are approximated because no phone calibration is supplied.
- A successful render is a geometry baseline, not proof that the model is ready for renovation placement.
