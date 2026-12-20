# Home Renovation AI — Geometry POC

## Try 2: structured room geometry

The current geometry-first slice builds a simplified, editable room shell from the frozen room photo bundle. It records line evidence overlays and exports a browser viewer with walls, floor, ceiling, openings, and approximate features.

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

The current engine is an OpenCV sparse structure-from-motion baseline. It is intentionally lightweight and has arbitrary relative scale. VGGT can later be added behind the same output contract and compared against this baseline.

## Run with the supplied room photos

```bash
python3 scripts/run_room_poc.py "/Users/axstormx/Downloads/Room Angles"
```

Then open:

```text
data/runs/room_001/output/viewer.html
```

The preparation step creates JPEG working copies and a manifest. It does not modify the original HEIC photographs.

## Outputs

- `point_cloud.ply`: colored sparse 3D point cloud.
- `camera_poses.json`: estimated relative camera poses.
- `reconstruction_metadata.json`: engine, coordinate convention, runtime, statistics, and limitations.
- `point_cloud_preview.png`: static front/top/side inspection preview.
- `viewer.html`: self-contained interactive orbit/zoom/pan viewer.

## Honest limitations

- Geometry is sparse and relative-scale, not a dimensionally accurate architectural model.
- Textureless walls, glossy surfaces, and occlusions can produce holes or outliers.
- Camera intrinsics are approximated because no phone calibration is supplied.
- A successful render is a geometry baseline, not proof that the model is ready for renovation placement.
