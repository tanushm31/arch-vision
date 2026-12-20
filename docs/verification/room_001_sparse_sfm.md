# Room 001 — Sparse SfM Verification

Date: 2026-12-20

## Command

```bash
python3 scripts/run_room_poc.py "/Users/axstormx/Downloads/Room Angles"
```

## Result

- Input: 18 HEIC photographs, converted to JPEG working copies.
- Engine: OpenCV SIFT matching, essential-matrix bootstrap, incremental PnP, and triangulation.
- Registered views: 6 of 18.
- Colored points: 4,089.
- Output: `point_cloud.ply`, `camera_poses.json`, `reconstruction_metadata.json`, `point_cloud_preview.png`, and a self-contained `viewer.html`.
- GPU: not required.

## Verification

- The output point cloud contains coherent colored feature clusters from the room photographs.
- The static projection preview was generated successfully.
- The viewer contains the point data and renders without a Python process or external Three.js dependency.
- The remaining 12 images were rejected by PnP stability checks and are listed in `reconstruction_metadata.json`.

## Interpretation

This proves the local geometry loop and output contract, but it is not yet an architectural model. It is sparse, relative-scale geometry. The next geometry improvement should be a VGGT comparison on the same frozen input bundle, followed by structured wall extraction.
