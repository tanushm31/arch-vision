# room_001 VGGT verification

Date: 2026-12-20

## Result

- Input: 18 room-angle photographs from `~/Downloads/Room Angles`.
- Runtime: Google Colab T4 GPU, using the official `facebook/VGGT-1B` checkpoint.
- Point map: `(18, 518, 518, 3)`.
- Exported cloud: 2,415,849 colored points.
- Browser check: passed in Google Chrome using the self-contained local viewer.

## Output

- `data/runs/room_001/output_vggt/viewer.html`
- `data/runs/room_001/output_vggt/point_cloud.ply`
- `data/runs/room_001/output_vggt/point_cloud_preview.png`
- `data/runs/room_001/output_vggt/reconstruction_metadata.json`

## Known limitation

This is a dense approximate point cloud, not yet a watertight mesh or editable wall/floor geometry. VGGT scale is relative/approximate. The next useful step is geometric cleanup and primitive extraction after visually inspecting this result.
