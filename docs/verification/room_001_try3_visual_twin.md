# Room 001 Try 3 — Existing-room visual twin

## Step

Step 8 of 10: create an appearance-only visual twin from the aligned photo/depth evidence.

## Inputs

- Frozen source images: `data/runs/room_001/input/images/` (18 images).
- MapAnything alignment outputs: `data/runs/room_001/output_try3/alignment/`.
- Try 3 shell transform: `data/runs/room_001/output_try3/shell_fit_metadata.json`.

## Result

`build_colored_visual_twin.py` produced a deterministic source-colored point sample:

- source points: `3,655,008`;
- retained points: `180,000`;
- source images represented: `18`;
- output: `data/runs/room_001/output_try3/visual_twin_points.json`.

`write_visual_twin_viewer.py` produced `visual_twin.html`. The local browser smoke test loaded it over HTTP and showed the appearance-only label and the 180,000-point count.

## Interpretation

This is a visual evidence branch, not a photorealistic Gaussian Splat and not the editable room model. It preserves captured movable objects for appearance inspection while the structured model continues to exclude them from architectural geometry. It does not modify `room_model.json`.

## Verification

- Both scripts compile with `python3 -m py_compile`.
- The JSON contract has equal point/color lengths and all 18 source images.
- The viewer loads from saved local files without Colab or a Python API.
- The existing-room viewer remains explicitly separate from the neutral structured geometry viewer.

## Decision

`proceed`. Keep this visual twin as optional appearance evidence. It is not a photorealism gate; proceed to the bounded future-design render and final export bundle.

## Limitations

- The visual twin is a colored point cloud, not Gaussian Splatting.
- Source colors include lighting and view-dependent effects; they are not calibrated PBR materials.
- Point sampling and generic camera interaction do not guarantee complete surfaces.
