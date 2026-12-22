# Room 001 Try 3 — Neutral browser geometry viewer

Date: 2026-12-22  
Step: Try 3, Step 7 of 10  
Decision: `proceed_to_existing_visual_twin`

## Command

```bash
python3 scripts/write_try3_geometry_viewer.py data/runs/room_001/output_try3
```

Serve the repository locally and open:

```text
http://127.0.0.1:8765/data/runs/room_001/output_try3/viewer.html
```

## Result

The self-contained neutral WebGL viewer loads `room_model.json` without Python
or Colab running. It reports six shell faces, nine feature primitives, and four
opening candidates. It provides inside-room, South/TV, North/back, East/right,
and West/left presets, plus shell, feature, and optional opening-marker toggles.

## Browser verification

- The page title and controls render successfully over local HTTP.
- The default inside view renders the shell, false ceiling, and feature solids.
- The South/TV preset shows the TV panel and media-console geometry in front of
  the South wall.
- Attached features are rendered in a separate depth pass so wall-mounted
  primitives remain visible in the inspection viewer; this is a viewer choice,
  not a change to the geometry contract.
- Opening markers are off by default because their current dimensions are
  review-required evidence, but they can be toggled on.

## Known limitations

This is neutral geometry, not a photorealistic render. Wall labels/openings are
approximate, materials are intentionally absent, and the camera convention is
POC-relative rather than surveyed geographic orientation.
