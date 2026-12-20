# room_001 Try 2 — material experiment v0.1

Date: 2026-12-20

## Goal

Apply plausible material appearance directly to the existing structured 3D geometry without changing room dimensions, feature placement, or geometry confidence.

## Pipeline

```text
structured object/surface ID
        ↓
semantic material class + broad colour cue
        ↓
material catalogue entry
        ↓
confidence/rationale assignment
        ↓
deterministic procedural browser pattern
        ↓
material appearance rendered on each 3D face
```

The browser currently synthesizes repeatable patterns for paint, tile, wood, wood/marble-look, fabric, glass, and blinds. The patterns are intentionally subdued so they do not pretend to be exact captured textures.

## Command

```bash
python3 scripts/apply_materials.py data/runs/room_001/output_try2
```

## Result

The command completed locally and produced:

- `material_catalog.json`: 12 material classes;
- `material_assignments.json`: 24 target assignments across surfaces, features, and openings;
- updated `room_model.json` with a separate `materials` layer;
- updated `viewer.html` with procedural material rendering on the actual 3D faces;
- updated `reconstruction_metadata.json` with material experiment metadata.

Representative assignments include warm wood/marble-look for the TV panel, dark reflective glass for the TV, light wood for the bookshelf, warm engineered wood for the table, muted fabric for the bed, neutral fabric blinds, grey stone-look tile for the floor, and paint for walls/ceiling.

## Checks

- Python compilation passed for all room-model/material scripts.
- Viewer JavaScript syntax check passed.
- All 24 assignments resolve to an entry in the 12-item catalogue.
- Every surface, feature, and opening has a `material_id`.
- `geometry_unchanged` is explicitly `true`.
- The material-enabled viewer was opened locally in Chrome.

## Limitations

- No physical material samples or calibrated colour references are available.
- The patterns are procedural approximations, not captured textures or PBR materials.
- Material confidence is independent from geometry confidence.
- The false ceiling is painted as a ceiling-family material; its detailed cove lighting is not yet simulated.

## Decision

**proceed** to material refinement. The next useful slice is a selectable material catalogue in the viewer plus per-surface overrides, followed by optional image-derived colour sampling from the source photos.
