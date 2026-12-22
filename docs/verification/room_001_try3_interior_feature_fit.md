# Room 001 Try 3 — Interior feature fit

Date: 2026-12-22  
Step: Try 3, Step 6 of 10  
Decision: `proceed_to_neutral_browser_geometry`

## Command

```bash
python3 scripts/fit_interior_features.py \
  data/runs/room_001/output_try3 \
  data/runs/room_001/output_try3/alignment \
  data/runs/room_001/output_try3/feature_evidence.json \
  --prior-model data/runs/room_001/output_try2/room_model.json
```

## Result

The room model now contains separate primitives for the false-ceiling tray,
TV panel, television, media console, bookshelf, bed, table, chair group, and
window blinds. Eight categories are modeled and two ambiguous categories remain
review-required: `dark_rect_candidate` and `storage_cabinet_candidate`.

Movable categories (`bed`, `table`, and `chair`) are marked `movable: true` and
are kept in `features`; they are not merged into any architectural surface.
Attached categories are assigned to wall IDs. The TV wall, media console, and
TV use the South/TV-wall convention; bookshelf uses West; blinds use East.

## Correction applied

The first raw lift from coarse masks produced implausibly large primitives. The
pipeline now preserves the raw lifted bounding box as evidence but uses the
earlier evidence-backed Try 2 primitive as a bounded geometry prior, scaled into
the new Step 4 shell. This is explicitly recorded as `geometry_prior:
scaled_try2_feature`; it is not treated as measured ground truth.

## Verification

- `room_model.json` remains schema-readable and retains the six shell faces.
- All eight modeled categories link to source image evidence.
- All attached features have an `attached_wall` value and are clamped inside
  the fitted shell.
- Movable objects remain separate from the shell.
- Ambiguous dark/storage evidence is not promoted to geometry.
- The feature preview is generated, but the neutral WebGL viewer is the next
  acceptance gate because the static preview is only a quick sanity view.
