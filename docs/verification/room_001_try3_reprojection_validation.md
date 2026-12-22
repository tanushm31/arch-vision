# Room 001 Try 3 — Photo reprojection validation

Date: 2026-12-22  
Step: Try 3, Step 5 of 10  
Decision: `proceed_with_review_required`

## Command

```bash
python3 scripts/validate_shell_reprojection.py \
  data/runs/room_001/output_try3/alignment \
  data/runs/room_001/output_try3/room_model.json \
  data/runs/room_001/output_try3/shell_fit_metadata.json \
  data/runs/room_001/output_try3/feature_evidence.json \
  data/runs/room_001/input/images \
  data/runs/room_001/output_try3
```

## Result

The script generated 18 overlays under
`data/runs/room_001/output_try3/reprojection_overlays/` and a summary at
`reprojection_validation.json`.

- Mean shell-supported pixel fraction: `0.3462`.
- Mean coarse floor agreement: `0.7893`.
- Mean coarse ceiling agreement: `0.8778`.
- Mean coarse wall agreement: `0.4924`.

The overlays show the ceiling and floor bands tracking the source photos and
the wall colors generally occupying the visible wall regions. Wall agreement
is weaker because the evidence polygons are coarse and the four wall labels are
derived from an oriented bounding frame, not surveyed wall correspondences.

## Decision and limitations

Proceed to feature fitting, but retain review-required confidence for wall
assignments and opening placement. This validation is a pixel-to-3D shell
consistency check using MapAnything point maps; it is not a claim of exact
camera reprojection or metric accuracy. Step 6 must keep movable furniture
separate from the architectural shell and preserve these uncertainties.
