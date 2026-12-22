# Room 001 Try 3 — Architectural shell fit

Date: 2026-12-22  
Step: Try 3, Step 4 of 10  
Decision: `proceed_to_reprojection_validation`

## Input

```bash
python3 scripts/fit_architectural_shell.py \
  data/runs/room_001/output_try3/alignment \
  data/runs/room_001/output_try3/feature_evidence.json \
  data/runs/room_001/output_try3
```

The input is the successful MapAnything alignment bundle from Step 3 plus the
human-inspectable evidence polygons and strict structural masks.

## Output

- `data/runs/room_001/output_try3/room_model.json`
- `data/runs/room_001/output_try3/shell_fit_metadata.json`
- `data/runs/room_001/output_try3/shell_fit_preview.png`

The fitted relative dimensions are approximately width `5.686`, depth `5.800`,
and height `2.330` model units. The model contains six connected shell faces,
four lifted opening candidates, and one bounded false-ceiling tray primitive.

## Verification

- The shell has positive dimensions and six surfaces: floor, ceiling, and four
  wall planes.
- Floor and ceiling plane supports were fitted from the aligned point maps and
  each surface has an explicit confidence value.
- All false-ceiling tray coordinates are clamped inside the shell and below the
  ceiling plane; the tray is not treated as a hidden ceiling.
- Four openings are retained as `approximate_lifted_evidence`; they are not
  silently promoted to measured door/window dimensions.
- The preview is visually coherent as a closed room shell, but it is not yet a
  photo-alignment acceptance result. Floor residual is relatively weak, so Step
  5 must test the fit in the source-image pixel evidence before proceeding.

## Known limitations

The wall faces are robust-bound planes rather than independently optimized wall
planes. The evidence polygons are coarse, and no measured room dimension was
provided. Hidden surfaces remain unknown. Reprojection validation is required
before interior features are lifted into this coordinate frame.
