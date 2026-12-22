# Room 001 Try 3 — Conceptual future-design render

## Step

Step 9 of 10: place one parametric renovation component on the structured room model.

## Result

`write_future_design_viewer.py` created:

- `data/runs/room_001/output_try3/design_spec.json`;
- `data/runs/room_001/output_try3/future_design.html`.

The design spec places one conceptual TV panel on `wall_south` at approximate relative-scale dimensions `[3.45, 0.12, 1.72]`. The browser render shows the six-face room shell, nine captured/evidence-backed features, and one additional conceptual feature.

## Verification

- Script compilation passed.
- The design spec has `status: conceptual_design_only`.
- The browser smoke test loaded the page and showed the conceptual-design label and `10 features`.
- `room_model.json` does not contain the added design feature; captured geometry remains unchanged.

## Decision

`proceed`. This proves the design branch can add editable geometry without silently rewriting reconstruction evidence.

## Limitations

- No Blender installation was available, so this is a WebGL geometry preview, not a photorealistic render.
- The material is intentionally unresolved; no user description was used as material evidence.
- Dimensions are relative-scale and not a construction or procurement specification.
