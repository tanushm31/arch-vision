# Room 001 Try 3 — Exclusion and structural masks

Date: 2026-12-22  
Step: Try 3, Step 2 — exclusion and structural evidence masks  
Decision: `proceed_with_review_required`

## Expected input

- `data/runs/room_001/input/images/`
- `data/runs/room_001/input/manifest.json`
- `data/runs/room_001/output_try3/capture_report.json`
- feature evidence generated from the same frozen images

## Commands

```bash
python3 scripts/segment_room_features.py \
  data/runs/room_001/input data/runs/room_001/output_try3
python3 scripts/build_exclusion_masks.py \
  data/runs/room_001/input data/runs/room_001/output_try3
```

## Outputs

- `data/runs/room_001/output_try3/registration_masks/`
- `data/runs/room_001/output_try3/structural_masks/`
- `data/runs/room_001/output_try3/exclusion_overlays/`
- `data/runs/room_001/output_try3/exclusion_evidence.json`
- `data/runs/room_001/output_try3/feature_evidence.json`

## Deterministic result

- 18/18 images processed.
- 110 evidence regions recorded.
- 9 detected movable evidence regions excluded from structural fitting and registration masks: bed, table, chair, TV, media console, and blinds.
- 37 ambiguous dark-rectangle or storage-candidate regions remain `review_required`.
- Original photographs were not modified.

## Mask semantics

- Registration masks use `255` for pixels usable by camera alignment and `0` for deliberately suppressed pixels.
- Structural masks use `255` for pixels allowed in architectural fitting and `0` for movable-object regions excluded from the room shell.
- Movable objects remain available as separate feature evidence; they are not erased from the visual record.

## Human inspection

The inspected overlays preserve doors, windows, bookshelves, TV-wall panels, and other attached evidence. Bed, table, chair, TV, media-console, and blind evidence is marked for exclusion from architectural fitting and registration. Ambiguous dark regions are shown in yellow and are not automatically removed because some overlap door/opening evidence.

## Limitations

This is an evidence-driven deterministic pass, not a learned general-purpose clutter detector. It did not automatically detect clothing, people, pets, or loose clutter in this run. Those categories must remain explicit future inputs or be corrected interactively rather than being hallucinated from color or shape.

## Decision

Proceed to dense MASt3R/DUSt3R alignment using the frozen images. Use the registration masks conservatively and apply structural masks during wall/floor/ceiling fitting. Carry the review-required regions forward as uncertainty; do not let them become structural geometry without evidence.
