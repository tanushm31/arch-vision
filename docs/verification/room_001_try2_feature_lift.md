# room_001 Try 2 — segmentation to 3D feature lift

Date: 2026-12-20

## Goal

Convert the inspected segmentation evidence into explicit, inspectable 3D primitives and report a confidence score for each association.

## Command

```bash
python3 scripts/build_room_model.py data/runs/room_001/input data/runs/room_001/output_try2
python3 scripts/segment_room_features.py data/runs/room_001/input data/runs/room_001/output_try2
python3 scripts/lift_features_to_3d.py data/runs/room_001/output_try2
```

## Result

The local run completed successfully for all 18 photographs. The generated room model has 9 explicit feature primitives in addition to the room shell and openings:

- false-ceiling tray;
- TV panel, television, and media console;
- bookshelf;
- bed;
- table;
- chair group;
- window blinds.

The viewer was regenerated and opened locally in Chrome at `data/runs/room_001/output_try2/viewer.html`.

## Viewer correction

The first viewer implementation projected only one face from each feature box, which made geometry appear like flat masks. It has been corrected to render all six faces of every box with depth sorting and side shading. The false ceiling is therefore visible as a solid tray with thickness, and furniture/built-ins are visible as solid volumetric primitives. The viewer JavaScript syntax check passed after regeneration.

## Evaluation

`feature_model_evaluation.json` contains 14 evidence items:

- 11 modeled and backed by a feature/opening ID;
- 1 review-required storage-cabinet candidate;
- 1 rejected generic dark-rectangle candidate;
- 3 shell-evidence categories (wall, floor, ceiling), which are already represented by the room shell rather than separate object primitives.

Highest-confidence modeled associations:

| Evidence | Accuracy proxy | Interpretation |
|---|---:|---|
| false ceiling | 0.845 | strong repeated evidence and explicit tray primitive |
| television | 0.822 | repeated, high-contrast rectangular object |
| TV panel | 0.819 | repeated wall-attached boundary |
| media console | 0.781 | visible front-wall feature |
| window | 0.758 | repeated opening evidence |
| bookshelf | 0.745 | repeated side-wall evidence |

Lower-confidence items are the bed (0.611), table (0.579), chair group (0.531), and blinds (0.656). These are modeled as approximate boxes/slatted planes and should be refined with additional views or manual dimensions before design placement depends on them. The storage-cabinet candidate scored 0.404 and is deliberately not modeled.

## Meaning of the score

The score is an evidence-backed accuracy proxy, not a measured geometric error. It combines segmentation confidence, number of supporting views, primitive-fit confidence, and an occlusion penalty. No ground-truth measurements were supplied, so this run cannot claim centimeter accuracy or true IoU/pose accuracy.

## Checks

- Python compilation passed for the three room-model scripts.
- All generated JSON files parsed successfully.
- Every item marked `modeled` references an existing feature or opening ID.
- `viewer.html` and `room_model_preview.png` were regenerated.
- The browser viewer opened from the local output bundle without a running Python or Colab process.

## Decision

**proceed** to material approximation only after this feature-lift slice is accepted. Keep the storage-cabinet candidate in review and do not let the confidence proxy be presented as surveyed accuracy.
