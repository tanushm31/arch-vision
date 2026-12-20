# room_001 Try 2 — feature segmentation evidence

Date: 2026-12-20

## Goal

Create an inspectable per-photo evidence layer for architectural regions and major room elements before applying materials.

## Command

```bash
python3 scripts/segment_room_features.py data/runs/room_001/input data/runs/room_001/output_try2
```

## Result

The command completed locally in 6.978 seconds for all 18 photographs and wrote:

- `feature_evidence.json`: 110 versioned regions with category, instance ID, normalized polygon, boundary segments, confidence, and source image;
- `feature_overlays/`: one inspectable overlay per source image;
- `segmentation_metadata.json`: category and runtime summary;
- an updated `room_model.json` link to the evidence layer.

Detected/evidenced categories include walls, floor, ceiling, false ceiling, TV panel, television, media console, bookshelf, bed, table, chair, window, blinds, door, and storage-cabinet candidates.

## Human inspection

The frontal TV-wall overlay clearly identifies the TV panel, television, media console, table, and chair regions. The side-room overlay identifies the bookshelf, bed, door, window, blinds, false-ceiling region, and an intentionally low-confidence storage/door candidate.

## Limitations

This is an evidence-first semi-automatic pass using structural regions, OpenCV dark-rectangle proposals, and explicit photo-specific hints. It is not yet a learned semantic segmentation model and some coarse regions overlap. Low-confidence candidates must not be converted into fixed geometry without review.

## Decision

**proceed** to improve feature-to-3D association and explicit false-ceiling/furniture primitives. Materials remain deferred until the segmentation layer is accepted and linked to model elements.
