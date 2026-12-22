# Try 3 — opening evidence and prime-view root cause

## Finding

The active `data/runs/room_001/output_try3/feature_evidence.json` was not produced by the generalized segmentation adapter. Its engine is `try2_feature_evidence_opencv_plus_explicit_hints`, which means the active bundle still comes from the legacy `scripts/segment_room_features.py` path.

That legacy path contains a filename-keyed `HINTS` table. Only `image_001.jpg`, `image_009.jpg`, `image_014.jpg`, and `image_018.jpg` receive hand-authored feature regions. The other source images receive only coarse wall/floor/ceiling regions and OpenCV `dark_rect_candidate` proposals.

The observed evidence confirms this:

- `image_001.jpg`: door, window, blinds, false ceiling, and furniture hints;
- `image_009.jpg`: window and false-ceiling hints;
- `image_014.jpg`: false ceiling and TV-wall hints, but no window or door region;
- `image_018.jpg`: false ceiling and TV-wall hints;
- `image_013.jpg`, `image_015.jpg`, and `image_017.jpg`: no door or TV-panel semantic regions;
- most remaining images: no opening or renovation-feature regions.

Therefore the earlier review request was correct: image 14 could not become a window candidate because the active segmentation output never proposed a window there. Images 13 and 15 could not contribute door geometry, and image 17 could not contribute TV-panel geometry.

## Why `window_005` appears to be the prime evidence

There is currently no prime-view selection algorithm. `scripts/associate_instances.py` only:

1. consumes the observations that already exist;
2. compares same-category observations using aligned 3D overlap, centroid distance, extent similarity, and appearance;
3. merges pairs above the match threshold;
4. emits track IDs in input/group order.

`window_005` is simply the first window track generated from the current JSON order. It is not a model judgment that image 1 is the best view. `window_019` is a separate one-observation window track from image 9. Image 14 is absent from the window candidates entirely.

## Why only a few images had masks

The segmentation review was faithfully showing sparse evidence, not hiding masks. The active generator emitted meaningful feature masks only where its `HINTS` table had entries. The generalized checkpoint adapter exists in `scripts/run_semantic_segmentation.py`, but its output has not replaced the active `feature_evidence.json` for this run.

The dark rectangles visible on many other images are generic OpenCV proposals. They are not accepted door, window, TV-panel, or furniture masks and must not be promoted into geometry.

## Corrective pipeline

1. Keep the legacy output as a diagnostic failure artifact only.
2. Run the generalized segmentation adapter across every image in Colab and store its output separately, without modifying `room_model.json`.
3. Review every generated mask, including images 13, 14, 15, and 17, before association.
4. Add a generalized view-quality score based on visible area, boundary completeness, occlusion, frontality, segmentation confidence, and cross-view reprojection—not image filenames.
5. Associate instances across views only after masks exist across the image set.
6. Choose a prime evidence view per instance from the quality score, while retaining side/depth/material observations as supporting evidence.

No image-specific coordinate or filename rule should be added to repair this room. If the generalized segmentation model misses a door or window, that is a model/backend limitation to solve with a promptable segmentation pass or review annotation contract, not a new `image_013.jpg` special case.
