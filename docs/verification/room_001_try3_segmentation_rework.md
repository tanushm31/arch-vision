# Room 001 Try 3 — generalized segmentation rework

Pipeline position: Try 3, Step 2 of 10 — segmentation and exclusion evidence.

## Problem confirmed

The previous opening gallery displayed only records in the `door`, `window`, and `blinds` categories. The evidence generator itself had a filename-keyed `HINTS` table, so only a small subset of images could receive those opening records. Images without a hint were not successfully segmented; they simply had no opening evidence. The original-image pane also used the wrong relative path and appeared blank.

## Changes

- `scripts/write_segmentation_review.py` now enumerates every source image, loads the original from `../input/images/`, renders all recorded categories, and reports whether evidence exists for the selected image.
- `scripts/run_semantic_segmentation.py` adds a generalized checkpoint-backed evidence adapter. It has no room-specific image-name branches or fixed coordinates and emits proposed masks, confidence, provenance, and explicit `not_detected` states.
- `notebooks/semantic_segmentation_colab.ipynb` provides the GPU execution adapter. The Mac environment does not have the required PyTorch/Transformers/Pillow runtime, so inference is not falsely reported as complete locally.
- `AGENTS.md` now forbids room-specific hardcoding in production segmentation and reconstruction logic.

## Verification

- `python3 -m py_compile scripts/write_segmentation_review.py scripts/run_semantic_segmentation.py` passed.
- The review generator reports 18 source images and writes 18 overlay files.
- The active `data/runs/room_001/output_try3/room_model.json` was not regenerated or modified by this change; its SHA-256 before/after is `00f4128fb84cbf2b162999cc0cb04075cbea5c441dc84e47d01a4b0bdd470f01`.
- The browser review visibly loads original images and distinguishes “evidence records present” from “no evidence was generated.”

## Decision

`revise_before_geometry_lift`. Do not use the legacy hint evidence to repair room 001 or to claim generalized segmentation quality. Run the new checkpoint adapter in Colab, inspect all generated masks, then add multi-view association and opening-specific validation before touching `room_model.json`.
