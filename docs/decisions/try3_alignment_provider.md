# Try 3 alignment provider decision

Date: 2026-12-22

## Decision

Use MapAnything's `facebook/map-anything-apache` checkpoint as the first dense-alignment candidate for the photo-only Try 3 experiment. Run it in Colab or another CUDA worker through `scripts/run_mapanything.py` and `notebooks/mapanything_room_001_colab.ipynb`.

## Why

The local M4 environment does not have PyTorch, CUDA, MASt3R, or DUSt3R installed. The alignment step therefore belongs on the planned Colab GPU worker. MapAnything exposes image-only metric reconstruction, confidence maps, camera outputs, and a unified interface for related models. Its documentation identifies an Apache 2.0 model variant intended for commercial-friendly use.

MASt3R/DUSt3R remain research comparisons, not the default product-oriented dependency. The official MASt3R repository is licensed CC BY-NC-SA 4.0 and explicitly states non-commercial use, so it is not selected as the default for product-oriented experiments without a separate licensing decision.

## Output contract

The runner exports portable evidence under the alignment output directory:

- per-image point/depth-confidence arrays;
- structural masks applied to the exported evidence;
- camera translations/quaternions where provided;
- `aligned_points_structural_only.ply` for inspection only;
- `alignment_metadata.json` with model, runtime, coordinate limitations, and per-view counts.

The PLY is not the final room model. The next local step must fit connected wall/floor/ceiling planes and openings from these outputs.

## License caution

The Apache model variant does not remove the need to verify all dependencies, model terms, and training-data notices before any commercial deployment. This is a POC integration decision, not legal advice.
