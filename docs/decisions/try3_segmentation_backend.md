# Try 3 segmentation backend decision

## Decision

Replace the room-specific OpenCV-plus-hints pass with a generalized semantic-segmentation adapter. The adapter is implemented in `scripts/run_semantic_segmentation.py` and accepts any image folder without branching on filenames, room dimensions, or known feature coordinates.

The initial checkpoint candidate is `Intel/dpt-large-ade`, an ADE20K semantic-segmentation model exposed through Transformers. It is an evaluation baseline for the POC, not a claim that ADE20K is sufficient for renovation-specific geometry. Its model card identifies an Apache-2.0 licence; checkpoint and dataset terms still need to be recorded before product-oriented use. See the [Intel model card](https://huggingface.co/Intel/dpt-large-ade) and [Transformers segmentation documentation](https://huggingface.co/docs/transformers/tasks/semantic_segmentation).

## Why this replaces the current pass

The previous `scripts/segment_room_features.py` used a `HINTS` table keyed by image filename. That made the evidence sparse by construction and allowed a single coarse polygon to become an opening candidate. It is retained only as a legacy diagnostic baseline and must not be extended.

The new runner:

- processes every image in the input folder;
- maps model labels into a stable room-feature vocabulary without image-specific rules;
- exports polygon evidence, confidence, source image, model provenance, and proposed status;
- records `not_detected` per image instead of fabricating a mask;
- keeps evidence separate from geometry fitting and human acceptance.

## Known limitation

Semantic segmentation gives class regions, not reliable instance identity or architectural topology. It may identify a window or door but cannot by itself decide whether two visible regions are the same opening, whether a door is open, or which wall plane owns it. Those decisions belong to the later multi-view association and opening-validation stages.

False ceilings, TV-panel layers, blinds, and other renovation-specific categories may not exist in the ADE20K label set. They must be added through a separately licensed promptable/instance segmentation backend or human-reviewed annotations, never through image-name special cases.

## Verification state

Local verification passes syntax and CLI checks. The Mac environment does not contain PyTorch, Transformers, or Pillow, so inference is intentionally deferred to the Colab GPU adapter. The active `room_model.json` is unchanged by this decision.
