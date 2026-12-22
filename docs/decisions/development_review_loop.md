# Development review loop

## Product decision

Human review is a development and evaluation workflow, not a homeowner-facing product feature. Homeowners should eventually receive a result and a confidence/uncertainty explanation; they should not be required to debug segmentation, tracking, or geometry internals.

## Review checkpoints

The developer reviews the pipeline at multiple boundaries:

1. capture audit;
2. exclusion masks;
3. per-image semantic segmentation;
4. camera/depth alignment;
5. cross-image instance association;
6. view selection and 3D evidence fusion;
7. structured geometry;
8. reprojection;
9. geometry validation;
10. export.

Each checkpoint must produce a concrete artifact, a review question, and a machine-readable decision of `unreviewed`, `accept`, `revise`, or `block`. `scripts/write_development_review.py` creates the internal dashboard and `development_review_feedback.json` is the review output.

## What feedback is allowed to change

Feedback may identify generalized improvements such as:

- prompt vocabulary or detector configuration;
- mask cleanup and boundary rules;
- confidence calibration;
- multi-view association thresholds;
- view-quality scoring;
- robust fusion or reprojection thresholds;
- validator rules that apply to all rooms.

Feedback must not become a filename-specific polygon, fixed coordinate, room-specific dimension, or special-case branch. A proposed workaround must be tested against at least one other room or fixture before it is promoted to the generalized pipeline.

## Current use

The dashboard is intentionally allowed to show missing stages as `not_implemented`. This makes development gaps visible instead of presenting a partial pipeline as complete.
