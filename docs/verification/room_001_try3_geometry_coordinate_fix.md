# Room 001 Try 3 — Geometry coordinate-frame repair

## Trigger

The first Try 3 viewer was rejected after visual inspection. The screenshot showed detached walls, features outside the room, and a false-ceiling tray that appeared disconnected.

## Root cause

`fit_architectural_shell.py` passed already-normalized shell coordinates into `model_point()` and then subtracted the alignment bounds a second time. The shell was therefore translated away from the feature primitives, which were correctly using the normalized frame.

This was a coordinate-frame bug, not evidence that the source photographs contained those floating objects.

## Repair

`model_point()` now returns the normalized shell coordinates directly. The shell and feature stages were regenerated, followed by the neutral viewer, visual twin, future-design viewer, and export bundle.

## Verification

- Floor, ceiling, and four wall faces share the normalized bounds `x=[-2.84317, 2.84317]`, `y=[0, 5.80015]`, `z=[0, 2.33042]`.
- All nine feature primitives are contained within those bounds.
- The false-ceiling tray is inside the shell at center `[-0.066, 2.70197, 2.29042]` with size `[4.44367, 4.46438, 0.08]`.
- The regenerated browser viewer loads with six shell faces, nine features, and four optional openings.
- Dependent design and export artifacts were regenerated so no stale shifted coordinates remain.

## Decision

The earlier viewer is rejected. The corrected coordinate-frame viewer is the active geometry output. Reprojection remains `review_required` because the source alignment has coarse wall agreement; that is a separate accuracy limitation from the repaired rendering bug.
