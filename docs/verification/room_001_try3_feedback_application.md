# Room 001 Try 3 — Applied human review

## Source

`/Users/axstormx/Downloads/room_001_feedback.txt`, exported from the debug viewer.

## Conservative application

The feedback application uses stable object IDs. It does not convert prose into new geometry. It applies the review in three ways:

1. Wrong active opening candidates are removed from `room_model.json` and preserved under `rejected_opening_candidates` with their review comments.
2. Wrong surfaces/features receive `human_review` metadata and remain flagged for a dedicated correction pass.
3. Feature evaluation entries become `review_required_human_feedback` when their stable ID was marked wrong.

The note that the room has three doors is retained as reference-only review prose and is not used to add three guessed doors.

## Result

- Active openings: `0`.
- Rejected candidates: `door_1`, `window_2`, `window_3`, `blinds_4`.
- Wrong feature review flags: false ceiling tray, bookshelf, television, and TV panel.
- Output: `data/runs/room_001/output_try3/room_feedback.json`.

The browser viewer now shows the rejection state, preloads the comments, and renders no opening boxes. The process is idempotent: rerunning the same feedback does not lose rejected candidates.

## Decision

`proceed_to_feature_correction`. Opening detection is closed as a failed evidence promotion. The next geometry pass should correct the false-ceiling layering, bookshelf placement, TV visibility, and two-layer TV-panel structure from source evidence rather than from guessed openings.
