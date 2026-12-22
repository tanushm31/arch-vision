# Room 001 Try 3 — Capture audit

Date: 2026-12-22  
Step: Try 3, Step 1 — audit and freeze the existing photo bundle  
Decision: `proceed_with_limitations`

## Expected input

- `data/runs/room_001/input/images/` — 18 frozen JPEG working images.
- `data/runs/room_001/input/manifest.json` — input manifest with image hashes.

## Command

```bash
python3 scripts/audit_capture.py \
  data/runs/room_001/input \
  data/runs/room_001/output_try3
```

## Outputs

- `data/runs/room_001/output_try3/capture_report.json`
- `data/runs/room_001/output_try3/frozen_manifest.json`
- `data/runs/room_001/output_try3/coverage_graph.png`
- `data/runs/room_001/output_try3/coverage_overlays/image_*.jpg`

## Deterministic result

- 18/18 images decoded successfully.
- All manifest filenames matched the image directory.
- No image crossed the deterministic blur or exposure review thresholds.
- No near-duplicate image pair was detected by the average-hash check.
- ORB geometric-overlap graph: 27 edges.
- Connected components: `[11, 4, 1, 1, 1]`.
- Report status: `review_required` because the low-level overlap graph is fragmented.

## Interpretation

The input bundle is usable for the next experiment, but the current deterministic feature graph does not establish one reliable camera graph. This is not treated as a geometry result and is not evidence that the room lacks visual coverage. Low-texture walls, repeated architectural patterns, and wide viewpoint changes can break ORB matching.

## Decision

Proceed to MASt3R/DUSt3R dense image alignment in Colab. The alignment step must report whether it reduces the disconnected-view problem. If it cannot establish a usable common frame, stop the automatic geometry path and retain the current approximate structured model as the fallback.
