# Step 3/4 — One photo-to-geometry function

## Interface

Run from the project root with the prepared Try 5 environment and cached weights.

```bash
.venv-try4/bin/python - <<'PY'
from src.reconstruction import reconstruct_room

room = reconstruct_room("data/runs/room_001/input/images")
print(room.preview)
print(room.report["decision"])
print(room.geometry["audit"])
PY
```

Each call uses fresh alignment and a unique run directory. The input is a folder of working photos. The result holds the relative-scale diagnostic geometry, the validation report and an absolute path to the offline viewer. Existing provisional-opening, deferred-feature and template rules stay in effect. A completed job with a camera verdict of `revise` remains review-only.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try5_function.py`. Three initial synthetic checks passed for separate calls, fresh mode, retention of uncertainty, and refusal of replayed, promoted, colliding or incomplete results. Proceed to the development-room trial.

## Input and camera checks

The public function raises `InsufficientEvidence` when there are too few photos or the camera or plane report explicitly returns revise. Other worker errors raise `ReconstructionError` with the stage and job location. Testing a separate folder with two actual working photos stopped before any model stages or output geometry. The three-view minimum follows the existing camera gate.

Ran `.venv-try4/bin/python -W error -m unittest discover -s tests -p 'test_try5*.py'`. All 19 tests passed. The photo-to-room job had already started when the error path was added. That run exercises the unchanged success path.

The new run used just the Try 4 Python environment, including calibration. The earlier fresh run used a second interpreter for calibration. Matrix arithmetic in the new run emitted warnings. Compared the camera outputs after the camera stage. Across all 18 cameras the largest absolute differences were 4.33 × 10⁻¹² in intrinsic matrix entries, below 2 × 10⁻¹⁴ in rotation entries and below 7 × 10⁻¹⁴ in center coordinates. Both runs supported 29 pairs and connected 16 cameras. The comparison did not supply any inference data.

## Optional features and verification

The synthetic shell fixture defers a shelf with too few votes and a window without a shared outline. Only floor and wall nodes remain. The tray stays labeled as a default study. In a separate synthetic viewer check under job/checks, headless Chrome displayed the review-required status, no shelf variant and no assumed cabinet. No synthetic evidence entered the room job. The viewer takes each variant’s verdict, provisional records and metrics from its outputs. Geometry fitting and camera thresholds are unchanged.

All 20 Try 5 tests passed with warnings treated as errors. The read-only verifier now selects the recorded or fresh workflow from the manifest. Its previous replay comparison passed for all 21 checkpoints, eight structured records and the camera comparison image.
