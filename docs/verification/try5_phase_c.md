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
