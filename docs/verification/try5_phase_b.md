# Step 2/4 — Fresh alignment

## Photo intake

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try5_fresh.py`. Two synthetic tests passed before model integration. Only working photos enter inference. Content hashes pin the copies. Internal IDs keep arbitrary original names out of the model. Each transport image is encoded once for inference and independent camera checks using the previous 1600-pixel long-side cap and JPEG quality 86. Keep the originals intact. Proceed to test the model.

## Worker and handoff

The fresh CLI takes a folder of working JPEG, PNG or WebP photos. HEIC/HEIF requires prior conversion. Run `sh scripts/setup_try5_alignment.sh` once on the existing Try 4 environment with uv. The model and encoder code are pinned and kept outside Git. See [the provider decision](../decisions/try5_alignment.md).

```bash
.venv-try4/bin/python scripts/reconstruct.py --fresh \
  --input data/runs/room_001/input/images \
  --run-id try5-fresh --geometry-python /opt/homebrew/bin/python3 \
  --stop-after capture
```

Intake and capture took 0.158 and 4.334 seconds. All 18 files were read. The audit reported five overlap groups and requested review. Preserve the warning while testing alignment. The output folder is `data/runs/try5-fresh/output_try4/`. The fresh worker writes `alignment/` with images.zip, camera metadata and per-view arrays. Only temporary links expose the paths expected by the frozen readers. No stored alignment is used. Camera checks retain the frozen independent fit from 3D rays, followed by held-out feature checks. Preserve the model intrinsics and validity in the new bundle.

All 14 Try 5 tests passed with warnings treated as errors. This includes a synthetic alignment fixture, mask and provenance checks, and CLI intake without access to the replay inspector. The checkpoint header and shared tensor aliases matched all 812 expected parameter names and shapes. Real inference still needs verification.

## Fresh local run and decision

To run intake through camera validation in one command, use the [README](../../README.md). To reproduce the continuation of this test from capture, use the same arguments with `--resume` and change the stop point.

```bash
.venv-try4/bin/python scripts/reconstruct.py --fresh \
  --input data/runs/room_001/input/images --run-id try5-fresh \
  --geometry-python /opt/homebrew/bin/python3 --resume --stop-after cameras
```

The only reused stages were this job's photo intake and capture audit. No recorded alignment, masks, review decisions or prior room geometry were supplied. Inference ran on the local M4 CPU with PyTorch 2.8.0 and MapAnything 1.1.4. The CUDA notebook was unnecessary for this test. Neither GPU execution nor a new household was tested. The model file's SHA-256 matched the pinned checkpoint. Offline setup verification with `UV_OFFLINE=1 sh scripts/setup_try5_alignment.sh` passed against the local cache.

| Check | Observed |
|---|---|
| Alignment, including worker startup and verification | 175.325 s |
| Pixel checks and calibration | 6.023 s and 25.346 s |
| Sum of five stage times through cameras | 211.186 s, excluding installation and time paused |
| Original photos and new dense maps | 18 of each, maps at 392 × 518 |
| Valid / excluded depth samples | 3,425,876 / 229,132 |
| Largest connected group | 6 initially, 16 after refinement |
| Held-out correspondences | 1,621 matches across 32 tested pairs |
| Median of pairwise median symmetric errors | 16.21 before and 1.89 after refinement in depth-map pixels |
| Supported pairs after refinement | 29 of 32 |
| Unsupported views | Input positions 6 and 12 |

All original-to-map transforms and valid sample counts agreed with the pixel handoff. The maximum absolute relative difference between the model focal lengths and the independent ray fits was 0.052%. The two wide crops showed stronger edge agreement than stretching. Read `alignment/alignment_metadata.json`, `pixel_review.html` and `correspondence_review.html` for evidence. The earlier replay had 30 supported pairs and the same number of connected cameras. This comparison is for evaluation only.

Resuming with `--stop-after planes` reused all five checkpoints and ran the frozen plane stage in 1.129 seconds. Inspected `plane_density.png` and the plane checks. The long edges are visible with competing offsets, especially along the lower edge. No corners or final walls are accepted by this diagnostic. The job is intentionally paused at planes.

All 115 tests passed with existing synthetic camera warnings. All 14 Try 5 checks passed with warnings treated as errors. The 20 frozen reference checksums passed and the earlier replay still passes `scripts/verify_try5.py`.

**Decision — Step 2/4 passed on the development room.** Next, expose the photo-to-geometry function and check its downstream behavior with this new alignment. Keep incomplete coverage and camera exclusions visible. Leave the geometry frozen. A successful camera check alone cannot establish architectural accuracy.
