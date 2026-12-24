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
