# Try 5 · Phase A verification

## Intake and calibration

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try5_replay.py`. Four synthetic tests passed including renamed inputs, added and replaced files, wrong model or camera order, changed raw input and mask exclusion.

The first new workspace is `data/runs/try5-phase-a/output_try4/`. The allowlist accepts the frozen manifest, transport image members, camera records and points/confidence arrays. Checked the new archive members and all 18 staged array key sets directly. The source archive and arrays also contain historical masks, which are excluded from the staged copies. Staged hashes therefore differ from the old files. No source-room reconstruction folder is supplied to the geometry commands. The model identifier and metadata version are checked and the exact recording is pinned on intake. The historical recording cannot attest to settings its producer did not save.

The original photo hashes matched. All 18 passed pixel integrity with 3,425,993 usable depth samples. Pose correction grew the connected set from six to 16 views with 30 supported pairs. Proceed to the learned models with these new transforms.

## Local job and restart

The following command started the clean test. Use a fresh ID for another clean run. Add `--resume` to recheck or continue an existing run with its original arguments.

```bash
.venv-try4/bin/python scripts/reconstruct.py \
  --input data/runs/room_001/input/images \
  --replay data/runs/room_001/output_try3 \
  --geometry-python /opt/homebrew/bin/python3 \
  --run-id try5-phase-a
```

The 21 stages ran in 412.099 seconds with zero reused stages. The working environment already had the pinned model weights and both Python environments. The geometry interpreter reproduces the local OpenCV environment used for pixels, cameras, planes and segmentation review. The other scripts use the invoking interpreter. Semantic segmentation took 53.338 seconds, detection 161.979 and instance masking 48.827, all on CPU. The capture report requested review. The runner preserves that warning and uses the frozen preview policy for provisional openings. It never reads the reviewer's choices. The optional shared review launcher is disabled for isolated jobs.

During development the runner gained additional schema and provenance checks. Rechecked the existing job with these checks and `--resume`. All 21 checkpoints passed in 3.347 seconds. See `job/status.json` for the latest attempt and `job/attempts/` for previous status files and results. A step key chains the input identity, the preceding key and output hashes, interpreter, script dependencies, arguments and, where applicable, device and weights. Each step has a log in `job/logs/`. Invalid outputs and their dependents move to `job/retired/` before regeneration. Treat only a completed status and its matching `result.json` as the job output.

In a separate run with ID `try5-resume-check` and `--stop-after pixels`, sent SIGINT to the test process group during capture. The CLI returned 130 and recorded the interruption. Resuming reused intake, reran capture and verified pixels. Appending a newline to the test job's generated capture report invalidated both capture and pixels on the next resume. The original photos and recording were untouched.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p 'test_try5*.py'`. All nine checks passed. The synthetic fixture also tests stale output retirement, changed recording rejection, isolation, and separation of technical completion from quality.
