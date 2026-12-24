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

## Comparison and decision

The main Python was 3.12.13 with OpenCV 5.1.0, NumPy 2.2.6, PyTorch 2.8.0 and Transformers 4.57.3. The geometry Python was 3.14.7 with OpenCV 5.0.0 and NumPy 2.5.3. This test used a clean job directory in the existing installation.

```bash
shasum -a 256 -c docs/verification/try4_geometry_freeze.sha256
.venv-try4/bin/python -W error scripts/verify_try5.py \
  data/runs/try5-phase-a/output_try4 \
  data/runs/room_001/output_try4/frozen/step_9_3_3ad75f1
.venv-try4/bin/python -m unittest discover -s tests
```

All 20 reference hashes passed. The read-only comparison checks the completed job, registered files, source digests and camera identities before comparing with the reference. All eight structured files matched after excluding only the values of the top-level source digests. Source filenames also matched. The combined photo comparison sheet was byte-identical. Chrome rendered the offline cutaway and photo comparison together. The screenshot is `phase_a_preview.png` in the new output folder.

The new associations produced 16 tracks from 95 observations and left 40 singletons. Four supported and four provisional records entered the preview. One deferred record stayed out. The combined model has 48 solids, four clear openings and zero collisions across 1,128 pairs after the frozen display adjustment to shelf height. The ceiling remains an illustrative default.

Both shelf-depth variants scored 16 cameras and excluded two unsupported views. Both returned **revise**. The rejected boundaries include a doorway, the continuous window, one floor seam, three wall junctions and the panel surround. Keep the review-only model at relative scale. Unchanged output shows that orchestration preserved the engine's behavior, including its failures.

All 10 focused tests passed with warnings treated as errors, including a regression test for differences in geometry or source names. All 111 tests passed in the full suite with existing numerical warnings in the synthetic camera tests.

**Decision — proceed to planning fresh alignment.** Phase A passed the local integration test. The replay still needs the original alignment for the exact working photos. New households, a fresh GPU run, optional-feature handling and export readiness remain unverified.
