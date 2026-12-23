# Try 5 · Phase A verification

## Intake and calibration

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try5_replay.py`. Four synthetic tests passed including renamed inputs, added and replaced files, wrong model or camera order, changed raw input and mask exclusion.

The first new workspace is `data/runs/try5-phase-a/output_try4/`. The allowlist accepts the frozen manifest, transport image members, camera records and points/confidence arrays. Checked the new archive members and all 18 staged array key sets directly. The source archive and arrays also contain historical masks, which are excluded from the staged copies. Staged hashes therefore differ from the old files. No source-room reconstruction folder is supplied to the geometry commands. The model identifier and metadata version are checked and the exact recording is pinned on intake. The historical recording cannot attest to settings its producer did not save.

The original photo hashes matched. All 18 passed pixel integrity with 3,425,993 usable depth samples. Pose correction grew the connected set from six to 16 views with 30 supported pairs. Proceed to the learned models with these new transforms.
