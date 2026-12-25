# ArchVision handoff for Astra

**Step 3/4 · unattended reconstruction.** Read [AGENTS.md](../AGENTS.md) first for active constraints and the findings log. Then read [README.md](../README.md) for setup, the workflow diagram and the 22 stages. Check `git status -sb` and `git log -5 --oneline` before doing any work. This document and current job artifacts should suffice without previous chats. When resuming, check the latest checkpoint at the bottom of this file.

## What we are building

A homeowner gives us overlapping phone photographs of one room. A single function should return a rotatable cutaway, a floor plan, editable relative geometry and an honest photo-alignment verdict without operator tuning. The eventual goal includes varied Indian homes. One development room cannot establish generalization. Prioritize a small working black box over extra features or fitting this example more tightly.

- `scripts/room_ui.py` handles local uploads. `src/reconstruction.py::reconstruct_room` creates a fresh CPU job for working photos. `scripts/reconstruct.py --fresh --device cuda` is the same pipeline with GPU selection. Each stage has a log and a checkpoint. Replays are for regression checks only.
- Joint MapAnything alignment estimates depth and cameras. Independent matches test calibration. UPerNet, Grounding DINO and SAM 2.1 provide labels and boundaries. Plane support, visibility, repeated views and physical constraints resolve ambiguous features. The builder constructs supported and explicitly provisional assemblies. Camera projections test them against the originals.
- User feedback is evaluation only. A TV can resemble a window, a wardrobe can resemble doors, and an open doorway can have a weak leaf mask. Check frame evidence and depth through the opening. Treat shelves as supported assemblies. The development window appears continuous behind separate blinds. Storage remains uncertain. The rounded ceiling tray is illustrative. Never encode these observations, counts, wall IDs, photo names or old placements as priors.
- Keep appearance separate. Units are relative and the current builder requires a rectangular envelope. Completion and accuracy are independent. Do not promote rejected geometry, open Step 10, modify the Try 4 freeze or rewrite the original Try 5 runs. Hold new homes for Step 4/4 after this experiment.

## Current assignment and restart procedure

The user wants a reproducible Colab GPU notebook that takes only photos, executes all stages, renders the model and exports portable results. Measure speed and geometry against the same 18 working JPEGs on the M4. Preserve model revisions, resolution, batch size, precision, thresholds and validation rules. CPU postprocessing and Colab hardware vary. Do not promise a speedup. Separate setup, transfer and compute time.

1. From the project root use `.venv-try4/bin/python scripts/verify_try5.py data/runs/try5-4a13a75d9587/output_try4`. This is the verified local UI run. Its runner measured **627.014 s**. The user's 14–15 minute observation was wall time. A different initial Phase C run took 619.443 s. Never mix the baselines.
2. The private upload ZIP is `data/runs/try5-colab-input/output_try4/room1-photos.zip`. Rebuild if absent using only sorted JPEGs in `data/runs/room_001/input/images/`. Compare ordered SHA-256 values against the baseline `job/manifest.json` photos values. No old cameras, masks, models, geometry or human review in the upload. Never commit photos, downloaded jobs, notebooks with outputs or model weights.
3. Use a fresh GPU runtime and a clean notebook. Verify accelerator, code revision, model downloads and precision. If interrupted, inspect the existing runtime and stage logs before starting another expensive run. Record actual errors. Do not silently fall back to CPU, change precision or reduce the image set. No paid resources without authorization.
4. Download the complete result, including the input manifest, timings, logs, camera diagnostics, integrated model and offline viewer. Check all 22 stages locally, ordered hashes and zero reused stages. Compare relative spans, attachments, camera support, clearance, matched outlines and rejections. Inspect both viewers. Numerical agreement alone cannot validate the room. Keep the verdict separate from timing. Disconnect the runtime after the download is safe.
5. Log results and outstanding risks in AGENTS.md and docs/verification. Commit small changes locally. Start updates with **Step 3/4**. Ask before a new public release. Preserve the blind evaluation split described in [the generalization plan](decisions/try4_generalization.md).

## Latest checkpoint

- Starting commit `81bf184`. Verified the Mac job with all 22 stages, 16 connected cameras, two excluded and verdict **revise**. Rebuilt and matched all 18 upload hashes. The original Colab notebooks are partial experiments. A full GPU result is pending.
- [Full notebook](../notebooks/archvision_colab.ipynb) and [benchmark instructions](verification/try5_colab.md) are now available. The notebook pins the public Mac revision and applies one guarded precision change in its own temporary checkout. No new GitHub push needed. Compare verified jobs with scripts/compare_try5.py after inference.
- Browser preference is **Google Chrome** for Colab. The private notebook is named archvision_colab.ipynb. Check Chrome before restarting it. Tesla T4 allocation and checkout of 81bf184 succeeded. Local commits 11eab36 and cf9e4ff hold the handoff and notebook. Source images and live account URLs stay out of Git.
