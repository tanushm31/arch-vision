# From a photo folder to an unattended preview

## Target

A person selects photographs of one room, clicks **Build room**, and gets an approximate 3D preview with limitations or a useful explanation of why reconstruction failed. No per-room code changes, prompts, feature approvals or file transfers. Keep the Step 9.3 geometry algorithms frozen for the first automation experiment. Human evaluation stays separate. Step 10 acceptance and claims about other homes remain open.

## What exists today

| Part | Evidence in this checkout | Gap for a new room |
|---|---|---|
| Intake | `scripts/prepare_room.py` and `scripts/audit_capture.py` | Connect to a single run ID and handle varying counts, orientations, duplicate files, poor overlap and resource limits. |
| Alignment | `scripts/run_mapanything.py` and the Colab notebook | Current notebook requires upload, runtime execution and download. The GPU adapter must record per-view transforms, calibration and validity explicitly. |
| Vision | Try 4 pixel, camera, plane and segmentation scripts | Seven scripts still read legacy alignment or transport paths under `output_try3`. Local segmentation worked on the development set. |
| Architect | Wall, association, fusion, handoff and construction scripts | Fitting already uses rules. Preview policy for provisional openings, absent features, collisions and the ceiling default still needs to be explicit. The builder currently requires a rectangular envelope. |
| Validation and output | Reprojection checks and a standalone integrated HTML review | Technical completion, visual quality and acceptance are different outcomes. Both current shelf variants still have a revise verdict. A new room has never passed this chain unattended. |

## Proposed sequence

1. **One local job from a folder.** Give each run a separate workspace, immutable manifest, per-stage log, status, timings and validated outputs. Start with a recorded alignment adapter to test everything downstream. Permit replay only for exact input hashes and matching model settings. Never read previous room decisions, tracks or placements. Verify that an interrupted job resumes correctly and stale results invalidate dependents. A replay counts as an integration test only.
2. **Fresh alignment.** Define a native Try 4 input bundle for transport images, original-to-model transforms, intrinsics, poses, valid depth and confidence. Adapt the existing runner and remove legacy path assumptions in pixels, cameras, planes, segmentation, consensus, outlines and walls. Prove one fresh GPU run with the existing Colab adapter first. Then connect a worker the application can invoke without an operator. Keep GPU provider choice separate from the reconstruction code. Manual Colab still counts as assisted execution.
3. **Make decisions predictable.** Preserve known uncertainty. Skip optional assemblies when unsupported, use a plain alternative where justified and label any requested default. Never require every room to contain a TV, shelving or a tray. A failed optional feature can yield a partial preview. Unsupported shell geometry, invalid calibration or unusable coverage must yield an explicit reason. Keep system errors distinct from requests for better photos. Run the validator automatically. Log proposed, excluded and rejected features. No automatic promotion of a failed preview.
4. **Simple UI.** Multi-file picker, Build room, progress, and a result page with the 3D model, photo comparison and limitations. Keep the pipeline usable independently of the UI. Show how to retry, resume or capture a missing view only when supported by evidence.
5. **Blind test.** Freeze the software before opening the next household. Run from original photos in an empty workspace. Record interventions, wall-clock time, memory, failures, missed features and invented features. Report coverage and quality separately. Repeat with changed image order, missing photos, a room without the optional assemblies and an unsupported layout. See [the generalization plan](try4_generalization.md).

## Milestone test

The first useful demo is one command that replays the known fixture from a clean run directory and produces the familiar preview and quality report. The first unattended product test is stricter. A previously unseen, sufficiently covered room must produce a recognizable preview from raw photos with zero operator or assistant actions after submission. A bad input set must produce an actionable failure without invented geometry. Log both. Neither a successful fixture replay nor a single unseen room establishes performance across Indian homes.
