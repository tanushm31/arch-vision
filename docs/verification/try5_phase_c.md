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

## End-to-end outcome

The single public function call above ran from a new directory with no previous attempts, no reused stages and no manual feature decisions. The Mac used CPU inference in the prepared environment. All 22 stages completed in 619.443 seconds including 199.484 seconds for alignment and 186.046 for detection. The job started with the success path in commit b4debbd. While it ran, input failure handling was added and the viewer was updated before its generation stage. Rechecked the returned geometry and verdict with the final loader. No geometry thresholds or room-specific exceptions changed.

```bash
out=data/runs/try5-65673062c52b/output_try4
.venv-try4/bin/python -W error scripts/verify_try5.py "$out"
.venv-try4/bin/python -m unittest discover -s tests
shasum -a 256 -c docs/verification/try4_geometry_freeze.sha256
```

All 22 stages verified independently. The 121-test suite passed with existing numerical warnings in synthetic calibration. The actual camera and plane logs also show NumPy matrix warnings. The 13 plane candidate offsets agreed with the Step 2 run within 6 × 10⁻¹⁴ relative units. The mask loader warned about the SAM 2 video model configuration. The masks passed the coverage and artifact checks. All 20 frozen reference hashes passed.

The capture audit requested review. Sixteen of 18 cameras were used. The segmentation review contains 1,048 layers. Association produced 14 tracks, with 42 observations left unlinked. Of nine fused records, three were supported, three provisional and three deferred. The relative-scale preview contains four walls, a floor, two door openings, a continuous window hypothesis, TV backing, display and cabinet. The ceiling is a default illustration. All three framed openings are clear and none of the 300 solid pairs collide.

Opened `integrated_review.html` in headless Chrome. The screenshot is `room_preview.png` beside the page. The 3D cutaway and source comparison render together. The shelf controls are hidden. The validator rejected three wall junctions and the TV surround sides. Median edge agreement was 97.4% for the backing, 85.3% for the cabinet and 53.3% for the window. These are boundary checks, not accuracy estimates for entire objects.

### Changes versus the earlier replay

- Six views still support the shelf outline at 76.5% median agreement during fusion. Its front offset shifted from +0.0064 to −0.0044 relative units, just behind the wall. The attachment gate deferred it. No offset override was applied.
- The earlier third door was a provisional two-view match. Its ambiguous ninth-view proposal no longer produced an opening outline. The thirteenth-view candidate stayed unlinked. No door was inserted from the earlier result.

**Decision — Step 3/4 passed as an automation test. Camera quality remains revise.** Keep this implementation fixed for evaluation on unseen photos. No export acceptance or cross-home claim follows from this test.

## Step 3/4 architecture revision

The user requested a review of the two omissions before blind evaluation. Keep the prior run and Try 4 reference unchanged. Investigate with copies of the hash-verified stages through consensus in a separate diagnostic workspace. Recompute the downstream stages there and separately run the public function from photos.

The detector found competing door and storage labels. The maximum door fraction in the first observation fell from 0.253 in replay to 0.197 in fresh alignment. A cutoff of 0.25 previously discarded it before testing geometry. Inspected both photos. One shows the opening head-on and the other shows the door leaf obliquely.

Preserve the existing semantic path. For weak labels, require a door proposal without a storage veto, floor contact, two jambs, a header, and a majority of visible central depths beyond the wall by more than the rim error or a tenth of the aperture height, whichever is larger. Require at least 40 samples and a repeated rectangle in another view. Existing reciprocal association and containment rules still apply. This cannot establish an exact frame width or a leaf angle.

The isolated test found 1,980 of 1,988 samples beyond the margin and a second frame with 0.821 overlap. The two-view fused outline remains sensitive to viewpoint. Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_outlines.py`. All eight tests passed. Proceed to provisional construction and camera checks.

### Shelf support and the visible front

A separate fresh call created `data/runs/try5-35e54add63ae/output_try4`. Verified all 22 stages before changing fusion. The two-view doorway reached construction. The six shelf masks all straddled the supporting wall in depth. Their pooled median fell 0.00439 relative units behind it, inside the weighted median absolute deviation of 0.00599. The previous handoff discarded the whole assembly.

For shelf tracks with consistent wall support, test the 90th percentile of visible depth in each view when the median is indistinguishable from the wall and the views agree on depth spanning it. Fit a front on the room side, refitting without each target and its neighboring cameras. Require improved median agreement on the same masks and all normal outline, stability and support checks. Retain the original offset, scatter and score. This is model selection on the development masks. The independent camera verdict remains separate.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try4_fuse.py`. All 14 tests passed including ambiguous depths, stable and unstable supports, alternate classes and a candidate with no improvement. With the first 14 verified stages reused, the candidate front at +0.09735 increased median agreement from 76.5% to 92.1%. Construction attached the shelf without a wall cut and passed all 465 pairs and four opening checks. Integration stopped because shortening the top bay for an illustrative tray would remove a detected level. Revise the preview to retain and report that conflict.

### Integrated photo check

The public call first ran from all 18 photos. After the shelf change we resumed at fusion, then at integration after the clearance fix. The final implementation used the original fresh alignment and learned masks from that job. No reviewer geometry entered the pipeline. Reproduce this incremental check from the repository root with the existing job, or use the function above for a new cold job.

```bash
.venv-try4/bin/python scripts/reconstruct.py --fresh --input data/runs/room_001/input/images --run-id try5-35e54add63ae --resume
.venv-try4/bin/python scripts/verify_try5.py data/runs/try5-35e54add63ae/output_try4
.venv-try4/bin/python scripts/verify_try5.py data/runs/try5-65673062c52b/output_try4
.venv-try4/bin/python -m unittest discover -s tests
shasum -a 256 -c docs/verification/try4_geometry_freeze.sha256
```

The combined view now uses the provisional shelf front and compares the illustrative depth in the alternate view. A cap that would intersect an observed board or divider stays in place. The diagnostic ceiling still overlaps the shelf and is excluded from the solid collision count. The audit found wall contact, 48 solids, 1,128 clear pairs and four clear framed openings. The continuous window, TV assembly and four walls remain. No door leaf angle, material or real scale is inferred.

| Source camera edge agreement | Fitting views | Other views | Overall | Verdict |
| --- | --- | --- | --- | --- |
| Shelf outline | 95.7% (6) | 0% (1) | 94.6% | Mixed |
| Shelf boards | 96.5% (6) | 1.4% (1) | 95.5% | Mixed |
| Recovered doorway | 74.8% (2) | 14.1% (4) | 32.8% | Reject placement |

Examined both cutaways in Chrome and the 16-camera comparison sheet. The side view in image 7 shows a narrow side of the shelf where the projection shows multiple front boards. At the illustrative depth the extra view improves to 47.0% outline agreement but the overall median falls to 82.2%. The door is clear in image 13. In image 3 the projected opening extends too far into the frame. Three wall junctions and the TV surround sides also fail. Two cameras remain unsupported. These photo checks do not supply fitting parameters.

All 127 tests passed, with numerical warnings in camera calibration and synthetic camera tests. Verified both 22-stage jobs and all 20 frozen hashes. **Decision — retain provisional geometry for review and keep the camera verdict at revise.** The development room cannot establish generalization. Reserve unseen rooms for Step 4/4.
