# Step 3/4 · Camera stability

## What changed between the two original jobs

The input was the two existing Room 1 runs from [the T4 benchmark](try5_colab.md). The original jobs and the old reference remain read-only. This is a post-run diagnosis. The product accepts an arbitrary set of working photos and knows no camera number or expected room feature.

A camera relied on one edge in the graph. For images 7 and 8, both environments supplied the same nine match locations to two decimal places in map pixels. Two descriptors described the same location, leaving eight distinct correspondences. The order differed. The old estimator drew a single random split from list indices with a generator shared across pairs. Even with the seed fixed, the three held-out positions referred to different physical points. Changes in one pair could also shift the split for unrelated pairs.

To isolate this, start from each job's camera_initial.json and the estimator at commit 754cbbb. Keep all camera parameters, world coordinates and other pairs fixed. Match endpoint quadruples by coordinate order and permute the four aligned arrays of only the disputed link into the other run's order. Refit with the old split. Neither the camera gate nor the original runs were edited.

| Fixed data | Original error | Same data in other order |
|---|---:|---:|
| M4 | 5.92 px, pass | 33.33 px, fail |
| T4 | 30.81 px, fail | 5.79 px, pass |

This intervention alone reverses both decisions. It explains the loss of support without attributing it solely to GPU precision. The earlier comparison also found small transport image differences.

## Implementation and controls

- Remove exact duplicate endpoint pairs so repeated SIFT orientations cannot count twice, appear on both sides of the split or inflate association votes. Sort endpoints on a subpixel grid with full precision tie breaking. Keep the original coordinates for fitting.
- Split each pair independently into three interleaved folds. Optimize the complete network separately for each fold. Each correspondence is scored once in both directions while absent from that fit. Use the median of the per-match maximum errors, preserving the original 12 map pixel threshold, 60 pixel span, 8 distinct inliers and 2 pixel intrinsic fit gates. Refit the output poses after scoring, retaining the cap of 100 training matches per pair.
- The final camera poses use all eligible data up to that cap. The reported errors are out-of-fold estimates. A match remains held out from pose optimization only. Homography selection still uses the candidate set. This is not independent validation on unseen photographs.
- Re-scoring the archived initial matches gave 7.42 px on Mac and 7.62 px on T4. Shuffling all pairs and all their rows left the scores unchanged. Five of eight held-out correspondences met the tolerance in each job. One entire fold still missed. These matches occupy a narrow strip of the image, so the link is fragile. The existing median test passes and the window must remain provisional.
- Checked finite corrections, rotations with determinant one and finite held-out errors in every fold on both archives and local reprocessing. NumPy emitted the previous matrix multiplication warnings on the Mac. The test for mismatched endpoints still fails the bad pair. The fold tests cover sparse and dense data, duplication, ordering, unrelated pair insertion and disjoint training and test indices.

## Reproduction

Use a new run ID for each job. The first command runs the synthetic regression suite. The next two exercise the CPU path and a local diagnostic replay of the T4 raw alignment. The replay checks the photo manifest, model versions, raw maps and transport archive, staging only photos, raw point and confidence arrays, camera metadata and transport images. It never stages previous fitted cameras or masks. All downstream stages run again.

```bash
py=.venv-try4/bin/python
photos=data/runs/try5-4a13a75d9587/output_try4/job/input/images
t4=data/runs/try5-918a99390677/output_try4
"$py" -m unittest discover -s tests -p test_camera_stability.py
"$py" scripts/reconstruct.py --fresh --input "$photos" --run-id try5-stability-mac
"$py" scripts/reconstruct.py --replay "$t4" --input "$photos" --run-id try5-stability-t4
"$py" scripts/verify_try5.py data/runs/try5-stability-mac/output_try4
"$py" scripts/verify_try5.py data/runs/try5-stability-t4/output_try4
```

For the recorded local experiments each command first stopped at `--stop-after pixels`, then continued with `--resume` after the calibration change. Both used previously empty folders. Elapsed times on resumed jobs omit preparation. Never treat a local replay as a fresh T4 benchmark.

Use [the calibration-only notebook on Colab](https://colab.research.google.com/github/tanushm31/arch-vision/blob/db7ad7fe8778e7a52a0806606436467302d75709/notebooks/archvision_colab.ipynb) for an independent GPU job. It prints the checkout revision 96763eb before installation. Run all, choose the matching photo ZIP and save the private result locally. Do not reuse a notebook from before the fix.

## Why the window could still disappear

Freezing the split eliminated a source of camera instability. Both local jobs connected 16 cameras, yet neither assembled an opening with the calibration change alone. An association failure remained downstream. To isolate it, resume those same two diagnostic workspaces after changing the relevant stage. The runner checks dependencies and invalidates changed stages and all later ones. No output from either reference was supplied as a mask, track or pose.

1. **Cropped semantic evidence.** In one view, the mask covered glazing and blinds. Its mutually visible pixels in a peer were 80.6% wall, even with 0.921 mask overlap on mutually visible rays. The original classifier had depended on a third view passing the visibility test. We retain the original checks, then allow a window-labeled peer mask with at least 55% glazing to corroborate a crop with direct glazing and strong glazing or covering evidence. Existing depth, visibility, sample, overlap and screen checks apply. The region and projected pixels are evidence from one camera. This recovered two multi-camera tracks on both jobs.
2. **How a wide mask enters association.** On Mac the wide outline was a nested alternative. Reprocessing T4 alignment gave a primary outline in a distinct view. The old code inspected only nested alternatives. For a separate frame, require a geometric peer in exactly one voting group, depth-consistent overlap in both directions, no conflicting pair and an unambiguous frame assignment. In either case the outline must span two disjoint tracks on the same wall, cover at least 70% of each counted box and have a divider between the group medians. Require two contributing cameras per group excluding the frame. A single track or a bare rectangle still cannot produce an opening.
3. **Fitting and rejection.** Treating the separate frame as an indication of continuity alone left only one vote for the left edge. The handoff correctly deferred it. The corroborated frame now votes once in the matching component group, like the nested frame. Its observation stays outside the component identity and is labeled `assembly_frame` in the fusion report. The camera participates in the same withheld-view checks as every other mask. No change to wall fitting, side-vote minimum, placement gates or export decision.

Both local jobs produced one provisional opening from six views with side vote counts 2, 5, 5 and 6. Each of its four wall-relative coordinates differed by less than 0.001 between jobs. Both had 12.4% median mask agreement in grouped holdouts. The integrated camera report rejects the placement in both jobs. This recurrence is evidence of repeatability on one development room only. Neither the continuity nor the dimensions have been validated. All three doors remained, though one camera verdict differed. Both previews passed 1,128 solid-pair checks. These are physical consistency checks only.

## Clean reruns

The [first combined notebook](https://colab.research.google.com/github/tanushm31/arch-vision/blob/a23d6c95b5cb6d8dd2b9e7b54fadfb628fe48625/notebooks/archvision_colab.ipynb) pins `9dcbc2f`. The link above for `96763eb` is the calibration-only control. That control independently connected 16 cameras and returned no window assembly on the Tesla T4 in 501.900 seconds. For the combined check we fetched and verified the new revision in the same running Colab environment, verified the FP32 worker and ran the unmodified reconstruction, viewer and download cells again. The same 18 uploaded photos and installed weights were available. Each call used a new job ID and fresh inference. Setup and transfer times belong to the session.

The clean Mac job `try5-stable-clean` took 594.631 seconds from the first stage to the end of the pipeline. It reused zero checkpoints. The camera values, association records, fusion, integrated preview and alignment match the resumed Mac experiment apart from source digests. Against the pre-change Mac job, integrated window agreement dropped from 53.3% to 48.5% and median error increased from 37 to 44 pixels. The adjoining wall base dropped from 48.6% to 16.0%. Both checks and one additional door changed from mixed to reject. These are regressions in source-camera alignment. They differ from the grouped mask score used in fusion. Keep this as a diagnostic preview.

## Downloaded GPU evidence and final correction

The clean T4 job `try5-180945107561` at 9dcbc2f passed all 22 checkpoints. It connected 16 views over 30 supported pairs versus 29 on Mac. Both excluded the same two cameras. The disputed link scored 7.62 vs 7.42 depth pixels. The largest connected-camera orientation difference was 3.03 degrees in the raw reconstruction coordinate systems. The two horizontal spans normalized by room height differed by 0.81% and 0.84%. Both runs used matching photo hashes and model revisions.

**The clean T4 job still missed the window.** The local replay had used its raw alignment with local matching and segmentation. The real T4 job instead preferred a small repeated pane over its enclosing divided frame. That discarded a mask linked to another photo at 0.93 visible IoU. The fix favors a divided window outline with another geometric peer when choosing between nested observations. It preserves the ordinary path for doors and plain masks. A plain frame can now qualify on its own track if supported by repeatable outlines on one majority wall without overlapping alternatives. The plain-frame branch has synthetic coverage only.

To isolate the final change, verified both original jobs with `scripts/verify_try5.py` and ran the last nine stages locally, starting with association, in separate diagnostic folders. Each used its own verified upstream evidence through wall fitting. No earlier associations, placements, feedback or room-specific values entered the new fits. The original downloaded archive and full benchmarks remain unchanged. The [current notebook](https://colab.research.google.com/github/tanushm31/arch-vision/blob/4097f02949c1fec1b3763c2e17d13ff5de8bcacb/notebooks/archvision_colab.ipynb) pins 7e55ff8. The final correction has not been run end to end on a new GPU session.

| Result after local reprocessing | Mac evidence | T4 evidence |
|---|---:|---:|
| Walls / doors / provisional windows | 4 / 3 / 1 | 4 / 3 / 1 |
| Views contributing to window | 6 | 6 |
| Grouped mask agreement | 12.4% | 16.2% |
| Window camera edge agreement | 48.5% | 52.3% |
| Solid collisions out of 1,128 | 0 | 0 |
| Camera verdict | revise | revise |

The corrected side-by-side model is in `data/runs/try5-check-gpu/output_try4/comparison.html`. Both `try5-check-*` directories have their own `integrated_review.html`, `openings.json` and `diagnostic.json` with postprocessing times. These are post-run diagnostics, excluded from end-to-end timings.

## Timing log

These are elapsed seconds per stage on the two clean jobs **before** the final association change. The T4 job reused the installed environment and uploaded photos with zero reconstruction checkpoints reused. Environment setup took 217.56 s and the upload including file selection took 359.71 s once for this session. Stage sums exclude some job bookkeeping.

| Stage | M4 CPU | Colab T4 host |
|---|---:|---:|
| intake | 0.142 | 0.391 |
| capture | 3.682 | 13.834 |
| align | 194.319 | 57.275 |
| pixels | 5.543 | 5.468 |
| cameras | 16.118 | 110.983 |
| planes | 0.740 | 1.311 |
| semantic | 47.404 | 21.036 |
| detector | 164.921 | 35.400 |
| mask | 51.735 | 34.663 |
| evidence | 21.776 | 37.726 |
| consensus | 14.870 | 20.617 |
| outlines | 6.136 | 11.759 |
| walls | 6.795 | 11.818 |
| associate | 6.530 | 11.407 |
| fuse | 5.949 | 8.229 |
| handoff | 0.731 | 2.172 |
| construct | 0.740 | 1.624 |
| alignment | 3.635 | 6.266 |
| architecture | 10.747 | 21.341 |
| media | 3.972 | 7.890 |
| integrate | 0.826 | 2.286 |
| review | 24.866 | 40.527 |
| **Whole job** | **594.631** | **470.979** |

Alignment, semantic segmentation, detection and mask inference together took 458.38 s on CPU and 148.37 s on the T4 host. This includes loading and I/O. The runner serializes stages. Alignment uses joint inference with memory-efficient minibatches of one. Segmentation iterates over photos, with per-query detection and SAM prompts grouped in batches of six. GPU utilization was not sampled. No batch size or model setting was changed.

The largest T4-host stage is CPU camera processing at 110.98 s, including SIFT, matching image pairs and pose refinement. Profile these parts individually before parallelizing. Next measure detector batching with memory and output checks. Compare the same photo set and device, recording setup separately. Keep Step 4/4 on hold. Decision **revise**.
