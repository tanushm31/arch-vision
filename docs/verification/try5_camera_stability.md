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

Use [the pinned notebook on Colab](https://colab.research.google.com/github/tanushm31/arch-vision/blob/db7ad7fe8778e7a52a0806606436467302d75709/notebooks/archvision_colab.ipynb) for an independent GPU job. It prints the checkout revision 96763eb before installation. Run all, choose the matching photo ZIP and save the private result locally. Do not reuse a notebook from before the fix.
