# Step 3/4 · Colab benchmark

Upload [the clean notebook](../../notebooks/archvision_colab.ipynb) to Colab. Choose a GPU and run all cells. The first cell fetches and checks the exact Git revision. In that temporary checkout it turns off MapAnything automatic mixed precision because the Mac CPU used FP32. It prints the diff and sets NVIDIA_TF32_OVERRIDE=0. The second cell installs a Python 3.12 environment, checks CUDA there and downloads the pinned models. The next cells take working photographs, invoke the repository CLI in a fresh job, verify artifacts, render the reviewer and download the full private job. No previous run is needed to generate a room.

Use the development ZIP from the [handoff](../ASTRA_HANDOFF.md) for this benchmark only. Compare job elapsed seconds with job elapsed seconds. Keep setup and upload separate. Retain the GPU name and runtime metadata from colab.json. Inspect the downloaded archive before extracting it into a new directory. From the project root, set candidate to the extracted output_try4 folder. Choose a fresh output name for the comparison viewer.

```bash
baseline=data/runs/try5-4a13a75d9587/output_try4
candidate=data/runs/try5-918a99390677/output_try4
.venv-try4/bin/python scripts/compare_try5.py "$baseline" "$candidate" --viewer "$candidate/paired-review.html" > "$candidate/comparison.json"
```

The command validates each job and checks ordered photo digests, model revisions and fresh execution. It reports the wall spans divided by room height and maximum feature rectangle edge changes as a fraction of room height. It groups by wall axis, side and feature type in along-wall order. Check the viewers for coordinate reversals or changes in identity. A positional match alone does not prove the two features are the same. Check shelf depth, contacts, tray warnings and held-out camera errors separately.

## Local verification

- The notebook cells compile. Running the staging cell on the private ZIP matched the 18 ordered SHA-256 values in the Mac job. The inline renderer produced a roughly 2 MB iframe from the Mac reviewer, rescaling diagnostic line coordinates with each photograph.
- Comparison control with candidate `data/runs/try5-76b7f29e5258/output_try4` on the same Mac verified two fresh jobs, 627.014 and 714.713 seconds. Both relative span changes and all eight rectangle shifts are zero. Both jobs require revision. This control measures local repeatability only.
- All 137 tests passed, including the three offline notebook checks, with prior synthetic camera warnings. All 20 frozen geometry hashes passed.

## First GPU run on Room 1

Chrome opened the clean notebook in a private-output Colab session on a Tesla T4 with 14,912 MiB total VRAM. The isolated interpreter reported Python 3.12.3, PyTorch 2.8.0+cu128 and CUDA 12.8. Setup verified the pinned checkout and downloaded the required models. The photo cell counted 18 working images. The runner reported the following timings after its verification step and fresh-job assertions.

| Work | Mac CPU seconds | Colab seconds |
|---|---:|---:|
| Alignment | 192.044 | 80.211 |
| Semantic segmentation | 67.257 | 24.394 |
| Detection | 175.984 | 37.600 |
| Instance masks | 55.879 | 33.136 |
| **Four inference stages** | **491.164** | **175.341** |
| Camera calibration | 17.127 | 106.101 |
| All remaining stages and overhead | 118.723 | 189.858 |
| **Full processing** | **627.014** | **471.300** |

The four stages with CUDA support ran 2.80× faster as a group. Other work including calibration took 295.959 s in Colab against 135.850 s locally. The net change was 155.714 s saved, or 24.8% less processing time. This compares two whole machines on one sample. It cannot isolate a chipset effect or predict production latency.

The notebook also measured setup at 176.193 s, upload including the file chooser at 323.101 s and staging at 0.079 s. Summing these with the pipeline gives 970.673 s (16m 11s), excluding initial GPU allocation, post-run verification, rendering and return transfer. The Mac comparison uses prepared photos and installed models. The user’s observed wall time includes a different set of operations.

## Downloaded geometry and decision

Downloaded the complete archive as `try5-918a99390677.zip`. All 844 members passed CRC checks. The two jobs each passed 22 checkpoint checks with zero reused stages. Their 18 ordered photo hashes and all model revisions match. The four device records independently say cpu on the Mac and cuda on the T4. Verified the exported alignment worker hash against the pinned worker with the one AMP change. No settings were tuned. Released the runtime after verification.

Open `comparison.html` in the candidate directory for the offline comparison or run the command above to regenerate a copy. Chrome rendered the embedded Colab viewer and changed it to Plan. The paired viewer showed the missing opening in Reverse, the shelf depth change in Main and Plan, and similar illustrative ceiling shapes in Ceiling. The per-job `integrated_review.html` files include the full photograph overlays. A later draft named `room-comparison.html` showed a blank Chrome tab. The committed generator uses the verified `comparison.html` version instead. Regenerating that report and the JSON produced byte-identical files. Both sets of embedded nodes and faces exactly matched their source models.

| Measurement | M4 | T4 |
|---|---:|---:|
| Connected cameras | 16 | 15 |
| Floor spans divided by height | 1.631 × 1.852 | 1.607 × 1.853 |
| Walls / door openings / windows | 4 / 3 / 1 | 4 / 3 / 0 |
| Shelf depth divided by room height | 3.33% from visible front | 9.95% illustrative |
| Median shelf outline agreement | 94.6% | 63.9% |
| Solid pairs checked / collisions | 1,128 / 0 | 820 / 0 |
| Rejected boundaries | 5 | 5 |
| Camera verdict | revise | revise |

The relative floor spans changed by −1.47% and +0.02%. The three doorway rectangles moved by at most 2.49% of room height in local wall coordinates. Corresponding TV backing, screen and cabinet edges moved by less than 0.73%. The shelf face outline moved by up to 1.78% but its preview depth nearly tripled. Both runs flag shelf clearance against the illustrative ceiling. Both rejected the same three junctions and one doorway. The Mac also rejected the surround sides, while Colab rejected a second doorway.

### Why the window disappeared

1. Check `correspondence_report.json`. Both runs excluded images 6 and 12. The only reported pair involving image 7 was 7–8 with three test matches. Its refined error changed from 5.92 to 30.81 depth pixels. The T4 job excluded camera 7.
2. Check `consensus.json`. The Mac had nine corroborated window proposals across images 8 and 14, all with image 7 in their supporting views. On Colab there were still raw window proposals in 8 and 14, but none qualified. Some lacked visible matches, others had conflicting or insufficient evidence.
3. Check `associations.json` and `surface_fusion.json`. The Mac combined two tracks into one provisional opening. Colab retained only the track from images 5, 15 and 16. Fusion deferred it as `partial_window_no_unique_assembly`. No opening was cut. These image numbers describe evaluation results only.

The first measurable difference precedes GPU model inference. Decoding the generated transport JPEGs on the same Mac found 15 of 18 differed slightly, with a mean absolute channel difference of 0.0000424 on a 0–255 scale. This comparison also changes OS, libraries, CPU and accelerator. No single cause for the calibration divergence has been isolated.

**Decision — proceed with the notebook for diagnostic scans, revise geometry before relying on cross-platform equivalence.** If pursuing a follow-up, isolate transport preprocessing and camera stability with common transport bytes in a separate diagnostic experiment. Keep the general user path photo-only, preserve validation gates and avoid room-specific changes. Blind testing remains pending.
