# ArchVision

Turn overlapping photos of one room into a **3D cutaway, a floor plan and a photo-by-photo alignment check**. Upload photos in a local browser, rotate the model and download the geometry as JSON or the viewer as a standalone HTML file.

**Step 3/4 · Local prototype.** The scanner runs unattended on the tested Mac. Dimensions are relative, the current builder requires a rectangular room envelope, and accuracy on other homes is still untested. A completed scan can have a **Needs revision** verdict.

## Run on a prepared Mac

Double-click [Open ArchVision.command](Open%20ArchVision.command) in Finder, or run this from the project root.

```bash
.venv-try4/bin/python scripts/room_ui.py --open
```

Open [ArchVision on this Mac](http://127.0.0.1:8765/). Keep the Mac awake and the Terminal window open while processing. Press Control-C in that window to stop the server after the scan finishes.

1. **Photograph one room.** Aim for 8–16 overlapping views from different corners. Include the floor, ceiling, windows and door frames. Keep the same lens. The minimum is three photos.
2. **Choose photos** or drop them into **New scan**. Use JPEG, PNG, WebP or HEIC/HEIF with the converter below. The upload limit is 256 MiB. An optional room name stays in your browser.
3. **Reconstruct room.** The app runs one scan at a time. You can reload the page to reconnect to the active job. **Recent scans** reopens finished previews.
4. **Inspect the result.** Drag to rotate, switch to **Reverse**, **Plan** or **Ceiling**, and compare the projection with the originals under **Camera check**. Look for shifted openings, missing features and poorly aligned corners before using the geometry.

## First-time setup

Tested on Apple Silicon with macOS, Python 3.12 and CPU inference. Start with Git and Homebrew installed. The following commands install [uv](https://github.com/astral-sh/uv) and the optional HEIC converter, create an isolated Python environment and fetch the pinned models.

```bash
git clone https://github.com/tanushm31/arch-vision.git
cd arch-vision
brew install uv libheif
uv venv --python 3.12 .venv-try4
uv pip install --python .venv-try4/bin/python -r requirements-try4.txt
.venv-try4/bin/python scripts/try4_weights.py
sh scripts/setup_try5_alignment.sh
.venv-try4/bin/python scripts/room_ui.py --open
```

Setup needs internet access for packages, GitHub and Hugging Face. The model cache on the test Mac used about 5.6 GB, plus the Python environment and space for scans. After setup, reconstruction runs locally. Supply your own photos. The scanner does not require a previous room, a recorded alignment or a cloud worker.

## From photos to a room model

```mermaid
flowchart TD
    A[Overlapping room photos] --> B[Check coverage and align cameras]
    B --> C{Enough shared evidence?}
    C -->|No| D[Stop and report the missing evidence]
    C -->|Yes| E[Detect surfaces and trace feature masks]
    E --> F[Fit walls and match features across photos]
    F --> G[Build the room and check physical fit]
    G --> H[Project the model into the original photos]
    H --> I[Interactive viewer, geometry JSON and quality report]
```

### The 22 stages of a fresh scan

The [browser app](scripts/room_ui.py) calls [`reconstruct_room()`](src/reconstruction.py). The [runner](scripts/reconstruct.py) uses the same stages for a fresh CLI job. The stage names below also identify the log files.

| # | Stage | What happens |
|---:|---|---|
| 1 | `intake` | Copy working photos into a new run and verify their content hashes. |
| 2 | `capture` | Check photo quality, duplicates and overlap. Record coverage warnings. |
| 3 | `align` | Run MapAnything to estimate camera poses, dense 3D points and confidence for each image. |
| 4 | `pixels` | Map coordinates between original and resized images. Exclude invalid depth samples. |
| 5 | `cameras` | Refine camera calibration using matched image features and test it on withheld matches. |
| 6 | `planes` | Estimate vertical direction and candidate floor, ceiling and wall planes. |
| 7 | `semantic` | Use UPerNet to label broad surfaces and objects in each photo. |
| 8 | `detector` | Use Grounding DINO to locate candidate features such as doors, windows and cabinets. |
| 9 | `mask` | Use SAM 2.1 to trace boundaries inside the detection boxes. |
| 10 | `evidence` | Gather labels, masks, scores and exclusions for each view. |
| 11 | `consensus` | Compare competing labels across views and preserve unresolved cases. |
| 12 | `outlines` | Test opening shapes against frame edges, depth and floor contact. |
| 13 | `walls` | Fit wall segments and estimate the floor plan, including uncertain junctions. |
| 14 | `associate` | Match observations of the same feature across cameras using wall support and visibility. |
| 15 | `fuse` | Combine outlines and depths in wall coordinates. Check predictions in withheld views. |
| 16 | `handoff` | Mark each feature as supported, provisional or deferred for preview construction. |
| 17 | `construct` | Build the shell, openings, frames and attached solids. Check contact, containment and collisions. |
| 18 | `alignment` | Project the base geometry into the source cameras and measure visible edge agreement. |
| 19 | `architecture` | Test shelf boards and ceiling profiles. Keep the default tray illustrative. |
| 20 | `media` | Estimate visible TV panel, surround and cabinet details where supported. |
| 21 | `integrate` | Combine the shell and assemblies. Recheck collisions and flag ceiling clearance risks. |
| 22 | `review` | Compare the combined model with the photos and generate the viewer, camera sheet and verdict. |

## Read the outputs

Each job writes to `data/runs/<run-id>/output_try4/`. The folder name reflects the geometry engine used by the current Try 5 runner.

| File | Purpose |
|---|---|
| `integrated_review.html` | Offline 3D viewer and photo comparison. **Contains room photos.** |
| `integrated_preview.json` | Structured geometry with parent relationships, solids, openings, assumptions and clearance warnings. |
| `result.json` | Camera verdict, rejected boundaries, provisional and deferred features, excluded cameras and output paths. |
| `integrated_alignment.json` and `integrated_cameras.jpg` | Per-view measurements and a visual comparison sheet. |
| `job/manifest.json`, `job/status.json` and `job/logs/` | Input hashes, progress, timing and stage-specific diagnostics. |

**Completion and accuracy are separate.** A job can finish with `decision: revise`. Check rejected boundaries and provisional features in the report. The default ceiling is a design assumption. The model does not establish real-world dimensions for construction.

## Run without the browser

The Python and CLI entry points take a folder of working JPEG, PNG or WebP images. Convert HEIC first or use the browser uploader. Replace the example folder with your own.

```bash
.venv-try4/bin/python scripts/reconstruct.py --fresh --input "/path/to/room-photos"
```

To pause after calibration, add `--stop-after cameras`. To resume a CLI job, repeat the command with the same input and `--run-id <printed-id> --resume`, omitting the stop flag. Use a new job if the photos change.

```python
from src.reconstruction import reconstruct_room

room = reconstruct_room("/path/to/room-photos")
print(room.preview)
print(room.geometry["audit"])
print(room.report["decision"], room.report["rejected"])
```

The function creates a fresh job on every call. If `InsufficientEvidence` is raised, check the number and overlap of the views. For other `ReconstructionError` failures, inspect the reported stage and its log. If model files are missing, rerun the two setup scripts.

## Verification

```bash
.venv-try4/bin/python -m unittest discover -s tests
# After a completed scan, replace <run-id> with its directory name.
.venv-try4/bin/python scripts/verify_try5.py "data/runs/<run-id>/output_try4"
```

In the [development-room browser test](docs/verification/try5_ui.md), 18 photos produced 16 connected cameras in about 12 minutes on an M4 MacBook Air. The preview included four walls, three door openings, a continuous window, shelves and a TV assembly. The camera verdict remained **revise**. One doorway, three wall junctions and the TV surround failed alignment checks. The illustrative tray also conflicted with the shelf.

For more detail, see the [function and accuracy checks](docs/verification/try5_phase_c.md), [fresh alignment](docs/verification/try5_phase_b.md), [recorded replay for regression testing](docs/verification/try5_phase_a.md), [geometry experiments](docs/verification/room_001_try4.md) and [plan for testing other homes](docs/decisions/try4_generalization.md).

Earlier approaches are documented in the [sparse reconstruction notes](docs/verification/room_001_sparse_sfm.md) and [Try 2 geometry notes](docs/verification/room_001_try2_geometry.md).

## Opening evidence and timings

Each completed job writes `output_try4/job/openings.json`. A repeated window or doorway may have strong photo evidence and still have uncertain placement. Check its contributing views, construction decision and camera verdict separately. A deferred track has no accepted geometry. Multiple tracks can describe parts of the same opening.

Every invocation records stage durations in `output_try4/job/status.json` and exports `job/timings.csv` with one row per attempt. Generate a combined log across local jobs with the following command.

```bash
.venv-try4/bin/python scripts/try5_reports.py > /tmp/archvision-timings.csv
```

Match `photoset` to compare the same working images. Use completed fresh jobs with zero reused stages for end-to-end comparisons. The device column refers to inference. CPU work is included in wall time. Blank stage times mean no recorded execution in that attempt. The [camera and timing report](docs/verification/try5_camera_stability.md) includes the full Mac and T4 breakdown.

## Run the full pipeline on Colab

Open [the pinned notebook](https://colab.research.google.com/github/tanushm31/arch-vision/blob/4097f02949c1fec1b3763c2e17d13ff5de8bcacb/notebooks/archvision_colab.ipynb) or upload [archvision_colab.ipynb](notebooks/archvision_colab.ipynb) at [Google Colab](https://colab.research.google.com/), select a GPU runtime and choose **Run all**. Select overlapping photos or one ZIP when prompted. Allow several GB of downloads for the isolated environment and models. The notebook shows the camera verdict and embeds the reviewer. Save the private result ZIP and open `output_try4/integrated_review.html` after extracting it. Disconnect the runtime after the download finishes. The ZIP contains the working photos.

The first benchmark predates the camera stability fix. On the same 18 development photos, processing took **7m 51s on a Colab T4** and **10m 27s on the Mac CPU**. Colab setup and upload added about 8m 19s. The GPU job lost a camera and omitted the provisional window. Both models need revision.

See [GPU verification](docs/verification/try5_colab.md) for the benchmark procedure and current test status. For project continuity see the [Astra handoff](docs/ASTRA_HANDOFF.md).
