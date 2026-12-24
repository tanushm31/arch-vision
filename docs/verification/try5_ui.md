# Step 3/4 — Local upload and review

## First browser check

Start `.venv-try4/bin/python scripts/room_ui.py` and open http://127.0.0.1:8765/. The app uses the existing prepared local environment. The upload contains working still images. The server writes numbered files to a temporary folder, retaining their bytes. The public call creates a fresh workspace and publishes the job ID to the UI through an optional callback. Progress is read from the runner’s own status. No reviewer feedback or scan history is supplied to inference.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_room_ui.py`. Four initial tests passed for invalid inputs, restricted routes, byte preservation under repeated names, exclusive execution, progress and exclusion of unverified outputs.

Chrome selected all 18 existing working photos and submitted a 60.8 MiB set to the running app. The fresh job was `try5-76b7f29e5258`. Its 18 manifest hashes matched the previous independent input set. Reopening the UI during alignment showed stage 3 of 22. Also opened a previous result and checked its interactive cutaway. A first pass exposed a zero-height home preview. Giving the embedded document a full-height root restored the visible model. Continue through job completion and check downloads.
## Mac launcher and photo intake

Double-click `Open ArchVision.command` in Finder on the prepared Mac. The script reopens the local app if it is already running. It otherwise launches the prepared interpreter and opens the browser. The app uses the existing `prepare_room.convert_or_copy` function for HEIC/HEIF uploads. Tested all 18 original HEIC files listed in the development manifest separately, after confirming their original hashes. Each output matched its working JPEG exactly. The ongoing inference job started from the 18 working JPEGs selected in Chrome. Browser-only room names and directory names stay out of the worker.

Checked the UI in isolated Chrome profiles at 1440 × 960 and 390 × 850. The form rejected fewer than three inputs, skipped repeated selections and supported removal and clearing. A corrupt fourth file produced an inline error and released the form. The full viewer produced four different canvas renders, allowed camera switching and showed alternate shelf depth. Initial Back navigation traversed an iframe history entry. Replacing the frame location now keeps the parent hash as the navigation target. Confirmed a single Back action returned to the scan list.

The focused suite now includes six tests, covering the HEIC adapter and recognition of interrupted jobs via the worker’s existing file lock. All 133 tests passed using `.venv-try4/bin/python -m unittest discover -s tests` with the prior camera warnings. `node --check viewer/app.js` and `zsh -n 'Open ArchVision.command'` passed.
## End-to-end result

From the repository root run the checks below. The comparison uses the prior architecture revision only after inference has finished.

```bash
out=data/runs/try5-76b7f29e5258/output_try4
ref=data/runs/try5-35e54add63ae/output_try4
.venv-try4/bin/python scripts/verify_try5.py "$out"
.venv-try4/bin/python scripts/verify_try5.py "$ref"
cmp "$out/result.json" "$ref/result.json"
cmp "$out/integrated_cameras.jpg" "$ref/integrated_cameras.jpg"
shasum -a 256 -c docs/verification/try4_geometry_freeze.sha256
```

The browser submission completed in 714.713 seconds with no reused stages. Both independent 22-stage jobs verified, as did the 20 frozen digests. The result summaries and camera comparison images are byte-identical. Comparing the parsed geometry and both alignment reports showed that only their top-level source hashes differed. Camera validation still says revise. Two of 18 views remain excluded. The relative preview contains four walls, three door openings, one continuous window, the provisional shelf, the TV assembly and the illustrative ceiling. All 1,128 solid pairs passed. The illustrated tray conflicts with the shelf. Door placement, three wall junctions and the surround still fail camera checks.

Chrome reconnected during processing, automatically opened the finished viewer, and downloaded the JSON geometry, report and offline viewer with checksums matching the local files. Restarting the final server exposed the completed job as the latest model. Verified reopening it through Recent scans. Screenshots are in the new output folder as `upload_ui.png` and `room_ui.png`.

**Decision — the local workflow is ready for use.** Keep the review verdict visible. Repetition on this development room establishes reproducibility here. Generalization to other rooms remains the Step 4/4 experiment.

## Opening the HTML file in Zen

Opened both viewer/index.html as a file and the running local app in isolated Zen profiles. The file reproduced the reported default fonts and oversized SVG because its asset URLs resolved against the filesystem root. The server already returned CSS with the expected MIME type. Changed the asset paths to be relative and added intrinsic icon sizes. Direct file access now shows a launch link and instructions for starting the server.

To verify, start the app, open viewer/index.html in Zen, click **Open ArchVision**, then select a recent scan. The browser marked the first navigation from the file as cross-site. The server now allows this for top-level navigation to the static home document only. Rechecked in Zen at 1470 × 920. The upload form, populated cutaway and all three saved scans appeared. Opening the latest result showed 16 source cameras and two exclusions. No reconstruction was started.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_room_ui.py` and `.venv-try4/bin/python -m unittest discover -s tests`. All seven UI tests and all 134 total tests passed. The new regression check covers the asset references, home navigation, host restriction and denial of cross-site iframe, upload, history and viewer requests. Retain the existing geometry verdict.
