# Step 3/4 — Local upload and review

## First browser check

Start `.venv-try4/bin/python scripts/room_ui.py` and open http://127.0.0.1:8765/. The app uses the existing prepared local environment. The upload contains working still images. The server writes numbered files to a temporary folder, retaining their bytes. The public call creates a fresh workspace and publishes the job ID to the UI through an optional callback. Progress is read from the runner’s own status. No reviewer feedback or scan history is supplied to inference.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_room_ui.py`. Four initial tests passed for invalid inputs, restricted routes, byte preservation under repeated names, exclusive execution, progress and exclusion of unverified outputs.

Chrome selected all 18 existing working photos and submitted a 60.8 MiB set to the running app. The fresh job was `try5-76b7f29e5258`. Its 18 manifest hashes matched the previous independent input set. Reopening the UI during alignment showed stage 3 of 22. Also opened a previous result and checked its interactive cutaway. A first pass exposed a zero-height home preview. Giving the embedded document a full-height root restored the visible model. Continue through job completion and check downloads.
## Mac launcher and photo intake

Double-click `Open ArchVision.command` in Finder on the prepared Mac. The script reopens the local app if it is already running. It otherwise launches the prepared interpreter and opens the browser. The app uses the existing `prepare_room.convert_or_copy` function for HEIC/HEIF uploads. Tested all 18 original HEIC files listed in the development manifest separately, after confirming their original hashes. Each output matched its working JPEG exactly. The ongoing inference job started from the 18 working JPEGs selected in Chrome. Browser-only room names and directory names stay out of the worker.

Checked the UI in isolated Chrome profiles at 1440 × 960 and 390 × 850. The form rejected fewer than three inputs, skipped repeated selections and supported removal and clearing. A corrupt fourth file produced an inline error and released the form. The full viewer produced four different canvas renders, allowed camera switching and showed alternate shelf depth. Initial Back navigation traversed an iframe history entry. Replacing the frame location now keeps the parent hash as the navigation target. Confirmed a single Back action returned to the scan list.

The focused suite now includes six tests, covering the HEIC adapter and recognition of interrupted jobs via the worker’s existing file lock. All 133 tests passed using `.venv-try4/bin/python -m unittest discover -s tests` with the prior camera warnings. `node --check viewer/app.js` and `zsh -n 'Open ArchVision.command'` passed.
