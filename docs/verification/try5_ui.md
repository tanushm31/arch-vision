# Step 3/4 — Local upload and review

## First browser check

Start `.venv-try4/bin/python scripts/room_ui.py` and open http://127.0.0.1:8765/. The app uses the existing prepared local environment. The upload contains working still images. The server writes numbered files to a temporary folder, retaining their bytes. The public call creates a fresh workspace and publishes the job ID to the UI through an optional callback. Progress is read from the runner’s own status. No reviewer feedback or scan history is supplied to inference.

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_room_ui.py`. Four initial tests passed for invalid inputs, restricted routes, byte preservation under repeated names, exclusive execution, progress and exclusion of unverified outputs.

Chrome selected all 18 existing working photos and submitted a 60.8 MiB set to the running app. The fresh job was `try5-76b7f29e5258`. Its 18 manifest hashes matched the previous independent input set. Reopening the UI during alignment showed stage 3 of 22. Also opened a previous result and checked its interactive cutaway. A first pass exposed a zero-height home preview. Giving the embedded document a full-height root restored the visible model. Continue through job completion and check downloads.
