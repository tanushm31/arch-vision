# Step 2/4 — Fresh alignment

## Photo intake

Run `.venv-try4/bin/python -W error -m unittest discover -s tests -p test_try5_fresh.py`. Two synthetic tests passed before model integration. Only working photos enter inference. Content hashes pin the copies. Internal IDs keep arbitrary original names out of the model. Each transport image is encoded once for inference and independent camera checks using the previous 1600-pixel long-side cap and JPEG quality 86. Keep the originals intact. Proceed to test the model.
