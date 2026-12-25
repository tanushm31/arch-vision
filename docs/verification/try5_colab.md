# Step 3/4 · Colab benchmark

Upload [the clean notebook](../../notebooks/archvision_colab.ipynb) to Colab. Choose a GPU and run all cells. The first cell fetches and checks the exact Git revision. In that temporary checkout it turns off MapAnything automatic mixed precision because the Mac CPU used FP32. It prints the diff and sets NVIDIA_TF32_OVERRIDE=0. The second cell installs a Python 3.12 environment, checks CUDA there and downloads the pinned models. The next cells take working photographs, invoke the repository CLI in a fresh job, verify artifacts, render the reviewer and download the full private job. No previous run is needed to generate a room.

Use the development ZIP from the [handoff](../ASTRA_HANDOFF.md) for this benchmark only. Compare job elapsed seconds with job elapsed seconds. Keep setup and upload separate. Retain the GPU name and runtime metadata from colab.json. Inspect the downloaded archive before extracting it into a new directory. From the project root, set candidate to the extracted output_try4 folder.

```bash
baseline=data/runs/try5-4a13a75d9587/output_try4
.venv-try4/bin/python scripts/compare_try5.py "$baseline" "$candidate" > "$candidate/comparison.json"
```

The command validates each job and checks ordered photo digests, model revisions and fresh execution. It reports the wall spans divided by room height and maximum feature rectangle edge changes as a fraction of room height. It groups by wall axis, side and feature type in along-wall order. Check the viewers for coordinate reversals or changes in identity. A positional match alone does not prove the two features are the same. Check shelf depth, contacts, tray warnings and held-out camera errors separately.

## Local verification

- The notebook cells compile. Running the staging cell on the private ZIP matched the 18 ordered SHA-256 values in the Mac job. The inline renderer produced a roughly 2 MB iframe from the Mac reviewer, rescaling diagnostic line coordinates with each photograph.
- Comparison control with candidate `data/runs/try5-76b7f29e5258/output_try4` on the same Mac verified two fresh jobs, 627.014 and 714.713 seconds. Both relative span changes and all eight rectangle shifts are zero. Both jobs require revision. This control measures local repeatability only.
- GPU execution and the device comparison are pending.
