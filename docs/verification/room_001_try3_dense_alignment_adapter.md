# Room 001 Try 3 — Dense alignment adapter

Date: 2026-12-22  
Step: Try 3, Step 3 preparation  
Decision: `awaiting_colab_execution`

## Expected input

The package command is:

```bash
python3 scripts/package_try3_alignment_input.py \
  data/runs/room_001/input \
  data/runs/room_001/output_try3 \
  data/runs/room_001/output_try3/try3_alignment_input.zip
```

The generated archive contains:

- 18 frozen room images;
- `manifest.json`;
- 18 registration masks;
- 18 strict structural masks.

## Adapter prepared

- Runner: `scripts/run_mapanything.py`
- Notebook: `notebooks/mapanything_room_001_colab.ipynb`
- Model: `facebook/map-anything-apache`
- Intended runtime: Colab CUDA GPU

The MapAnything Apache checkpoint was selected instead of making MASt3R the default because the official MASt3R repository is CC BY-NC-SA 4.0 and states non-commercial use. The Apache model choice is a product-oriented POC compatibility decision; all model and dependency licenses still require review before deployment.

## Expected Colab output

```text
alignment_metadata.json
aligned_points_structural_only.ply
camera_translations.npy
confidence_maps/*.npz
image_*_alignment.npz
```

The PLY is inspection evidence only. The next local step will fit connected architectural planes and openings from the aligned outputs.

## Local verification

- `scripts/run_mapanything.py` passes Python compilation.
- `notebooks/mapanything_room_001_colab.ipynb` passes JSON validation.
- The input archive contains 18 images, 18 registration masks, and 18 structural masks.
- Local execution is not attempted because PyTorch and CUDA are unavailable on this M4 environment.

## Required external action

Run the prepared notebook on a Colab GPU, upload `try3_alignment_input.zip`, download the output archive, and place it under `data/runs/room_001/output_try3/alignment/`. Do not proceed to architectural plane fitting until `alignment_metadata.json` and the camera/depth artifacts have been reviewed.
