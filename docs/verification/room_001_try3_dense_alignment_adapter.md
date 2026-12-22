# Room 001 Try 3 — Dense alignment adapter

Date: 2026-12-22  
Step: Try 3, Step 3 of 10 — dense alignment
Decision: `proceed`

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

Colab transport used the compact variant because the browser rejected the
original 63.5 MB archive before upload:

```bash
python3 scripts/package_try3_alignment_input.py \
  data/runs/room_001/input \
  data/runs/room_001/output_try3 \
  data/runs/room_001/output_try3/try3_alignment_input_compact.zip \
  --max-side 1600 --jpeg-quality 86
```

This produced a 4.6 MB archive. The original photos and frozen manifest were
not modified.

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
- Colab run completed on a Tesla T4 with 14.56 GB VRAM and CUDA 13.0.
- MapAnything processed all 18 views in 192.428 seconds.
- `alignment_metadata.json` reports 3,448,573 points after structural masks.
- All 18 `image_*_alignment.npz` files and 18 confidence maps are present.
- The exported PLY contains exactly 3,448,573 vertices; its finite-coordinate
  bounding-box extent is approximately `[5.81, 3.26, 9.25]` in model units.
- `structural_masks_applied` and `registration_masks_available` are both true.
- The compact bundle is a transport optimization only; the source images remain
  the local source of truth.

## Result location

The downloaded output is under
`data/runs/room_001/output_try3/alignment/`. The point cloud is alignment
evidence only; it is not accepted as the final room model. Proceed to
architectural plane fitting with explicit scale/coordinate validation.
