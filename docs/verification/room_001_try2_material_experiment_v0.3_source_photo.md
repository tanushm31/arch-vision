# Room 001 Try 2 — Material Experiment v0.3 (source-photo evidence)

Date: 2026-12-20  
Decision: `proceed` to material refinement, with geometry held constant.

## Purpose

This slice tests a material pipeline derived from the frozen room photographs. The user's verbal description was not used to assign materials; it remains a verification criterion only. The pipeline extracts small source-photo crops as evidence assets, assigns them to structured material classes, and renders them on the existing 3D solids through a self-contained WebGL viewer.

## Commands executed

```bash
python3 scripts/build_material_assets.py \
  data/runs/room_001/input data/runs/room_001/output_try2
python3 scripts/apply_materials.py data/runs/room_001/output_try2
python3 scripts/write_webgl_viewer.py data/runs/room_001/output_try2
```

Additional checks:

- Python compilation passed for the material and viewer scripts.
- `room_model.json` remains at `material_experiments_v0.3_source_photo` and validates as JSON.
- `material_evidence.json` contains 8 source-photo crop assets.
- The structured model contains 25 material assignments across 12 material classes.
- The generated viewer JavaScript passes Node syntax validation.
- A localhost browser smoke test loaded the viewer and all 8 texture files with HTTP 200 responses.

## Source-photo evidence assets

The evidence bundle contains crops for dark charcoal wall, fluted light wood, white marble-look panel, white marble-look console, light floor tile, beige roller blind, dark wood door, and bed textile. Each asset records its source filename and normalized crop rectangle in `material_evidence.json`.

## Result

The room geometry is unchanged. The viewer now applies source-photo textures to the structured shell, TV-wall primitives, openings, bed, and selected furniture. It remains a deliberately simple WebGL renderer: textures are sampled on primitive faces with basic directional lighting and roughness sheen. The result is a source-grounded appearance experiment, not calibrated photogrammetric texture projection or full PBR.

## Known limitations

- Crop-to-face UVs are generic `[0,1]` mappings; they are not camera-calibrated.
- One evidence crop can repeat on several faces and may not preserve real-world scale.
- The renderer has no normal/roughness maps, tone mapping, or physically calibrated lighting yet.
- Photo-derived crops include lighting from the capture and therefore are not fully illumination-neutral.
- The browser viewer is intentionally self-contained and uses no external Three.js dependency.

## Acceptance decision

`proceed`: the material layer is now source-photo-derived, reproducible, independently reloadable, and visible on the actual 3D geometry. The next refinement should improve face-specific UV orientation and lighting/PBR parameters before attempting photorealistic material matching.
