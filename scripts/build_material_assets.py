#!/usr/bin/env python3
"""Extract small source-photo material references for the material experiment.

The crop coordinates are evidence references into the frozen room photographs.
They are not material assignments by themselves; the manifest records where each
reference came from so the viewer and later review remain reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


CROPS = {
    "dark_charcoal_wall": ("image_018.jpg", (0.00, 0.16, 0.25, 0.58)),
    "fluted_light_wood": ("image_018.jpg", (0.27, 0.18, 0.325, 0.65)),
    "white_marble_panel": ("image_018.jpg", (0.34, 0.255, 0.75, 0.36)),
    "white_marble_console": ("image_018.jpg", (0.30, 0.715, 0.78, 0.80)),
    "light_floor_tile": ("image_018.jpg", (0.10, 0.84, 0.55, 0.98)),
    "beige_roller_blind": ("image_001.jpg", (0.78, 0.20, 0.98, 0.65)),
    "dark_wood_door": ("image_001.jpg", (0.00, 0.42, 0.24, 0.82)),
    "bed_textile": ("image_001.jpg", (0.05, 0.72, 0.68, 0.96)),
}


def crop_image(source: Path, bounds: tuple[float, float, float, float]) -> tuple[object, list[int]]:
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read source image: {source}")
    height, width = image.shape[:2]
    x0, y0, x1, y1 = bounds
    left, top = max(0, int(width * x0)), max(0, int(height * y0))
    right, bottom = min(width, int(width * x1)), min(height, int(height * y1))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        raise RuntimeError(f"Empty crop for {source.name}: {bounds}")
    return crop, [left, top, right, bottom]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build source-photo material reference crops")
    parser.add_argument("input", type=Path, help="prepared room input directory")
    parser.add_argument("output", type=Path, help="Try 2 output directory")
    args = parser.parse_args()
    asset_dir = args.output / "material_textures"
    asset_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": "0.1", "source": "room_001_frozen_photo_bundle", "assets": {}}
    for material_id, (filename, bounds) in CROPS.items():
        source = args.input / "images" / filename
        crop, pixel_bounds = crop_image(source, bounds)
        output = asset_dir / f"{material_id}.jpg"
        if not cv2.imwrite(str(output), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            raise RuntimeError(f"Could not write {output}")
        manifest["assets"][material_id] = {
            "path": f"material_textures/{output.name}",
            "source_image": filename,
            "normalized_crop": list(bounds),
            "pixel_crop": pixel_bounds,
            "width": int(crop.shape[1]),
            "height": int(crop.shape[0]),
        }
    manifest_path = args.output / "material_evidence.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"asset_count": len(manifest["assets"]), "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
