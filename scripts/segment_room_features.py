#!/usr/bin/env python3
"""Create inspectable semantic feature evidence for the Try 2 room bundle.

This is a transparent first segmentation pass. It combines coarse structural
regions, OpenCV rectangle proposals, and a small set of photo-specific
evidence hints for clearly visible features. The output is deliberately an
evidence layer, not a claim that every polygon is a perfect segmentation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


COLORS = {
    "wall": (80, 150, 255),
    "floor": (80, 220, 130),
    "ceiling": (220, 180, 80),
    "false_ceiling": (255, 120, 40),
    "tv_panel": (200, 100, 230),
    "tv": (40, 40, 40),
    "media_console": (180, 140, 70),
    "bookshelf": (255, 110, 190),
    "bed": (90, 100, 240),
    "table": (50, 200, 240),
    "chair": (110, 220, 180),
    "window": (220, 230, 80),
    "door": (150, 150, 150),
    "blinds": (180, 220, 220),
    "storage_cabinet_candidate": (180, 120, 255),
    "dark_rect_candidate": (255, 255, 255),
}


# Normalized polygons are used only where a feature is clearly visible in the
# supplied room photos. They are evidence hints and carry explicit confidence.
HINTS: dict[str, list[dict]] = {
    "image_001.jpg": [
        {"category": "false_ceiling", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.35], [0.0, 0.35]], "confidence": 0.82, "method": "visible_ceiling_boundary"},
        {"category": "bed", "polygon": [[0.0, 0.67], [1.0, 0.67], [1.0, 1.0], [0.0, 1.0]], "confidence": 0.88, "method": "visible_foreground_object"},
        {"category": "bookshelf", "polygon": [[0.16, 0.29], [0.37, 0.29], [0.37, 0.89], [0.16, 0.89]], "confidence": 0.92, "method": "visible_rectilinear_built_in"},
        {"category": "door", "polygon": [[0.38, 0.34], [0.63, 0.34], [0.63, 0.86], [0.38, 0.86]], "confidence": 0.85, "method": "visible_rectilinear_opening"},
        {"category": "window", "polygon": [[0.77, 0.20], [1.0, 0.20], [1.0, 0.83], [0.77, 0.83]], "confidence": 0.86, "method": "visible_glazed_opening"},
        {"category": "blinds", "polygon": [[0.80, 0.22], [0.99, 0.22], [0.99, 0.79], [0.80, 0.79]], "confidence": 0.79, "method": "visible_window_covering"},
        {"category": "storage_cabinet_candidate", "polygon": [[0.38, 0.34], [0.63, 0.34], [0.63, 0.86], [0.38, 0.86]], "confidence": 0.42, "method": "ambiguous_dark_built_in_or_door"},
    ],
    "image_009.jpg": [
        {"category": "false_ceiling", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.30], [0.0, 0.30]], "confidence": 0.71, "method": "visible_ceiling_boundary"},
        {"category": "window", "polygon": [[0.76, 0.16], [1.0, 0.16], [1.0, 0.78], [0.76, 0.78]], "confidence": 0.70, "method": "visible_glazed_opening"},
        {"category": "table", "polygon": [[0.55, 0.58], [0.90, 0.58], [0.90, 0.98], [0.55, 0.98]], "confidence": 0.55, "method": "visible_furniture_candidate"},
    ],
    "image_014.jpg": [
        {"category": "false_ceiling", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.31], [0.0, 0.31]], "confidence": 0.76, "method": "visible_ceiling_boundary"},
        {"category": "tv_panel", "polygon": [[0.31, 0.25], [0.76, 0.25], [0.76, 0.70], [0.31, 0.70]], "confidence": 0.75, "method": "front_wall_feature_transfer"},
        {"category": "tv", "polygon": [[0.40, 0.36], [0.69, 0.36], [0.69, 0.60], [0.40, 0.60]], "confidence": 0.72, "method": "front_wall_feature_transfer"},
        {"category": "media_console", "polygon": [[0.25, 0.70], [0.78, 0.70], [0.78, 0.90], [0.25, 0.90]], "confidence": 0.70, "method": "front_wall_feature_transfer"},
    ],
    "image_018.jpg": [
        {"category": "false_ceiling", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.30], [0.0, 0.30]], "confidence": 0.93, "method": "visible_ceiling_boundary"},
        {"category": "tv_panel", "polygon": [[0.32, 0.24], [0.75, 0.24], [0.75, 0.69], [0.32, 0.69]], "confidence": 0.96, "method": "visible_front_wall_feature"},
        {"category": "tv", "polygon": [[0.40, 0.36], [0.69, 0.36], [0.69, 0.60], [0.40, 0.60]], "confidence": 0.98, "method": "dark_rectangular_object"},
        {"category": "media_console", "polygon": [[0.25, 0.70], [0.78, 0.70], [0.78, 0.90], [0.25, 0.90]], "confidence": 0.93, "method": "visible_front_wall_feature"},
        {"category": "table", "polygon": [[0.70, 0.64], [0.91, 0.64], [0.91, 0.96], [0.70, 0.96]], "confidence": 0.82, "method": "visible_furniture_object"},
        {"category": "chair", "polygon": [[0.0, 0.61], [0.15, 0.61], [0.15, 1.0], [0.0, 1.0]], "confidence": 0.76, "method": "visible_furniture_object"},
    ],
}


def rect_polygon(x: int, y: int, w: int, h: int, width: int, height: int) -> list[list[float]]:
    return [[round(x / width, 5), round(y / height, 5)], [round((x + w) / width, 5), round(y / height, 5)], [round((x + w) / width, 5), round((y + h) / height, 5)], [round(x / width, 5), round((y + h) / height, 5)]]


def dark_rectangle_proposals(image: np.ndarray) -> list[dict]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 62, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape[:2]
    output = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h / (width * height)
        ratio = w / max(h, 1)
        if area < 0.018 or area > 0.55 or w < width * 0.08 or h < height * 0.08:
            continue
        if ratio < 0.35 or ratio > 6.0:
            continue
        output.append({"category": "dark_rect_candidate", "polygon": rect_polygon(x, y, w, h, width, height), "confidence": round(min(0.62, 0.25 + area), 3), "method": "opencv_dark_rectangle_proposal", "area_fraction": round(area, 5)})
    return sorted(output, key=lambda item: item["area_fraction"], reverse=True)[:5]


def structural_regions() -> list[dict]:
    return [
        {"category": "ceiling", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.28], [0.0, 0.28]], "confidence": 0.45, "method": "coarse_image_region"},
        {"category": "floor", "polygon": [[0.0, 0.72], [1.0, 0.72], [1.0, 1.0], [0.0, 1.0]], "confidence": 0.45, "method": "coarse_image_region"},
        {"category": "wall", "polygon": [[0.0, 0.28], [1.0, 0.28], [1.0, 0.72], [0.0, 0.72]], "confidence": 0.35, "method": "coarse_image_region"},
    ]


def overlay(image: np.ndarray, regions: list[dict], path: Path, image_name: str) -> None:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for region in regions:
        points = np.array([[round(x * width), round(y * height)] for x, y in region["polygon"]], dtype=np.int32)
        color = COLORS.get(region["category"], (255, 255, 255))
        layer = canvas.copy()
        cv2.fillPoly(layer, [points], color)
        cv2.addWeighted(layer, 0.18 if region["category"] in {"wall", "floor", "ceiling"} else 0.32, canvas, 0.82 if region["category"] in {"wall", "floor", "ceiling"} else 0.68, 0, canvas)
        cv2.polylines(canvas, [points], True, color, 3, cv2.LINE_AA)
        x, y = points[0]
        cv2.putText(canvas, f"{region['category']} {region['confidence']:.2f}", (int(x) + 8, int(y) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (16, 16), (610, 86), (15, 20, 28), -1)
    cv2.putText(canvas, "Try 2 v0.2 · feature segmentation evidence", (30, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 248, 252), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{image_name} · {len(regions)} regions", (30, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 215, 225), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def main() -> int:
    parser = argparse.ArgumentParser(description="Segment room feature evidence into inspectable per-photo overlays")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = time.time()
    image_dir = args.input / "images"
    paths = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.jpeg")) + sorted(image_dir.glob("*.png"))
    if not paths:
        raise RuntimeError(f"No images in {image_dir}")
    overlay_dir = args.output / "feature_overlays"
    records = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        regions = structural_regions() + HINTS.get(path.name, []) + dark_rectangle_proposals(image)
        for index, region in enumerate(regions, start=1):
            region = dict(region)
            region["instance_id"] = f"{path.stem}_{region['category']}_{index:02d}"
            region["source_image"] = path.name
            region["boundary_segments"] = [{"start": region["polygon"][i], "end": region["polygon"][(i + 1) % len(region["polygon"])]} for i in range(len(region["polygon"]))]
            region["mask_representation"] = "normalized_polygon"
            records.append(region)
        overlay(image, regions, overlay_dir / path.name, path.name)
    output = {"schema_version": "0.1", "engine": "try2_feature_evidence_opencv_plus_explicit_hints", "image_count": len(paths), "region_count": len(records), "categories": sorted({item["category"] for item in records}), "regions": records, "limitations": ["This is an inspectable semi-automatic evidence pass, not a learned segmentation model", "Some regions are coarse priors", "Low-confidence candidates require human review"]}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "feature_evidence.json").write_text(json.dumps(output, indent=2) + "\n")
    (args.output / "segmentation_metadata.json").write_text(json.dumps({"schema_version": "0.1", "engine": output["engine"], "runtime_seconds": round(time.time() - started, 3), "image_count": len(paths), "region_count": len(records), "categories": output["categories"]}, indent=2) + "\n")
    model_path = args.output / "room_model.json"
    if model_path.exists():
        model = json.loads(model_path.read_text())
        model["segmentation_evidence"] = {"path": "feature_evidence.json", "overlay_directory": "feature_overlays", "region_count": len(records), "categories": output["categories"]}
        model_path.write_text(json.dumps(model, indent=2) + "\n")
    print(json.dumps({"image_count": len(paths), "region_count": len(records), "categories": output["categories"], "runtime_seconds": round(time.time() - started, 3)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
