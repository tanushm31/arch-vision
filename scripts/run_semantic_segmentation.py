#!/usr/bin/env python3
"""Run generalized semantic segmentation for room-photo evidence.

The runner has no image-name, room-shape, or coordinate-specific logic. It
uses a semantic segmentation checkpoint and exports evidence for every image.
It is intentionally separate from the structured room model: evidence must be
reviewed and validated before it can be lifted into geometry.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


# These are generalized ontology aliases, not room-specific rules. The model's
# ADE20K labels are mapped into the product vocabulary when a label exists.
LABEL_ALIASES = {
    "wall": {"wall"},
    "floor": {"floor"},
    "ceiling": {"ceiling"},
    "door": {"door"},
    "window": {"window"},
    "bed": {"bed"},
    "table": {"table", "desk"},
    "chair": {"chair"},
    "bookshelf": {"bookcase", "bookshelf"},
    "cabinet": {"cabinet", "wardrobe", "chest of drawers"},
    "television": {"television", "tv"},
}


def canonical_category(label: str) -> str | None:
    normalized = " ".join(label.lower().replace("_", " ").split())
    for category, aliases in LABEL_ALIASES.items():
        if normalized in aliases:
            return category
    return None


def polygon_from_mask(mask: np.ndarray, width: int, height: int) -> list[list[float]] | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.5, 0.004 * cv2.arcLength(contour, True))
    simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(simplified) < 3:
        return None
    return [[round(float(x) / max(width - 1, 1), 6), round(float(y) / max(height - 1, 1), 6)] for x, y in simplified]


def write_overlay(image: np.ndarray, records: list[dict], path: Path) -> None:
    colors = {
        "wall": (80, 150, 255), "floor": (80, 220, 130), "ceiling": (220, 180, 80),
        "door": (40, 80, 255), "window": (0, 220, 255), "bed": (90, 100, 240),
        "table": (50, 200, 240), "chair": (110, 220, 180), "bookshelf": (255, 110, 190),
        "cabinet": (180, 120, 255), "television": (40, 40, 40),
    }
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for record in records:
        polygon = np.round(np.asarray(record["polygon"]) * [width - 1, height - 1]).astype(np.int32)
        color = colors.get(record["category"], (255, 255, 255))
        layer = canvas.copy()
        cv2.fillPoly(layer, [polygon], color)
        canvas = cv2.addWeighted(layer, 0.28, canvas, 0.72, 0)
        cv2.polylines(canvas, [polygon], True, color, 3, cv2.LINE_AA)
        x, y = polygon[0]
        cv2.putText(canvas, f"{record['category']} {record['confidence']:.2f}", (int(x) + 5, max(24, int(y) - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a generalized semantic segmentation checkpoint on room images")
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="Intel/dpt-large-ade")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--min-area", type=float, default=0.002)
    args = parser.parse_args()

    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    except ImportError as exc:
        raise SystemExit(
            "Semantic segmentation dependencies are not installed. Run this runner in the pinned Colab adapter "
            "or install torch, transformers, and pillow in the selected environment."
        ) from exc

    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    else:
        device_name = args.device
    device = torch.device(device_name)
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForSemanticSegmentation.from_pretrained(args.model).to(device).eval()
    id_to_label = {int(key): str(value) for key, value in model.config.id2label.items()}

    image_paths = sorted(path for path in args.images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    evidence_dir = args.output / "semantic_segmentation_overlays"
    records: list[dict] = []
    image_status: list[dict] = []
    started = time.time()
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        logits = torch.nn.functional.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)[0]
        probabilities = torch.softmax(logits, dim=0).cpu().numpy()
        labels = probabilities.argmax(axis=0)
        image_records: list[dict] = []
        for model_id, label in id_to_label.items():
            category = canonical_category(label)
            if category is None:
                continue
            mask = labels == model_id
            total = float(mask.mean())
            if not mask.any() or total < args.min_area:
                continue
            components = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for component_index in range(1, components[0]):
                x, y, component_width, component_height, area = components[2][component_index]
                area_fraction = float(area) / float(width * height)
                if area_fraction < args.min_area:
                    continue
                component_mask = np.zeros_like(mask, dtype=np.uint8)
                component_mask[components[1] == component_index] = 1
                polygon = polygon_from_mask(component_mask, width, height)
                if polygon is None:
                    continue
                confidence = float(probabilities[model_id][component_mask.astype(bool)].mean())
                record = {
                    "schema_version": "0.2",
                    "instance_id": f"{image_path.stem}_{category}_{component_index:02d}",
                    "source_image": image_path.name,
                    "category": category,
                    "polygon": polygon,
                    "confidence": round(confidence, 4),
                    "method": "semantic_segmentation_checkpoint",
                    "model": args.model,
                    "model_label": label,
                    "area_fraction": round(area_fraction, 6),
                    "status": "proposed",
                    "mask_representation": "normalized_polygon",
                }
                image_records.append(record)
        records.extend(image_records)
        write_overlay(cv2.imread(str(image_path), cv2.IMREAD_COLOR), image_records, evidence_dir / image_path.name)
        image_status.append({"source_image": image_path.name, "status": "detected" if image_records else "not_detected", "record_count": len(image_records)})

    categories = sorted({record["category"] for record in records})
    payload = {
        "schema_version": "0.2",
        "engine": "semantic_segmentation_checkpoint",
        "model": args.model,
        "device": device_name,
        "image_count": len(image_paths),
        "region_count": len(records),
        "categories": categories,
        "images": image_status,
        "regions": records,
        "limitations": [
            "Semantic masks are proposals and require review before geometry lifting.",
            "ADE20K labels do not cover every renovation-specific class, such as false-ceiling tray or TV panel layers.",
            "Thin, occluded, or partially visible openings may require a promptable instance-segmentation review pass.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "feature_evidence.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.output / "segmentation_metadata.json").write_text(json.dumps({"engine": payload["engine"], "model": args.model, "device": device_name, "runtime_seconds": round(time.time() - started, 3), "image_count": len(image_paths), "region_count": len(records), "categories": categories}, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "image_count": len(image_paths), "region_count": len(records), "categories": categories, "device": device_name}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
