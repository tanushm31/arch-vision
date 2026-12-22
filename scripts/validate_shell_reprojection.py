#!/usr/bin/env python3
"""Validate a fitted shell by classifying aligned pixels back onto shell faces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


SURFACE_COLORS = {
    "floor": (80, 150, 230),
    "ceiling": (220, 190, 90),
    "wall_south": (60, 210, 100),
    "wall_east": (210, 90, 180),
    "wall_north": (210, 150, 60),
    "wall_west": (90, 220, 220),
}


def polygon_mask(polygon: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    points = np.round(np.asarray(polygon, dtype=np.float32) * [width - 1, height - 1]).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate fitted shell against aligned pixel evidence")
    parser.add_argument("alignment", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("shell_metadata", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    model = json.loads(args.model.read_text())
    metadata = json.loads(args.shell_metadata.read_text())
    evidence = json.loads(args.evidence.read_text())
    transform = metadata["transform"]
    origin = np.asarray(transform["origin_world"], dtype=np.float64)
    basis = np.asarray(transform["basis_columns_world"], dtype=np.float64)
    x_mid = (float(transform["x_low"]) + float(transform["x_high"])) / 2.0
    y_low = float(transform["y_low"])
    floor_level = float(transform["floor_level"])
    dims = model["dimensions"]
    half_width, depth, height = dims["width"] / 2.0, dims["depth"], dims["height"]
    tolerance = max(0.08, min(dims.values()) * 0.08)
    by_image: dict[str, list[dict[str, object]]] = {}
    for region in evidence["regions"]:
        by_image.setdefault(str(region["source_image"]), []).append(region)

    overlay_dir = args.output / "reprojection_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, object]] = []
    for path in sorted(args.alignment.glob("image_*_alignment.npz")):
        image_name = path.name.replace("_alignment.npz", ".jpg")
        data = np.load(path)
        points = np.asarray(data["points"], dtype=np.float64)
        structural = np.asarray(data["structural_mask"], dtype=bool)
        valid = structural & np.isfinite(points).all(axis=-1)
        local = (points - origin) @ basis
        local[..., 0] -= x_mid
        local[..., 1] -= y_low
        local[..., 2] -= floor_level
        distances = np.stack(
            [
                np.abs(local[..., 2]),
                np.abs(local[..., 2] - height),
                np.abs(local[..., 0] + half_width),
                np.abs(local[..., 0] - half_width),
                np.abs(local[..., 1]),
                np.abs(local[..., 1] - depth),
            ],
            axis=-1,
        )
        labels = np.argmin(distances, axis=-1)
        nearest = np.min(distances, axis=-1)
        supported = valid & (nearest <= tolerance)
        shell_labels = ["floor", "ceiling", "wall_west", "wall_east", "wall_south", "wall_north"]

        image_path = args.images / image_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not load source image {image_path}")
        small = cv2.resize(image, (points.shape[1], points.shape[0]), interpolation=cv2.INTER_AREA)
        color = np.zeros_like(small)
        for label_index, label in enumerate(shell_labels):
            color[labels == label_index] = SURFACE_COLORS[label]
        blended = small.copy()
        blended[supported] = cv2.addWeighted(small[supported], 0.42, color[supported], 0.58, 0)
        blended[valid & ~supported] = cv2.addWeighted(small[valid & ~supported], 0.75, np.full_like(small[valid & ~supported], (45, 45, 45)), 0.25, 0)
        blended = cv2.resize(blended, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.putText(blended, f"Try 3 shell evidence · {image_name} · support {supported.mean():.1%}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.imwrite(str(overlay_dir / image_name), blended)

        report: dict[str, object] = {
            "image": image_name,
            "valid_pixel_fraction": round(float(valid.mean()), 4),
            "shell_support_fraction": round(float(supported.mean()), 4),
            "median_nearest_surface_distance": round(float(np.median(nearest[valid])), 5) if valid.any() else None,
            "surface_fractions": {label: round(float((supported & (labels == index)).sum() / max(int(supported.sum()), 1)), 4) for index, label in enumerate(shell_labels)},
        }
        category_agreement: dict[str, float] = {}
        for category in ("floor", "ceiling", "wall"):
            regions = [region for region in by_image.get(image_name, []) if region["category"] == category]
            if not regions:
                continue
            mask = np.zeros(points.shape[:2], dtype=bool)
            for region in regions:
                mask |= polygon_mask(region["polygon"], points.shape[:2])
            expected = labels == 0 if category == "floor" else labels == 1 if category == "ceiling" else np.isin(labels, [2, 3, 4, 5])
            compare = mask & valid
            category_agreement[category] = round(float((expected & compare).sum() / max(int(compare.sum()), 1)), 4)
        report["coarse_semantic_agreement"] = category_agreement
        reports.append(report)

    summary = {
        "schema_version": "0.1",
        "status": "reprojection_review_required",
        "image_count": len(reports),
        "mean_shell_support_fraction": round(float(np.mean([r["shell_support_fraction"] for r in reports])), 4),
        "mean_semantic_agreement": {
            category: round(float(np.mean([r["coarse_semantic_agreement"][category] for r in reports if category in r["coarse_semantic_agreement"]])), 4)
            for category in ("floor", "ceiling", "wall")
            if any(category in r["coarse_semantic_agreement"] for r in reports)
        },
        "tolerance": tolerance,
        "method": "pixel-aligned MapAnything point maps classified against fitted shell faces; no hidden camera reprojection claimed",
        "views": reports,
        "limitations": [
            "The semantic polygons are coarse and therefore agreement is a diagnostic, not a ground-truth score.",
            "The output tests the point-map-to-shell relationship; it does not recover missing viewpoints.",
            "Human inspection of reprojection_overlays remains required before feature fitting.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "reprojection_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("status", "image_count", "mean_shell_support_fraction", "mean_semantic_agreement", "tolerance")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
