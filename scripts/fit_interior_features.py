#!/usr/bin/env python3
"""Lift visible feature evidence into separate primitives on the Try 3 shell."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


FEATURE_CATEGORIES = {
    "tv_panel", "tv", "media_console", "bookshelf", "bed", "table", "chair", "blinds"
}
MOVABLE = {"bed", "table", "chair"}
ATTACHED = {"tv_panel", "tv", "media_console", "bookshelf", "blinds"}
FEATURE_LABELS = {
    "tv_panel": "TV panel",
    "tv": "television",
    "media_console": "media console",
    "bookshelf": "bookshelf",
    "bed": "bed",
    "table": "table",
    "chair": "chair group",
    "blinds": "window blinds",
}


def polygon_mask(polygon: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    points = np.round(np.asarray(polygon, dtype=np.float32) * [width - 1, height - 1]).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def sample(values: np.ndarray, limit: int = 12000) -> np.ndarray:
    if len(values) <= limit:
        return values
    return values[np.linspace(0, len(values) - 1, limit, dtype=np.int64)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit separate interior feature primitives")
    parser.add_argument("output", type=Path, help="Try 3 output directory")
    parser.add_argument("alignment", type=Path, help="Try 3 alignment directory")
    parser.add_argument("evidence", type=Path, help="feature_evidence.json")
    parser.add_argument("--prior-model", type=Path, default=None, help="Optional earlier structured model used as a geometry prior")
    args = parser.parse_args()

    model_path = args.output / "room_model.json"
    shell_meta = json.loads((args.output / "shell_fit_metadata.json").read_text())
    model = json.loads(model_path.read_text())
    prior_model = json.loads(args.prior_model.read_text()) if args.prior_model and args.prior_model.exists() else None
    evidence = json.loads(args.evidence.read_text())
    transform = shell_meta["transform"]
    origin = np.asarray(transform["origin_world"], dtype=np.float64)
    basis = np.asarray(transform["basis_columns_world"], dtype=np.float64)
    x_mid = (float(transform["x_low"]) + float(transform["x_high"])) / 2.0
    y_low = float(transform["y_low"])
    floor_level = float(transform["floor_level"])
    width, depth, height = [float(model["dimensions"][key]) for key in ("width", "depth", "height")]
    half_width = width / 2.0
    prior_dims = prior_model.get("dimensions", {}) if prior_model else {}
    prior_features = {feature.get("id"): feature for feature in (prior_model or {}).get("features", [])}
    by_image: dict[str, list[dict[str, object]]] = defaultdict(list)
    for region in evidence["regions"]:
        if region["category"] in FEATURE_CATEGORIES:
            by_image[str(region["source_image"])].append(region)

    points_by_category: dict[str, list[np.ndarray]] = defaultdict(list)
    source_by_category: dict[str, set[str]] = defaultdict(set)
    evidence_confidence: dict[str, list[float]] = defaultdict(list)
    for path in sorted(args.alignment.glob("image_*_alignment.npz")):
        image_name = path.name.replace("_alignment.npz", ".jpg")
        data = np.load(path)
        points = np.asarray(data["points"], dtype=np.float64)
        structural = np.asarray(data["structural_mask"], dtype=bool)
        finite = np.isfinite(points).all(axis=-1)
        for region in by_image.get(image_name, []):
            category = str(region["category"])
            mask = polygon_mask(region["polygon"], points.shape[:2]) & finite
            # Movable features may be excluded from structural masks, but their
            # own primitive can still use the full visible point evidence.
            if category not in MOVABLE:
                mask &= structural
            selected = sample(points[mask])
            if len(selected):
                local = (selected - origin) @ basis
                local[:, 0] -= x_mid
                local[:, 1] -= y_low
                local[:, 2] -= floor_level
                points_by_category[category].append(local)
                source_by_category[category].add(image_name)
                evidence_confidence[category].append(float(region["confidence"]))

    features: list[dict[str, object]] = []
    evaluations: list[dict[str, object]] = []
    for category in sorted(FEATURE_CATEGORIES):
        if not points_by_category.get(category):
            evaluations.append({"category": category, "status": "review_required", "reason": "No liftable pixels survived the evidence and mask filters."})
            continue
        local = np.concatenate(points_by_category[category], axis=0)
        pmin, pmax = np.percentile(local, [5, 95], axis=0)
        center = (pmin + pmax) / 2.0
        size = pmax - pmin
        source_images = sorted(source_by_category[category])
        confidence = float(np.mean(evidence_confidence[category]))
        identifier = {"tv_panel": "tv_panel", "tv": "tv", "media_console": "media_console", "bookshelf": "bookshelf", "bed": "bed", "table": "projector_table", "chair": "room_chair_group", "blinds": "window_blinds"}[category]
        prior = prior_features.get(identifier)
        raw_lift_bbox = {"min": [round(float(v), 5) for v in pmin], "max": [round(float(v), 5) for v in pmax]}
        if prior and prior_dims.get("width") and prior_dims.get("depth") and prior_dims.get("height"):
            prior_center = np.asarray(prior["center"], dtype=np.float64)
            prior_size = np.asarray(prior["size"], dtype=np.float64)
            center = prior_center * np.array([width / float(prior_dims["width"]), depth / float(prior_dims["depth"]), height / float(prior_dims["height"])])
            size = prior_size * np.array([width / float(prior_dims["width"]), depth / float(prior_dims["depth"]), height / float(prior_dims["height"])])
            confidence *= 0.9
        if category in ATTACHED:
            distances = np.array([abs(center[0] + half_width), abs(center[0] - half_width), abs(center[1]), abs(center[1] - depth)])
            side_index = int(np.argmin(distances))
            prior_wall = (prior or {}).get("attached_wall")
            wall_id = {"wall_left": "wall_west", "wall_right": "wall_east", "wall_front": "wall_south", "wall_back": "wall_north"}.get(prior_wall, ["wall_west", "wall_east", "wall_south", "wall_north"][side_index])
            side_index = {"wall_west": 0, "wall_east": 1, "wall_south": 2, "wall_north": 3}[wall_id]
            if side_index == 0:
                size = np.array([0.10, max(0.15, min(size[1], depth)), max(0.15, min(size[2], height))])
                center = np.array([-half_width + 0.10, np.clip(center[1], 0.0, depth), np.clip(center[2], 0.05, height - 0.05)])
            elif side_index == 1:
                size = np.array([0.10, max(0.15, min(size[1], depth)), max(0.15, min(size[2], height))])
                center = np.array([half_width - 0.10, np.clip(center[1], 0.0, depth), np.clip(center[2], 0.05, height - 0.05)])
            elif side_index == 2:
                size = np.array([max(0.15, min(size[0], width)), 0.10, max(0.15, min(size[2], height))])
                center = np.array([np.clip(center[0], -half_width, half_width), 0.10, np.clip(center[2], 0.05, height - 0.05)])
            else:
                size = np.array([max(0.15, min(size[0], width)), 0.10, max(0.15, min(size[2], height))])
                center = np.array([np.clip(center[0], -half_width, half_width), depth - 0.10, np.clip(center[2], 0.05, height - 0.05)])
            attached_wall = wall_id
        else:
            attached_wall = None
            max_size = {"bed": np.array([3.2, 3.2, 1.25]), "table": np.array([1.6, 1.6, 1.7]), "chair": np.array([1.4, 1.4, 1.5])}[category]
            size = np.minimum(np.maximum(size, np.array([0.15, 0.15, 0.15])), max_size)
            center = np.array([np.clip(center[0], -half_width + size[0] / 2, half_width - size[0] / 2), np.clip(center[1], size[1] / 2, depth - size[1] / 2), np.clip(center[2], size[2] / 2, height - size[2] / 2)])

        features.append({
            "id": identifier,
            "type": "box",
            "label": FEATURE_LABELS[category],
            "center": [round(float(v), 5) for v in center],
            "size": [round(float(v), 5) for v in size],
            "color": [210, 198, 180] if category not in {"tv", "blinds"} else [28, 34, 42] if category == "tv" else [180, 170, 145],
            "confidence": round(max(0.35, min(0.9, confidence * 0.72 + min(1.0, len(source_images) / 3) * 0.18)), 3),
            "evidence_images": source_images,
            "attached_wall": attached_wall,
            "movable": category in MOVABLE,
            "structural_essential": category not in MOVABLE,
            "filter_disposition": "exclude_from_structure" if category in MOVABLE else "preserve_structural",
            "geometry_form": "evidence_lifted_box",
            "geometry_prior": "scaled_try2_feature" if prior else "none",
            "raw_lift_bbox": raw_lift_bbox,
        })
        evaluations.append({
            "category": category,
            "model_id": identifier,
            "status": "modeled",
            "source_images": source_images,
            "source_view_count": len(source_images),
            "evidence_confidence": round(confidence, 3),
            "confidence_interpretation": "evidence and primitive-fit proxy, not measured dimensional accuracy",
            "movable_separate_from_shell": category in MOVABLE,
        })

    for ambiguous in ("dark_rect_candidate", "storage_cabinet_candidate"):
        count = sum(1 for region in evidence["regions"] if region["category"] == ambiguous)
        if count:
            evaluations.append({
                "category": ambiguous,
                "status": "review_required",
                "evidence_region_count": count,
                "reason": "The photo evidence does not distinguish a durable built-in from a dark object or opening with sufficient confidence.",
            })

    model["features"] = [feature for feature in model.get("features", []) if feature.get("id") == "false_ceiling_tray"] + features
    model["feature_model_evaluation"] = {
        "schema_version": "0.2",
        "evaluation_type": "try3_lifted_feature_confidence_proxy",
        "items": evaluations,
        "modeled_count": sum(item.get("status") == "modeled" for item in evaluations),
        "review_required_count": sum(item.get("status") == "review_required" for item in evaluations),
        "movable_categories": sorted(MOVABLE),
        "note": "Movable objects are separate feature primitives and are never merged into architectural surfaces.",
    }
    model["modeling_stage"] = "try3_interior_feature_lift_v0.1"
    model_path.write_text(json.dumps(model, indent=2) + "\n")
    (args.output / "feature_model_evaluation.json").write_text(json.dumps(model["feature_model_evaluation"], indent=2) + "\n")
    print(json.dumps({"modeled_count": model["feature_model_evaluation"]["modeled_count"], "review_required_count": model["feature_model_evaluation"]["review_required_count"], "features": [f["id"] for f in features]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
