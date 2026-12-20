#!/usr/bin/env python3
"""Lift Try 2 feature evidence into 3D primitives and evaluate confidence."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import build_room_model


GEOMETRY_FIT = {
    "false_ceiling": 0.76,
    "tv_panel": 0.91,
    "tv": 0.94,
    "media_console": 0.83,
    "bookshelf": 0.78,
    "bed": 0.62,
    "table": 0.58,
    "chair": 0.55,
    "window": 0.81,
    "door": 0.84,
    "blinds": 0.69,
}


FEATURE_MAP = {
    "false_ceiling": "false_ceiling_tray",
    "tv_panel": "tv_panel",
    "tv": "tv",
    "media_console": "media_console",
    "bookshelf": "bookshelf",
    "bed": "bed",
    "table": "projector_table",
    "chair": "room_chair_group",
    "blinds": "window_blinds",
}


def score(category: str, records: list[dict], image_count: int) -> dict:
    confidence = sum(float(item["confidence"]) for item in records) / max(1, len(records))
    images = sorted({item["source_image"] for item in records})
    # Three or more independent views is a useful POC-level support threshold;
    # this is not a metric accuracy estimate.
    support = min(1.0, len(images) / 3.0)
    fit = GEOMETRY_FIT.get(category, 0.45)
    occlusion_penalty = 0.08 if category in {"bed", "table", "chair"} else 0.0
    proxy = max(0.0, min(1.0, 0.55 * confidence + 0.25 * support + 0.20 * fit - occlusion_penalty))
    return {
        "category": category,
        "source_images": images,
        "source_view_count": len(images),
        "evidence_confidence": round(confidence, 3),
        "multi_view_support": round(support, 3),
        "primitive_fit_confidence": round(fit, 3),
        "accuracy_proxy": round(proxy, 3),
        "accuracy_interpretation": "evidence/modeling confidence proxy; not a measured dimensional error",
        "status": "modeled" if category in FEATURE_MAP or category in {"window", "door"} else "not_modeled",
    }


def add_or_replace(features: list[dict], feature: dict) -> None:
    features[:] = [item for item in features if item.get("id") != feature["id"]]
    features.append(feature)


def main() -> int:
    parser = argparse.ArgumentParser(description="Lift segmented room features into 3D and evaluate confidence")
    parser.add_argument("output", type=Path, help="Try 2 output directory")
    args = parser.parse_args()
    started = time.time()
    model_path = args.output / "room_model.json"
    evidence_path = args.output / "feature_evidence.json"
    if not model_path.exists() or not evidence_path.exists():
        raise RuntimeError("Run build_room_model.py and segment_room_features.py first")
    model = json.loads(model_path.read_text())
    evidence = json.loads(evidence_path.read_text())
    by_category: dict[str, list[dict]] = defaultdict(list)
    for item in evidence["regions"]:
        by_category[item["category"]].append(item)

    # Add an explicit rounded-tray approximation for the visible false ceiling.
    add_or_replace(model["features"], build_room_model.box(
        "false_ceiling_tray", "false ceiling tray", [0.0, 2.35, 2.69], [4.55, 3.1, 0.14], [224, 219, 207],
        0.76, ["image_001.jpg", "image_014.jpg", "image_018.jpg"], "ceiling",
    ) | {"geometry_form": "rounded_rectangle_extrusion", "cove_gap": 0.12})
    add_or_replace(model["features"], build_room_model.box(
        "window_blinds", "window blinds", [2.79, 3.28, 1.62], [0.06, 1.82, 1.65], [184, 173, 146],
        0.69, ["image_001.jpg", "image_009.jpg"], "wall_right",
    ) | {"geometry_form": "slatted_plane"})
    # Split the visually distinct TV-wall zones so material experiments can be
    # applied to actual surfaces rather than one generic panel colour.
    add_or_replace(model["features"], build_room_model.box(
        "tv_back_board", "smaller TV back board", [0.0, -0.14, 1.55], [2.72, 0.10, 1.52], [180, 145, 108], 0.70,
        ["image_018.jpg", "image_014.jpg"], "wall_front",
    ) | {"geometry_form": "flat_wall_panel", "material_zone": "smaller_tv_back_board"})

    evaluations = []
    for category, records in sorted(by_category.items()):
        evaluation = score(category, records, evidence["image_count"])
        if category in FEATURE_MAP:
            evaluation["model_id"] = FEATURE_MAP[category]
            evaluation["modeling_method"] = "parametric primitive anchored to room shell"
        elif category in {"window", "door"}:
            evaluation["model_id"] = "window_right" if category == "window" else "opening_right_entry"
            evaluation["modeling_method"] = "opening attached to wall plane"
        elif category == "storage_cabinet_candidate":
            evaluation["status"] = "review_required"
            evaluation["reason"] = "ambiguous with a dark door/built-in; not promoted to geometry"
        elif category in {"wall", "floor", "ceiling"}:
            evaluation["status"] = "shell_evidence"
            evaluation["reason"] = "already represented by room shell surfaces"
        elif category == "dark_rect_candidate":
            evaluation["status"] = "rejected_as_generic_candidate"
            evaluation["reason"] = "proposal retained for review but not promoted without semantic identity"
        evaluations.append(evaluation)

    # Attach confidence/evidence metadata to the modeled features and openings.
    evaluation_by_id = {item.get("model_id"): item for item in evaluations if item.get("model_id")}
    for feature in model["features"]:
        evaluation = evaluation_by_id.get(feature["id"])
        if evaluation:
            feature["model_evaluation"] = evaluation
    for opening in model["openings"]:
        evaluation = evaluation_by_id.get(opening["id"])
        if evaluation:
            opening["model_evaluation"] = evaluation
    model["feature_model_evaluation"] = {
        "schema_version": "0.1",
        "evaluation_type": "evidence_and_primitive_confidence_proxy",
        "ground_truth_note": "No measured room survey or object dimensions are available; scores are not dimensional accuracy claims.",
        "items": evaluations,
        "modeled_count": sum(item["status"] == "modeled" for item in evaluations),
        "review_required_count": sum(item["status"] == "review_required" for item in evaluations),
        "rejected_candidate_count": sum(item["status"] == "rejected_as_generic_candidate" for item in evaluations),
    }
    model["modeling_stage"] = "try2_feature_lift_v0.1"
    model["runtime_seconds_feature_lift"] = round(time.time() - started, 3)
    model_path.write_text(json.dumps(model, indent=2) + "\n")
    (args.output / "feature_model_evaluation.json").write_text(json.dumps(model["feature_model_evaluation"], indent=2) + "\n")
    build_room_model.write_preview(model, args.output / "room_model_preview.png")
    build_room_model.write_viewer(model, args.output / "viewer.html")
    metadata_path = args.output / "reconstruction_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata.update({"modeling_stage": model["modeling_stage"], "modeled_feature_count": model["feature_model_evaluation"]["modeled_count"], "review_required_count": model["feature_model_evaluation"]["review_required_count"], "feature_lift_runtime_seconds": model["runtime_seconds_feature_lift"]})
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"modeled_count": model["feature_model_evaluation"]["modeled_count"], "review_required_count": model["feature_model_evaluation"]["review_required_count"], "rejected_candidate_count": model["feature_model_evaluation"]["rejected_candidate_count"], "runtime_seconds": model["runtime_seconds_feature_lift"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
