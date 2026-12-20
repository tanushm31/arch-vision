#!/usr/bin/env python3
"""Assign deterministic, visually plausible material approximations to the Try 2 model.

This slice intentionally changes appearance metadata only. Geometry, feature IDs,
confidence scores, and evidence references remain untouched.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import build_room_model


CATALOG = {
    "dark_charcoal_wall": {"label": "source-photo dark charcoal wall", "kind": "source_photo", "base_color": [65, 64, 63], "roughness": 0.82, "pattern_scale": 1.0, "evidence_asset": "dark_charcoal_wall"},
    "fluted_light_wood": {"label": "source-photo fluted light wood", "kind": "source_photo", "base_color": [176, 130, 82], "roughness": 0.58, "pattern_scale": 1.0, "evidence_asset": "fluted_light_wood"},
    "white_marble": {"label": "source-photo white marble-look surface", "kind": "source_photo", "base_color": [222, 216, 202], "roughness": 0.46, "pattern_scale": 1.0, "evidence_asset": "white_marble_panel"},
    "white_marble_console": {"label": "source-photo marble-look console", "kind": "source_photo", "base_color": [218, 211, 195], "roughness": 0.52, "pattern_scale": 1.0, "evidence_asset": "white_marble_console"},
    "light_floor_tile": {"label": "source-photo light floor tile", "kind": "source_photo", "base_color": [210, 201, 184], "roughness": 0.62, "pattern_scale": 1.0, "evidence_asset": "light_floor_tile"},
    "beige_blind": {"label": "source-photo beige roller blind", "kind": "source_photo", "base_color": [174, 155, 128], "roughness": 0.82, "pattern_scale": 1.0, "evidence_asset": "beige_roller_blind"},
    "dark_wood": {"label": "source-photo dark wood", "kind": "source_photo", "base_color": [92, 61, 42], "roughness": 0.64, "pattern_scale": 1.0, "evidence_asset": "dark_wood_door"},
    "bed_textile": {"label": "source-photo bed textile", "kind": "source_photo", "base_color": [130, 69, 62], "roughness": 0.95, "pattern_scale": 1.0, "evidence_asset": "bed_textile"},
    "ceiling_paint": {"label": "warm white ceiling paint", "kind": "paint", "base_color": [238, 235, 226], "roughness": 0.92, "pattern_scale": 0.7},
    "dark_tv_glass": {"label": "dark TV glass", "kind": "glass", "base_color": [18, 26, 33], "roughness": 0.16, "pattern_scale": 1.0},
    "window_glass": {"label": "window glass", "kind": "glass", "base_color": [94, 150, 174], "roughness": 0.1, "pattern_scale": 1.0},
    "warm_paint": {"label": "fallback warm paint", "kind": "paint", "base_color": [180, 176, 170], "roughness": 0.88, "pattern_scale": 0.9},
}


SURFACE_ASSIGNMENTS = {
    "floor": ("light_floor_tile", 0.74, "source crop from image_018 floor"),
    "ceiling": ("ceiling_paint", 0.73, "bright ceiling / false-ceiling family"),
}

FEATURE_ASSIGNMENTS = {
    "tv_panel": ("fluted_light_wood", 0.82, "source crop from image_018 fluted TV-wall background"),
    "tv_back_board": ("white_marble", 0.82, "source crop from image_018 marble slab around TV"),
    "tv": ("dark_tv_glass", 0.94, "screen is a dark reflective plane"),
    "media_console": ("white_marble_console", 0.78, "source crop from image_018 lower console"),
    "bed": ("bed_textile", 0.72, "source crop from image_001 bedding"),
    "bookshelf": ("dark_wood", 0.58, "source-photo wood reference"),
    "projector_table": ("dark_wood", 0.54, "source-photo wood reference"),
    "room_chair_group": ("dark_wood", 0.35, "fallback source-photo dark material reference"),
    "false_ceiling_tray": ("ceiling_paint", 0.79, "same ceiling family with a brighter tray face"),
    "window_blinds": ("beige_blind", 0.82, "source crop from image_001 roller blind"),
}

OPENING_ASSIGNMENTS = {
    "opening_right_entry": ("dark_wood", 0.58, "source-photo dark door/wood reference"),
    "window_right": ("window_glass", 0.56, "window material is represented as reflective glass"),
    "door_back": ("dark_wood", 0.62, "source crop from image_001 door/wood"),
}


def assignment(target_type: str, target_id: str, material_id: str, confidence: float, rationale: str) -> dict:
    material = CATALOG[material_id]
    return {
        "target_type": target_type,
        "target_id": target_id,
        "material_id": material_id,
        "material_label": material["label"],
        "confidence": confidence,
        "rationale": rationale,
        "status": "approximate_experiment",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply material approximations to the structured Try 2 room model")
    parser.add_argument("output", type=Path, help="Try 2 output directory")
    args = parser.parse_args()
    started = time.time()
    model_path = args.output / "room_model.json"
    if not model_path.exists():
        raise RuntimeError("Run the room-model and feature-lift steps first")
    model = json.loads(model_path.read_text())
    assignments = []
    evidence_manifest_path = args.output / "material_evidence.json"
    evidence_manifest = json.loads(evidence_manifest_path.read_text()) if evidence_manifest_path.exists() else {"assets": {}}
    for material in CATALOG.values():
        asset_id = material.get("evidence_asset")
        if asset_id and asset_id in evidence_manifest.get("assets", {}):
            material["texture_path"] = evidence_manifest["assets"][asset_id]["path"]
            material["source_image"] = evidence_manifest["assets"][asset_id]["source_image"]
            material["source_crop"] = evidence_manifest["assets"][asset_id]["normalized_crop"]

    for surface in model["surfaces"]:
        default = ("dark_charcoal_wall", 0.70, "source-photo dark wall reference") if surface["type"] == "wall" else ("warm_paint", 0.42, "fallback paint approximation")
        material_id, confidence, rationale = SURFACE_ASSIGNMENTS.get(surface["id"], default)
        surface["material_id"] = material_id
        surface["material_confidence"] = confidence
        assignments.append(assignment("surface", surface["id"], material_id, confidence, rationale))

    for feature in model["features"]:
        material_id, confidence, rationale = FEATURE_ASSIGNMENTS.get(feature["id"], ("warm_paint", 0.35, "fallback appearance approximation"))
        feature["material_id"] = material_id
        feature["material_confidence"] = confidence
        assignments.append(assignment("feature", feature["id"], material_id, confidence, rationale))

    for opening in model["openings"]:
        material_id, confidence, rationale = OPENING_ASSIGNMENTS.get(opening["id"], ("warm_paint", 0.35, "fallback opening appearance approximation"))
        opening["material_id"] = material_id
        opening["material_confidence"] = confidence
        assignments.append(assignment("opening", opening["id"], material_id, confidence, rationale))

    material_layer = {
        "schema_version": "0.1",
        "pipeline_version": "material_experiments_v0.3_source_photo",
        "status": "approximate_materials_on_structured_geometry",
        "geometry_unchanged": True,
        "appearance_method": "source-photo crop evidence plus WebGL texture sampling",
        "exact_texture_claim": False,
        "catalog": CATALOG,
        "assignments": assignments,
        "limitations": [
            "Source crops are visual references from the frozen room bundle, not calibrated material scans.",
            "Texture projection and lighting remain approximate until a full Three.js/PBR renderer is integrated.",
            "Material confidence is separate from geometry confidence.",
        ],
    }
    model["materials"] = material_layer
    model["material_experiment_stage"] = "material_experiments_v0.3_source_photo"
    model["runtime_seconds_materials"] = round(time.time() - started, 3)
    model_path.write_text(json.dumps(model, indent=2) + "\n")
    (args.output / "material_catalog.json").write_text(json.dumps({"schema_version": "0.1", "catalog": CATALOG}, indent=2) + "\n")
    (args.output / "material_assignments.json").write_text(json.dumps({"schema_version": "0.1", "assignments": assignments}, indent=2) + "\n")
    build_room_model.write_preview(model, args.output / "room_model_preview.png")
    build_room_model.write_viewer(model, args.output / "viewer.html")
    metadata_path = args.output / "reconstruction_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata.update({"surface_count": len(model["surfaces"]), "feature_count": len(model["features"]), "opening_count": len(model["openings"]), "material_experiment_stage": model["material_experiment_stage"], "material_assignment_count": len(assignments), "material_runtime_seconds": model["runtime_seconds_materials"]})
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"material_assignment_count": len(assignments), "material_count": len(CATALOG), "runtime_seconds": model["runtime_seconds_materials"], "viewer": str(args.output / "viewer.html")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
