#!/usr/bin/env python3
"""Package the Try 3 structured model, visual evidence, and conceptual design metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Write Try 3 export bundle metadata")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = json.loads((args.output / "room_model.json").read_text())
    design = json.loads((args.output / "design_spec.json").read_text())
    visual = json.loads((args.output / "visual_twin_points.json").read_text())

    features = model.get("features", [])
    attached = [f["id"] for f in features if f.get("attached_to") or f.get("attached_wall")]
    movable = [f["id"] for f in features if f.get("movable")]
    artifacts = [
        "room_model.json",
        "viewer.html",
        "visual_twin_points.json",
        "visual_twin.html",
        "design_spec.json",
        "future_design.html",
        "reprojection_validation.json",
        "feature_model_evaluation.json",
    ]
    hashes = {name: sha256(args.output / name) for name in artifacts if (args.output / name).exists()}
    bundle = {
        "schema_version": "0.1",
        "kind": "home_renovation_poc_export",
        "status": "geometry_verified_conceptual_design",
        "stage_snapshot": {
            "current_stage": "existing_room_geometry",
            "next_stage": "renovation_design_review",
            "scale_status": model.get("scale_status", "approximate"),
        },
        "room_model": {
            "path": "room_model.json",
            "dimensions": model.get("dimensions"),
            "surface_count": len(model.get("surfaces", [])),
            "opening_count": len(model.get("openings", [])),
            "feature_count": len(features),
            "attached_feature_ids": attached,
            "movable_feature_ids": movable,
        },
        "visual_evidence": {
            "path": "visual_twin_points.json",
            "point_count": visual.get("point_count"),
            "source_point_count": visual.get("source_point_count"),
            "status": visual.get("status"),
        },
        "conceptual_design": {
            "path": "design_spec.json",
            "design_id": design.get("design_id"),
            "component": design.get("component"),
            "target_wall": design.get("target_wall"),
            "status": design.get("status"),
        },
        "bill_of_materials": [
            {
                "component": design.get("component"),
                "quantity": 1,
                "unit": "conceptual assembly",
                "dimensions_model_units": design.get("placement", {}).get("size"),
                "procurement_status": "not_ready; relative scale and material unresolved",
            }
        ],
        "artifacts": artifacts,
        "sha256": hashes,
        "limitations": [
            "Room dimensions are relative-scale approximations, not measured quantities.",
            "Visual twin is colored point evidence, not a photorealistic or procurement-grade model.",
            "The TV-panel design is conceptual and does not infer material, thickness, fasteners, or cut list.",
            "Hidden geometry and uncertain openings remain explicitly approximate.",
        ],
    }
    path = args.output / "export_bundle.json"
    path.write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps({"output": str(path), "artifacts": len(hashes), "features": len(features)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
