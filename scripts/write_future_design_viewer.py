#!/usr/bin/env python3
"""Create one bounded conceptual renovation preview without changing room_model.json."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from write_try3_geometry_viewer import write_viewer


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a conceptual TV-panel design preview")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    model_path = args.output / "room_model.json"
    model = json.loads(model_path.read_text())

    design = {
        "schema_version": "0.1",
        "kind": "design_spec",
        "status": "conceptual_design_only",
        "design_id": "tv_panel_preview_001",
        "target_wall": "wall_south",
        "component": "tv_panel",
        "placement": {"center": [0.0, 3.04, 1.22], "size": [3.45, 0.12, 1.72]},
        "material": {"class": "unresolved_wood_or_stone_look", "status": "not_assigned"},
        "limitations": [
            "Placement is approximate and relative-scale.",
            "This preview does not infer a material from the user's description.",
            "The design component is separate from captured-room evidence.",
        ],
    }
    (args.output / "design_spec.json").write_text(json.dumps(design, indent=2) + "\n")

    preview = copy.deepcopy(model)
    preview["features"] = list(preview.get("features", [])) + [{
        "id": "design_tv_panel_preview_001",
        "type": "box",
        "label": "CONCEPTUAL TV panel preview",
        "center": design["placement"]["center"],
        "size": design["placement"]["size"],
        "color": [116, 92, 70],
        "confidence": 1.0,
        "attached_to": "wall_south",
        "movable": False,
        "status": "conceptual_design_only",
        "evidence_images": [],
    }]
    output_path = args.output / "future_design.html"
    write_viewer(preview, output_path)
    html = output_path.read_text()
    html = html.replace("Try 3 — Neutral Room Geometry", "Try 3 — Conceptual Future Design")
    html = html.replace("Try 3 · Neutral room geometry", "Try 3 · Conceptual future design")
    html = html.replace(
        "Structured shell and approximate features from the photo alignment pass. This view intentionally has no materials.",
        "Structured room plus one conceptual TV-panel placement. The added component is not captured-room truth and has no material assigned.",
    )
    output_path.write_text(html)
    print(json.dumps({"design_spec": str(args.output / "design_spec.json"), "viewer": str(output_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
