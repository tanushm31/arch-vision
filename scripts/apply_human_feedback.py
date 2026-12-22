#!/usr/bin/env python3
"""Apply exported human review to a Try 3 model without inventing geometry."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


ITEM_RE = re.compile(r"^-\s+([^|]+?)\s+\|\s+([^|]+?)\s+\|\s+visible=(true|false)\s+\|\s+wrong=(true|false)\s+\|\s*(.*)$")


def parse_feedback(path: Path) -> dict:
    lines = path.read_text().splitlines()
    general = ""
    items: list[dict] = []
    camera_view = ""
    for line in lines:
        if line.startswith("Camera view:"):
            camera_view = line.split(":", 1)[1].strip()
        elif line.startswith("General notes:"):
            general = line.split(":", 1)[1].strip()
        else:
            match = ITEM_RE.match(line)
            if match:
                identifier, label, visible, wrong, comment = match.groups()
                items.append({
                    "id": identifier.strip(),
                    "label": label.strip(),
                    "visible": visible == "true",
                    "marked_wrong": wrong == "true",
                    "comment": comment.strip() if comment.strip() != "(no comment)" else "",
                })
    return {"camera_view": camera_view, "general_notes": general, "items": items}


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply room feedback conservatively")
    parser.add_argument("model", type=Path)
    parser.add_argument("feedback", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    model = json.loads(args.model.read_text())
    feedback = parse_feedback(args.feedback)
    by_id = {item["id"]: item for item in feedback["items"]}
    rejected_openings = []
    active_openings = []
    opening_candidates = list(model.get("openings", [])) + list(model.get("rejected_opening_candidates", []))
    for opening in opening_candidates:
        review = by_id.get(opening["id"])
        if review and review["marked_wrong"]:
            rejected = dict(opening)
            rejected.update({
                "active": False,
                "status": "rejected_by_human_feedback",
                "rejection_reason": review["comment"] or "Marked wrong in human review.",
            })
            rejected_openings.append(rejected)
        else:
            active_openings.append(opening)
    model["openings"] = active_openings
    model["rejected_opening_candidates"] = rejected_openings

    for collection_name in ("surfaces", "features"):
        for element in model.get(collection_name, []):
            review = by_id.get(element["id"])
            if review:
                element["human_review"] = {
                    "marked_wrong": review["marked_wrong"],
                    "visible_in_review": review["visible"],
                    "comment": review["comment"],
                }
                if review["marked_wrong"]:
                    element["status"] = "review_required_human_feedback"

    for evaluation in model.get("feature_model_evaluation", {}).get("items", []):
        identifier = evaluation.get("model_id") or evaluation.get("category")
        review = by_id.get(identifier)
        if review and review["marked_wrong"]:
            evaluation["status"] = "review_required_human_feedback"
            evaluation["human_feedback_comment"] = review["comment"]

    model["human_feedback"] = {
        "schema_version": "0.1",
        "source_file": str(args.feedback),
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "camera_view": feedback["camera_view"],
        "general_notes": feedback["general_notes"],
        "items": feedback["items"],
        "policy": {
            "wrong_openings_removed_from_active_model": True,
            "reference_only_room_facts_not_used_as_geometry_inputs": True,
            "wrong_features_flagged_but_not_silently_rebuilt": True,
        },
    }
    model.setdefault("verification", {})["status"] = "human_feedback_applied"
    model["verification"]["human_review_required"] = True
    model.setdefault("evidence", {}).setdefault("limitations", []).append(
        "Human review rejected the first opening candidates; replacements require fresh structural evidence and are not inferred from review prose."
    )

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "room_model.json").write_text(json.dumps(model, indent=2) + "\n")
    (args.output / "room_feedback.json").write_text(json.dumps(model["human_feedback"], indent=2) + "\n")
    print(json.dumps({
        "active_openings": len(active_openings),
        "rejected_openings": [item["id"] for item in rejected_openings],
        "marked_wrong": [item["id"] for item in feedback["items"] if item["marked_wrong"]],
        "feedback_output": str(args.output / "room_feedback.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
