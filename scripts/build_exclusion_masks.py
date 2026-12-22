#!/usr/bin/env python3
"""Build conservative registration and structural masks from feature evidence.

The masks deliberately have different semantics:

* registration masks remove only objects known to damage camera alignment;
* structural masks remove movable objects from architectural plane fitting.

This script does not claim to detect every item such as clothing. Unknown
regions remain review-required instead of being silently erased.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


MOVABLE_FROM_EVIDENCE = {"chair", "table", "bed", "tv", "media_console", "blinds"}
REGISTRATION_EXCLUDE = {"person", "pet", "motion", "clothing", "loose_clutter"} | MOVABLE_FROM_EVIDENCE
ARCHITECTURAL = {"wall", "floor", "ceiling", "false_ceiling", "door", "window", "tv_panel", "bookshelf"}
REVIEW_CATEGORIES = {"storage_cabinet_candidate", "dark_rect_candidate"}


def polygon_points(region: dict, width: int, height: int) -> np.ndarray:
    return np.array([[round(x * width), round(y * height)] for x, y in region["polygon"]], dtype=np.int32)


def fill_region(mask: np.ndarray, region: dict, value: int) -> None:
    height, width = mask.shape[:2]
    cv2.fillPoly(mask, [polygon_points(region, width, height)], value)


def draw_overlay(image: np.ndarray, regions: list[dict], output: Path) -> None:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for region in regions:
        points = polygon_points(region, width, height)
        disposition = region["disposition"]
        if disposition == "exclude_from_structure":
            color, alpha = (0, 0, 255), 0.35
            label = f"EXCLUDE {region['category']}"
        elif disposition == "review_required":
            color, alpha = (0, 190, 255), 0.28
            label = f"REVIEW {region['category']}"
        else:
            color, alpha = (0, 180, 0), 0.16
            label = f"KEEP {region['category']}"
        layer = canvas.copy()
        cv2.fillPoly(layer, [points], color)
        cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, canvas)
        cv2.polylines(canvas, [points], True, color, 3, cv2.LINE_AA)
        x, y = points[0]
        cv2.putText(canvas, label, (int(x) + 6, int(y) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (16, 16), (760, 78), (15, 20, 28), -1)
    cv2.putText(canvas, "Try 3 · structural exclusion review", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 248, 252), 2, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> int:
    parser = argparse.ArgumentParser(description="Build conservative exclusion and structural masks")
    parser.add_argument("input", type=Path, help="Frozen input bundle")
    parser.add_argument("output", type=Path, help="Try 3 output directory")
    args = parser.parse_args()
    started = time.time()
    evidence_path = args.output / "feature_evidence.json"
    report_path = args.output / "capture_report.json"
    if not evidence_path.exists() or not report_path.exists():
        raise SystemExit("Expected capture_report.json and feature_evidence.json; run the audit and segmentation pass first")
    evidence = json.loads(evidence_path.read_text())
    report = json.loads(report_path.read_text())
    image_dir = args.input / "images"
    paths = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.jpeg")) + sorted(image_dir.glob("*.png"))
    by_image: dict[str, list[dict]] = {path.name: [] for path in paths}
    for source in evidence.get("regions", []):
        by_image.setdefault(source["source_image"], []).append(source)

    registration_dir = args.output / "registration_masks"
    structural_dir = args.output / "structural_masks"
    overlay_dir = args.output / "exclusion_overlays"
    records: list[dict] = []
    automatic_exclusions = 0
    review_count = 0
    registration_suppressed = 0

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        height, width = image.shape[:2]
        registration_mask = np.full((height, width), 255, dtype=np.uint8)
        structural_mask = np.full((height, width), 255, dtype=np.uint8)
        image_regions = []
        for source in by_image.get(path.name, []):
            category = source["category"]
            if category in MOVABLE_FROM_EVIDENCE:
                disposition = "exclude_from_structure"
                reason = "movable object; retain as a separate feature but exclude from architectural fitting"
                fill_region(structural_mask, source, 0)
                automatic_exclusions += 1
            elif category in REVIEW_CATEGORIES:
                disposition = "review_required"
                reason = "ambiguous candidate; do not erase without human confirmation"
                review_count += 1
            else:
                disposition = "preserve_structural_evidence"
                reason = "architectural or attached feature evidence"
            if category in REGISTRATION_EXCLUDE:
                fill_region(registration_mask, source, 0)
                registration_suppressed += 1
            record = {
                "source_image": path.name,
                "category": category,
                "instance_id": source.get("instance_id"),
                "polygon": source["polygon"],
                "confidence": source.get("confidence"),
                "disposition": disposition,
                "reason": reason,
                "registration_suppressed": category in REGISTRATION_EXCLUDE,
            }
            image_regions.append(record)
            records.append(record)
        registration_dir.mkdir(parents=True, exist_ok=True)
        structural_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(registration_dir / f"{path.stem}.png"), registration_mask)
        cv2.imwrite(str(structural_dir / f"{path.stem}.png"), structural_mask)
        draw_overlay(image, image_regions, overlay_dir / path.name)

    output = {
        "schema_version": "0.1",
        "engine": "evidence_driven_conservative_exclusion_masks",
        "input_manifest": str(args.input / "manifest.json"),
        "capture_report": str(report_path),
        "image_count": len(paths),
        "regions": records,
        "automatic_structural_exclusions": automatic_exclusions,
        "review_required_regions": review_count,
        "registration_suppressed_regions": registration_suppressed,
        "mask_semantics": {
            "registration_masks": "255 means usable for camera alignment; 0 means suppressed",
            "structural_masks": "255 means allowed in architectural fitting; 0 means excluded as movable evidence",
        },
        "limitations": [
            "No clothing, people, pets, or loose-clutter detector is installed in this deterministic pass.",
            "Detected movable categories are excluded from both registration and structural fitting, but preserved in feature evidence.",
            "Ambiguous dark rectangles and storage candidates remain review-required.",
            "Masks do not prove a semantic category; they are inspectable evidence for the next alignment/fitting stage.",
        ],
        "status": "review_required" if review_count else "proceed",
        "runtime_seconds": round(time.time() - started, 3),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "exclusion_evidence.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"status": output["status"], "image_count": len(paths), "automatic_structural_exclusions": automatic_exclusions, "review_required_regions": review_count, "registration_suppressed_regions": registration_suppressed, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
