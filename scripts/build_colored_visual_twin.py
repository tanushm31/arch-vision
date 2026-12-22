#!/usr/bin/env python3
"""Build a source-colored point-cloud visual twin without changing room_model.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a source-colored visual twin point sample")
    parser.add_argument("alignment", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("shell_metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-points", type=int, default=180000)
    args = parser.parse_args()

    meta = json.loads(args.shell_metadata.read_text())
    transform = meta["transform"]
    origin = np.asarray(transform["origin_world"], dtype=np.float64)
    basis = np.asarray(transform["basis_columns_world"], dtype=np.float64)
    x_mid = (float(transform["x_low"]) + float(transform["x_high"])) / 2.0
    y_low = float(transform["y_low"])
    floor_level = float(transform["floor_level"])

    point_chunks: list[np.ndarray] = []
    color_chunks: list[np.ndarray] = []
    source_counts: dict[str, int] = {}
    for path in sorted(args.alignment.glob("image_*_alignment.npz")):
        image_name = path.name.replace("_alignment.npz", ".jpg")
        source = cv2.imread(str(args.images / image_name), cv2.IMREAD_COLOR)
        if source is None:
            raise RuntimeError(f"Missing source image {args.images / image_name}")
        data = np.load(path)
        points = np.asarray(data["points"], dtype=np.float64)
        valid = np.isfinite(points).all(axis=-1)
        local = (points[valid] - origin) @ basis
        local[:, 0] -= x_mid
        local[:, 1] -= y_low
        local[:, 2] -= floor_level
        resized = cv2.resize(source, (points.shape[1], points.shape[0]), interpolation=cv2.INTER_AREA)
        colors = resized.reshape(-1, 3)[valid.reshape(-1)][:, ::-1].copy()
        point_chunks.append(local)
        color_chunks.append(colors)
        source_counts[image_name] = len(local)

    points = np.concatenate(point_chunks, axis=0)
    colors = np.concatenate(color_chunks, axis=0)
    if len(points) > args.max_points:
        indices = np.linspace(0, len(points) - 1, args.max_points, dtype=np.int64)
        points, colors = points[indices], colors[indices]
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "0.1",
        "kind": "existing_room_visual_twin_evidence",
        "status": "visual_evidence_only",
        "coordinate_convention": "Try 3 structured shell coordinates; relative scale",
        "point_count": int(len(points)),
        "source_point_count": int(sum(source_counts.values())),
        "source_images": source_counts,
        "points": np.round(points, 5).tolist(),
        "colors_rgb": colors.tolist(),
        "limitations": [
            "This is a colored point sample, not a Gaussian-splat reconstruction.",
            "Movable objects remain visible because this branch preserves captured appearance.",
            "It must never update room_model.json or structured feature placement.",
        ],
    }
    (args.output / "visual_twin_points.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(json.dumps({"point_count": payload["point_count"], "source_point_count": payload["source_point_count"], "output": str(args.output / "visual_twin_points.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
