#!/usr/bin/env python3
"""Turn an exported PLY point cloud into the local browser viewer bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import reconstruct_room


def read_ply(path: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    lines = path.read_text().splitlines()
    start = lines.index("end_header") + 1
    points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    for line in lines[start:]:
        fields = line.split()
        if len(fields) < 6:
            continue
        points.append(np.array([float(fields[0]), float(fields[1]), float(fields[2])], dtype=np.float64))
        # PLY stores RGB; the local renderer stores OpenCV-style BGR internally.
        colors.append(np.array([int(fields[5]), int(fields[4]), int(fields[3])], dtype=np.uint8))
    if not points:
        raise RuntimeError(f"No vertices found in {path}")
    return points, colors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("ply", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    points, colors = read_ply(args.ply)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": "0.1",
        "engine": "vggt_imported_point_cloud",
        "point_count": len(points),
        "coordinate_convention": "as exported by VGGT; relative scale",
        "limitations": ["VGGT geometry is approximate and relative-scale.", "Structured walls are not extracted yet."],
    }
    if args.metadata and args.metadata.exists():
        metadata.update(json.loads(args.metadata.read_text()))
    reconstruct_room.write_ply(args.output / "point_cloud.ply", points, colors)
    reconstruct_room.write_preview(args.output / "point_cloud_preview.png", points, colors)
    reconstruct_room.write_viewer(args.output / "viewer.html", points, colors, metadata)
    (args.output / "reconstruction_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Imported {len(points)} points to {args.output}")
    print(f"Open {args.output / 'viewer.html'} in a browser")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
