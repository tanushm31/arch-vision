#!/usr/bin/env python3
"""One-command runner for the first room geometry POC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import prepare_room
import reconstruct_room


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare room photos and render a sparse 3D reconstruction")
    parser.add_argument("photos", type=Path, help="Folder containing HEIC/JPEG/PNG room photographs")
    parser.add_argument("--run-dir", type=Path, default=Path("data/runs/room_001"))
    parser.add_argument("--max-dimension", type=int, default=1600)
    args = parser.parse_args()

    input_dir = args.run_dir / "input"
    output_dir = args.run_dir / "output"
    sys.argv = ["prepare_room.py", str(args.photos), str(input_dir)]
    prepare_room.main()
    sys.argv = [
        "reconstruct_room.py",
        str(input_dir),
        str(output_dir),
        "--max-dimension",
        str(args.max_dimension),
    ]
    return reconstruct_room.main()


if __name__ == "__main__":
    raise SystemExit(main())
