#!/usr/bin/env python3
"""Package frozen images and Try 3 masks for the Colab alignment adapter."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Try 3 alignment input")
    parser.add_argument("input", type=Path, help="Frozen input bundle")
    parser.add_argument("output", type=Path, help="Try 3 output directory containing masks")
    parser.add_argument("archive", type=Path, help="Destination zip archive")
    args = parser.parse_args()
    files = sorted((args.input / "images").glob("*.jpg")) + sorted((args.input / "images").glob("*.jpeg")) + sorted((args.input / "images").glob("*.png"))
    files += [args.input / "manifest.json"]
    files += sorted((args.output / "registration_masks").glob("*.png"))
    files += sorted((args.output / "structural_masks").glob("*.png"))
    if not files or not all(path.exists() for path in files):
        raise SystemExit("Expected frozen images, manifest, registration masks, and structural masks")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.parent.name == "images":
                relative = Path("images") / path.name
            elif path.parent.name in {"registration_masks", "structural_masks"}:
                relative = Path(path.parent.name) / path.name
            else:
                relative = Path(path.name)
            archive.write(path, relative.as_posix())
    print(f"Packaged {len(files)} files: {args.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
