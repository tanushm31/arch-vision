#!/usr/bin/env python3
"""Prepare a room photo bundle for reconstruction.

HEIC originals are converted to JPEG working copies. JPEG/PNG inputs are copied
as-is. Originals are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


SUPPORTED = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in {".heic", ".heif"}:
        converter = shutil.which("heif-convert")
        if not converter:
            raise RuntimeError(
                "HEIC input requires heif-convert. Install libheif or provide JPEG/PNG inputs."
            )
        result = subprocess.run(
            [converter, str(source), str(destination)],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(f"Failed to convert {source}: {result.stderr.strip()}")
    else:
        shutil.copy2(source, destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Folder containing room photographs")
    parser.add_argument("output", type=Path, help="Room input bundle directory")
    args = parser.parse_args()

    sources = sorted(
        path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED
    )
    if len(sources) < 2:
        raise SystemExit("Need at least two supported images")

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, source in enumerate(sources, start=1):
        destination = image_dir / f"image_{index:03d}.jpg"
        convert_or_copy(source, destination)
        entries.append(
            {
                "index": index - 1,
                "source_name": source.name,
                "filename": destination.name,
                "source_sha256": sha256(source),
                "working_sha256": sha256(destination),
            }
        )

    manifest = {
        "schema_version": "0.1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(args.input),
        "image_count": len(entries),
        "images": entries,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(entries)} images in {image_dir}")
    print(f"Manifest: {args.output / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
