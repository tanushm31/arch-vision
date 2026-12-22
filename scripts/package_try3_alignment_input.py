#!/usr/bin/env python3
"""Package frozen images and Try 3 masks for the Colab alignment adapter."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Try 3 alignment input")
    parser.add_argument("input", type=Path, help="Frozen input bundle")
    parser.add_argument("output", type=Path, help="Try 3 output directory containing masks")
    parser.add_argument("archive", type=Path, help="Destination zip archive")
    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
        help="Optional maximum image side for a compact transport copy; source images remain unchanged",
    )
    parser.add_argument("--jpeg-quality", type=int, default=88)
    args = parser.parse_args()
    source_images = sorted((args.input / "images").glob("*.jpg")) + sorted((args.input / "images").glob("*.jpeg")) + sorted((args.input / "images").glob("*.png"))
    mask_files = sorted((args.output / "registration_masks").glob("*.png")) + sorted((args.output / "structural_masks").glob("*.png"))
    files = source_images + [args.input / "manifest.json"] + mask_files
    if not files or not all(path.exists() for path in files):
        raise SystemExit("Expected frozen images, manifest, registration masks, and structural masks")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="try3_alignment_package_") as temporary:
        staging = Path(temporary)
        staged_images = staging / "images"
        staged_images.mkdir()
        archive_files: list[tuple[Path, Path]] = []
        for source in source_images:
            destination = staged_images / source.name
            if args.max_side is None:
                shutil.copy2(source, destination)
            else:
                try:
                    import cv2
                except ImportError as error:
                    raise SystemExit("--max-side requires opencv-python") from error
                image = cv2.imread(str(source), cv2.IMREAD_COLOR)
                if image is None:
                    raise SystemExit(f"Could not decode {source}")
                height, width = image.shape[:2]
                scale = min(1.0, args.max_side / max(height, width))
                if scale < 1.0:
                    image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(destination), image, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]):
                    raise SystemExit(f"Could not encode {destination}")
            archive_files.append((destination, Path("images") / source.name))
        archive_files.append((args.input / "manifest.json", Path("manifest.json")))
        archive_files.extend((path, Path(path.parent.name) / path.name) for path in mask_files)
        with zipfile.ZipFile(args.archive, "w", zipfile.ZIP_DEFLATED) as archive:
            for path, relative in archive_files:
                archive.write(path, relative.as_posix())
    print(f"Packaged {len(files)} files: {args.archive}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
