#!/usr/bin/env python3
"""Run MapAnything image-only alignment and export portable evidence.

This runner is intended for Colab or another CUDA worker after installing the
MapAnything package. It is deliberately an adapter: model code stays outside
the repository, while input/output contracts remain local and versioned.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def squeeze_batch(value):
    array = to_numpy(value)
    if array is None:
        return None
    while array.ndim > 0 and array.shape[0] == 1:
        array = array[0]
    return array


def load_mask(mask_path: Path, target_shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    height, width = target_shape
    mask = Image.open(mask_path).convert("L").resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(mask) > 0


def write_ascii_ply(path: Path, points: np.ndarray, colors: np.ndarray | None) -> None:
    if colors is None:
        colors = np.full((len(points), 3), 190, dtype=np.uint8)
    with path.open("w") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, colors):
            handle.write(f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} {int(color[0])} {int(color[1])} {int(color[2])}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MapAnything image-only alignment")
    parser.add_argument("input", type=Path, help="Frozen input bundle containing images/")
    parser.add_argument("output", type=Path, help="Alignment output directory")
    parser.add_argument("--model", default="facebook/map-anything-apache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=518)
    args = parser.parse_args()
    started = time.time()

    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Colab alignment runner")
    device = args.device
    image_dir = args.input / "images"
    image_paths = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.jpeg")) + sorted(image_dir.glob("*.png"))
    if len(image_paths) < 2:
        raise RuntimeError("At least two input images are required")
    structural_dir = args.input / "structural_masks"
    registration_dir = args.input / "registration_masks"
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    confidence_dir = output / "confidence_maps"
    confidence_dir.mkdir(exist_ok=True)

    views = load_images(str(image_dir), resolution_set=args.resolution, norm_type="dinov2", patch_size=14)
    model = MapAnything.from_pretrained(args.model).to(device).eval()
    amp_dtype = "bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp16"
    with torch.no_grad():
        predictions = model.infer(
            views,
            memory_efficient_inference=True,
            minibatch_size=1,
            use_amp=True,
            amp_dtype=amp_dtype,
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=False,
            confidence_percentile=10,
        )

    all_points = []
    all_colors = []
    camera_records = []
    per_view = []
    for index, (path, prediction) in enumerate(zip(image_paths, predictions), start=1):
        points = squeeze_batch(prediction.get("pts3d"))
        confidence = squeeze_batch(prediction.get("conf"))
        translation = squeeze_batch(prediction.get("cam_trans"))
        quaternion = squeeze_batch(prediction.get("cam_quats"))
        if points is None or confidence is None:
            raise RuntimeError(f"MapAnything prediction for {path.name} lacks pts3d or conf")
        if confidence.ndim == 3 and confidence.shape[-1] == 1:
            confidence = confidence[..., 0]
        if confidence.ndim == 3:
            confidence = confidence.mean(axis=-1)
        if points.ndim != 3 or points.shape[-1] != 3:
            raise RuntimeError(f"Unexpected pts3d shape for {path.name}: {points.shape}")
        mask_path = structural_dir / f"{path.stem}.png"
        structural_mask = load_mask(mask_path, points.shape[:2]) if mask_path.exists() else np.ones(points.shape[:2], dtype=bool)
        valid = structural_mask & np.isfinite(points).all(axis=-1) & np.isfinite(confidence)
        view_points = points[valid]
        view_confidence = confidence[valid]
        np.savez_compressed(confidence_dir / f"{path.stem}.npz", confidence=confidence, structural_mask=structural_mask)
        np.savez_compressed(output / f"{path.stem}_alignment.npz", points=points, confidence=confidence, structural_mask=structural_mask)
        if len(view_points):
            all_points.append(view_points)
            all_colors.append(np.full((len(view_points), 3), 190, dtype=np.uint8))
        camera_records.append({"image_index": index, "filename": path.name, "cam_trans": to_numpy(translation).tolist() if translation is not None else None, "cam_quats": to_numpy(quaternion).tolist() if quaternion is not None else None})
        per_view.append({"filename": path.name, "point_count_after_structural_mask": int(len(view_points)), "confidence_mean_after_structural_mask": float(view_confidence.mean()) if len(view_confidence) else 0.0})

    if not all_points:
        raise RuntimeError("All points were removed by structural masks")
    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    keep = np.isfinite(points).all(axis=1)
    points, colors = points[keep], colors[keep]
    write_ascii_ply(output / "aligned_points_structural_only.ply", points, colors)
    np.save(output / "camera_translations.npy", np.asarray([x["cam_trans"] for x in camera_records], dtype=object), allow_pickle=True)
    metadata = {
        "schema_version": "0.1",
        "engine": "MapAnything image-only metric reconstruction",
        "model": args.model,
        "license_note": "Apache model variant selected for product-oriented POC compatibility; verify model and dependency licenses before product use.",
        "coordinate_convention": "MapAnything cam2world/world output; inspect and normalize before structured fitting",
        "image_count": len(image_paths),
        "point_count_after_structural_masks": int(len(points)),
        "input_images": [path.name for path in image_paths],
        "structural_masks_applied": structural_dir.exists(),
        "registration_masks_available": registration_dir.exists(),
        "per_view": per_view,
        "cameras": camera_records,
        "limitations": [
            "This is dense alignment/depth evidence, not the final architectural room model.",
            "Structural masks were applied after inference to remove detected movable-object evidence.",
            "Unmodeled temporary clutter categories remain possible because masks are conservative.",
            "Scale and coordinate convention require validation before wall-plane fitting.",
        ],
        "runtime_seconds": round(time.time() - started, 3),
    }
    (output / "alignment_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"image_count": len(image_paths), "point_count": int(len(points)), "output": str(output), "runtime_seconds": metadata["runtime_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
