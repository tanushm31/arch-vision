#!/usr/bin/env python3
"""Fit a connected room shell from MapAnything points and photo evidence.

This is intentionally conservative. It uses the aligned point maps as metric
evidence, fits a floor/ceiling frame, derives four connected wall planes from
the robust bounds, and keeps openings as explicit approximate evidence. It
does not pretend that coarse 2-D masks alone recover hidden geometry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


STRUCTURAL_CATEGORIES = {"wall", "floor", "ceiling", "false_ceiling"}


def sample_rows(values: np.ndarray, limit: int) -> np.ndarray:
    if len(values) <= limit:
        return values
    indices = np.linspace(0, len(values) - 1, limit, dtype=np.int64)
    return values[indices]


def polygon_mask(polygon: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    points = np.round(np.asarray(polygon, dtype=np.float32) * [width - 1, height - 1]).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def plane_fit(points: np.ndarray) -> dict[str, object]:
    center = np.median(points, axis=0)
    _, singular_values, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    distances = np.abs((points - center) @ normal)
    residual = float(np.median(distances))
    return {
        "center": center,
        "normal": normal,
        "residual_median": residual,
        "residual_p90": float(np.percentile(distances, 90)),
        "singular_values": singular_values,
    }


def confidence(residual: float, scale: float, support: int) -> float:
    residual_score = max(0.0, min(1.0, 1.0 - residual / max(scale * 0.08, 1e-6)))
    support_score = min(1.0, support / 4000.0)
    return round(0.35 + 0.45 * residual_score + 0.2 * support_score, 3)


def quad(a: list[float], b: list[float], c: list[float], d: list[float], kind: str, identifier: str, conf: float, evidence: list[str]) -> dict[str, object]:
    return {
        "id": identifier,
        "type": kind,
        "vertices": [a, b, c, d],
        "color": [178, 184, 192] if kind == "wall" else [198, 202, 206] if kind == "floor" else [224, 224, 220],
        "confidence": conf,
        "evidence_images": evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit a connected architectural shell from aligned point maps")
    parser.add_argument("alignment", type=Path, help="Try 3 alignment output directory")
    parser.add_argument("evidence", type=Path, help="feature_evidence.json from the same room")
    parser.add_argument("output", type=Path, help="Try 3 output directory")
    parser.add_argument("--sample-per-view", type=int, default=12000)
    args = parser.parse_args()

    evidence_data = json.loads(args.evidence.read_text())
    regions = evidence_data["regions"]
    by_image: dict[str, list[dict[str, object]]] = {}
    by_category: dict[str, list[dict[str, object]]] = {}
    for region in regions:
        by_image.setdefault(str(region["source_image"]), []).append(region)
        by_category.setdefault(str(region["category"]), []).append(region)

    all_points: list[np.ndarray] = []
    category_points: dict[str, list[np.ndarray]] = {}
    view_names: list[str] = []
    for path in sorted(args.alignment.glob("image_*_alignment.npz")):
        name = path.name.replace("_alignment.npz", ".jpg")
        data = np.load(path)
        points = np.asarray(data["points"], dtype=np.float64)
        valid = np.asarray(data["structural_mask"], dtype=bool) & np.isfinite(points).all(axis=-1)
        flattened = sample_rows(points[valid], args.sample_per_view)
        if len(flattened):
            all_points.append(flattened)
            view_names.append(name)
        for region in by_image.get(name, []):
            category = str(region["category"])
            region_mask = polygon_mask(region["polygon"], points.shape[:2]) & valid
            selected = sample_rows(points[region_mask], max(500, args.sample_per_view // 4))
            if len(selected):
                category_points.setdefault(category, []).append(selected)

    if len(all_points) < 2:
        raise RuntimeError("No aligned point maps were found")
    points = np.concatenate(all_points, axis=0)
    robust_min = np.percentile(points, 1.0, axis=0)
    robust_max = np.percentile(points, 99.0, axis=0)
    inlier = np.all((points >= robust_min) & (points <= robust_max), axis=1)
    points = points[inlier]
    if len(points) < 1000:
        raise RuntimeError("Too few robust alignment points for a shell")

    floor_points = np.concatenate(category_points.get("floor", []), axis=0) if category_points.get("floor") else points
    ceiling_points = np.concatenate(category_points.get("ceiling", []), axis=0) if category_points.get("ceiling") else points
    floor_fit = plane_fit(sample_rows(floor_points, 30000))
    ceiling_fit = plane_fit(sample_rows(ceiling_points, 30000))
    z_axis = np.asarray(floor_fit["normal"], dtype=np.float64)
    floor_center = np.asarray(floor_fit["center"], dtype=np.float64)
    if np.dot(np.asarray(ceiling_fit["center"]) - floor_center, z_axis) < 0:
        z_axis = -z_axis
    z_axis /= max(np.linalg.norm(z_axis), 1e-12)

    centered = points - floor_center
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    horizontal = [eigenvectors[:, index] for index in np.argsort(eigenvalues)[::-1] if abs(float(np.dot(eigenvectors[:, index], z_axis))) < 0.8]
    if len(horizontal) < 2:
        raise RuntimeError("Could not derive horizontal axes from aligned points")
    x_axis = horizontal[0] / max(np.linalg.norm(horizontal[0]), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(np.linalg.norm(y_axis), 1e-12)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(np.linalg.norm(x_axis), 1e-12)
    basis = np.stack([x_axis, y_axis, z_axis], axis=1)
    transformed = centered @ basis
    low = np.percentile(transformed, 1.5, axis=0)
    high = np.percentile(transformed, 98.5, axis=0)
    floor_level = float(np.median((floor_points - floor_center) @ z_axis))
    ceiling_level = float(np.median((ceiling_points - floor_center) @ z_axis))
    if ceiling_level <= floor_level + 0.2:
        floor_level, ceiling_level = float(low[2]), float(high[2])
    width = float(high[0] - low[0])
    depth = float(high[1] - low[1])
    height = float(ceiling_level - floor_level)
    if min(width, depth, height) <= 0:
        raise RuntimeError(f"Invalid shell dimensions: {(width, depth, height)}")

    def model_point(x: float, y: float, z: float) -> list[float]:
        # x/y/z passed here are already in the normalized shell frame below.
        # The previous implementation subtracted the alignment bounds a second
        # time, shifting every shell surface away from the lifted features.
        return [round(x, 5), round(y, 5), round(z, 5)]

    x0, x1 = -width / 2.0, width / 2.0
    y0, y1 = 0.0, depth
    z0, z1 = 0.0, height
    floor_conf = confidence(float(floor_fit["residual_median"]), height, len(floor_points))
    ceiling_conf = confidence(float(ceiling_fit["residual_median"]), height, len(ceiling_points))
    surfaces = [
        quad(model_point(x0, y0, z0), model_point(x1, y0, z0), model_point(x1, y1, z0), model_point(x0, y1, z0), "floor", "floor", floor_conf, view_names),
        quad(model_point(x0, y0, z1), model_point(x1, y0, z1), model_point(x1, y1, z1), model_point(x0, y1, z1), "ceiling", "ceiling", ceiling_conf, view_names),
        quad(model_point(x0, y0, z0), model_point(x1, y0, z0), model_point(x1, y0, z1), model_point(x0, y0, z1), "wall", "wall_south", round((floor_conf + ceiling_conf) / 2, 3), view_names),
        quad(model_point(x1, y0, z0), model_point(x1, y1, z0), model_point(x1, y1, z1), model_point(x1, y0, z1), "wall", "wall_east", round((floor_conf + ceiling_conf) / 2, 3), view_names),
        quad(model_point(x1, y1, z0), model_point(x0, y1, z0), model_point(x0, y1, z1), model_point(x1, y1, z1), "wall", "wall_north", round((floor_conf + ceiling_conf) / 2, 3), view_names),
        quad(model_point(x0, y1, z0), model_point(x0, y0, z0), model_point(x0, y0, z1), model_point(x0, y1, z1), "wall", "wall_west", round((floor_conf + ceiling_conf) / 2, 3), view_names),
    ]

    openings: list[dict[str, object]] = []
    for category in ("door", "window", "blinds"):
        for region in by_category.get(category, []):
            name = str(region["source_image"])
            path = args.alignment / f"{Path(name).stem}_alignment.npz"
            if not path.exists():
                continue
            data = np.load(path)
            region_mask = polygon_mask(region["polygon"], data["points"].shape[:2]) & np.asarray(data["structural_mask"], dtype=bool)
            lifted = np.asarray(data["points"], dtype=np.float64)[region_mask]
            lifted = lifted[np.isfinite(lifted).all(axis=1)]
            if len(lifted) < 20:
                continue
            local = (lifted - floor_center) @ basis
            local[:, 0] -= (low[0] + high[0]) / 2.0
            local[:, 1] -= low[1]
            local[:, 2] -= floor_level
            center = np.median(local, axis=0)
            bounds_min, bounds_max = np.percentile(local, [5, 95], axis=0)
            distances = np.array([abs(center[0] - x0), abs(center[0] - x1), abs(center[1] - y0), abs(center[1] - y1)])
            side_index = int(np.argmin(distances))
            wall_id = ["wall_west", "wall_east", "wall_south", "wall_north"][side_index]
            openings.append({
                "id": f"{category}_{len(openings) + 1}",
                "type": "opening" if category != "blinds" else "window_treatment",
                "category": category,
                "wall_id": wall_id,
                "center": [round(float(v), 5) for v in center],
                "size": [round(float(bounds_max[0] - bounds_min[0]), 5), round(float(bounds_max[1] - bounds_min[1]), 5), round(float(bounds_max[2] - bounds_min[2]), 5)],
                "confidence": round(float(region["confidence"]) * 0.7, 3),
                "evidence_images": [name],
                "structural_essential": True,
                "filter_disposition": "preserve_structural",
                "status": "approximate_lifted_evidence",
            })

    features: list[dict[str, object]] = []
    false_points = np.concatenate(category_points.get("false_ceiling", []), axis=0) if category_points.get("false_ceiling") else np.empty((0, 3))
    if len(false_points) >= 20:
        local = (false_points - floor_center) @ basis
        local[:, 0] -= (low[0] + high[0]) / 2.0
        local[:, 1] -= low[1]
        local[:, 2] -= floor_level
        pmin, pmax = np.percentile(local, [5, 95], axis=0)
        tray_x0, tray_x1 = max(x0, float(pmin[0])), min(x1, float(pmax[0]))
        tray_y0, tray_y1 = max(y0, float(pmin[1])), min(y1, float(pmax[1]))
        tray_z = min(height - 0.04, max(0.05, float(pmax[2]) - 0.04))
        features.append({
            "id": "false_ceiling_tray",
            "type": "box",
            "label": "false ceiling tray (approximate)",
            "center": [round((tray_x0 + tray_x1) / 2, 5), round((tray_y0 + tray_y1) / 2, 5), round(tray_z, 5)],
            "size": [round(max(0.1, tray_x1 - tray_x0), 5), round(max(0.1, tray_y1 - tray_y0), 5), 0.08],
            "color": [224, 220, 210],
            "confidence": 0.62,
            "evidence_images": sorted({str(region["source_image"]) for region in by_category.get("false_ceiling", [])}),
            "attached_to": "ceiling",
            "structural_essential": True,
            "filter_disposition": "preserve_structural",
            "status": "approximate_lifted_evidence",
        })

    model = {
        "schema_version": "0.3",
        "model_type": "structured_room_shell",
        "engine": "try3_mapanything_plane_frame_fitter",
        "coordinate_convention": "x=room width, y=depth from South/TV-wall convention, z=up; relative MapAnything units",
        "scale_status": "approximate_relative_scale",
        "dimensions": {"width": round(width, 5), "depth": round(depth, 5), "height": round(height, 5)},
        "surfaces": surfaces,
        "openings": openings,
        "features": features,
        "evidence": {
            "alignment_directory": str(args.alignment),
            "images": view_names,
            "method": "robust percentile bounds, floor/ceiling PCA plane fits, connected oriented shell",
            "plane_fits": {
                "floor": {"residual_median": float(floor_fit["residual_median"]), "residual_p90": float(floor_fit["residual_p90"]), "support": len(floor_points)},
                "ceiling": {"residual_median": float(ceiling_fit["residual_median"]), "residual_p90": float(ceiling_fit["residual_p90"]), "support": len(ceiling_points)},
            },
            "limitations": [
                "Wall faces are connected robust-bound planes; their exact junctions require reprojection review.",
                "Openings are lifted from coarse evidence polygons and remain approximate until Step 5.",
                "Scale is relative because no measured room dimension was supplied.",
                "Hidden walls and unseen ceiling regions are not independently observed.",
            ],
        },
        "verification": {"status": "shell_fit_candidate", "human_review_required": True},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "room_model.json").write_text(json.dumps(model, indent=2) + "\n")
    metadata = {
        "schema_version": "0.1",
        "status": "proceed_to_reprojection_validation",
        "point_count_used": int(len(points)),
        "dimensions": model["dimensions"],
        "floor_confidence": floor_conf,
        "ceiling_confidence": ceiling_conf,
        "opening_count": len(openings),
        "feature_count": len(features),
        "axes_world": {"x": x_axis.tolist(), "y": y_axis.tolist(), "z": z_axis.tolist()},
        "transform": {
            "origin_world": floor_center.tolist(),
            "basis_columns_world": basis.tolist(),
            "x_low": float(low[0]),
            "x_high": float(high[0]),
            "y_low": float(low[1]),
            "y_high": float(high[1]),
            "floor_level": floor_level,
            "ceiling_level": ceiling_level,
        },
    }
    (args.output / "shell_fit_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
