#!/usr/bin/env python3
"""Audit and freeze a room photo bundle before reconstruction.

This is intentionally a deterministic capture-quality and image-overlap check.
It is not a semantic room-understanding model and does not claim to know which
wall each photograph shows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_small(path: Path, max_dimension: int = 1200) -> tuple[np.ndarray, float]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unable to decode image: {path}")
    scale = min(1.0, max_dimension / max(image.shape[:2]))
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image, scale


def image_metrics(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "blur_score_laplacian_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
        "mean_brightness": round(float(gray.mean()), 3),
        "dark_pixel_fraction": round(float((gray < 20).mean()), 5),
        "bright_pixel_fraction": round(float((gray > 245).mean()), 5),
    }


def average_hash(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    return (small > small.mean()).astype(np.uint8).reshape(-1)


def hamming(left: np.ndarray, right: np.ndarray) -> int:
    return int(np.count_nonzero(left != right))


def overlap_graph(images: list[np.ndarray]) -> tuple[list[dict], list[int]]:
    orb = cv2.ORB_create(nfeatures=1800, fastThreshold=12)
    keypoints: list[list[cv2.KeyPoint]] = []
    descriptors: list[np.ndarray | None] = []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, desc = orb.detectAndCompute(gray, None)
        keypoints.append(kp)
        descriptors.append(desc)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    edges: list[dict] = []
    adjacency = [[] for _ in images]
    for i in range(len(images)):
        if descriptors[i] is None:
            continue
        for j in range(i + 1, len(images)):
            if descriptors[j] is None:
                continue
            matches = matcher.knnMatch(descriptors[i], descriptors[j], k=2)
            good = [m for m, n in matches if m.distance < 0.75 * n.distance]
            if len(good) < 12:
                continue
            points_i = np.float32([keypoints[i][m.queryIdx].pt for m in good])
            points_j = np.float32([keypoints[j][m.trainIdx].pt for m in good])
            homography_inliers = len(good)
            if len(good) >= 8:
                matrix, mask = cv2.findHomography(points_i, points_j, cv2.RANSAC, 5.0)
                if mask is not None:
                    homography_inliers = int(mask.ravel().sum())
            if homography_inliers >= 10:
                edge = {
                    "image_a": i + 1,
                    "image_b": j + 1,
                    "ratio_matches": len(good),
                    "geometric_inliers": homography_inliers,
                }
                edges.append(edge)
                adjacency[i].append(j)
                adjacency[j].append(i)

    components: list[int] = []
    visited = set()
    for start in range(len(images)):
        if start in visited:
            continue
        stack = [start]
        size = 0
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            size += 1
            stack.extend(adjacency[node])
        components.append(size)
    return edges, sorted(components, reverse=True)


def draw_overlay(image: np.ndarray, metric: dict, image_index: int, out: Path) -> None:
    canvas = image.copy()
    blur = metric["blur_score_laplacian_variance"]
    brightness = metric["mean_brightness"]
    if blur < 80 or brightness < 35 or brightness > 225:
        color = (0, 0, 255)
        status = "REVIEW"
    else:
        color = (0, 170, 0)
        status = "PASS"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), color, 12)
    lines = [
        f"image_{image_index:03d}  {status}",
        f"blur={blur:.1f}  brightness={brightness:.1f}",
        f"dark={metric['dark_pixel_fraction']:.3f} bright={metric['bright_pixel_fraction']:.3f}",
    ]
    y = 42
    for line in lines:
        cv2.putText(canvas, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        y += 38
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def draw_graph(image_count: int, edges: list[dict], components: list[int], out: Path) -> None:
    width, height = 1400, 720
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    center = (width // 2, height // 2 + 20)
    radius = min(width, height) * 0.34
    points = []
    for index in range(image_count):
        angle = -math.pi / 2 + index * (2 * math.pi / image_count)
        points.append((int(center[0] + radius * math.cos(angle)), int(center[1] + radius * math.sin(angle))))
    for edge in edges:
        a, b = points[edge["image_a"] - 1], points[edge["image_b"] - 1]
        strength = min(255, 80 + edge["geometric_inliers"] * 5)
        cv2.line(canvas, a, b, (strength, 190, 80), 2, cv2.LINE_AA)
    for index, point in enumerate(points, start=1):
        cv2.circle(canvas, point, 23, (70, 100, 210), -1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (point[0] - 9, point[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"ORB overlap graph: {len(edges)} geometric edges; components={components}", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 30, 30), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and freeze a room photo bundle")
    parser.add_argument("input", type=Path, help="Frozen input bundle containing images/ and manifest.json")
    parser.add_argument("output", type=Path, help="Try 3 output directory")
    args = parser.parse_args()
    started = time.time()
    image_dir = args.input / "images"
    manifest_path = args.input / "manifest.json"
    if not image_dir.exists() or not manifest_path.exists():
        raise SystemExit("Expected input/images and input/manifest.json")
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not paths:
        raise SystemExit("No supported images found")
    manifest = json.loads(manifest_path.read_text())
    manifest_names = {item["filename"] for item in manifest.get("images", [])}
    actual_names = {p.name for p in paths}
    if manifest_names != actual_names:
        raise SystemExit("Manifest filenames do not match input image files")

    images = []
    records = []
    hashes = []
    for index, path in enumerate(paths, start=1):
        image, _ = load_small(path)
        images.append(image)
        metric = image_metrics(image)
        metric.update({"image_index": index, "filename": path.name, "sha256": sha256(path)})
        metric["quality_flags"] = []
        if metric["blur_score_laplacian_variance"] < 80:
            metric["quality_flags"].append("low_texture_or_blur_review")
        if metric["mean_brightness"] < 35:
            metric["quality_flags"].append("dark_review")
        if metric["mean_brightness"] > 225:
            metric["quality_flags"].append("overexposed_review")
        records.append(metric)
        hashes.append(average_hash(image))

    near_duplicates = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            distance = hamming(hashes[i], hashes[j])
            if distance <= 18:
                near_duplicates.append({"image_a": i + 1, "image_b": j + 1, "hash_distance": distance})

    edges, components = overlap_graph(images)
    review_images = [r["image_index"] for r in records if r["quality_flags"]]
    recommendations = []
    if review_images:
        recommendations.append(f"Review quality flags on images {review_images} before trusting fine detail.")
    if near_duplicates:
        recommendations.append("Near-duplicate views exist; keep them for evidence but do not count them as independent coverage.")
    if len(components) > 1:
        recommendations.append(f"The overlap graph has disconnected components {components}; alignment may be brittle.")
    if not recommendations:
        recommendations.append("No deterministic quality blocker found; proceed to dense image alignment.")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    overlay_dir = output / "coverage_overlays"
    for image, record in zip(images, records):
        draw_overlay(image, record, record["image_index"], overlay_dir / record["filename"])
    draw_graph(len(images), edges, components, output / "coverage_graph.png")

    source_manifest_hash = sha256(manifest_path)
    frozen = dict(manifest)
    frozen["freeze"] = {
        "source_manifest_sha256": source_manifest_hash,
        "frozen_image_sha256": {record["filename"]: record["sha256"] for record in records},
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "try3_photo_only_structured_reconstruction",
    }
    (output / "frozen_manifest.json").write_text(json.dumps(frozen, indent=2) + "\n")
    report = {
        "schema_version": "0.1",
        "engine": "deterministic_capture_audit_opencv_orb",
        "input_manifest": str(manifest_path),
        "image_count": len(records),
        "images": records,
        "near_duplicates": near_duplicates,
        "overlap_graph": {"edge_count": len(edges), "edges": edges, "connected_components": components},
        "coverage_observations": [
            "This audit measures image quality and feature-overlap connectivity only.",
            "It does not identify walls or prove room coverage.",
            "Low-texture architectural surfaces can appear disconnected even when views overlap visually.",
        ],
        "recommendations": recommendations,
        "status": "review_required" if review_images or len(components) > 1 else "proceed",
        "runtime_seconds": round(time.time() - started, 3),
    }
    (output / "capture_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "image_count": len(records), "overlap_edges": len(edges), "components": components, "near_duplicates": len(near_duplicates), "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
