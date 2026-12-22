#!/usr/bin/env python3
"""Associate per-image feature evidence into cross-image instance tracks.

This is an evidence-only stage. It uses aligned 3D points plus deterministic
appearance/shape descriptors and never writes room geometry. It has no
image-name or room-specific branches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


STRUCTURAL_CATEGORIES = {"wall", "floor", "ceiling"}
AMBIGUOUS_CATEGORIES = {"dark_rect_candidate", "storage_cabinet_candidate"}


def polygon_mask(polygon: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    points = np.round(np.asarray(polygon, dtype=np.float32) * [width - 1, height - 1]).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def stable_sample(values: np.ndarray, limit: int, seed_text: str) -> np.ndarray:
    if len(values) <= limit:
        return values
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return values[rng.choice(len(values), size=limit, replace=False)]


def crop_histogram(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if not np.any(mask):
        return np.zeros(48, dtype=np.float64)
    hist = cv2.calcHist([hsv], [0, 1], mask.astype(np.uint8), [12, 4], [0, 180, 0, 256]).reshape(-1).astype(np.float64)
    norm = np.linalg.norm(hist)
    return hist / norm if norm else hist


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def aabb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(points, 5, axis=0), np.percentile(points, 95, axis=0)


def aabb_iou(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    intersection = np.prod(np.maximum(hi - lo, 0.0))
    volume_a = np.prod(np.maximum(a[1] - a[0], 1e-8))
    volume_b = np.prod(np.maximum(b[1] - b[0], 1e-8))
    union = volume_a + volume_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def observation(region: dict, output: Path, images: Path, sample_limit: int) -> dict | None:
    category = str(region["category"])
    if category in STRUCTURAL_CATEGORIES:
        return None
    source = str(region["source_image"])
    alignment_path = output / "alignment" / f"{Path(source).stem}_alignment.npz"
    image_path = images / source
    if not alignment_path.exists() or not image_path.exists():
        return {"region_id": region["instance_id"], "source_image": source, "category": category, "status": "not_lifted", "reason": "Missing aligned points or source image"}
    data = np.load(alignment_path)
    points = np.asarray(data["points"], dtype=np.float64)
    structural = np.asarray(data["structural_mask"], dtype=bool)
    mask = polygon_mask(region["polygon"], points.shape[:2]) & structural & np.isfinite(points).all(axis=2)
    selected = points[mask]
    selected = stable_sample(selected, sample_limit, str(region["instance_id"]))
    if len(selected) < 20:
        return {"region_id": region["instance_id"], "source_image": source, "category": category, "status": "not_lifted", "reason": "Fewer than 20 valid aligned pixels survived the structural mask"}
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    feature_mask = polygon_mask(region["polygon"], image.shape[:2]) if image is not None else mask
    lower, upper = aabb(selected)
    return {
        "region_id": region["instance_id"],
        "source_image": source,
        "category": category,
        "status": "proposed",
        "segmentation_confidence": float(region.get("confidence", 0.0)),
        "method": region.get("method", "unknown"),
        "centroid": np.median(selected, axis=0).round(6).tolist(),
        "aabb_min": lower.round(6).tolist(),
        "aabb_max": upper.round(6).tolist(),
        "extent": (upper - lower).round(6).tolist(),
        "point_count": int(len(selected)),
        "appearance_histogram": crop_histogram(image, feature_mask).round(6).tolist() if image is not None else [0.0] * 48,
        "polygon": region["polygon"],
    }


def pair_score(a: dict, b: dict, scene_scale: float) -> dict:
    centroid_distance = float(np.linalg.norm(np.asarray(a["centroid"]) - np.asarray(b["centroid"])))
    distance_score = float(np.exp(-centroid_distance / max(scene_scale * 0.18, 1e-6)))
    overlap = aabb_iou((np.asarray(a["aabb_min"]), np.asarray(a["aabb_max"])), (np.asarray(b["aabb_min"]), np.asarray(b["aabb_max"])))
    extent_a = np.maximum(np.asarray(a["extent"]), 1e-6)
    extent_b = np.maximum(np.asarray(b["extent"]), 1e-6)
    extent_score = float(np.exp(-np.mean(np.abs(np.log(extent_a / extent_b)))) )
    appearance_score = cosine_similarity(np.asarray(a["appearance_histogram"]), np.asarray(b["appearance_histogram"]))
    score = 0.50 * overlap + 0.25 * distance_score + 0.15 * extent_score + 0.10 * appearance_score
    return {"score": round(float(score), 6), "centroid_distance": round(centroid_distance, 6), "aabb_iou": round(overlap, 6), "distance_score": round(distance_score, 6), "extent_score": round(extent_score, 6), "appearance_score": round(appearance_score, 6)}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> int:
    parser = argparse.ArgumentParser(description="Associate segmentation evidence across images")
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--match-threshold", type=float, default=0.58)
    parser.add_argument("--ambiguous-band", type=float, default=0.08)
    parser.add_argument("--sample-limit", type=int, default=3500)
    args = parser.parse_args()
    evidence = json.loads((args.output / "feature_evidence.json").read_text())
    observations = [item for region in evidence.get("regions", []) if (item := observation(region, args.output, args.images, args.sample_limit)) is not None]
    valid = [item for item in observations if item["status"] == "proposed"]
    if valid:
        all_points = np.asarray([item["centroid"] for item in valid], dtype=float)
        scene_scale = float(np.linalg.norm(np.percentile(all_points, 95, axis=0) - np.percentile(all_points, 5, axis=0)))
    else:
        scene_scale = 1.0
    uf = UnionFind(len(valid))
    pair_records = []
    for i, left in enumerate(valid):
        for j in range(i + 1, len(valid)):
            right = valid[j]
            if left["source_image"] == right["source_image"] or left["category"] != right["category"]:
                continue
            metrics = pair_score(left, right, scene_scale)
            decision = "merge" if metrics["score"] >= args.match_threshold else ("ambiguous" if metrics["score"] >= args.match_threshold - args.ambiguous_band else "separate")
            pair_records.append({"left_region_id": left["region_id"], "right_region_id": right["region_id"], "category": left["category"], "decision": decision, **metrics})
            if decision == "merge":
                uf.union(i, j)
    groups: dict[int, list[dict]] = {}
    for index, item in enumerate(valid):
        groups.setdefault(uf.find(index), []).append(item)
    tracks = []
    for track_index, group in enumerate(groups.values(), 1):
        category = group[0]["category"]
        tracks.append({"instance_id": f"{category}_{track_index:03d}", "category": category, "status": "proposed" if category not in AMBIGUOUS_CATEGORIES else "review_required", "observations": [{"region_id": item["region_id"], "source_image": item["source_image"], "centroid": item["centroid"], "polygon": item["polygon"], "segmentation_confidence": item["segmentation_confidence"]} for item in group], "observation_count": len(group), "supporting_images": sorted({item["source_image"] for item in group}), "association_confidence": round(float(np.mean([item["segmentation_confidence"] for item in group])), 4)})
    pair_ambiguities = [pair for pair in pair_records if pair["decision"] == "ambiguous"]
    payload = {"schema_version": "0.1", "engine": "deterministic_3d_evidence_association", "parameters": {"match_threshold": args.match_threshold, "ambiguous_band": args.ambiguous_band, "sample_limit": args.sample_limit}, "scene_scale": round(scene_scale, 6), "observation_count": len(observations), "lifted_observation_count": len(valid), "track_count": len(tracks), "ambiguous_pair_count": len(pair_ambiguities), "observations": observations, "tracks": tracks, "pair_records": pair_records, "limitations": ["Association is evidence-only and uses current aligned depth plus deterministic descriptors.", "No track is promoted to structured geometry at this stage.", "Legacy coarse polygons may create false or incomplete tracks and must be reviewed before geometry fitting."]}
    (args.output / "instance_tracks.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.output / "instance_association_summary.json").write_text(json.dumps({key: payload[key] for key in ("engine", "parameters", "observation_count", "lifted_observation_count", "track_count", "ambiguous_pair_count", "scene_scale")}, indent=2) + "\n")
    print(json.dumps({"output": str(args.output / "instance_tracks.json"), "tracks": len(tracks), "observations": len(valid), "ambiguous_pairs": len(pair_ambiguities), "scene_scale": scene_scale}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
