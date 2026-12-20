#!/usr/bin/env python3
"""Small, local, dependency-light sparse room reconstruction baseline.

This is an intentionally honest baseline: it estimates relative camera poses
and triangulates a sparse colored point cloud. Metric dimensions are unknown
without calibration or scale references. The output contract is designed so a
VGGT runner can replace this engine later.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def load_images(folder: Path, max_dimension: int) -> tuple[list[Path], list[np.ndarray], list[float]]:
    paths = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")) + sorted(folder.glob("*.png"))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least two JPG/PNG images in {folder}")
    images: list[np.ndarray] = []
    scales: list[float] = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        height, width = image.shape[:2]
        scale = min(1.0, max_dimension / max(height, width))
        if scale < 1.0:
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        images.append(image)
        scales.append(scale)
    return paths, images, scales


def make_intrinsics(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    # Approximation for an uncalibrated phone camera. The reconstruction is
    # explicitly relative-scale until real calibration is supplied.
    focal = 0.9 * max(width, height)
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def detect_features(images: list[np.ndarray]) -> tuple[list[list[cv2.KeyPoint]], list[np.ndarray]]:
    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01)
    keypoints: list[list[cv2.KeyPoint]] = []
    descriptors: list[np.ndarray] = []
    for index, image in enumerate(images):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        points, desc = detector.detectAndCompute(gray, None)
        if desc is None or len(points) < 20:
            raise RuntimeError(f"Image {index} has too few usable features ({len(points)})")
        keypoints.append(points)
        descriptors.append(desc)
        print(f"features image_{index + 1:03d}: {len(points)}")
    return keypoints, descriptors


def match_features(descriptor_a: np.ndarray, descriptor_b: np.ndarray) -> list[cv2.DMatch]:
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(descriptor_a, descriptor_b, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    # A feature should contribute at most once to a pair.
    unique: dict[int, cv2.DMatch] = {}
    for match in sorted(good, key=lambda item: item.distance):
        if match.trainIdx not in unique:
            unique[match.trainIdx] = match
    return list(unique.values())


def camera_depth(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return (rotation @ points.T + translation.reshape(3, 1))[2]


def triangulate(
    camera_a: np.ndarray,
    camera_b: np.ndarray,
    points_a: np.ndarray,
    points_b: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    projection_a = intrinsics @ camera_a
    projection_b = intrinsics @ camera_b
    homogeneous = cv2.triangulatePoints(projection_a, projection_b, points_a.T, points_b.T)
    weights = homogeneous[3:]
    # Preserve the sign of the homogeneous coordinate. Clamping all weights
    # to positive values turns otherwise valid points into enormous outliers.
    safe_weights = np.where(np.abs(weights) < 1e-12, np.where(weights < 0, -1e-12, 1e-12), weights)
    return (homogeneous[:3] / safe_weights).T


def reprojection_error(points_3d: np.ndarray, points_2d: np.ndarray, camera: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    rotation = camera[:, :3]
    translation = camera[:, 3]
    projected = (intrinsics @ (rotation @ points_3d.T + translation[:, None])).T
    projected = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-12)
    return np.linalg.norm(projected - points_2d, axis=1)


def add_point(points: list[np.ndarray], colors: list[np.ndarray], point: np.ndarray, color: np.ndarray) -> int:
    points.append(point.astype(np.float64))
    colors.append(color.astype(np.uint8))
    return len(points) - 1


def write_ply(path: Path, points: list[np.ndarray], colors: list[np.ndarray]) -> None:
    with path.open("w") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, colors):
            handle.write(f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} {color[2]} {color[1]} {color[0]}\n")


def write_preview(path: Path, points: list[np.ndarray], colors: list[np.ndarray]) -> None:
    canvas = np.zeros((900, 1200, 3), dtype=np.uint8)
    canvas[:] = (20, 24, 30)
    xyz = np.asarray(points, dtype=np.float64)
    rgb = np.asarray(colors, dtype=np.uint8)
    lower, upper = np.percentile(xyz, [1, 99], axis=0)
    xyz = np.minimum(np.maximum(xyz, lower), upper)
    for index, (name, (axis_a, axis_b)) in enumerate((("front", (0, 1)), ("top", (0, 2)), ("side", (1, 2)))):
        x_offset = (index % 2) * 400
        y_offset = (index // 2) * 450
        crop = np.zeros((400, 400, 3), dtype=np.uint8)
        crop[:] = (16, 20, 26)
        u = (xyz[:, axis_a] - lower[axis_a]) / (upper[axis_a] - lower[axis_a] + 1e-9)
        v = (xyz[:, axis_b] - lower[axis_b]) / (upper[axis_b] - lower[axis_b] + 1e-9)
        for coordinate, color in zip(np.column_stack((u, v)), rgb):
            x = int(coordinate[0] * 379) + 10
            y = 389 - int(coordinate[1] * 379)
            cv2.circle(crop, (x, y), 1, tuple(int(value) for value in color[::-1]), -1)
        cv2.putText(crop, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 235, 240), 2, cv2.LINE_AA)
        canvas[y_offset:y_offset + 400, x_offset:x_offset + 400] = crop
    cv2.putText(canvas, "Sparse SfM point cloud projections (percentile-clipped)", (20, 875), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 225, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def write_viewer(path: Path, points: list[np.ndarray], colors: list[np.ndarray], metadata: dict) -> None:
    data = [
        {"p": [round(float(value), 6) for value in point], "c": [int(color[2]), int(color[1]), int(color[0])]}
        for point, color in zip(points, colors)
    ]
    payload = json.dumps(data, separators=(",", ":"))
    metadata_json = json.dumps(metadata, indent=2)
    html = f'''<!doctype html>
<html><head><meta charset="utf-8"><title>Room reconstruction</title>
<style>html,body{{margin:0;height:100%;overflow:hidden;background:#101318;color:#e8eef5;font:14px system-ui}}#info{{position:fixed;z-index:2;left:12px;top:10px;background:#101318dd;padding:10px;border-radius:8px;max-width:380px}}canvas{{display:block;width:100%;height:100%;cursor:grab}}canvas:active{{cursor:grabbing}}pre{{white-space:pre-wrap}}</style>
</head><body><canvas id="view"></canvas><div id="info"><b>Room reconstruction</b><br>Drag to orbit · shift-drag to pan · scroll to zoom<br><span id="count"></span><details><summary>Metadata</summary><pre>{metadata_json}</pre></details></div>
<script>
const data = {payload};
const canvas=document.querySelector('#view'), ctx=canvas.getContext('2d');
document.querySelector('#count').textContent=`${{data.length.toLocaleString()}} reconstructed points · self-contained viewer`;
const bounds=data.reduce((a,d)=>{{for(let i=0;i<3;i++){{a.lo[i]=Math.min(a.lo[i],d.p[i]);a.hi[i]=Math.max(a.hi[i],d.p[i]);}}return a;}},{{lo:[Infinity,Infinity,Infinity],hi:[-Infinity,-Infinity,-Infinity]}});
const center=bounds.lo.map((v,i)=>(v+bounds.hi[i])/2), span=Math.max(...bounds.hi.map((v,i)=>v-bounds.lo[i]));
let yaw=.55,pitch=.18,zoom=1,panX=0,panY=0,drag=null;
function resize(){{canvas.width=innerWidth*devicePixelRatio;canvas.height=innerHeight*devicePixelRatio;ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);render();}}
function project(p){{let x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2];let cy=Math.cos(yaw),sy=Math.sin(yaw);let x1=x*cy-z*sy,z1=x*sy+z*cy;let cp=Math.cos(pitch),sp=Math.sin(pitch);let y1=y*cp-z1*sp,z2=y*sp+z1*cp;let depth=Math.max(.15*span,z2+span*1.5),scale=Math.min(innerWidth,innerHeight)*.62/depth;return [innerWidth/2+panX+x1*scale*zoom,innerHeight/2+panY-y1*scale*zoom,z2]}}
function render(){{ctx.clearRect(0,0,innerWidth,innerHeight);ctx.fillStyle='#101318';ctx.fillRect(0,0,innerWidth,innerHeight);let projected=data.map(d=>({{q:project(d.p),c:d.c}})).sort((a,b)=>a.q[2]-b.q[2]);for(const item of projected){{const [x,y,z]=item.q;if(x<-4||x>innerWidth+4||y<-4||y>innerHeight+4)continue;const alpha=Math.max(.2,Math.min(1,.55+(z/span+.5)*.3));ctx.fillStyle=`rgba(${{item.c[0]}},${{item.c[1]}},${{item.c[2]}},${{alpha}})`;ctx.fillRect(x,y,Math.max(1,1.8*zoom),Math.max(1,1.8*zoom));}}}}
canvas.addEventListener('pointerdown',e=>{{drag={{x:e.clientX,y:e.clientY,button:e.button,shift:e.shiftKey}};canvas.setPointerCapture(e.pointerId);}});
canvas.addEventListener('pointermove',e=>{{if(!drag)return;let dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(drag.shift||drag.button===2){{panX+=dx;panY+=dy;}}else{{yaw+=dx*.008;pitch=Math.max(-1.45,Math.min(1.45,pitch+dy*.008));}}drag.x=e.clientX;drag.y=e.clientY;render();}});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('contextmenu',e=>e.preventDefault());canvas.addEventListener('wheel',e=>{{e.preventDefault();zoom=Math.max(.15,Math.min(8,zoom*Math.exp(-e.deltaY*.001)));render();}},{{passive:false}});addEventListener('resize',resize);resize();
</script></body></html>'''
    path.write_text(html)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Prepared room input directory containing images/")
    parser.add_argument("output", type=Path, help="Output directory")
    parser.add_argument("--max-dimension", type=int, default=1600)
    parser.add_argument("--min-points", type=int, default=40)
    args = parser.parse_args()

    started = time.time()
    paths, images, _ = load_images(args.input / "images", args.max_dimension)
    intrinsics = make_intrinsics(images[0])
    keypoints, descriptors = detect_features(images)
    points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    feature_points: list[dict[int, int]] = [dict() for _ in images]
    cameras: list[np.ndarray | None] = [None for _ in images]
    cameras[0] = np.hstack((np.eye(3), np.zeros((3, 1))))

    initial_matches = match_features(descriptors[0], descriptors[1])
    if len(initial_matches) < args.min_points:
        raise RuntimeError(f"Only {len(initial_matches)} initial matches; need {args.min_points}")
    first_a = np.float32([keypoints[0][m.queryIdx].pt for m in initial_matches])
    first_b = np.float32([keypoints[1][m.trainIdx].pt for m in initial_matches])
    essential, mask = cv2.findEssentialMat(first_a, first_b, intrinsics, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if essential is None:
        raise RuntimeError("Could not estimate an essential matrix for the first image pair")
    _, rotation, translation, pose_mask = cv2.recoverPose(essential, first_a, first_b, intrinsics, mask=mask)
    cameras[1] = np.hstack((rotation, translation))
    inliers = pose_mask.ravel().astype(bool)
    first_3d = triangulate(cameras[0], cameras[1], first_a[inliers], first_b[inliers], intrinsics)
    first_matches = [match for match, keep in zip(initial_matches, inliers) if keep]
    valid = (camera_depth(first_3d, np.eye(3), np.zeros(3)) > 0) & (camera_depth(first_3d, rotation, translation) > 0)
    first_3d = first_3d[valid]
    first_matches = [match for match, keep in zip(first_matches, valid) if keep]
    for point, match in zip(first_3d, first_matches):
        color = images[0][round(keypoints[0][match.queryIdx].pt[1]), round(keypoints[0][match.queryIdx].pt[0])]
        point_id = add_point(points, colors, point, color)
        feature_points[0][match.queryIdx] = point_id
        feature_points[1][match.trainIdx] = point_id
    print(f"bootstrap: {len(first_matches)} inliers, {len(points)} points")

    pair_stats = []
    registered = [0, 1]
    remaining = set(range(2, len(images)))
    failed_images = []
    while remaining:
        # A room capture is not guaranteed to be ordered as a smooth camera
        # path. Select the unregistered image with the strongest overlap with
        # the current 3D map, as in an incremental SfM mapper.
        best_image = None
        best_matches = []
        best_pnp_count = -1
        for candidate in sorted(remaining):
            candidate_matches = []
            for previous in registered:
                for match in match_features(descriptors[previous], descriptors[candidate]):
                    candidate_matches.append((previous, match))
            unique_points = set()
            unique_features = set()
            for previous, match in candidate_matches:
                point_id = feature_points[previous].get(match.queryIdx)
                if point_id is not None and point_id not in unique_points and match.trainIdx not in unique_features:
                    unique_points.add(point_id)
                    unique_features.add(match.trainIdx)
            if len(unique_points) > best_pnp_count:
                best_image = candidate
                best_matches = candidate_matches
                best_pnp_count = len(unique_points)
        if best_image is None or best_pnp_count < 6:
            print(f"stopping registration: no remaining image has 6 3D-2D correspondences (best={best_pnp_count})")
            break
        image_index = best_image
        candidate_matches = best_matches
        object_points = []
        image_points = []
        pnp_matches = []
        seen_points = set()
        seen_current_features = set()
        for previous, match in candidate_matches:
            point_id = feature_points[previous].get(match.queryIdx)
            if point_id is not None and point_id not in seen_points and match.trainIdx not in seen_current_features:
                object_points.append(points[point_id])
                image_points.append(keypoints[image_index][match.trainIdx].pt)
                pnp_matches.append((previous, match, point_id))
                seen_points.add(point_id)
                seen_current_features.add(match.trainIdx)
        if len(object_points) < 6:
            raise RuntimeError(f"Image {image_index} has only {len(object_points)} 3D-2D correspondences; cannot estimate pose")
        ok, rvec, tvec, pnp_inliers = cv2.solvePnPRansac(
            np.float32(object_points), np.float32(image_points), intrinsics, None,
            flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=4.0, confidence=0.999, iterationsCount=300,
        )
        if not ok or pnp_inliers is None or len(pnp_inliers) < 6:
            print(f"skipping image_{image_index + 1:03d}: PnP failed with {len(object_points)} correspondences")
            failed_images.append({"image": paths[image_index].name, "reason": "pnp_failed", "correspondences": len(object_points)})
            remaining.remove(image_index)
            continue
        rmat, _ = cv2.Rodrigues(rvec)
        cameras[image_index] = np.hstack((rmat, tvec))
        inlier_indices = set(int(value) for value in pnp_inliers.ravel())
        for index, (previous, match, point_id) in enumerate(pnp_matches):
            if index in inlier_indices:
                feature_points[image_index][match.trainIdx] = point_id

        current_camera = cameras[image_index]
        assert current_camera is not None
        added = 0
        for previous in registered:
            previous_camera = cameras[previous]
            assert previous_camera is not None
            new_a = []
            new_b = []
            new_matches = []
            for candidate_previous, match in candidate_matches:
                if candidate_previous != previous:
                    continue
                if match.trainIdx in feature_points[image_index] or match.queryIdx in feature_points[previous]:
                    continue
                new_a.append(keypoints[previous][match.queryIdx].pt)
                new_b.append(keypoints[image_index][match.trainIdx].pt)
                new_matches.append(match)
            if len(new_matches) < 2:
                continue
            triangulated = triangulate(previous_camera, current_camera, np.float32(new_a), np.float32(new_b), intrinsics)
            depths_a = camera_depth(triangulated, previous_camera[:, :3], previous_camera[:, 3])
            depths_b = camera_depth(triangulated, current_camera[:, :3], current_camera[:, 3])
            errors_a = reprojection_error(triangulated, np.float32(new_a), previous_camera, intrinsics)
            errors_b = reprojection_error(triangulated, np.float32(new_b), current_camera, intrinsics)
            good = (depths_a > 0) & (depths_b > 0) & (errors_a < 5.0) & (errors_b < 5.0)
            for point, match, keep in zip(triangulated, new_matches, good):
                if not keep or match.trainIdx in feature_points[image_index] or match.queryIdx in feature_points[previous]:
                    continue
                color = images[image_index][round(keypoints[image_index][match.trainIdx].pt[1]), round(keypoints[image_index][match.trainIdx].pt[0])]
                point_id = add_point(points, colors, point, color)
                feature_points[previous][match.queryIdx] = point_id
                feature_points[image_index][match.trainIdx] = point_id
                added += 1
        pair_stats.append({"image": image_index, "matches": len(candidate_matches), "pnp_correspondences": len(object_points), "pnp_inliers": len(pnp_inliers), "new_points": added})
        print(f"image_{image_index + 1:03d}: matches={len(candidate_matches)} pnp={len(pnp_inliers)} new_points={added} total_points={len(points)}")
        registered.append(image_index)
        remaining.remove(image_index)

    if len(points) < args.min_points:
        raise RuntimeError(f"Reconstruction produced only {len(points)} points")

    args.output.mkdir(parents=True, exist_ok=True)
    write_ply(args.output / "point_cloud.ply", points, colors)
    camera_payload = []
    for index in registered:
        path = paths[index]
        camera = cameras[index]
        assert camera is not None
        rotation = camera[:, :3]
        translation = camera[:, 3]
        center = (-rotation.T @ translation).tolist()
        camera_payload.append({"image": path.name, "world_to_camera": camera.tolist(), "camera_center": center})
    metadata = {
        "schema_version": "0.1",
        "engine": "opencv_sparse_sfm_baseline",
        "coordinate_convention": "arbitrary_relative_scale; camera matrices are world_to_camera",
        "input_images": [path.name for path in paths],
        "image_count": len(paths),
        "registered_images": [paths[index].name for index in registered],
        "unregistered_images": [paths[index].name for index in sorted(remaining)],
        "failed_images": failed_images,
        "point_count": len(points),
        "intrinsics": intrinsics.tolist(),
        "runtime_seconds": round(time.time() - started, 3),
        "limitations": [
            "No metric scale; add a known measurement or calibration in a later phase.",
            "Sparse feature-based geometry; walls and textureless surfaces may be incomplete.",
            "Approximate intrinsics are used because phone calibration was not supplied.",
        ],
        "pair_stats": pair_stats,
    }
    (args.output / "camera_poses.json").write_text(json.dumps(camera_payload, indent=2) + "\n")
    (args.output / "reconstruction_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_preview(args.output / "point_cloud_preview.png", points, colors)
    write_viewer(args.output / "viewer.html", points, colors, metadata)
    print(f"Wrote {len(points)} points to {args.output / 'point_cloud.ply'}")
    print(f"Open {args.output / 'viewer.html'} in a browser to inspect the reconstruction")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
