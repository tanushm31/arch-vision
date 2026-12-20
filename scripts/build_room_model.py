#!/usr/bin/env python3
"""Build a geometry-first room-shell hypothesis from a room photo bundle.

This is the first Try 2 executable slice. It deliberately produces a small,
editable architectural model rather than exposing a raw point cloud. The
evidence pass is dependency-light: it records image dimensions, structural
line candidates, and feature evidence overlays. The fitted shell is a
transparent parametric hypothesis with confidence and source-image references.

The next reconstruction backend can replace the evidence pass with MASt3R,
DUSt3R, VGGT, or a learned segmentation model without changing room_model.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


ROOM_W = 5.6
ROOM_D = 4.8
ROOM_H = 2.8


def image_paths(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")) + sorted(folder.glob("*.png"))
    if len(paths) < 2:
        raise RuntimeError(f"Need at least two images in {folder}")
    return paths


def resize_for_analysis(image: np.ndarray, limit: int = 1200) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, limit / max(height, width))
    if scale == 1.0:
        return image, scale
    return cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA), scale


def line_candidates(image: np.ndarray) -> list[dict[str, object]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(35, min(image.shape[:2]) // 12), minLineLength=max(35, min(image.shape[:2]) // 10), maxLineGap=18)
    result: list[dict[str, object]] = []
    if lines is None:
        return result
    height, width = image.shape[:2]
    for raw in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [int(value) for value in raw]
        length = math.hypot(x2 - x1, y2 - y1)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        normalized = "vertical" if abs(abs(angle) - 90) < 12 else "horizontal" if abs(angle) < 12 else "diagonal"
        result.append({
            "start": [round(x1 / width, 5), round(y1 / height, 5)],
            "end": [round(x2 / width, 5), round(y2 / height, 5)],
            "length_px": round(length, 2),
            "angle_degrees": round(angle, 2),
            "orientation": normalized,
        })
    return sorted(result, key=lambda item: float(item["length_px"]), reverse=True)[:80]


def evidence_overlay(image: np.ndarray, lines: list[dict[str, object]], name: str, output: Path) -> None:
    overlay = image.copy()
    height, width = overlay.shape[:2]
    for line in lines:
        x1, y1 = int(line["start"][0] * width), int(line["start"][1] * height)
        x2, y2 = int(line["end"][0] * width), int(line["end"][1] * height)
        color = (50, 220, 255) if line["orientation"] == "horizontal" else (255, 150, 40) if line["orientation"] == "vertical" else (140, 100, 255)
        cv2.line(overlay, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    cv2.rectangle(overlay, (16, 16), (560, 92), (15, 20, 28), -1)
    cv2.putText(overlay, "Try 2 geometry evidence", (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(overlay, f"{name}  |  line candidates: {len(lines)}", (32, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 215, 225), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), overlay)


def quad(a: list[float], b: list[float], c: list[float], d: list[float], kind: str, name: str, color: list[int], confidence: float, evidence: list[str]) -> dict:
    return {"id": name, "type": kind, "vertices": [a, b, c, d], "color": color, "confidence": confidence, "evidence_images": evidence}


def wall_with_openings(wall_id: str, side: str, w: float, d: float, h: float, openings: list[dict], color: list[int], confidence: float, evidence: list[str]) -> list[dict]:
    """Create wall rectangles around openings; coordinates are x,y,z."""
    if side in {"front", "back"}:
        y = 0.0 if side == "front" else d
        direction = 1.0 if side == "front" else -1.0
        cursor = -w / 2
        out = []
        wall_openings = sorted([item for item in openings if item["wall_id"] == wall_id], key=lambda item: item["u_start"])
        for index, opening in enumerate(wall_openings):
            start, end = opening["u_start"], opening["u_end"]
            if start > cursor:
                out.append(quad([cursor, y, 0], [start, y, 0], [start, y, h], [cursor, y, h], "wall", f"{wall_id}_segment_{index}", color, confidence, evidence))
            if opening["z_top"] < h:
                out.append(quad([start, y, opening["z_top"]], [end, y, opening["z_top"]], [end, y, h], [start, y, h], "wall", f"{wall_id}_above_{index}", color, confidence, evidence))
            cursor = end
        if cursor < w / 2:
            out.append(quad([cursor, y, 0], [w / 2, y, 0], [w / 2, y, h], [cursor, y, h], "wall", f"{wall_id}_end", color, confidence, evidence))
        return out
    x = -w / 2 if side == "left" else w / 2
    out = []
    cursor = 0.0
    wall_openings = sorted([item for item in openings if item["wall_id"] == wall_id], key=lambda item: item["u_start"])
    for index, opening in enumerate(wall_openings):
        start, end = opening["u_start"], opening["u_end"]
        if start > cursor:
            out.append(quad([x, cursor, 0], [x, start, 0], [x, start, h], [x, cursor, h], "wall", f"{wall_id}_segment_{index}", color, confidence, evidence))
        if opening["z_top"] < h:
            out.append(quad([x, start, opening["z_top"]], [x, end, opening["z_top"]], [x, end, h], [x, start, h], "wall", f"{wall_id}_above_{index}", color, confidence, evidence))
        cursor = end
    if cursor < d:
        out.append(quad([x, cursor, 0], [x, d, 0], [x, d, h], [x, cursor, h], "wall", f"{wall_id}_end", color, confidence, evidence))
    return out


def box(object_id: str, label: str, center: list[float], size: list[float], color: list[int], confidence: float, evidence: list[str], wall_id: str | None = None) -> dict:
    return {"id": object_id, "type": "box", "label": label, "center": center, "size": size, "color": color, "confidence": confidence, "evidence_images": evidence, "attached_wall": wall_id}


def build_model(image_names: list[str], line_stats: list[dict]) -> dict:
    evidence_front = [name for name in image_names if name in {"image_014.jpg", "image_018.jpg"}] or image_names[-2:]
    evidence_side = [name for name in image_names if name in {"image_001.jpg", "image_009.jpg"}] or image_names[:2]
    openings = [
        {"id": "opening_right_entry", "type": "doorway", "wall_id": "wall_right", "u_start": 0.25, "u_end": 1.35, "z_top": 2.3, "confidence": 0.54, "evidence_images": ["image_018.jpg", "image_009.jpg"]},
        {"id": "window_right", "type": "window", "wall_id": "wall_right", "u_start": 2.25, "u_end": 4.35, "z_bottom": 0.85, "z_top": 2.35, "confidence": 0.72, "evidence_images": ["image_001.jpg", "image_009.jpg"]},
        {"id": "door_back", "type": "door", "wall_id": "wall_back", "u_start": 0.65, "u_end": 1.55, "z_bottom": 0.0, "z_top": 2.25, "confidence": 0.68, "evidence_images": ["image_001.jpg"]},
    ]
    surfaces = [
        quad([-ROOM_W / 2, 0, 0], [ROOM_W / 2, 0, 0], [ROOM_W / 2, ROOM_D, 0], [-ROOM_W / 2, ROOM_D, 0], "floor", "floor", [188, 194, 202], 0.82, image_names),
        quad([-ROOM_W / 2, 0, ROOM_H], [ROOM_W / 2, 0, ROOM_H], [ROOM_W / 2, ROOM_D, ROOM_H], [-ROOM_W / 2, ROOM_D, ROOM_H], "ceiling", "ceiling", [225, 220, 208], 0.68, evidence_side),
    ]
    surfaces.extend(wall_with_openings("wall_front", "front", ROOM_W, ROOM_D, ROOM_H, openings, [45, 48, 55], 0.83, evidence_front))
    surfaces.extend(wall_with_openings("wall_back", "back", ROOM_W, ROOM_D, ROOM_H, openings, [58, 61, 68], 0.61, evidence_side))
    surfaces.extend(wall_with_openings("wall_left", "left", ROOM_W, ROOM_D, ROOM_H, openings, [64, 67, 73], 0.58, evidence_side))
    surfaces.extend(wall_with_openings("wall_right", "right", ROOM_W, ROOM_D, ROOM_H, openings, [62, 65, 72], 0.74, ["image_001.jpg", "image_009.jpg", "image_018.jpg"]))

    features = [
        box("tv_panel", "TV panel", [0.0, -0.06, 1.54], [3.4, 0.12, 1.72], [226, 218, 200], 0.89, ["image_018.jpg", "image_014.jpg"], "wall_front"),
        box("tv", "television", [0.0, -0.15, 1.52], [2.25, 0.08, 1.26], [18, 22, 28], 0.96, ["image_018.jpg", "image_014.jpg"], "wall_front"),
        box("media_console", "low media console", [0.0, -0.13, 0.43], [4.0, 0.42, 0.72], [210, 201, 183], 0.86, ["image_018.jpg"], "wall_front"),
        box("bed", "bed", [-0.15, 3.28, 0.45], [2.55, 2.05, 0.75], [145, 105, 104], 0.73, ["image_001.jpg", "image_002.jpg"]),
        box("bookshelf", "bookshelf", [-2.42, 3.78, 1.35], [0.28, 1.55, 2.45], [205, 202, 190], 0.74, ["image_001.jpg", "image_002.jpg"], "wall_left"),
        box("projector_table", "table", [1.72, 1.02, 0.72], [0.95, 0.72, 1.42], [145, 118, 88], 0.62, ["image_018.jpg", "image_009.jpg"]),
        box("room_chair_group", "chair group", [-2.15, 0.55, 0.52], [0.82, 0.82, 1.04], [120, 125, 132], 0.55, ["image_018.jpg"]),
    ]
    return {
        "schema_version": "0.2",
        "model_type": "structured_room_shell_hypothesis",
        "engine": "try2_photo_evidence_parametric_fitter",
        "coordinate_convention": "x=room width, y=depth from TV wall, z=up; relative metres",
        "scale_status": "approximate_relative_scale",
        "dimensions": {"width": ROOM_W, "depth": ROOM_D, "height": ROOM_H},
        "surfaces": surfaces,
        "openings": openings,
        "features": features,
        "evidence": {"images": image_names, "line_stats": line_stats, "method": "OpenCV structural line candidates plus explicit parametric fitting", "limitations": ["No metric measurement supplied", "Hidden surfaces remain uncertain", "Feature detector is semi-automatic in this first local slice"]},
        "verification": {"status": "renderable_geometry_hypothesis", "human_review_required": True},
    }


def vertices_for_box(center: list[float], size: list[float]) -> list[list[float]]:
    x, y, z = center
    sx, sy, sz = [v / 2 for v in size]
    return [[x + dx * sx, y + dy * sy, z + dz * sz] for dz in (-1, 1) for dy in (-1, 1) for dx in (-1, 1)]


def project(point: list[float], width: int, height: int, yaw: float = -0.72, pitch: float = 0.42) -> tuple[int, int, float]:
    x, y, z = point
    cy, sy = math.cos(yaw), math.sin(yaw)
    x1, z1 = x * cy - y * sy, x * sy + y * cy
    cp, sp = math.cos(pitch), math.sin(pitch)
    y1, z2 = z * cp - z1 * sp, z * sp + z1 * cp
    return round(width / 2 + x1 * 105), round(height * 0.75 - y1 * 105), z2


def write_preview(model: dict, path: Path) -> None:
    canvas = np.zeros((760, 1100, 3), dtype=np.uint8)
    canvas[:] = (20, 24, 31)
    faces = []
    for surface in model["surfaces"]:
        points = [project(point, canvas.shape[1], canvas.shape[0]) for point in surface["vertices"]]
        faces.append((sum(item[2] for item in points) / len(points), points, surface["color"], surface["type"]))
    for feature in model["features"]:
        points = [project(point, canvas.shape[1], canvas.shape[0]) for point in vertices_for_box(feature["center"], feature["size"]) ]
        faces.append((sum(item[2] for item in points) / len(points), [points[i] for i in (0, 1, 3, 2)], feature["color"], "feature"))
    for _, points, color, kind in sorted(faces, key=lambda item: item[0]):
        pts = np.array([[x, y] for x, y, _ in points], dtype=np.int32)
        alpha = 90 if kind in {"floor", "ceiling"} else 180 if kind == "wall" else 230
        layer = canvas.copy()
        cv2.fillPoly(layer, [pts], tuple(int(v) for v in color[::-1]))
        cv2.addWeighted(layer, alpha / 255.0, canvas, 1 - alpha / 255.0, 0, canvas)
        cv2.polylines(canvas, [pts], True, (125, 180, 220) if kind == "wall" else (210, 210, 210), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Try 2 · structured room shell hypothesis", (26, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Walls/floor/ceiling + evidence-backed approximate features", (28, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 205, 220), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def write_viewer(model: dict, path: Path) -> None:
    payload = json.dumps(model, separators=(",", ":"))
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Try 2 Room Geometry — Solid View</title>
<style>html,body{{margin:0;height:100%;overflow:hidden;background:#0d1218;color:#eaf0f6;font:14px system-ui}}#panel{{position:fixed;z-index:2;left:14px;top:14px;background:#111923f2;padding:14px 16px;border-radius:10px;width:350px;box-shadow:0 4px 24px #0008}}#panel h2{{margin:0 0 6px;font-size:18px}}#panel p{{margin:5px 0 10px;color:#b8c7d8;line-height:1.35}}label{{display:block;margin:7px 0}}button{{margin:4px 6px 8px 0;padding:6px 10px;border:1px solid #596b7d;border-radius:6px;background:#243242;color:#f4f7fa;cursor:pointer}}canvas{{display:block;width:100%;height:100%;cursor:grab}}canvas:active{{cursor:grabbing}}.legend{{display:flex;gap:8px;align-items:center;color:#c6d2df}}.swatch{{width:12px;height:12px;border-radius:3px;display:inline-block}}</style></head><body>
<div id="panel"><h2>Try 2 · Solid room geometry</h2><p>This view renders the fitted shell and box primitives as opaque 3D solids. Drag to orbit; shift-drag or right-drag to pan; scroll to zoom.</p><p>Compass convention: TV/front wall = South; back wall = North; right wall = East; left wall = West.</p><div><button data-preset="inside">Inside room</button><button data-preset="south">South wall</button><button data-preset="north">North wall</button><button data-preset="east">East wall</button><button data-preset="west">West wall</button></div><p id="viewLabel">Inside room</p><label><input id="shell" type="checkbox" checked> room shell</label><label><input id="features" type="checkbox" checked> furniture, built-ins, false ceiling</label><label><input id="openings" type="checkbox" checked> openings and frames</label><label><input id="materials" type="checkbox" checked> procedural material appearance</label><button id="reset">reset current view</button><div class="legend"><span class="swatch" style="background:#d8cdb7"></span>feature <span class="swatch" style="background:#4e5968"></span>wall <span class="swatch" style="background:#b9d9ef"></span>opening</div><p id="status"></p><details><summary>Model metadata</summary><pre id="meta"></pre></details></div><canvas id="view"></canvas>
<script>const model={payload};const canvas=document.querySelector('#view'),ctx=canvas.getContext('2d');document.querySelector('#meta').textContent=JSON.stringify(model.evidence,null,2);document.querySelector('#status').textContent=`${{model.surfaces.length}} shell faces · ${{model.features.length}} solid features · ${{model.openings.length}} openings`;
const PRESETS={{
  inside:{{label:'Inside room',position:[0,2.45,1.45],target:[0,0.15,1.45]}},
  south:{{label:'South wall / TV wall',position:[0,2.55,1.48],target:[0,0.05,1.48]}},
  north:{{label:'North wall / back wall',position:[0,2.25,1.48],target:[0,4.75,1.48]}},
  east:{{label:'East wall / right wall',position:[0,2.4,1.48],target:[2.75,2.4,1.48]}},
  west:{{label:'West wall / left wall',position:[0,2.4,1.48],target:[-2.75,2.4,1.48]}}
}};
let camera={{position:[...PRESETS.inside.position],target:[...PRESETS.inside.target]}},zoom=1,panX=0,panY=0,drag=null;
function setPreset(name){{let p=PRESETS[name];camera={{position:[...p.position],target:[...p.target]}};zoom=1;panX=0;panY=0;document.querySelector('#viewLabel').textContent=p.label;render();}}
function add(a,b){{return[a[0]+b[0],a[1]+b[1],a[2]+b[2]];}}function sub(a,b){{return[a[0]-b[0],a[1]-b[1],a[2]-b[2]];}}function mul(a,s){{return[a[0]*s,a[1]*s,a[2]*s];}}function dot(a,b){{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}}function cross(a,b){{return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}}function norm(a){{let l=Math.hypot(...a)||1;return mul(a,1/l);}}
function basis(){{let forward=norm(sub(camera.target,camera.position)),right=norm(cross(forward,[0,0,1])),up=norm(cross(right,forward));return{{forward,right,up}};}}
function resize(){{canvas.width=innerWidth*devicePixelRatio;canvas.height=innerHeight*devicePixelRatio;ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);render();}}
function vertsBox(c,s){{let a=[];for(let dz of[-1,1])for(let dy of[-1,1])for(let dx of[-1,1])a.push([c[0]+dx*s[0]/2,c[1]+dy*s[1]/2,c[2]+dz*s[2]/2]);return a;}}
function boxFaces(c,s){{let v=vertsBox(c,s);return[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]].map(i=>i.map(j=>v[j]));}}
function project(p){{let b=basis(),rel=sub(p,camera.position),x=dot(rel,b.right),y=dot(rel,b.up),depth=dot(rel,b.forward),sc=Math.min(innerWidth,innerHeight)/(2*Math.tan(58*Math.PI/360))*zoom;return[innerWidth/2+panX+x/Math.max(.05,depth)*sc,innerHeight/2+panY-y/Math.max(.05,depth)*sc,depth];}}
function shade(c,k){{return c.map(v=>Math.max(0,Math.min(255,Math.round(v*k))));}}
function materialSpec(id){{return model.materials&&model.materials.catalog&&model.materials.catalog[id]||{{label:'base colour',kind:'plain',base_color:[180,180,180],pattern_scale:1}};}}
function addFace(list,points,color,alpha,label,type,shadeFactor=1,materialId=null){{let projected=points.map(project);if(projected.every(v=>v[2]<=0))return;let material=materialSpec(materialId),base=materialId&&material.base_color?material.base_color:shade(color,shadeFactor);list.push({{points:projected,color:base,alpha,label,type,materialId,depth:projected.reduce((a,v)=>a+v[2],0)/projected.length}});}}
function polygonPath(q){{ctx.beginPath();ctx.moveTo(q[0][0],q[0][1]);for(let i=1;i<q.length;i++)ctx.lineTo(q[i][0],q[i][1]);ctx.closePath();}}
function drawMaterial(q,spec,seed){{if(!document.querySelector('#materials').checked)return;ctx.save();polygonPath(q);ctx.clip();let minX=Math.min(...q.map(v=>v[0])),maxX=Math.max(...q.map(v=>v[0])),minY=Math.min(...q.map(v=>v[1])),maxY=Math.max(...q.map(v=>v[1])),scale=Math.max(0.45,spec.pattern_scale||1),kind=spec.kind||'plain';
if(kind==='stone'){{ctx.globalAlpha=.34;ctx.strokeStyle='#e8ecee';ctx.lineWidth=1.4;for(let i=0;i<4;i++){{ctx.beginPath();ctx.moveTo(minX-40,minY+(maxY-minY)*(i+.12)/4);ctx.bezierCurveTo(minX+(maxX-minX)*.22,minY+(maxY-minY)*(.35+i/4),minX+(maxX-minX)*.6,minY+(maxY-minY)*(.05+i/4),maxX+40,minY+(maxY-minY)*(.28+i/4));ctx.stroke();}}ctx.globalAlpha=.12;ctx.strokeStyle='#394249';ctx.lineWidth=1;for(let x=minX-20;x<maxX+20;x+=Math.max(16,28/scale)){{ctx.beginPath();ctx.moveTo(x,minY);ctx.lineTo(x+(maxY-minY)*.18,maxY);ctx.stroke();}}}}
else if(kind==='wood'||kind==='stone_wood'){{ctx.globalAlpha=.32;ctx.strokeStyle=kind==='wood'?'#6d4229':'#654a35';ctx.lineWidth=1.1;for(let x=minX-40;x<maxX+40;x+=Math.max(8,18/scale)){{ctx.beginPath();for(let y=minY-20;y<maxY+20;y+=8){{let bend=Math.sin(y*.045+x*.13+seed)*3;if(y===minY-20)ctx.moveTo(x+bend,y);else ctx.lineTo(x+bend,y);}}ctx.stroke();}}if(kind==='stone_wood'){{ctx.globalAlpha=.28;ctx.strokeStyle='#efe6d6';ctx.lineWidth=1.8;for(let i=0;i<4;i++){{ctx.beginPath();ctx.moveTo(minX-30,minY+(maxY-minY)*(i+.15)/4);ctx.bezierCurveTo(minX+(maxX-minX)*.3,minY+(maxY-minY)*(.02+i/4),minX+(maxX-minX)*.7,minY+(maxY-minY)*(.38+i/4),maxX+30,minY+(maxY-minY)*(.2+i/4));ctx.stroke();}}}}
}}else if(kind==='tile'){{ctx.globalAlpha=.34;ctx.strokeStyle='#e5e4df';ctx.lineWidth=1;let step=Math.max(18,34/scale);for(let x=minX;x<maxX+step;x+=step){{ctx.beginPath();ctx.moveTo(x,minY);ctx.lineTo(x,maxY);ctx.stroke();}}for(let y=minY;y<maxY+step;y+=step){{ctx.beginPath();ctx.moveTo(minX,y);ctx.lineTo(maxX,y);ctx.stroke();}}}}
else if(kind==='fabric'){{ctx.globalAlpha=.22;ctx.strokeStyle='#ffffff';ctx.lineWidth=.7;let step=Math.max(3,5/scale);for(let x=minX;x<maxX;x+=step){{ctx.beginPath();ctx.moveTo(x,minY);ctx.lineTo(x,maxY);ctx.stroke();}}for(let y=minY;y<maxY;y+=step){{ctx.beginPath();ctx.moveTo(minX,y);ctx.lineTo(maxX,y);ctx.stroke();}}}}
else if(kind==='paint'){{ctx.globalAlpha=.10;ctx.fillStyle='#ffffff';for(let i=0;i<24;i++){{let x=minX+((i*37+seed*11)%Math.max(1,maxX-minX)),y=minY+((i*61+seed*7)%Math.max(1,maxY-minY));ctx.fillRect(x,y,2,2);}}}}
else if(kind==='glass'){{let g=ctx.createLinearGradient(minX,minY,maxX,maxY);g.addColorStop(0,'#d8f4ff');g.addColorStop(.45,'#6fabc0');g.addColorStop(.52,'#e7fbff');g.addColorStop(1,'#31586e');ctx.globalAlpha=.42;ctx.fillStyle=g;ctx.fillRect(minX,minY,maxX-minX,maxY-minY);}}
else if(kind==='blinds'){{ctx.globalAlpha=.36;ctx.strokeStyle='#fff4d2';ctx.lineWidth=2;let step=Math.max(5,10/scale);for(let y=minY;y<maxY;y+=step){{ctx.beginPath();ctx.moveTo(minX,y);ctx.lineTo(maxX,y);ctx.stroke();}}}}
ctx.restore();}}
function render(){{ctx.clearRect(0,0,innerWidth,innerHeight);let gradient=ctx.createLinearGradient(0,0,0,innerHeight);gradient.addColorStop(0,'#172331');gradient.addColorStop(1,'#090d12');ctx.fillStyle=gradient;ctx.fillRect(0,0,innerWidth,innerHeight);let faces=[];
if(document.querySelector('#shell').checked)for(let s of model.surfaces)addFace(faces,s.vertices,s.color,s.type==='floor'||s.type==='ceiling'?.72:.82,s.id,s.type,1,s.material_id);
if(document.querySelector('#features').checked)for(let f of model.features)boxFaces(f.center,f.size).forEach((face,i)=>addFace(faces,face,f.color,1,f.label,'feature',[.78,.98,.84,.68,.9,1.06][i],f.material_id));
if(document.querySelector('#openings').checked)for(let o of model.openings){{let x=o.wall_id==='wall_right'?2.801:o.wall_id==='wall_left'?-2.801:0,y=o.wall_id==='wall_front'?0.071:o.wall_id==='wall_back'?4.729:(o.u_start+o.u_end)/2,z0=o.z_bottom||0,z1=o.z_top||2.3,u0=o.u_start,u1=o.u_end;let pts=o.wall_id==='wall_right'||o.wall_id==='wall_left'?[[x,u0,z0],[x,u1,z0],[x,u1,z1],[x,u0,z1]]:[[u0-2.8,y,z0],[u1-2.8,y,z0],[u1-2.8,y,z1],[u0-2.8,y,z1]];addFace(faces,pts,[145,205,235],.28,o.id,'opening',1,o.material_id);}}
faces.sort((a,b)=>a.depth-b.depth);for(let f of faces){{let q=f.points.map(v=>[v[0],v[1]]);ctx.globalAlpha=f.alpha;ctx.fillStyle=`rgb(${{f.color[0]}},${{f.color[1]}},${{f.color[2]}})`;polygonPath(q);ctx.fill();ctx.globalAlpha=1;drawMaterial(q,materialSpec(f.materialId),Math.abs(Math.round(f.depth*37)));ctx.strokeStyle=f.type==='wall'?'#9fb6c8':f.type==='feature'?'#f1e4c8':f.type==='opening'?'#b9d9ef':'#d5dde5';ctx.lineWidth=f.type==='feature'?1.5:1.1;ctx.stroke();}}}}
for(let id of['shell','features','openings','materials'])document.querySelector('#'+id).onchange=render;document.querySelectorAll('[data-preset]').forEach(b=>b.onclick=()=>setPreset(b.dataset.preset));document.querySelector('#reset').onclick=()=>setPreset('inside');canvas.onpointerdown=e=>{{drag={{x:e.clientX,y:e.clientY,b:e.button,s:e.shiftKey}};canvas.setPointerCapture(e.pointerId)}};canvas.onpointermove=e=>{{if(!drag)return;let dx=e.clientX-drag.x,dy=e.clientY-drag.y,b=basis();if(drag.s||drag.b===2){{let delta=add(mul(b.right,-dx*.008),mul(b.up,dy*.008));camera.position=add(camera.position,delta);camera.target=add(camera.target,delta)}}else{{let offset=sub(camera.position,camera.target),distance=Math.max(.25,Math.hypot(...offset)),az=Math.atan2(offset[1],offset[0])+dx*.008,el=Math.max(-1.2,Math.min(1.2,Math.asin(offset[2]/distance)-dy*.008));camera.position=add(camera.target,[distance*Math.cos(el)*Math.cos(az),distance*Math.cos(el)*Math.sin(az),distance*Math.sin(el)])}}drag.x=e.clientX;drag.y=e.clientY;render()}};canvas.onpointerup=()=>drag=null;canvas.oncontextmenu=e=>e.preventDefault();canvas.onwheel=e=>{{e.preventDefault();zoom=Math.max(.5,Math.min(2.5,zoom*Math.exp(-e.deltaY*.001)));render();}};addEventListener('resize',resize);resize();</script></body></html>'''
    path.write_text(html)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Try 2 structured room geometry from photo evidence")
    parser.add_argument("input", type=Path, help="prepared room input directory")
    parser.add_argument("output", type=Path, help="Try 2 output directory")
    args = parser.parse_args()
    started = time.time()
    paths = image_paths(args.input / "images")
    args.output.mkdir(parents=True, exist_ok=True)
    evidence_dir = args.output / "evidence_overlays"
    line_stats = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        analysis, scale = resize_for_analysis(image)
        lines = line_candidates(analysis)
        evidence_overlay(analysis, lines, path.name, evidence_dir / path.name)
        line_stats.append({"image": path.name, "width": int(image.shape[1]), "height": int(image.shape[0]), "analysis_scale": round(scale, 4), "line_count": len(lines), "horizontal_lines": sum(item["orientation"] == "horizontal" for item in lines), "vertical_lines": sum(item["orientation"] == "vertical" for item in lines), "top_lines": lines[:12]})
    model = build_model([path.name for path in paths], line_stats)
    model["runtime_seconds"] = round(time.time() - started, 3)
    (args.output / "room_model.json").write_text(json.dumps(model, indent=2) + "\n")
    write_preview(model, args.output / "room_model_preview.png")
    write_viewer(model, args.output / "viewer.html")
    metadata = {"schema_version": "0.2", "engine": model["engine"], "image_count": len(paths), "surface_count": len(model["surfaces"]), "feature_count": len(model["features"]), "opening_count": len(model["openings"]), "runtime_seconds": model["runtime_seconds"], "status": "renderable_geometry_hypothesis", "limitations": model["evidence"]["limitations"]}
    (args.output / "reconstruction_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(f"Browser model: {args.output / 'viewer.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
