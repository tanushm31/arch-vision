#!/usr/bin/env python3
"""Create a browser gallery for inspecting raw door/window segmentation evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLORS = {
    "door": (40, 80, 255),
    "window": (0, 220, 255),
    "blinds": (255, 220, 0),
}


def draw_overlay(image: np.ndarray, regions: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for region in regions:
        category = region["category"]
        if category not in COLORS:
            continue
        h, w = canvas.shape[:2]
        polygon = np.round(np.asarray(region["polygon"], dtype=np.float32) * [w - 1, h - 1]).astype(np.int32)
        color = COLORS[category]
        layer = canvas.copy()
        cv2.fillPoly(layer, [polygon], color)
        canvas = cv2.addWeighted(layer, 0.28, canvas, 0.72, 0)
        cv2.polylines(canvas, [polygon], True, color, 4, cv2.LINE_AA)
        x, y = polygon[0]
        label = f"{category}  conf={region['confidence']:.2f}"
        cv2.putText(canvas, label, (int(x), max(28, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a segmentation evidence review gallery")
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path)
    args = parser.parse_args()
    evidence = json.loads((args.output / "feature_evidence.json").read_text())
    by_image: dict[str, list[dict]] = {}
    for region in evidence["regions"]:
        by_image.setdefault(str(region["source_image"]), []).append(region)
    relevant = {name: [r for r in regions if r["category"] in COLORS] for name, regions in by_image.items()}

    overlay_dir = args.output / "segmentation_review_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for name, regions in relevant.items():
        image = cv2.imread(str(args.images / name), cv2.IMREAD_COLOR)
        if image is None:
            continue
        cv2.imwrite(str(overlay_dir / name), draw_overlay(image, regions), [cv2.IMWRITE_JPEG_QUALITY, 92])

    payload = json.dumps(relevant, separators=(",", ":"))
    options = "".join(f'<option value="{name}">{name}</option>' for name in sorted(relevant))
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Room 001 — Opening Segmentation Review</title>
<style>html,body{{margin:0;background:#0b1118;color:#eef4f8;font:14px system-ui}}#app{{padding:18px}}h1{{margin:0 0 6px}}.note{{color:#b9c8d5;max-width:900px;line-height:1.4}}.toolbar{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0}}select,button{{background:#1d2b39;color:#fff;border:1px solid #63798b;border-radius:5px;padding:7px 10px}}label{{margin-right:12px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}figure{{margin:0;background:#121c26;padding:10px;border-radius:8px}}figure img{{width:100%;display:block;background:#05090d}}figcaption{{margin-top:8px;color:#b9c8d5}}#meta{{margin-top:14px;background:#121c26;padding:12px;border-radius:8px;line-height:1.5}}.door{{color:#ff5c66}}.window{{color:#ffe24a}}.blinds{{color:#54eaff}}</style></head><body><main id="app"><h1>Room 001 · Opening segmentation review</h1><p class="note">This page shows the raw 2D evidence before 3D lifting. These polygons are not the room model. Inspect whether the proposed door, window, and blinds regions actually cover the correct pixels.</p><div class="toolbar"><label>Image <select id="image">{options}</select></label><label><input id="door" type="checkbox" checked> door</label><label><input id="window" type="checkbox" checked> window</label><label><input id="blinds" type="checkbox" checked> blinds</label><button id="prev">previous</button><button id="next">next</button></div><div class="grid"><figure><img id="original"><figcaption>Original source photograph</figcaption></figure><figure><img id="overlay"><figcaption>Opening masks overlaid: <span class="door">door</span>, <span class="window">window</span>, <span class="blinds">blinds</span></figcaption></figure></div><section id="meta"></section></main><script>const records={payload};const select=document.querySelector('#image');const original=document.querySelector('#original');const overlay=document.querySelector('#overlay');const meta=document.querySelector('#meta');const checks=['door','window','blinds'];function render(){{const name=select.value;original.src='../../input/images/'+name;overlay.src='segmentation_review_overlays/'+name;const rows=(records[name]||[]).filter(r=>document.querySelector('#'+r.category).checked);meta.innerHTML='<b>'+name+'</b><br>'+ (rows.length?rows.map(r=>'<span class="'+r.category+'"><b>'+r.category+'</b> · confidence='+r.confidence+' · method='+r.method+' · polygon='+JSON.stringify(r.polygon)+'</span>').join('<br>'):'No selected opening masks in this image.');}}checks.forEach(id=>document.querySelector('#'+id).onchange=render);select.onchange=render;function move(delta){{select.selectedIndex=(select.selectedIndex+delta+select.options.length)%select.options.length;render();}}document.querySelector('#prev').onclick=()=>move(-1);document.querySelector('#next').onclick=()=>move(1);render();</script></body></html>'''
    (args.output / "segmentation_review.html").write_text(html)
    print(json.dumps({"viewer": str(args.output / "segmentation_review.html"), "images": len(relevant), "images_with_opening_masks": sum(bool(v) for v in relevant.values())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
