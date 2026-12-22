#!/usr/bin/env python3
"""Write a non-mutating browser review of generalized feature evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


PALETTE = [
    (80, 150, 255), (80, 220, 130), (220, 180, 80), (255, 120, 40),
    (200, 100, 230), (40, 40, 40), (180, 140, 70), (255, 110, 190),
    (90, 100, 240), (50, 200, 240), (110, 220, 180), (220, 230, 80),
    (150, 150, 150), (180, 220, 220), (180, 120, 255), (255, 255, 255),
]


def category_colors(categories: list[str]) -> dict[str, tuple[int, int, int]]:
    return {category: PALETTE[index % len(PALETTE)] for index, category in enumerate(categories)}


def draw_overlay(image: np.ndarray, regions: list[dict], colors: dict[str, tuple[int, int, int]]) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for region in regions:
        category = str(region["category"])
        polygon = np.round(np.asarray(region["polygon"], dtype=np.float32) * [width - 1, height - 1]).astype(np.int32)
        color = colors[category]
        layer = canvas.copy()
        cv2.fillPoly(layer, [polygon], color)
        alpha = 0.18 if category in {"wall", "floor", "ceiling"} else 0.30
        canvas = cv2.addWeighted(layer, alpha, canvas, 1.0 - alpha, 0)
        cv2.polylines(canvas, [polygon], True, color, 3, cv2.LINE_AA)
        x, y = polygon[0]
        label = f"{category}  conf={float(region['confidence']):.2f}"
        cv2.putText(canvas, label, (int(x) + 6, max(25, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a browser review of all raw segmentation evidence")
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path)
    args = parser.parse_args()

    evidence = json.loads((args.output / "feature_evidence.json").read_text())
    source_images = sorted(path.name for path in args.images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    by_image: dict[str, list[dict]] = {name: [] for name in source_images}
    for region in evidence.get("regions", []):
        name = str(region["source_image"])
        by_image.setdefault(name, []).append(region)
    categories = sorted({str(region["category"]) for regions in by_image.values() for region in regions})
    colors = category_colors(categories)

    overlay_dir = args.output / "segmentation_review_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for name in source_images:
        image = cv2.imread(str(args.images / name), cv2.IMREAD_COLOR)
        if image is None:
            continue
        cv2.imwrite(str(overlay_dir / name), draw_overlay(image, by_image[name], colors), [cv2.IMWRITE_JPEG_QUALITY, 92])

    serializable = {name: [{key: value for key, value in region.items() if key != "mask_path"} for region in regions] for name, regions in by_image.items()}
    payload = json.dumps(serializable, separators=(",", ":"))
    color_payload = json.dumps({category: "rgb(%d,%d,%d)" % (b, g, r) for category, (b, g, r) in colors.items()})
    options = "".join(f'<option value="{name}">{name}</option>' for name in source_images)
    checks = "".join(f'<label><input class="category" data-category="{category}" type="checkbox" checked> {category}</label>' for category in categories)
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Room 001 · Feature segmentation review</title>
<style>html,body{{margin:0;background:#0b1118;color:#eef4f8;font:14px system-ui}}#app{{padding:18px}}h1{{margin:0 0 6px}}.note{{color:#b9c8d5;max-width:1100px;line-height:1.45}}.toolbar{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0}}select,button{{background:#1d2b39;color:#fff;border:1px solid #63798b;border-radius:5px;padding:7px 10px}}label{{margin-right:12px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}figure{{margin:0;background:#121c26;padding:10px;border-radius:8px}}figure img{{width:100%;display:block;background:#05090d}}figcaption{{margin-top:8px;color:#b9c8d5}}#meta{{margin-top:14px;background:#121c26;padding:12px;border-radius:8px;line-height:1.5}}.warning{{color:#ffcc66}}.ok{{color:#8ee6a3}}</style></head><body><main id="app"><h1>Room 001 · Feature segmentation review</h1><p class="note">This page shows raw 2D evidence before 3D lifting. It is an inspection tool, not the room model. Every source image is listed. A category is only evidence where a record exists; it is not treated as detected merely because the image appears in the gallery.</p><div class="toolbar"><label>Image <select id="image">{options}</select></label>{checks}<button id="prev">previous</button><button id="next">next</button></div><div class="grid"><figure><img id="original"><figcaption>Original source photograph</figcaption></figure><figure><img id="overlay"><figcaption>Evidence overlay; toggle categories above</figcaption></figure></div><section id="meta"></section></main><script>const records={payload};const colors={color_payload};const select=document.querySelector('#image');const original=document.querySelector('#original');const overlay=document.querySelector('#overlay');const meta=document.querySelector('#meta');const checks=[...document.querySelectorAll('.category')];function render(){{const name=select.value;original.src='../input/images/'+name;overlay.src='segmentation_review_overlays/'+name;const all=records[name]||[];const active=new Set(checks.filter(c=>c.checked).map(c=>c.dataset.category));const rows=all.filter(r=>active.has(r.category));const counts={{}};all.forEach(r=>counts[r.category]=(counts[r.category]||0)+1);const countText=Object.keys(counts).sort().map(k=>k+': '+counts[k]).join(' · ');const status=all.length?'Evidence records present for this image.':'No evidence was generated for this image.';meta.innerHTML='<b>'+name+'</b><br><span class="'+(all.length?'ok':'warning')+'">'+status+'</span><br>All records: '+all.length+(countText?'<br>Categories: '+countText:'')+'<br>Visible after filters: '+rows.length+'<br><br>'+(rows.length?rows.map(r=>'<span><b>'+r.category+'</b> · confidence='+r.confidence+' · method='+r.method+' · polygon='+JSON.stringify(r.polygon)+'</span>').join('<br>'):'No selected evidence masks in this image.');}}checks.forEach(c=>c.onchange=render);select.onchange=render;function move(delta){{select.selectedIndex=(select.selectedIndex+delta+select.options.length)%select.options.length;render();}}document.querySelector('#prev').onclick=()=>move(-1);document.querySelector('#next').onclick=()=>move(1);render();</script></body></html>'''
    (args.output / "segmentation_review.html").write_text(html)
    print(json.dumps({"viewer": str(args.output / "segmentation_review.html"), "source_images": len(source_images), "categories": categories, "images_with_evidence": sum(bool(v) for v in by_image.values())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
