#!/usr/bin/env python3
"""Create a development review page for cross-image instance association."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Write an instance-association review page")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads((args.output / "instance_tracks.json").read_text())
    tracks = data.get("tracks", [])
    pair_records = data.get("pair_records", [])
    payload = json.dumps({"tracks": tracks, "pairs": pair_records, "summary": {key: data.get(key) for key in ("observation_count", "lifted_observation_count", "track_count", "ambiguous_pair_count", "scene_scale")}}, separators=(",", ":"))
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Instance association review</title>
<style>html,body{{margin:0;background:#0b1118;color:#eef4f8;font:14px system-ui}}main{{max-width:1200px;margin:auto;padding:20px}}h1{{margin:0 0 6px}}.note{{color:#b9c8d5;line-height:1.45}}.summary,.track,.pairs{{background:#121c26;border:1px solid #263746;border-radius:9px;padding:12px;margin:12px 0}}.track{{cursor:pointer}}.track:hover{{border-color:#79b8e8}}.review_required{{color:#ffd166}}.proposed{{color:#8ee6a3}}button,select{{background:#1d2b39;color:#fff;border:1px solid #63798b;border-radius:5px;padding:7px 10px}}#details{{background:#121c26;border:1px solid #63798b;border-radius:9px;padding:14px;min-height:100px}}.images{{display:flex;gap:10px;flex-wrap:wrap}}figure{{margin:0;width:180px}}figure img{{width:180px;height:130px;object-fit:cover;background:#05090d}}figcaption{{color:#b9c8d5;font-size:12px;margin-top:4px}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #263746;padding:6px;text-align:left;font-size:12px}}</style></head><body><main><h1>Cross-image instance association review</h1><p class="note">Development-only evidence gate. This page tests whether observations from different photographs were grouped into the same physical object. It does not modify the room model. Multi-view associations generated from ambiguous or legacy evidence must be reviewed before fusion.</p><div class="summary" id="summary"></div><label>Category filter <select id="filter"><option value="all">all</option></select></label><div id="tracks"></div><section id="details"><b>Select a track to inspect its supporting images.</b></section><section class="pairs"><h2>Ambiguous pair candidates</h2><table><thead><tr><th>Category</th><th>Left</th><th>Right</th><th>Score</th><th>3D IoU</th><th>Decision</th></tr></thead><tbody id="pairs"></tbody></table></section></main><script>const data={payload};const trackRoot=document.querySelector('#tracks');const detail=document.querySelector('#details');const filter=document.querySelector('#filter');const categories=[...new Set(data.tracks.map(t=>t.category))].sort();categories.forEach(c=>{{const o=document.createElement('option');o.value=c;o.textContent=c;filter.appendChild(o)}});document.querySelector('#summary').textContent='Observations: '+data.summary.observation_count+' · tracks: '+data.summary.track_count+' · ambiguous pairs: '+data.summary.ambiguous_pair_count+' · multi-observation tracks: '+data.tracks.filter(t=>t.observation_count>1).length;function render(){{const rows=data.tracks.filter(t=>filter.value==='all'||t.category===filter.value);trackRoot.innerHTML=rows.map((t,i)=>`<article class="track" data-index="${{data.tracks.indexOf(t)}}"><b>${{t.instance_id}}</b> · ${{t.category}} · <span class="${{t.status}}">${{t.status}}</span><br>observations: ${{t.observation_count}} · images: ${{t.supporting_images.join(', ')}} · association confidence: ${{t.association_confidence}}</article>`).join('');document.querySelectorAll('.track').forEach(el=>el.onclick=()=>show(Number(el.dataset.index)));}}function show(i){{const t=data.tracks[i];detail.innerHTML='<h2>'+t.instance_id+'</h2><p>Category: '+t.category+' · status: '+t.status+' · observations: '+t.observation_count+' · confidence: '+t.association_confidence+'</p><div class="images">'+t.observations.map(o=>'<figure><img src="../input/images/'+o.source_image+'"><figcaption>'+o.source_image+' · '+o.region_id+' · segmentation confidence '+o.segmentation_confidence+'</figcaption></figure>').join('')+'</div>';}}document.querySelector('#pairs').innerHTML=data.pairs.filter(p=>p.decision==='ambiguous').map(p=>'<tr><td>'+p.category+'</td><td>'+p.left_region_id+'</td><td>'+p.right_region_id+'</td><td>'+p.score+'</td><td>'+p.aabb_iou+'</td><td>'+p.decision+'</td></tr>').join('');filter.onchange=render;render();</script></body></html>'''
    path = args.output / "instance_association_review.html"
    path.write_text(html)
    print(json.dumps({"viewer": str(path), "tracks": len(tracks), "ambiguous_pairs": data.get("ambiguous_pair_count", 0)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
