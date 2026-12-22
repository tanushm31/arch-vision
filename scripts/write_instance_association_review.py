#!/usr/bin/env python3
"""Create a development review page for cross-image instance association."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Write an instance-association review page")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--images",
        type=Path,
        help="Source image directory; defaults to the run's input/images directory",
    )
    args = parser.parse_args()

    data = json.loads((args.output / "instance_tracks.json").read_text())
    tracks = data.get("tracks", [])
    pair_records = data.get("pair_records", [])
    image_dir = args.images or (args.output.parent / "input" / "images")
    review_image_dir = args.output / "review_images"
    review_image_dir.mkdir(parents=True, exist_ok=True)

    source_images = sorted(
        {
            observation.get("source_image")
            for track in tracks
            for observation in track.get("observations", [])
            if observation.get("source_image")
        }
    )
    copied_images = []
    missing_images = []
    for source_image in source_images:
        source = image_dir / source_image
        target = review_image_dir / source_image
        if source.is_file():
            shutil.copy2(source, target)
            copied_images.append(source_image)
        else:
            missing_images.append(source_image)

    payload = json.dumps(
        {
            "tracks": tracks,
            "pairs": pair_records,
            "summary": {
                key: data.get(key)
                for key in (
                    "observation_count",
                    "lifted_observation_count",
                    "track_count",
                    "ambiguous_pair_count",
                    "scene_scale",
                )
            },
        },
        separators=(",", ":"),
    )

    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Instance association review</title>
<style>
html,body{margin:0;background:#0b1118;color:#eef4f8;font:14px system-ui}
main{max-width:1200px;margin:auto;padding:20px}h1{margin:0 0 6px}
.note{color:#b9c8d5;line-height:1.45}.summary,.track,.pairs,#details{background:#121c26;border:1px solid #263746;border-radius:9px;padding:12px;margin:12px 0}
.track{cursor:pointer}.track:hover,.candidate-card:hover{border-color:#79b8e8}
.review_required{color:#ffd166}.proposed{color:#8ee6a3}
button,select{background:#1d2b39;color:#fff;border:1px solid #63798b;border-radius:5px;padding:7px 10px}
#details{border-color:#63798b;min-height:100px}.images,.candidate-grid{display:flex;gap:14px;flex-wrap:wrap}
figure{margin:0;width:300px}.photo{position:relative;width:300px;background:#05090d;border:1px solid #405366;overflow:hidden}
.photo img{width:100%;height:auto;display:block}.photo svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.photo polygon{fill:rgba(255,90,120,.22);stroke:#ff5a78;stroke-width:.012}
figcaption{color:#b9c8d5;font-size:12px;margin-top:4px}.candidate-card{background:#0d1720;border:1px solid #304454;border-radius:8px;padding:10px;cursor:pointer;width:200px}
.candidate-card h4{margin:0 0 5px}.candidate-card .photo{width:180px}.candidate-card figure{width:180px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #263746;padding:6px;text-align:left;font-size:12px}
.missing{color:#ff8a8a;padding:20px 8px}.muted{color:#b9c8d5}
</style></head><body><main>
<h1>Cross-image instance association review</h1>
<p class="note">Development-only evidence gate. Click a track to inspect its source photos. The pink polygon is the proposed segmentation region. When a track has only one observation, other candidate tracks in the same category are shown for comparison. This page does not modify the room model.</p>
<div class="summary" id="summary"></div>
<label>Category filter <select id="filter"><option value="all">all</option></select></label>
<div id="tracks"></div>
<section id="details"><b>Select a track to inspect its supporting images.</b></section>
<section class="pairs"><h2>Ambiguous pair candidates</h2>
<table><thead><tr><th>Category</th><th>Left</th><th>Right</th><th>Score</th><th>3D IoU</th><th>Decision</th></tr></thead><tbody id="pairs"></tbody></table>
</section></main>
<script>
const data=__PAYLOAD__;
const copiedImages=__COPIED__;
const missingImages=__MISSING__;
const trackRoot=document.querySelector('#tracks');
const detail=document.querySelector('#details');
const filter=document.querySelector('#filter');
const categories=[...new Set(data.tracks.map(t=>t.category))].sort();
categories.forEach(c=>{const o=document.createElement('option');o.value=c;o.textContent=c;filter.appendChild(o)});
document.querySelector('#summary').textContent='Observations: '+data.summary.observation_count+' · tracks: '+data.summary.track_count+' · ambiguous pairs: '+data.summary.ambiguous_pair_count+' · multi-observation tracks: '+data.tracks.filter(t=>t.observation_count>1).length+' · review photos: '+copiedImages.length;

function fitPhoto(img){
  if(img.naturalWidth && img.naturalHeight){img.parentElement.style.aspectRatio=img.naturalWidth+'/'+img.naturalHeight;}
}
function imageFigure(o, compact=false){
  const points=(o.polygon||[]).map(p=>p[0]+','+p[1]).join(' ');
  const source=copiedImages.includes(o.source_image)?'review_images/'+o.source_image:'';
  const figureClass=compact?' class="compact-figure"':'';
  const body=source
    ? '<img src="'+source+'" alt="'+o.source_image+'" onload="fitPhoto(this)">'
    : '<div class="missing">Source image missing: '+o.source_image+'</div>';
  return '<figure'+figureClass+'><div class="photo">'+body+'<svg viewBox="0 0 1 1" preserveAspectRatio="none"><polygon points="'+points+'"></polygon></svg></div><figcaption>'+o.source_image+' · '+o.region_id+' · segmentation confidence '+o.segmentation_confidence+'</figcaption></figure>';
}
function candidateCard(t){
  const index=data.tracks.indexOf(t);
  const preview=t.observations.slice(0,1).map(o=>imageFigure(o,true)).join('');
  return '<article class="candidate-card" data-index="'+index+'"><h4>'+t.instance_id+'</h4><div class="muted">'+t.observation_count+' observation'+(t.observation_count===1?'':'s')+' · confidence '+t.association_confidence+'</div>'+preview+'</article>';
}
function bindTrackClicks(){
  document.querySelectorAll('.track').forEach(el=>el.onclick=()=>show(Number(el.dataset.index)));
  document.querySelectorAll('.candidate-card').forEach(el=>el.onclick=()=>show(Number(el.dataset.index)));
}
function render(){
  const rows=data.tracks.filter(t=>filter.value==='all'||t.category===filter.value);
  trackRoot.innerHTML=rows.map(t=>'<article class="track" data-index="'+data.tracks.indexOf(t)+'"><b>'+t.instance_id+'</b> · '+t.category+' · <span class="'+t.status+'">'+t.status+'</span><br>observations: '+t.observation_count+' · images: '+t.supporting_images.join(', ')+' · association confidence: '+t.association_confidence+'</article>').join('');
  bindTrackClicks();
}
function show(i){
  const t=data.tracks[i];
  const candidates=data.tracks.filter(other=>other.category===t.category && other.instance_id!==t.instance_id);
  const candidateText=candidates.length
    ? '<h3>Other '+t.category+' candidates for comparison</h3><p class="muted">These are separate tracks. If one shows the same physical object, the association step missed a merge.</p><div class="candidate-grid">'+candidates.map(candidateCard).join('')+'</div>'
    : '<p class="muted">No other candidate track exists for this category.</p>';
  detail.innerHTML='<h2>'+t.instance_id+'</h2><p>Category: '+t.category+' · status: '+t.status+' · observations: '+t.observation_count+' · confidence: '+t.association_confidence+'</p><div class="images">'+t.observations.map(o=>imageFigure(o)).join('')+'</div>'+candidateText;
  bindTrackClicks();
}
document.querySelector('#pairs').innerHTML=data.pairs.filter(p=>p.decision==='ambiguous').map(p=>'<tr><td>'+p.category+'</td><td>'+p.left_region_id+'</td><td>'+p.right_region_id+'</td><td>'+p.score+'</td><td>'+p.aabb_iou+'</td><td>'+p.decision+'</td></tr>').join('');
filter.onchange=render;render();
</script></body></html>"""
    html = html.replace("__PAYLOAD__", payload)
    html = html.replace("__COPIED__", json.dumps(copied_images))
    html = html.replace("__MISSING__", json.dumps(missing_images))

    path = args.output / "instance_association_review.html"
    path.write_text(html)
    print(
        json.dumps(
            {
                "viewer": str(path),
                "tracks": len(tracks),
                "ambiguous_pairs": data.get("ambiguous_pair_count", 0),
                "copied_images": len(copied_images),
                "missing_images": missing_images,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
