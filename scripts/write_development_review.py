#!/usr/bin/env python3
"""Create a development-only, stage-by-stage review dashboard.

The dashboard is an evaluation harness. It does not mutate the room model and
it does not encode room-specific corrections into the reconstruction pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


STAGES = [
    (1, "Capture audit", "Are the photos usable and do they cover the room?", [("capture_report.json", "capture report"), ("coverage_graph.png", "coverage graph")]),
    (2, "Exclusion masks", "Are movable and temporary objects excluded without removing architecture?", [("exclusion_evidence.json", "exclusion evidence"), ("exclusion_overlays/image_001.jpg", "exclusion overlay")]),
    (3, "2D segmentation", "Do masks cover the correct pixels in every image?", [("feature_evidence.json", "feature evidence JSON"), ("segmentation_review.html", "open segmentation review")]),
    (4, "Camera and depth alignment", "Do overlapping images share a coherent 3D frame?", [("alignment/alignment_metadata.json", "alignment metadata"), ("alignment/aligned_points_structural_only.ply", "aligned point cloud")]),
    (5, "Instance association", "Are partial observations grouped into the same physical object?", [("instance_tracks.json", "instance tracks"), ("instance_association_review.html", "association review")]),
    (6, "View selection and evidence fusion", "Is the best shape view separated from depth and material evidence?", [("view_selection.json", "view selection"), ("fused_instance_evidence.json", "fused evidence")]),
    (7, "Structured geometry", "Are accepted observations converted into attached, bounded geometry?", [("room_model.json", "structured room model"), ("viewer.html", "neutral geometry viewer")]),
    (8, "Reprojection", "Does the fitted geometry line up again in every supporting photo?", [("reprojection_overlays/image_001.jpg", "reprojection overlay"), ("reprojection_report.json", "reprojection report")]),
    (9, "Geometry validation", "Are attachments, layering, containment, and duplicate objects valid?", [("geometry_validation.json", "geometry validation report")]),
    (10, "Export", "Is the result portable and traceable back to evidence?", [("export_bundle.json", "export bundle"), ("future_design.html", "future-design viewer")]),
]


def build_manifest(output: Path) -> dict:
    stages = []
    for number, name, question, artifacts in STAGES:
        listed = []
        for relative, label in artifacts:
            path = output / relative
            listed.append({"label": label, "path": relative, "exists": path.exists()})
        stages.append({
            "stage": number,
            "name": name,
            "review_question": question,
            "status": "ready" if all(item["exists"] for item in listed) else ("partial" if any(item["exists"] for item in listed) else "not_implemented"),
            "artifacts": listed,
        })
    return {"schema_version": "0.1", "run": output.parent.name, "output_directory": str(output), "development_only": True, "stages": stages}


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a development-only multi-stage review dashboard")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.output)
    (args.output / "development_review.json").write_text(json.dumps(manifest, indent=2) + "\n")
    payload = json.dumps(manifest, separators=(",", ":"))
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Development review · {manifest['run']}</title>
<style>html,body{{margin:0;background:#0b1118;color:#eef4f8;font:14px system-ui}}main{{max-width:1100px;margin:auto;padding:24px}}h1{{margin:0 0 6px}}.note{{color:#b9c8d5;line-height:1.45}}.stage{{background:#121c26;border:1px solid #263746;border-radius:10px;padding:14px;margin:12px 0}}.stage h2{{margin:0 0 6px;font-size:18px}}.question{{color:#b9c8d5;margin:0 0 10px}}.ready{{color:#8ee6a3}}.partial{{color:#ffd166}}.not_implemented{{color:#ff8d8d}}.artifact{{display:inline-block;margin:4px 8px 4px 0}}a,button{{color:#d9efff;background:#1d2b39;border:1px solid #63798b;border-radius:5px;padding:7px 10px;text-decoration:none;cursor:pointer}}select,textarea{{background:#0d151d;color:#fff;border:1px solid #63798b;border-radius:5px;padding:7px}}textarea{{width:100%;min-height:54px;box-sizing:border-box;margin-top:8px}}.review{{display:grid;grid-template-columns:180px 1fr;gap:8px;align-items:center;margin-top:10px}}#global{{width:100%;min-height:80px;box-sizing:border-box}}.toolbar{{display:flex;gap:10px;margin:16px 0;flex-wrap:wrap}}</style></head><body><main><h1>Development review · {manifest['run']}</h1><p class="note">Internal evaluation harness only. Review each stage to locate failures in the pipeline. This does not change the structured room model and is not a homeowner-facing feature. “Not implemented” means the artifact is genuinely missing.</p><div class="toolbar"><button id="export">Export review feedback</button><button id="reset">Reset form</button></div><label>Global notes<textarea id="global" placeholder="What worked, what failed, and what should be investigated next?"></textarea></label><div id="stages"></div></main><script>const manifest={payload};const root=document.querySelector('#stages');function render(){{root.innerHTML=manifest.stages.map(s=>`<section class="stage"><h2>Step ${{s.stage}} of 10 · ${{s.name}}</h2><p class="question">${{s.review_question}}</p><div class="${{s.status}}">Artifact status: ${{s.status}}</div><div>${{s.artifacts.map(a=>a.exists?`<span class="artifact"><a href="${{a.path}}" target="_blank">${{a.label}}</a></span>`:`<span class="artifact">${{a.label}} — missing</span>`).join('')}}</div><div class="review"><label for="decision-${{s.stage}}">Review decision</label><select id="decision-${{s.stage}}"><option value="unreviewed">unreviewed</option><option value="accept">accept</option><option value="revise">revise</option><option value="block">block</option></select><label for="notes-${{s.stage}}">Feedback</label><textarea id="notes-${{s.stage}}" placeholder="Describe the concrete failure or success at this stage."></textarea></div></section>`).join('')}}function collect(){{return {{schema_version:'0.1',development_only:true,run:manifest.run,timestamp:new Date().toISOString(),global_notes:document.querySelector('#global').value,stages:manifest.stages.map(s=>({{stage:s.stage,name:s.name,decision:document.querySelector('#decision-'+s.stage).value,notes:document.querySelector('#notes-'+s.stage).value}}))}}}}document.querySelector('#export').onclick=()=>{{const blob=new Blob([JSON.stringify(collect(),null,2)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='development_review_feedback.json';a.click();URL.revokeObjectURL(a.href);}};document.querySelector('#reset').onclick=()=>{{document.querySelector('#global').value='';manifest.stages.forEach(s=>{{document.querySelector('#decision-'+s.stage).value='unreviewed';document.querySelector('#notes-'+s.stage).value='';}})}};render();</script></body></html>'''
    (args.output / "development_review.html").write_text(html)
    print(json.dumps({"manifest": str(args.output / "development_review.json"), "viewer": str(args.output / "development_review.html"), "ready": sum(stage["status"] == "ready" for stage in manifest["stages"]), "partial": sum(stage["status"] == "partial" for stage in manifest["stages"]), "not_implemented": sum(stage["status"] == "not_implemented" for stage in manifest["stages"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
