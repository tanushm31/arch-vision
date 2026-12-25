"""Post-run comparison of independent, verified fresh jobs. No inference inputs."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from verify_try5 import verify


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def inspect(folder):
    with redirect_stdout(sys.stderr):
        verify(folder)
    status = read(folder, "job/status")
    result = read(folder, "result")
    if result["mode"] != "fresh_alignment" or status["reused"]:
        raise ValueError("Need a fresh job without reused steps")
    models = [read(folder, name) for name in ("alignment/alignment_metadata", "semantic", "detector", "mask")]
    model_ids = [(m["model"], m["revision"], m.get("encoder_revision")) for m in models]
    devices = {m["device"] for m in models}
    if len(devices) != 1:
        raise ValueError("Mixed inference devices")
    geometry = read(folder, "integrated_preview")
    nodes = geometry["nodes"]
    x, y, right, back = geometry["bounds"]
    height = geometry["top"] - geometry["floor"]
    walls = {n["id"]: n for n in nodes if n["kind"] == "wall"}
    features = defaultdict(list)
    for node in nodes:
        if node["kind"] == "wall" or "rect" not in node:
            continue
        wall = walls[node["wall"]]
        key = f"{wall['axis']}/{wall['side']}/{node['kind']}"
        origin = [wall["rect"][0], geometry["floor"]] * 2
        edges = [(a-b)/height for a,b in zip(node["rect"], origin, strict=True)]
        features[key].append(dict(edges=edges, status=node["status"], id=node["id"]))
    for group in features.values():
        group.sort(key=lambda row: row["edges"][0])
    records = read(folder, "integrated_alignment")["records"]
    info = dict(job=status["run_id"], device=devices.pop(), seconds=status["elapsed_seconds"],
                stages={k: v["seconds"] for k,v in status["steps"].items()},
                spans=[right-x, back-y, height], spans_per_height=[(right-x)/height, (back-y)/height],
                counts=Counter(n["kind"] for n in nodes), features=features,
                clearance_risks=geometry["clearance_risks"], connected=result["connected"],
                excluded=result["excluded"], verdict=result["decision"], rejected=result["rejected"],
                edge_agreement={r["id"]:r["overall"]["median_agreement"] for r in records})
    if (folder/"colab.json").exists():
        info["colab"] = read(folder, "colab")
    return list(read(folder, "job/manifest")["photos"].values()), model_ids, info


def compare(first, second):
    hashes, models, a = inspect(first)
    other, revisions, b = inspect(second)
    if hashes != other or models != revisions:
        raise ValueError("Different ordered photo hashes or model revisions")
    delta = {}
    for key in sorted(a["features"].keys() | b["features"].keys()):
        left, right = a["features"].get(key, []), b["features"].get(key, [])
        delta[key] = None if len(left) != len(right) else [
            max(abs(x-y) for x,y in zip(u["edges"], v["edges"], strict=True))
            for u,v in zip(left, right)]
    return dict(photos=len(hashes), baseline=a, candidate=b, speedup=a["seconds"]/b["seconds"],
                span_change_percent=[100*(y/x-1) for x,y in zip(a["spans_per_height"],b["spans_per_height"])],
                max_rect_shift_per_height=delta,
                matching="Same axis/side/kind, sorted by wall position. Null means unequal counts. "
                         "Check camera views for axis flips, identity changes and depth.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.baseline.samefile(args.candidate):
        parser.error("Supply two different job folders")
    print(json.dumps(compare(args.baseline, args.candidate), indent=2, allow_nan=False))
