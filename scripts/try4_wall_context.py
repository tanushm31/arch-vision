"""Check the provisional shell against visible surfaces adjacent to window areas."""
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, sha
from try4_review import load_layer


def window_regions(out):
    from jsonschema import validate
    data = read(out/"consensus.json")
    validate(data,read(Path(__file__).resolve().parents[1]/"src/schemas/try4_consensus.schema.json"))
    for name in ("camera_calibration.json","image_transforms.json","segmentation_evidence.json"):
        if data["sources"][name]!=sha(out/name):
            raise ValueError("Stale window-area review")
    groups = defaultdict(list)
    for r in data["rows"]:
        if r["connected"] and r["result"]=="window_area":
            groups[r["name"]].append(r["representative"])
    return groups


def adjacent_samples(out,items,shape,ids,x,y,p,axes):
    if not ids:
        return []
    region = np.zeros(shape,np.uint8)
    for i in ids:
        region |= load_layer(out,items[i-1]["mask"],shape)
    # Only measure external wall pixels. No assumption about the depth of
    # glazing, shutters, the trim or anything concealed behind a covering.
    radius = max(1,round(.04*min(shape)))
    outside = (region==0)&(cv.dilate(region,np.ones((radius*2+1,)*2,np.uint8))>0)
    selected = outside[y,x] & (axes>=0)
    return [(k,p[selected&(axes==k)]) for k in (0,1) if (selected&(axes==k)).sum()>=30]


def compare(views,data):
    for w in data["walls"]:
        k,sign = w["axis"],w["side"]
        votes = []
        for v in views:
            for axis,p in v.get("window_adjacent",[]):
                if axis!=k:
                    continue
                keep = ((sign*(p[:,k]-v["C"][k])>0)&(p[:,1-k]>=w["a"][1-k])
                        &(p[:,1-k]<=w["b"][1-k])&(p[:,2]>=data["floor"])
                        &(p[:,2]<=data["ceiling_reference"]))
                q = p[keep,k]
                if len(q)>=30:
                    votes.append(dict(name=v["name"],samples=len(q),offset=float(np.median(q))))
        support = [r["offset"] for r in votes]
        context = dict(views=votes,status="insufficient")
        if len(support)>=2:
            delta = float(np.median(support)-w["offset"])
            context.update(median_offset=float(np.median(support)),delta=delta,
                           spread=float(np.ptp(support)),
                           status="consistent" if abs(delta)<=data["cell_size"] and
                           np.ptp(support)<=2*data["cell_size"] else "mixed")
        w["window_context"] = context
        if data["envelope"]:
            span = data["envelope"]["span"][k]
            for alt in w["alternatives"]:
                alt["relative_shift"] = abs(alt["offset"]-w["offset"])/span
