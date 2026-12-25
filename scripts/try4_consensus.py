"""Step 4 development QA. Check conflicting masks without creating geometry."""
import argparse
from itertools import permutations
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, sha, validity
from try4_review import load_layer, overlaps
from try4_hardware import review_hardware

# Vocabulary describes hypotheses, never camera names or scene layout.
SEMANTICS = {
    "display": {"television", "crt screen", "monitor"},
    "glazing": {"window"},
    "cover": {"blinds", "curtain"},
    "storage": {"wardrobe", "cabinet"},
    "door": {"door"},
    "ceiling": {"ceiling"},
    "wall": {"wall"},
}
STRIDE = 2
MIN_SAMPLES = 80
MIN_COVERAGE = .18
MIN_IOU = .55


def family(label):
    words = set(label.split())
    if label == "false ceiling":
        return "profile"
    if label == "tv wall panel":
        return "backing"
    if label in ("television", "television tv"):
        return "display"
    if words <= {"door", "doorway", "frame"} and words & {"door", "doorway"}:
        return "door"
    if words == {"window"}:
        return "window"
    if label in ("blinds", "curtain", "window blind curtain"):
        return "cover"
    if words & {"cabinet", "wardrobe"} and "bookshelf" not in words:
        return "storage"
    return None


def groups(items, thumbs):
    # Collapse duplicate prompts before counting votes. Preserve every proposal ID.
    owner = {r["index"]:r["other"] for r in overlaps(thumbs,items)}
    result = {}
    for i,item in enumerate(items):
        if not item["pixels"]:
            continue
        key = owner.get(i,i)
        row = result.setdefault(key,dict(ids=[],scores={}))
        row["ids"].append(i+1)
        kind = family(item["category"])
        if kind:
            row["scores"][kind] = max(round(item["score"],3),row["scores"].get(kind,0))
    return result


def load(room, out, meta, cam, record):
    stem = Path(meta["name"]).stem
    source = room/"output_try3/alignment"/(stem+"_alignment.npz")
    if sha(source)!=meta["points_hash"] or record["connected"]!=cam["connected"]:
        raise ValueError("Stale point map or camera status")
    with np.load(source) as data:
        points = data["points"]
        valid = validity(points,data["confidence"])
    if not np.array_equal(valid,cv.imread(str(out/"valid_depth_masks"/(stem+".png")),0)>0):
        raise ValueError("Invalid depth mask")
    h,w = valid.shape
    if [w,h]!=meta["map_wh"] or meta["transport_wh"]!=record["transport_wh"]:
        raise ValueError("Unexpected frame dimensions")
    # Sample transport pixels at the centers of the recovered map rays.
    y,x = np.indices((h,w))
    xy = np.stack([x,y,np.ones_like(x)],axis=-1) @ np.array(meta["map_to_original"]).T
    uv = np.floor((xy[:,:,:2]+.5)*meta["transport_wh"]/meta["source_wh"]).astype(int)
    if np.any(uv<0) or np.any(uv>=meta["transport_wh"]):
        raise ValueError("Map outside transport")
    def layer(info):
        return load_layer(out,info,tuple(reversed(meta["transport_wh"])))
    semantic = layer(record["semantic_map"])[uv[:,:,1],uv[:,:,0]]
    classes = {i["index"]:i["category"] for i in record["items"] if i["kind"]=="Semantic"}
    aliases = {term:key for key,terms in SEMANTICS.items() for term in terms}
    lookup = {i:aliases.get(c,c) for i,c in classes.items()}
    items = [i for i in record["items"] if i["kind"]=="Instance"]
    thumbs, masks = [], []
    for item in items:
        mask = layer(item["mask"])
        if cv.countNonZero(mask)!=item["pixels"]:
            raise ValueError("Mask area changed")
        thumbs.append(cv.resize(mask,(256,256),interpolation=cv.INTER_NEAREST_EXACT))
        masks.append((mask[uv[:,:,1],uv[:,:,0]]>0).ravel())
    regions = groups(items,thumbs)
    world = (points.astype(float)-cam["raw_center"])@np.array(cam["correction"]).T+cam["center"]
    sample = np.flatnonzero(valid & (x%STRIDE==0) & (y%STRIDE==0))
    return dict(uv=uv,meta=meta,cam=cam,world=world.reshape(-1,3),valid=valid,sample=sample,
                masks=masks,regions=regions,lookup=lookup,semantic=semantic.ravel(),items=items)


def rays(points,cam):
    local = np.einsum("ij,jk->ik",points-cam["center"],cam["rotation"])
    pixel = np.einsum("ij,kj->ik",local,cam["K"])
    return pixel[:,:2]/np.maximum(pixel[:,2:],1e-8), local[:,2]


def correspond(a,b):
    """Return source and target pixel indices with mutually compatible depth."""
    src = a["sample"]
    uv,z = rays(a["world"][src],b["cam"])
    h,w = b["valid"].shape
    ok = (z>0)&(uv[:,0]>=0)&(uv[:,0]<=w-1)&(uv[:,1]>=0)&(uv[:,1]<=h-1)
    x,y = np.rint(uv[ok]).astype(int).T
    src,dst,z = src[ok],y*w+x,z[ok]
    target = b["world"][dst]
    _,depth = rays(target,b["cam"])
    back,forward = rays(target,a["cam"])
    expected = np.column_stack(np.unravel_index(src,a["valid"].shape)[::-1])
    keep = (b["valid"].ravel()[dst] & (forward>0) & (np.abs(z-depth)<=.06*z)
            & (np.linalg.norm(back-expected,axis=1)<=8))
    return src[keep],dst[keep]


def fractions(view,pixels):
    counts = {}
    for index,n in enumerate(np.bincount(view["semantic"][pixels])):
        if n:
            key = view["lookup"][index]
            counts[key] = counts.get(key,0)+int(n)
    return {key:round(n/len(pixels),3) for key,n in sorted(counts.items(),key=lambda p:-p[1])}


def compare(a,b,rows):
    src,dst = correspond(a,b)
    if len(src)<MIN_SAMPLES:
        return
    candidates = {i:b["masks"][i][dst] for i,g in b["regions"].items() if g["scores"]}
    areas = {i:int(mask.sum()) for i,mask in candidates.items()}
    for i,row in rows.items():
        inside = a["masks"][i][src]
        n = int(inside.sum())
        if n<max(MIN_SAMPLES,MIN_COVERAGE*row["samples"]):
            continue
        pixels = dst[inside]
        if len(np.unique(pixels))<MIN_SAMPLES:
            continue
        # IoU restricted to mutually visible rays. Cropped or hidden pixels abstain.
        best,match = 0,None
        for j,mask in candidates.items():
            shared = int(np.count_nonzero(mask & inside))
            iou = shared/(n+areas[j]-shared)
            if iou>best:
                best,match = iou,j
        vote = dict(name=b["cam"]["name"],samples=n,coverage=round(n/row["samples"],3),
                    semantic=fractions(b,pixels),iou=round(best,3),scores={},ids=[])
        if best>=MIN_IOU:
            vote.update(b["regions"][match])
            if "window" in row["scores"] and "window" in vote["scores"]:
                # A mutually visible crop can be dominated by the wall at a jamb.
                # Record the peer mask separately, never as another camera vote.
                sample = b["sample"]
                region = sample[b["masks"][match][sample]]
                if len(region)>=MIN_SAMPLES:
                    vote["mask_semantic"] = fractions(b,region)
        row["others"].append(vote)


def collect(room):
    out = room/"output_try4"
    from try4_validate import run as validate_inputs
    validate_inputs(out,4)
    meta,cameras,evidence = [read(out/(key+".json")) for key in
                             ("image_transforms","camera_calibration","segmentation_evidence")]
    views = [load(room,out,*args) for args in zip(meta["images"],cameras["cameras"],evidence["images"],strict=True)]
    results = {}
    for a in views:
        rows = results[a["cam"]["name"]] = {}
        for i,g in a["regions"].items():
            if not g["scores"].keys() & {"window","door","profile"}:
                continue
            pixels = a["sample"][a["masks"][i][a["sample"]]]
            rows[i] = dict(name=a["cam"]["name"],representative=i+1,**g,
                           labels=[a["items"][k-1]["category"] for k in g["ids"]],
                           connected=a["cam"]["connected"],samples=len(pixels),
                           surrounds_screen=surrounds(a,i),semantic=fractions(a,pixels),others=[],hardware={})
    for a,b in permutations([v for v in views if v["cam"]["connected"]],2):
        compare(a,b,results[a["cam"]["name"]])
    review_hardware(room,views,results)
    return views,[r for rows in results.values() for r in rows.values()]


def decide(row):
    """One vote per camera. Output is a class hypothesis, never an opening."""
    if not row["connected"]:
        return "unsupported", "Camera disconnected"
    votes = [row,*row["others"]]
    def sem(v,k):
        return v["semantic"].get(k,0)
    def score(v,k):
        return v["scores"].get(k,0)
    def glazing(v):
        return sem(v,"glazing")+sem(v,"cover")
    if row["hardware"] and max(sem(v,"door") for v in votes)<.35:
        return "storage_likely", "Similar paired pulls and storage proposals in two photos. Appearance only"
    if row["samples"]<MIN_SAMPLES:
        return "unresolved","Insufficient valid depth in crop"
    if len(votes)<2:
        return "unresolved","No other view passed visibility checks"
    if "profile" in row["scores"]:
        if sum(sem(v,"ceiling")>=.7 for v in votes)>=2 and sem(row,"ceiling")>=.7:
            return "ceiling_only","Ceiling corroborated. Profile and height changes unknown"
        return "unresolved","Missing ceiling corroboration"
    screen = [v for v in votes if score(v,"display")>=.5 and score(v,"display")>score(v,"window")]
    if max(glazing(v) for v in votes)<.5:
        if len(screen)>=2 and row in screen and any(sem(v,"display")>.5 for v in screen):
            return "display","Repeated screen masks with semantic display support"
        if (score(row,"backing")>=.4 and row.get("surrounds_screen")
                and sum(score(v,"backing")>=.4 for v in votes)>=2 and not screen):
            return "tv_backing","Repeated backing masks around a separate screen"
    if "window" in row["scores"] and not screen:
        if (glazing(row)>=.55 and sum(glazing(v)>=.55 for v in votes)>=2
                and any(sem(v,"glazing")>=.15 and glazing(v)>=.55 for v in votes)
                and not any(sem(v,"display")>.5 for v in votes)):
            return "window_area","Glazing or covering corroborated. Aperture count and concealed edges unknown"
        if (sem(row,"glazing")>=.15 and glazing(row)>=.55
                and not any(sem(v,"display")>.5 for v in votes)):
            for peer in row["others"]:
                mask = peer.get("mask_semantic",{})
                if (peer["name"]!=row["name"] and "window" in peer["scores"]
                        and peer["iou"]>=MIN_IOU and mask.get("glazing",0)>=.55):
                    return "window_area","Overlapping window masks with direct glazing in both views. Extent unknown"
    if "door" in row["scores"]:
        if (sem(row,"door")>=.35 and sum(sem(v,"door")>=.35 for v in votes)>=2
                and max(sem(v,"storage") for v in votes)<.35 and max(glazing(v) for v in votes)<.35):
            return "door_area","Door pixels corroborated. Frame, leaf and passage unresolved"
    return "unresolved","Conflicting or insufficient class evidence"


def surrounds(view,i):
    # A backing should enclose a separate display, not duplicate the screen mask.
    x,y,u,v = view["items"][i]["box"]
    for j,g in view["regions"].items():
        if i==j or g["scores"].get("display",0)<.5:
            continue
        l,t,r,b = view["items"][j]["box"]
        if (x<=l<r<=u and y<=t<b<=v and (r-l)*(b-t)<.85*(u-x)*(v-y)
                and (view["masks"][i] & view["masks"][j]).sum()<.25*view["masks"][j].sum()):
            return j+1
    return None


def sensitivity(row):
    """Reapply the rule after removing each peer's evidence, holding poses fixed."""
    peers = set(row["hardware"]) | {v["name"] for v in row["others"]}
    changes = []
    for name in sorted(peers):
        reduced = dict(row,others=[v for v in row["others"] if v["name"]!=name],
                       hardware={k:v for k,v in row["hardware"].items() if k!=name})
        if decide(reduced)[0]!=row["result"]:
            changes.append(name)
    return changes


def run(room):
    from collections import Counter
    from try4_consensus_review import render
    from jsonschema import Draft202012Validator
    out = room/"output_try4"
    sources = {name:sha(out/name) for name in
               ["image_transforms.json","camera_calibration.json","segmentation_evidence.json"]}
    views,rows = collect(room)
    for row in rows:
        row["result"],row["reason"] = decide(row)
        row["sensitive_to"] = sensitivity(row)
    summary = dict(Counter(r["result"] for r in rows))
    data = dict(schema_version="try4.consensus.1",decision="review_required",sources=sources,
                summary=summary,rows=rows,units="per-view mask groups, not physical objects")
    schema = read(Path(__file__).resolve().parents[1]/"src/schemas/try4_consensus.schema.json")
    Draft202012Validator(schema).validate(data)
    save(out/"consensus.json",data)
    render(room,views,rows,correspond)
    print(len(rows),summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
