"""Build an offline developer review from uncropped photos and verified model outputs."""
import argparse
import base64
import json
import re
from urllib.parse import quote
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, sha
from try4_segment import photos, MOVABLE, MODELS, QUERIES, category

GROUPS = {"Windows":["window","blinds","curtain"],"Doors":["door","doorway","door frame","door handle"],
          "TV wall":["television","tv wall panel","tv cabinet"],"Shell":["wall","ceiling","floor"],
          "Ceiling detail":["false ceiling","ceiling fan","fan"],
          "Storage":["cabinet","wardrobe","bookshelf","shelf"],"Movable":sorted(MOVABLE)}
COLORS = ["#35d6fd","#ffb65a","#c088ff","#5debab","#ff6c95","#fbeb72","#99a1ff","#e2836b"]


def topics(label):
    # DINO can emit multiple spans. Use prompt vocabulary for navigation only.
    exact = [g for g,terms in GROUPS.items() if label in terms]
    if exact:
        return exact
    hints = set()
    for phrase in sorted(sum(QUERIES,[]),key=len,reverse=True):
        label,found = re.subn(r"\b"+re.escape(phrase)+r"\b"," ",label)
        if found:
            hints.add(category(phrase))
    return [g for g,terms in GROUPS.items() if hints.intersection(terms)] or ["Other"]


def load_layer(out,info,shape):
    path = out/info["file"]
    if sha(path)!=info["sha256"]:
        raise ValueError("Layer hash mismatch")
    image = cv.imread(str(path),-1)
    if image.shape!=shape or image.dtype!=np.uint8:
        raise ValueError("Layer resolution mismatch")
    return image


def overlaps(masks,items):
    """Diagnostic only. Keep the highest detector score as a comparison point."""
    result = []
    unique = []
    for i in sorted(range(len(masks)),key=lambda j:-items[j]["score"]):
        if not masks[i].any():
            continue
        for j in unique:
            intersection = cv.countNonZero(cv.bitwise_and(masks[i],masks[j]))
            union = cv.countNonZero(cv.bitwise_or(masks[i],masks[j]))
            if intersection >= .9*union:
                result.append(dict(index=i,other=j,iou=intersection/union,
                                   labels=[items[i]["category"],items[j]["category"]]))
                break
        else:
            unique.append(i)
    return result


def encode(array,kind):
    ok,data = cv.imencode("."+kind,array)
    if not ok:
        raise IOError("Preview encoding failed")
    return f"data:image/{kind};base64,"+base64.b64encode(data).decode()


def overlay(mask,color,size):
    binary = cv.resize(mask.astype(np.uint8),size,interpolation=cv.INTER_NEAREST_EXACT)
    edge = cv.morphologyEx(binary,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    image = np.zeros((*binary.shape,4),np.uint8)
    image[binary>0] = [*bytes.fromhex(color[1:])[::-1],85]
    image[edge>0,3] = 255
    image[edge>0,:3] = list(bytes.fromhex(color[1:])[::-1])
    return encode(image,"png")


def contact_sheet(pages,kind):
    # Use the same encoded overlays as the offline page for a quick rendering check.
    def decode(data):
        return cv.imdecode(np.frombuffer(base64.b64decode(data.split(",",1)[1]),np.uint8),-1)
    panel = np.full((((len(pages)+5)//6)*326,6*248,3),22,np.uint8)
    for i,page in enumerate(pages):
        img = decode(page["photo"])
        for layer in page["layers"]:
            if layer["kind"]!=kind or not set(layer["topics"]).intersection({"Windows","Doors","TV wall"}):
                continue
            if kind=="Instance" and not layer["primary"]:
                continue
            tint = decode(layer["data"])
            alpha = tint[:,:,3:]/255
            img = (img*(1-alpha)+tint[:,:,:3]*alpha).astype(np.uint8)
        scale = min(242/img.shape[1],296/img.shape[0])
        small = cv.resize(img,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        y,x = 326*(i//6),248*(i%6)
        cv.putText(panel,page["name"],(x+4,y+18),0,.48,(225,225,225))
        panel[y+24:y+24+small.shape[0],x:x+small.shape[1]] = small
    return panel


def validate(out,key):
    doc = read(out/(key+".json"))
    if (doc["input_hash"]!=sha(out/"image_transforms.json") or doc["revision"]!=MODELS[key][1]
            or doc["model"]!=MODELS[key][0]):
        raise ValueError("Mismatched model or input")
    if key=="mask" and doc["detector_hash"]!=sha(out/"detector.json"):
        raise ValueError("Stale masks")
    rows = doc["images"]
    if [r["name"] for r in rows]!=[r["name"] for r in read(out/"image_transforms.json")["images"]]:
        raise ValueError("Missing, duplicate or out-of-order views")
    return {r["name"]:r for r in rows}


def link_review(review):
    # Only publish a launcher for runs in this checkout.
    root = Path(__file__).resolve().parents[1]/"data"
    path = review.resolve()
    if not path.is_relative_to(root/"runs"):
        return
    url = quote(path.relative_to(root).as_posix())
    (root/"try4_latest.html").write_text(
        f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}">'
        f'<title>Photo review</title><a href="{url}">Open the latest photo review</a>')


def run(room,partial=False,publish=True):
    out = room/"output_try4"
    semantic = validate(out,"semantic")
    if not partial:
        detector,instances = validate(out,"detector"),validate(out,"mask")
        config = read(out/"detector.json")
        if config["queries"]!=QUERIES:
            raise ValueError("Stale class prompts")
    pages,records = [],[]
    cameras = {c["name"]:c["connected"] for c in read(out/"camera_calibration.json")["cameras"]}
    for row,rgb in photos(room):
        name = row["name"]
        h,w = rgb.shape[:2]
        size = (round(960*w/max(h,w)),round(960*h/max(h,w)))
        photo = cv.resize(rgb[:,:,::-1],size,interpolation=cv.INTER_AREA)
        layers,entries,thumbnails,similar = [],[],[],[]
        sem = semantic[name]
        lbl = load_layer(out,sem["label_map"],(h,w))
        load_layer(out,sem["confidence_map"],(h,w))
        if set(np.unique(lbl))!={r["index"] for r in sem["labels"]}:
            raise ValueError("Unknown semantic class")
        def add(kind,item,mask,score,box=None):
            cat = item["category"]
            count = int(np.count_nonzero(mask))
            if count!=item["pixels"] or not 0<=score<=1:
                raise ValueError("Bad item metadata")
            groups = topics(cat)
            entries.append(dict(kind=kind,role="exclude" if cat in MOVABLE else "unverified",review_groups=groups,**item))
            options = sum(GROUPS.values(),[])
            color = COLORS[(options.index(cat) if cat in options else len(layers))%len(COLORS)]
            layers.append(dict(cat=cat,kind=kind,raw=item["raw"],score=round(score,3),color=color,
                               topics=groups,primary=[],ambiguous=not item.get("recognized",True),
                               area=round(100*count/(h*w),3),box=box,quality=item.get("mask_quality"),
                               data=overlay(mask>0,color,size)))
        for item in sem["labels"]:
            if category(item["raw"])!=item["category"]:
                raise ValueError("Label mapping changed")
            add("Semantic",item,lbl==item["index"],item["mean_score"])
        if not partial:
            det = detector[name]["detections"]
            masks = instances[name]["instances"]
            if len(det)!=len(masks):
                raise ValueError("Missing instance")
            for d,item in zip(det,masks):
                if any(item[k]!=v for k,v in d.items()):
                    raise ValueError("Mismatched prompt")
                mask = load_layer(out,item["mask"],(h,w))
                if ((mask!=0)&(mask!=255)).any():
                    raise ValueError("Non-binary mask")
                thumbnails.append(cv.resize(mask,(256,256),interpolation=cv.INTER_NEAREST_EXACT))
                box = (np.array(item["box"])/[w,h,w,h]).tolist()
                if not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
                    raise ValueError("Out-of-bounds box")
                add("Instance",item,mask,item["score"],box)
            similar = overlaps(thumbnails,masks)
            for pair in similar:
                layers[len(sem["labels"])+pair["index"]]["similar"] = pair["other"]+1
            for j,layer in enumerate(layers[len(sem["labels"]):]):
                layer["number"] = j+1
            for group in [*GROUPS,"Other"]:
                candidates = [l for l in layers if l["kind"]=="Instance" and group in l["topics"] and l["area"]>0]
                if candidates:
                    max(candidates,key=lambda l:l["score"])["primary"].append(group)
        visible = {r["category"] for r in entries if r["pixels"]}
        missing = {k:sorted(set(values)-visible) for k,values in GROUPS.items()}
        records.append(dict(name=name,transport_wh=[w,h],source_wh=row["source_wh"],connected=cameras[name],
                       semantic_map=sem["label_map"],confidence_map=sem["confidence_map"],items=entries,
                       no_evidence=missing,overlapping_instances=similar))
        pages.append(dict(name=name,connected=cameras[name],photo=encode(photo,"jpeg"),layers=layers))
    keys = ["semantic"] if partial else list(MODELS)
    title = "Semantic baseline" if partial else "Structure review"
    threshold = "" if partial else (f' · Box threshold {config["threshold"]} · Text threshold {config["text_threshold"]}'
                                   ' · Similar means at least 90% mask IoU on a 256 px grid. All proposals retained.')
    stem = "semantic_review" if partial else "segmentation_review"
    for kind in (["Semantic"] if partial else ["Semantic","Instance"]):
        if not cv.imwrite(str(out/(kind.lower()+"_overview.jpg")),contact_sheet(pages,kind)):
            raise IOError("Contact sheet failed")
    data = json.dumps(dict(pages=pages,groups=GROUPS,title=title,threshold=threshold),allow_nan=False).replace("<","\\u003c")
    review = out/(stem+".html")
    template = Path(__file__).with_name("try4_review.html").read_text()
    marker = "/*__REVIEW__*/null"
    if template.count(marker)!=1:
        raise ValueError("Missing or duplicate review placeholder")
    review.write_text(template.replace(marker,data))
    if not partial:
        save(out/"segmentation_evidence.json",dict(images=records,decision="review_required",
            models=MODELS,thresholds=[config["threshold"],config["text_threshold"]],
            input_hash=sha(out/"image_transforms.json"),artifacts={k:sha(out/(k+".json")) for k in keys},
            coordinates="uncropped transport pixels. Scale by source_wh / transport_wh before map crop."))
    if publish and (not partial or not (out/"segmentation_review.html").exists()):
        link_review(review)
    for group,labels in GROUPS.items():
        print(group, {kind:sum(any(r["kind"]==kind and group in r["review_groups"] and r["pixels"]>0
                                  for r in record["items"]) for record in records) for kind in ("Semantic","Instance")})
    print(stem,len(records),"photos",sum(len(r["items"]) for r in records),"layers")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    parser.add_argument("--semantic-only",action="store_true")
    parser.add_argument("--no-launcher",action="store_true")
    args = parser.parse_args()
    run(args.room,args.semantic_only,not args.no_launcher)
