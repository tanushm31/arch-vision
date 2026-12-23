"""Local full-view semantic labels, text detections, then independent instance masks."""
import argparse
import hashlib
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, sha
from try4_weights import MODELS, ROOT

# Joint prompts grouped by task. All views receive exactly the same queries.
QUERIES = [
    ["door","doorway","door frame","window","window blind","curtain","door handle"],
    ["television","tv wall panel","tv cabinet","bookshelf","wardrobe","cabinet","false ceiling","ceiling fan"],
    ["person","chair","stool","clothes","bag","bed","table","desk","blanket","suitcase"]
]
ALIASES = {"windowpane":"window","blind":"blinds","window blind":"blinds","screen door":"door",
           "television receiver":"television","bookcase":"bookshelf","swivel chair":"chair",
           "armchair":"chair","apparel":"clothes","coffee table":"table","chest of drawers":"cabinet"}
MOVABLE = {"person","chair","stool","clothes","bag","bed","table","desk","blanket","suitcase",
           "pillow","sofa","seat","cushion","computer","monitor","bottle","animal","towel","rug","ottoman"}
CATEGORIES = set(sum(QUERIES,[])) | {"wall","floor","ceiling","blinds"} | MOVABLE
BOX_THRESHOLD = .22
TEXT_THRESHOLD = .2


def category(raw):
    label = raw.lower().strip().rstrip(".")
    return ALIASES.get(label,label)


def photos(room):
    out = room/"output_try4"
    meta = read(out/"image_transforms.json")
    archive = room/"output_try3/try3_alignment_input_compact.zip"
    if sha(archive)!=meta["archive_hash"] or meta["decision"]!="proceed":
        raise ValueError("Stale photo archive")
    with zipfile.ZipFile(archive) as z:
        for row in meta["images"]:
            buf = z.read("images/"+row["name"])
            if hashlib.sha256(buf).hexdigest()!=row["transport_hash"]:
                raise ValueError("Transport hash mismatch")
            rgb = cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_COLOR)[:,:,::-1].copy()
            if list(rgb.shape[1::-1])!=row["transport_wh"]:
                raise ValueError("Unexpected photo size")
            yield row,rgb


def write_png(out,file,array):
    path = out/file
    path.parent.mkdir(exist_ok=True,parents=True)
    if not cv.imwrite(str(path),array) or not np.array_equal(cv.imread(str(path),-1),array):
        raise IOError(file)
    return dict(file=file,sha256=sha(path))


def semantic(proc,model,rgb,device,out,stem):
    batch = proc(images=rgb,return_tensors="pt").to(device)
    logits = model(**batch).logits[0].float().cpu()
    scores,labels = logits.softmax(0).max(0)
    h,w = rgb.shape[:2]
    lbl = cv.resize(labels.numpy().astype(np.uint8),(w,h),interpolation=cv.INTER_NEAREST_EXACT)
    prob = cv.resize(scores.numpy(),(w,h),interpolation=cv.INTER_NEAREST_EXACT)
    items = []
    for idx,count in zip(*np.unique(lbl,return_counts=True)):
        raw = model.config.id2label[int(idx)]
        items.append(dict(raw=raw,category=category(raw),index=int(idx),pixels=int(count),
                          mean_score=float(prob[lbl==idx].mean())))
    return dict(labels=items,label_map=write_png(out,f"semantic/{stem}.png",lbl),
                confidence_map=write_png(out,f"confidence/{stem}.png",np.rint(prob*255).astype(np.uint8)))


def detect(proc,model,rgb,device):
    h,w = rgb.shape[:2]
    detections = []
    for query in QUERIES:
        batch = proc(images=rgb,text=". ".join(query)+".",return_tensors="pt").to(device)
        result = proc.post_process_grounded_object_detection(model(**batch),batch.input_ids,
                 threshold=BOX_THRESHOLD,text_threshold=TEXT_THRESHOLD,target_sizes=[(h,w)])[0]
        for box,score,raw in zip(result["boxes"].tolist(),result["scores"].tolist(),result["text_labels"]):
            box = np.clip(box,0,[w,h,w,h])
            if min(box[2:]-box[:2])<2:
                continue
            label = category(raw)
            detections.append(dict(raw=raw,category=label or "unknown",score=score,box=box.tolist(),
                                   query=QUERIES.index(query),recognized=label in CATEGORIES))
    return dict(detections=detections)


def instances(proc,model,rgb,device,boxes,out,stem):
    import torch
    if not boxes:
        return dict(instances=[])
    inputs = proc(images=rgb,return_tensors="pt")
    original = inputs["original_sizes"]
    features = model.get_image_embeddings(inputs["pixel_values"].to(device))
    items = []
    for start in range(0,len(boxes),6):
        group = boxes[start:start+6]
        prompts = proc(input_boxes=[[r["box"] for r in group]],original_sizes=original,return_tensors="pt")
        pred = model(image_embeddings=features,input_boxes=prompts["input_boxes"].to(device),multimask_output=True)
        best = pred.iou_scores[0].argmax(-1)
        ix = torch.arange(len(group),device=device)
        low = pred.pred_masks[0,ix,best].unsqueeze(0).unsqueeze(2).cpu()
        masks = proc.post_process_masks(low,original)[0].numpy()
        for j,row in enumerate(group):
            region = masks[j,0].astype(np.uint8)*255
            if region.shape!=rgb.shape[:2]:
                raise ValueError("Mask dimensions mismatch")
            count = int(np.count_nonzero(region))
            item = dict(**row,mask_quality=float(pred.iou_scores[0,j,best[j]].item()),
                        pixels=count,mask=write_png(out,f"instances/{stem}_{start+j:03d}.png",region))
            items.append(item)
    return dict(instances=items)


def run(room,key,device):
    import torch
    import transformers as tr
    torch.set_num_threads(4)
    torch.manual_seed(0)
    out = room/"output_try4"
    planes = read(out/"plane_candidates.json")
    if planes["decision"]!="proceed" or planes["calibration_hash"]!=sha(out/"camera_calibration.json"):
        raise ValueError("Rerun plane checks")
    if device=="auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(key,device,flush=True)
    repo,rev = MODELS[key]
    path = ROOT/rev
    proc_cls,model_cls = {"semantic":(tr.AutoImageProcessor,tr.AutoModelForSemanticSegmentation),
                          "detector":(tr.AutoProcessor,tr.AutoModelForZeroShotObjectDetection),
                          "mask":(tr.Sam2Processor,tr.Sam2Model)}[key]
    proc = proc_cls.from_pretrained(path,local_files_only=True,use_fast=False)
    model,info = model_cls.from_pretrained(path,local_files_only=True,use_safetensors=True,output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("Incomplete checkpoint load")
    model = model.eval().to(device)
    inputs = sha(out/"image_transforms.json")
    rows = []
    extra = {}
    if key=="detector":
        extra.update(queries=QUERIES,threshold=BOX_THRESHOLD,text_threshold=TEXT_THRESHOLD)
    if key=="mask":
        source = read(out/"detector.json")
        if source["input_hash"]!=inputs or source["revision"]!=MODELS["detector"][1]:
            raise ValueError("Stale detections")
        detections = {r["name"]:r["detections"] for r in source["images"]}
        extra.update(detector_hash=sha(out/"detector.json"))
    with torch.inference_mode():
        for row,rgb in photos(room):
            name = row["name"]
            stem = Path(name).stem
            if key=="semantic":
                result = semantic(proc,model,rgb,device,out,stem)
            elif key=="detector":
                result = detect(proc,model,rgb,device)
            else:
                result = instances(proc,model,rgb,device,detections[name],out,stem)
            rows.append(dict(name=name,**result))
            print(name,len(next(iter(result.values()))),flush=True)
    save(out/(key+".json"),dict(model=repo,revision=rev,device=device,input_hash=inputs,
         torch=str(torch.__version__),transformers=tr.__version__,images=rows,**extra))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    parser.add_argument("stage",choices=MODELS)
    parser.add_argument("--device",default="auto",choices=["auto","cpu","mps","cuda"])
    args = parser.parse_args()
    run(args.room,args.stage,args.device)
