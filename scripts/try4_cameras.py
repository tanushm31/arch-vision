"""Check migrated camera estimates against independent SIFT correspondences."""
import argparse
import html
import itertools
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, sha, preview, report


def rotation(quat):
    x,y,z,w = np.array(quat) / np.linalg.norm(quat)
    return np.eye(3) + 2*np.array([[-y*y-z*z,x*y-z*w,x*z+y*w],
                                   [x*y+z*w,-x*x-z*z,y*z-x*w],
                                   [x*z-y*w,y*z+x*w,-x*x-y*y]])


def project(points, camera):
    p = (points-camera["center"]) @ np.array(camera["rotation"])
    ray = p @ np.array(camera["K"]).T
    return ray[:,:2] / np.maximum(ray[:,2:],1e-8)


def calibrate(p, valid, pose):
    center = np.array(pose["cam_trans"])
    R = rotation(pose["cam_quats"])
    v,u = np.where(valid)
    local = (p[v,u]-center) @ R
    if len(v)<100 or (local[:,2] <= 0).mean() > .01:
        raise ValueError("Insufficient forward rays")
    train = (np.arange(len(v)) % 5 == 0) & (local[:,2]>0)
    K = np.eye(3)
    for i,coord in enumerate((u,v)):
        slope, offset = np.polyfit(local[train,i]/local[train,2],coord[train],1)
        if slope <= 0:
            raise ValueError("Invalid focal length")
        K[i,i],K[i,2] = slope, offset
    cam = dict(name=pose["filename"],center=center.tolist(),rotation=R.tolist(),K=K.tolist())
    error = np.linalg.norm(project(p[v,u],cam)-np.column_stack([u,v]),axis=1)
    cam["median_fit_px"] = float(np.median(error[~train]))
    return cam


def load_views(room):
    out = room/"output_try4"
    align = room/"output_try3/alignment"
    rec = read(out/"image_transforms.json")
    if rec["decision"]!="proceed" or sha(align/"alignment_metadata.json")!=rec["camera_hash"]:
        raise ValueError("Rerun pixel checks")
    poses = {r["filename"]:r for r in read(align/"alignment_metadata.json")["cameras"]}
    archive = room/"output_try3/try3_alignment_input_compact.zip"
    if sha(archive)!=rec["archive_hash"]:
        raise ValueError("Transport changed")
    sift = cv.SIFT_create(nfeatures=4500)
    with zipfile.ZipFile(archive) as bundle:
        for row in rec["images"]:
            name = row["name"]
            stem = Path(name).stem
            path = align/(stem+"_alignment.npz")
            if sha(path)!=row["points_hash"]:
                raise ValueError("Point map changed")
            points = np.load(path)["points"]
            mask = cv.imread(str(out/"valid_depth_masks"/(stem+".png")),0)>0
            cam = calibrate(points,mask,poses[name])
            im = cv.imdecode(np.frombuffer(bundle.read("images/"+name),np.uint8),0)
            keys,desc = sift.detectAndCompute(im,None)
            xy = np.array([k.pt for k in keys]).reshape(-1,2)
            # Match in the larger transport frame, then map both endpoints to depth.
            original = (xy+.5)*np.array(row["source_wh"])/row["transport_wh"]-.5
            M = np.array(row["original_to_map"])
            uv = original @ M[:2,:2].T + M[:2,2]
            u,v = np.rint(uv).astype(int).T
            h,w = mask.shape
            ok = (u>=0)&(u<w)&(v>=0)&(v<h)
            u,v = u.clip(0,w-1),v.clip(0,h-1)
            ok &= mask[v,u]
            cam["original_K"] = (np.array(row["map_to_original"]) @ cam["K"]).tolist()
            yield dict(cam=cam,xy=xy,uv=uv,desc=desc,ok=ok,xyz=points[v,u],
                       small=cv.imread(str(out/"processed"/(stem+".png"))))


def matches(a,b):
    if a["desc"] is None or b["desc"] is None:
        return []
    links = cv.BFMatcher().knnMatch(a["desc"],b["desc"],k=2)
    return [(m.queryIdx,m.trainIdx) for pair in links if len(pair)==2
            for m,n in [pair] if m.distance<.72*n.distance]


def compare(a,b,links):
    ab = matches(a,b)
    ba = set(matches(b,a))
    pairs = [(i,j) for i,j in ab if (j,i) in ba and a["ok"][i] and b["ok"][j]]
    row = dict(left=a["cam"]["name"],right=b["cam"]["name"],usable=len(pairs),inliers=0,status="insufficient")
    if len(pairs)<8:
        return row,None
    i,j = np.array(pairs).T
    # Independent planar patch consensus, never use predicted poses to pick inliers.
    _,mask = cv.findHomography(a["xy"][i],b["xy"][j],cv.RANSAC,4)
    if mask is None:
        return row,None
    i,j = i[mask.ravel()>0],j[mask.ravel()>0]
    # One point can produce several SIFT descriptors at different orientations.
    # Never count the same correspondence twice for support or association.
    from try4_refine import unique_matches
    ids = unique_matches(a["uv"][i],b["uv"][j])
    i,j = i[ids],j[ids]
    row["inliers"]=len(i)
    if len(i)<8:
        return row,None
    left,right = a["uv"][i],b["uv"][j]
    X,Y = a["xyz"][i],b["xyz"][j]
    links.append(dict(left=row['left'],right=row['right'],uv1=left.tolist(),uv2=right.tolist(),
                      world1=X.tolist(),world2=Y.tolist()))
    err = np.maximum(np.linalg.norm(project(X,b["cam"])-right,axis=1),
                     np.linalg.norm(project(Y,a["cam"])-left,axis=1))
    spread = min(float(np.linalg.norm(np.ptp(p,axis=0))) for p in [left,right])
    median = float(np.median(err))
    row.update(median_px=median,p90_px=float(np.percentile(err,90)),
               median_distance=float(np.median(np.linalg.norm(X-Y,axis=1))),
               span_px=spread,status="supported" if median<=12 and spread>=60 else "weak")
    panel = np.hstack([a["small"],b["small"]])
    for k in np.linspace(0,len(i)-1,min(12,len(i)),dtype=int):
        c = (100,230,120) if err[k]<=12 else (60,130,255)
        x = tuple(np.rint(left[k]).astype(int))
        y = tuple(np.rint(right[k]+[a["small"].shape[1],0]).astype(int))
        cv.line(panel,x,y,c,1,cv.LINE_AA)
    return row, panel


def run(room):
    cv.setNumThreads(4)
    cv.setRNGSeed(0)
    out = room/"output_try4"
    views = list(load_views(room))
    cameras = [v["cam"] for v in views]
    results, cards, links = [], [], []
    groups = {c["name"]:{c["name"]} for c in cameras}
    for a,b in itertools.combinations(views,2):
        row,panel = compare(a,b,links)
        results.append(row)
        if panel is None:
            continue
        l,r = row["left"],row["right"]
        if row["status"]=="supported" and max(a["cam"]["median_fit_px"],b["cam"]["median_fit_px"])<=2:
            group = groups[l]|groups[r]
            for name in group:
                groups[name]=group
        cards.append(f'<article><h2>{html.escape(l)} / {html.escape(r)}</h2>'
                     f'{row["status"]} · {row["inliers"]} matches · median {row["median_px"]:.2f} px<br>{preview(panel)}</article>')
    largest = max(groups.values(),key=len)
    for cam in cameras:
        cam["connected"] = cam["name"] in largest and len(largest)>1
    decision = "proceed" if len(largest)>=max(3,.6*len(cameras)) else "revise"
    save(out/"camera_initial.json",dict(cameras=cameras,links=links,frame="OpenCV camera to world, K in map pixels, fitted",
         transforms_hash=sha(out/"image_transforms.json"),decision=decision))
    save(out/"initial_report.json",dict(pairs=results,connected=sorted(largest),decision=decision,
         criteria="Mutual SIFT ratio 0.72, homography RANSAC 4 transport px, >=8 unique inliers spanning >=60 map px, median symmetric error <=12 map px."))
    report(out,"initial_review.html","Initial cross-view checks",
           f"{len(largest)} of {len(views)} views in the largest supported group. Lines join visual matches. "
           "Orange indicates over 12 pixels of disagreement in either direction. These tests cover textured patches only."
           + "".join(cards))
    print(decision, len(largest), "connected, missing",sorted(set(groups)-largest),
          "supported",sum(r["status"]=="supported" for r in results),"worst median",max(c["median_fit_px"] for c in cameras))
    from try4_refine import refine
    refine(out)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
