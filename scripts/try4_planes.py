"""Discover surface directions and offsets. No final shell or inferred topology."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, sha, report, preview


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(length < 1e-9):
        raise ValueError("Insufficient directional support")
    return v / length


def frame(normals, camera_up):
    up = unit(np.median(camera_up, axis=0))
    for _ in range(4):
        dot = normals @ up
        ok = abs(dot) > .91
        if not ok.any():
            raise ValueError("Cannot establish vertical")
        up = unit(np.median(normals[ok] * np.sign(dot[ok,None]), axis=0))
    u = np.eye(3)[np.argmin(abs(up))]
    x = unit(u - up * (u @ up))
    y = np.cross(up,x)
    wall = normals[abs(normals @ up) < .25]
    if not len(wall):
        raise ValueError("No vertical surfaces")
    angles = np.arctan2(wall@y,wall@x)
    moment = np.exp(4j*angles).mean()
    yaw = np.angle(moment)/4
    a = np.cos(yaw)*x + np.sin(yaw)*y
    return np.stack([a,np.cross(up,a),up]), float(abs(moment))


def collect(room,out,cams):
    manifest = {r["name"]:r for r in read(out/"image_transforms.json")["images"]}
    samples = []
    for index,c in enumerate(cams):
        stem = Path(c["name"]).stem
        source = room/"output_try3/alignment"/(stem+"_alignment.npz")
        if sha(source)!=manifest[c["name"]]["points_hash"]:
            raise ValueError("Stale points")
        with np.load(source) as data:
            p = data["points"].astype(float)
        valid = cv.imread(str(out/"valid_depth_masks"/(stem+".png")),0)
        keep = cv.erode(valid,np.ones((5,5),np.uint8))[2:-2:3,2:-2:3]>0
        dx = p[2:-2:3,4::3] - p[2:-2:3,:-4:3]
        dy = p[4::3,2:-2:3] - p[:-4:3,2:-2:3]
        n = np.cross(dx,dy)
        keep &= np.linalg.norm(n,axis=2)>1e-9
        D = np.array(c["correction"])
        world = (p[2:-2:3,2:-2:3][keep]-c["raw_center"])@D.T+c["center"]
        samples.append(np.column_stack([world,unit(n[keep])@D.T,np.full(len(world),index)]))
    return np.vstack(samples)


def peaks(points, normals, ids, centers, width):
    values = []
    for k in range(3):
        select = abs(normals[:,k])>.90
        z,view = points[select,k],ids[select]
        if len(z)<20:
            continue
        bins = np.arange(*(np.percentile(z,[.1,99.9])+[-3*width,3*width]),width)
        hist = np.convolve(np.histogram(z,bins)[0],[1,2,3,2,1],mode="same")
        for sign in [-1,1]:
            # A potential envelope must contain most camera centers on its inner side.
            limit = np.quantile(sign*centers[:,k],.90)
            found = []
            for i in np.argsort(-hist):
                offset = bins[i]+width/2
                if sign*offset<=limit or hist[i]<=0 or any(abs(offset-x)<5*width for x in found):
                    continue
                if i==0 or i>=len(hist)-1 or hist[i]<max(hist[i-1],hist[i+1]):
                    continue
                mask = abs(z-offset)<2*width
                votes = np.bincount(view[mask])
                support = np.flatnonzero(votes>=20)
                if len(support)<2:
                    continue
                found.append(offset)
                values.append(dict(axis=k,side=sign,offset=float(np.median(z[mask])),
                                   views=support.tolist(),samples=int(mask.sum()),rank=len(found)))
                if len(found)==3:
                    break
    return values


def junctions(p,n,ids,planes,width):
    result = []
    for x in [a for a in planes if a["axis"]==0 and a["rank"]==1]:
        for y in [a for a in planes if a["axis"]==1 and a["rank"]==1]:
            xy = [x["offset"],y["offset"]]
            near = abs(p[:,:2]-xy)
            votes = []
            for k in range(2):
                local = (near[:,k]<2*width)&(near[:,1-k]<5*width)&(abs(n[:,k])>.9)
                votes.append(np.flatnonzero(np.bincount(ids[local])>=10).tolist())
            result.append(dict(xy=xy,nearby_views=votes,shared_views=sorted(set(votes[0])&set(votes[1]))))
    return result


def diagram(p,c,planes):
    # Equal scale on both axes. Show only density and independent plane offsets.
    extent = max(np.percentile(abs(p[:,:2]),99.8),np.max(abs(c[:,:2])))*1.1
    hist = np.histogram2d(*p[:,:2].T,bins=660,range=[[-extent,extent]]*2)[0]
    density = np.clip(255*np.log1p(hist.T[::-1])/np.log1p(max(2,np.percentile(hist,99.97))),0,255)
    draw = cv.applyColorMap(density.astype("uint8"),cv.COLORMAP_OCEAN)
    def pos(x):
        return int((x/extent+1)*330)
    for plane in planes:
        k,v = plane["axis"],pos(plane["offset"])
        if k<2:
            xy = ((v,0),(v,659)) if k==0 else ((0,659-v),(659,659-v))
            cv.line(draw,*xy,(45,175,250) if plane["rank"]==1 else (120,100,95),1)
    for i,(a,b,_) in enumerate(c):
        xy = (pos(a),659-pos(b))
        cv.circle(draw,xy,4,(130,255,85),-1)
        cv.putText(draw,str(i+1),np.add(xy,[4,-5]),0,.4,(165,255,160))
    return draw


def run(room):
    out = room/"output_try4"
    data = read(out/"camera_calibration.json")
    if data["decision"]!="proceed" or data["transforms_hash"]!=sha(out/"image_transforms.json"):
        raise ValueError("Camera gate failed")
    cams = [c for c in data["cameras"] if c["connected"]]
    raw = collect(room,out,cams)
    ids = raw[:,6].astype(int)
    centers = np.array([c["center"] for c in cams])
    up = -np.array([c["rotation"] for c in cams])[:,:,1]
    origin = np.median(centers,axis=0)
    basis,strength = frame(raw[:,3:6],up)
    p,n,c = (raw[:,:3]-origin)@basis.T,raw[:,3:6]@basis.T,(centers-origin)@basis.T
    scale = float(np.median(np.linalg.norm(p-c[ids],axis=1)))
    width = scale/60
    planes = peaks(p,n,ids,c,width)
    splits = []
    for i in range(2):
        mask = ids%2==i
        local,s = frame(raw[mask,3:6],up[i::2])
        angles = np.degrees(np.arccos(np.clip(np.max(abs(local@basis.T),axis=0),0,1)))
        # Compare offsets in one fixed frame after independent direction checks.
        subset = peaks(p[mask],n[mask],ids[mask],c,width)
        splits.append(dict(angles_deg=angles.tolist(),strength=s,planes=subset))
    for a in planes:
        distances = [min([abs(b["offset"]-a["offset"]) for b in group["planes"]
                         if (b["axis"],b["side"])==(a["axis"],a["side"])]+[np.inf]) for group in splits]
        a["split_distance"] = [d if np.isfinite(d) else None for d in distances]
        a["repeatable"] = bool(max(distances)<3*width)
    repeat = {(a["axis"],a["side"]) for a in planes if a["repeatable"]}
    passed = (strength>.25 and max(max(g["angles_deg"]) for g in splits)<8
              and (2,1) in repeat and (2,-1) in repeat and len(repeat)>=5)
    decision = "proceed" if passed else "revise"
    corners = junctions(p,n,ids,planes,width)
    save(out/"plane_candidates.json",dict(decision=decision,corners=corners,calibration_hash=sha(out/"camera_calibration.json"),
         origin=origin.tolist(),basis_rows=basis.tolist(),names=[a["name"] for a in cams],bin_width=width,
         strength=strength,planes=planes,splits=splits,units="relative",status="hypotheses only"))
    img = diagram(p,c,planes)
    if not cv.imwrite(str(out/"plane_density.png"),img):
        raise IOError("Density plot failed")
    rows = "".join(f'<tr><td>{["X","Y","Height"][a["axis"]]}</td><td>{a["offset"]:.3f}</td>'
                   f'<td>{len(a["views"])}</td><td>{"Yes" if a["repeatable"] else "Unresolved"}</td></tr>' for a in planes)
    report(out,"plane_review.html","Candidate planes",
           f'{decision.upper()} · Orange lines show strongest offsets. Grey lines mark alternatives. '
           'Green numbers index connected cameras in the list below. Lines extend beyond observed surfaces. '
           'Furniture can also produce peaks. No room corners have been accepted.<br>'+preview(img)+
           '<p>'+", ".join(f'{i+1} = {a["name"]}' for i,a in enumerate(cams))+
           '</p><table><tr><th>Axis</th><th>Relative offset</th><th>Views</th><th>Repeated in both halves</th></tr>'+rows+'</table>')
    print(decision,strength,width,[g["angles_deg"] for g in splits])
    print("Adjacent plane support in shared views", [len(a["shared_views"]) for a in corners])
    for a in planes:
        print(a["axis"],round(a["offset"],3),a["samples"],len(a["views"]),a["repeatable"],a["split_distance"])
    if not passed:
        raise SystemExit(1)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
