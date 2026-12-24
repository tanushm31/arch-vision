"""Step 4 exploratory outlines only. No accepted wall cuts or hidden structure."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, sha
from try4_segment import photos, MOVABLE
from try4_review import load_layer


def transform(H,xy):
    p = np.einsum("ij,kj->ik",np.column_stack([xy,np.ones(len(xy))]),H)
    return np.divide(p[:,:2],p[:,2:],out=np.full_like(p[:,:2],np.inf),where=abs(p[:,2:])>1e-9)


def projection(cam,meta,frame):
    scale = np.array(meta["transport_wh"])/meta["source_wh"]
    resize = np.diag([*scale,1.])
    resize[:2,2] = (scale-1)/2
    K = resize@cam["original_K"]
    basis = np.array(frame["basis_rows"])
    center = basis@(np.array(cam["center"])-frame["origin"])
    M = K@np.array(cam["rotation"]).T@basis.T
    return np.column_stack([M,-M@center]),center


def plane(P,axis,offset):
    return np.column_stack([np.delete(P[:,:3],axis,1),P[:,3]+offset*P[:,axis]])


def load(room):
    from try4_validate import run as validate
    from jsonschema import validate as check
    out = room/"output_try4"
    validate(out,4)
    data = read(out/"consensus.json")
    check(data,read(Path(__file__).resolve().parents[1]/"src/schemas/try4_consensus.schema.json"))
    for key in ("camera_calibration.json","segmentation_evidence.json","image_transforms.json"):
        if data["sources"][key]!=sha(out/key):
            raise ValueError("Stale votes")
    frame = read(out/"plane_candidates.json")
    cams = read(out/"camera_calibration.json")["cameras"]
    evidence = read(out/"segmentation_evidence.json")["images"]
    views = []
    for (meta,rgb),cam,rec in zip(photos(room),cams,evidence,strict=True):
        if not cam["connected"]:
            continue
        name = cam["name"]
        P,C = projection(cam,meta,frame)
        items = [i for i in rec["items"] if i["kind"]=="Instance"]
        labels = {i["index"]:i["category"] for i in rec["items"] if i["kind"]=="Semantic"}
        sem = load_layer(out,rec["semantic_map"],rgb.shape[:2])
        img = cv.cvtColor(rgb,cv.COLOR_RGB2BGR)
        gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        lines = cv.createLineSegmentDetector().detect(gray)[0]
        lines = np.empty((0,2,2)) if lines is None else lines.reshape(-1,2,2)
        lines = lines[np.linalg.norm(lines[:,1]-lines[:,0],axis=1)>.022*min(gray.shape)]
        def region(classes):
            return np.isin(sem,[k for k,v in labels.items() if v in classes])
        occluded = region(MOVABLE | {"lamp","light","vase","plant"})
        fans = []
        for item in items:
            if item["category"]=="ceiling fan" and item["score"]>=.5:
                x,y,u,w = item["box"]
                if w-y>.02*len(gray) and u-x>w-y:
                    fans.append([(x+u)/2,y])
        views.append(dict(occluded=occluded,fans=fans,P=P,C=C,img=img,name=name,items=items,lines=lines,
                          floor=region({"floor"}),ceiling=region({"ceiling"}),
                          distance=cv.distanceTransform(255-cv.Canny(gray,35,95),cv.DIST_L2,5),
                          rows=[r for r in data["rows"] if r["name"]==name]))
        views[-1]["points"] = points_for_view(room,views[-1],meta,cam,frame)
    return views,frame


def level(frame,sign):
    candidates = [p for p in frame["planes"] if p["axis"]==2 and p["side"]==sign and p["repeatable"]]
    if not candidates:
        raise ValueError("No repeatable horizontal reference")
    return min(candidates,key=lambda p:p["rank"])["offset"]


def ceiling_lines(v,z,height):
    H = plane(v["P"],2,z)
    lines = v["lines"]
    pts = transform(np.linalg.inv(H),lines.reshape(-1,2)).reshape(-1,2,2)
    delta = abs(pts[:,1]-pts[:,0])
    # Require ceiling pixels on both sides to separate internal lines from wall junctions.
    mask = cv.erode(v["ceiling"].astype(np.uint8),np.ones((11,11),np.uint8))
    mid = np.rint(lines.mean(1)).astype(int)
    valid = mask[mid[:,1],mid[:,0]]>0
    valid &= (np.max(abs(pts-v["C"][:2]),axis=(1,2))<height*3)
    valid &= (np.einsum("...j,j->...",pts,H[2,:2])+H[2,2]>0).all(axis=1)
    for k in range(2):
        keep = valid & (delta[:,k]<.09*delta[:,1-k]) & (delta[:,1-k]>.06*height)
        for line in pts[keep]:
            yield k,line[:,k].mean(),*sorted(line[:,1-k]),v["name"]


def points_for_view(room,v,meta,cam,frame):
    stem = Path(v["name"]).stem
    path = room/"output_try3/alignment"/(stem+"_alignment.npz")
    if sha(path)!=meta["points_hash"]:
        raise ValueError("Point map changed")
    from try4_pixels import validity
    with np.load(path) as data:
        xyz = data["points"]
        y,x = np.where(validity(xyz,data["confidence"]))
    sample = np.arange(0,len(x),3)
    y,x = y[sample],x[sample]
    orig = transform(np.array(meta["map_to_original"]),np.column_stack([x,y]))
    uv = np.floor((orig+.5)*meta["transport_wh"]/meta["source_wh"]).astype(int)
    world = np.einsum("ij,kj->ik",xyz[y,x]-cam["raw_center"],cam["correction"])+cam["center"]
    return uv,np.einsum("ij,kj->ik",world-frame["origin"],frame["basis_rows"])


def contour(mask):
    curves = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
    return np.vstack(curves).reshape(-1,2)


def wall_reference(v,mask,frame):
    # Measure the rim as the interior may look through a passage or be occluded.
    uv,xyz = v["points"]
    radius = max(2,round(.012*min(mask.shape)))
    rim = cv.morphologyEx(mask,cv.MORPH_GRADIENT,np.ones((radius*2+1,)*2,np.uint8))
    pts = xyz[rim[uv[:,1],uv[:,0]]>0]
    if len(pts)<40:
        return
    options = []
    for p in frame["planes"]:
        k,s = p["axis"],p["offset"]
        if k==2 or not p["repeatable"] or p["side"]*(s-v["C"][k])<=0:
            continue
        distance = abs(pts[:,k]-s)
        options.append((np.median(distance),k,s))
    if not options:
        return
    err,k,s = min(options)
    if err>frame["bin_width"]*8:
        return
    H = plane(v["P"],k,s)
    return H,k,s,float(err)


def corners(rect):
    x,y,u,w = rect
    return np.array([[x,y],[u,y],[u,w],[x,w]],float)


def estimate(v,mask,frame):
    ref = wall_reference(v,mask,frame)
    if ref is None:
        return
    H,k,s,err = ref
    pts = transform(np.linalg.inv(H),contour(mask))
    if not np.isfinite(pts).all() or (np.einsum("...j,j->...",pts,H[2,:2])+H[2,2]<=0).any():
        return
    rect = np.percentile(pts,[1,99],axis=0).ravel()
    return rect,H,k,s,err


def overlap(a,b):
    lo,hi = np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])
    area = np.maximum(hi-lo,0).prod()
    return float(area/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area))


def line_coverage(lo,hi,segments):
    grid = np.linspace(lo,hi,100)
    covered = np.zeros(len(grid),bool)
    for start,end in segments:
        covered |= (start<=grid)&(grid<=end)
    return float(covered.mean())


def divisions(v,H,rect):
    # Cluster long interior vertical runs. Never assume equally sized panels.
    x,y,u,w = rect
    width,height = u-x,w-y
    lines = transform(np.linalg.inv(H),v["lines"].reshape(-1,2)).reshape(-1,2,2)
    runs = []
    for pair in lines:
        if not np.isfinite(pair).all():
            continue
        s = pair[:,0].mean()
        a,b = sorted(pair[:,1])
        if (x+.1*width<s<u-.1*width and abs(pair[0,0]-pair[1,0])<.09*(b-a)
                and min(b,w)-max(a,y)>.16*height and b-a<1.3*height):
            runs.append((s,a,b))
    peaks = []
    for pos,a,b in runs:
        group = [(l,r) for s,l,r in runs if abs(s-pos)<.035*width]
        support = line_coverage(y,w,group)
        if support>=.5 and len(group)>=2:
            peaks.append((support,len(group),pos))
    cuts = []
    for support,count,pos in sorted(peaks,reverse=True):
        if all(abs(pos-c["at"])>.12*width for c in cuts):
            cuts.append(dict(at=float(pos),support=support,runs=count))
    return sorted(cuts,key=lambda c:c["at"])


def edge_checks(v,H,rect):
    # Direct image support along the projected rectangle. Only visible samples
    # inside the frame are scored. This is a diagnostic, not independent truth.
    xy = corners(rect)
    result = []
    for a,b in zip(xy,np.roll(xy,-1,axis=0)):
        pts = transform(H,np.linspace(a,b,120))
        x,y = np.rint(pts).astype(int).T
        h,w = v["floor"].shape
        valid = (x>=0)&(y>=0)&(x<w)&(y<h)
        hits = v["distance"][y[valid],x[valid]]<=.009*min(w,h)
        result.append(dict(inside=round(float(valid.mean()),3),
                           nearby=round(float(hits.mean()),3) if len(hits) else 0))
    return result


def passage_evidence(v,row):
    """Look through the frame, without requiring a closed door leaf."""
    # corners() starts at the sill. Both jambs and the head must be visible.
    if row['floor_proximity']<.5 or any(e['parallel']<.5 for e in row['edges'][1:]):
        return None
    uv,xyz = v['points']
    axis,s = row['axis'],row['offset']
    _,z,_,t = row['rect']
    # Sample inside the jambs. A flush wardrobe may also have a strong frame.
    quad = np.asarray(row['quad'])
    core = quad.mean(0)+.75*(quad-quad.mean(0))
    mask = np.zeros(v['floor'].shape,np.uint8)
    cv.fillConvexPoly(mask,np.rint(core).astype(np.int32),1)
    col,line = uv.T
    inside = (mask[line,col]>0) & ~v['occluded'][line,col]
    depth = (xyz[inside,axis]-s)*np.sign(s-v['C'][axis])
    margin = max(row['rim_error'],.1*(t-z))
    beyond = int((depth>margin).sum())
    if len(depth)<40 or beyond<=len(depth)/2:
        return None
    return dict(samples=len(depth),beyond=beyond,margin=margin)


def opening_candidates(out,v,frame):
    floor,top = level(frame,-1),level(frame,1)
    scale = top-floor
    result = []
    for r in v["rows"]:
        window = r["result"]=="window_area"
        if not window and ("door" not in r["scores"] or r["result"]=="storage_likely"):
            continue
        weak = not window and max(p["semantic"].get("door",0) for p in [r,*r["others"]])<.25
        i = r["representative"]
        mask = load_layer(out,v["items"][i-1]["mask"],v["floor"].shape)
        if not mask.any():
            continue
        fit = estimate(v,mask,frame)
        if fit is None:
            continue
        rect,H,k,s,err = fit
        x,y,u,w = rect
        if min(u-x,w-y)<.08*scale or err>.1*scale:
            continue
        if w<=floor:
            continue
        if window:
            if w-y<.23*scale or y<floor-.04*scale or w>top+.05*scale:
                continue
        else:
            if (not .2<(u-x)/(w-floor)<.82 or abs(y-floor)>.16*scale or
                    not .55*scale<w-floor<scale or w-y<.45*scale):
                continue
            rect[1] = floor
        H = refine_edges(v,mask,H,rect,window)
        edges = edge_checks(v,H,rect)
        row = dict(name=v["name"],proposal=i,kind="window" if window else "door",
                           axis=k,offset=s,rect=rect.tolist(),rim_error=err,
                           observed_bottom=float(y),edges=edges,quad=transform(H,corners(rect)).tolist(),classification=r["result"],
                           cuts=divisions(v,H,rect) if window else [],peers=[])
        opening_support(v,row)
        if weak:
            evidence = passage_evidence(v,row)
            if not evidence:
                continue
            row['passage'] = evidence
        result.append(row)
    return result


def compare_rectangles(rows,scale):
    for r in rows:
        best = {}
        a = np.array(r["rect"])
        for q in rows:
            if (q["name"]==r["name"] or q["kind"]!=r["kind"] or q["axis"]!=r["axis"]
                    or abs(q["offset"]-r["offset"])>.1*scale):
                continue
            b = np.array(q["rect"])
            iou = overlap(a,b)
            if iou<.35 or best.get(q["name"],{}).get("iou",0)>=iou:
                continue
            best[q["name"]] = dict(name=q["name"],proposal=q["proposal"],iou=round(iou,3),
                                   top_difference=round(float(abs(b[3]-a[3])/scale),3))
        r["peers"] = list(best.values())
        r["status"] = "single_view"
        if any(p["iou"]>=.6 and p["top_difference"]<=.06 for p in r["peers"]):
            r["status"] = "repeated_shape"
        elif best:
            r["status"] = "partial_overlap"


def supported_outlines(rows,height):
    compare_rectangles(rows,height)
    # A geometrically recovered opening needs another view of the same frame.
    kept = [r for r in rows if 'passage' not in r or r['status']=='repeated_shape']
    if len(kept)!=len(rows):
        compare_rectangles(kept,height)
    return kept


def refine_edges(v,mask,H,rect,window):
    """Refine each projected side against long local lines close to the mask rim.
    The image correction is never used to change camera poses or wall coordinates.
    """
    quad = transform(H,corners(rect))
    lines = v["lines"].astype(float)
    radius = max(3,round(.012*min(mask.shape)))
    boundary = cv.morphologyEx(mask,cv.MORPH_GRADIENT,np.ones((2*radius+1,)*2,np.uint8))
    x,y = np.rint(lines.mean(1)).astype(int).T
    lines = lines[boundary[y,x]>0]
    chosen = []
    for i,(a,b) in enumerate(zip(quad,np.roll(quad,-1,axis=0))):
        length = np.linalg.norm(b-a)
        direction = (b-a)/length
        normal = direction[::-1]*[1,-1]
        depth = abs((quad[i-1]-a)@normal)
        along = np.einsum("ijk,k->ij",lines-a,direction)
        off = np.einsum("ijk,k->ij",lines-a,normal)
        lo,hi = along.min(1),along.max(1)
        keep = (hi-lo>.1*length)&(hi>0)&(lo<length)&(abs(off).max(1)<.23*depth)
        keep &= abs(off[:,1]-off[:,0])<.21*(hi-lo)
        best,line = 0,(a,b)
        for j in np.flatnonzero(keep):
            slope = (off[j,1]-off[j,0])/(along[j,1]-along[j,0])
            intercept = off[j,0]-slope*along[j,0]
            end = intercept+slope*length
            if max(abs(intercept),abs(end))>.24*depth:
                continue
            close = keep & (abs(off-intercept-along*slope).max(1)<.6*radius)
            coverage = line_coverage(0,length,zip(lo[close],hi[close]))
            score = coverage-.45*(abs(intercept)+abs(end))/depth
            if score>best and coverage>.23 and (window or i!=0):
                best,line = score,(a+normal*intercept,b+normal*end)
        chosen.append(np.cross([*line[0],1],[*line[1],1]))
    cross = np.cross(np.roll(chosen,1,axis=0),chosen)
    if (abs(cross[:,2])<1e-6).any():
        return H
    refined = cross[:,:2]/cross[:,2:]
    if (not cv.isContourConvex(refined.astype(np.float32)) or
            np.max(abs(refined-quad)/np.maximum(np.ptp(quad,axis=0),1))>.25):
        return H
    return cv.getPerspectiveTransform(corners(rect).astype(np.float32),refined.astype(np.float32))


def ceiling_peaks(lines,axis,tol):
    rows = [l[1:] for l in lines if l[0]==axis]
    choices = []
    for s,_,_,_ in rows:
        near = [(a,b,n) for x,a,b,n in rows if abs(x-s)<tol]
        count = len(set(n for a,b,n in near))
        strength = sum(b-a for a,b,n in near)*min(count,3)
        choices.append((strength,s,near))
    selected = []
    for _,s,runs in sorted(choices,reverse=True):
        if not any(abs(s-x)<2*tol for x,_ in selected):
            selected.append((s,runs))
        if len(selected)>=10:
            break
    return sorted(selected)


def side_score(start,end,runs):
    names = set()
    intervals = []
    for a,b,n in runs:
        if min(b,end)-max(a,start)>.06*(end-start):
            names.add(n)
            intervals.append((a,b))
    coverage = line_coverage(start,end,intervals)
    return dict(coverage=coverage,views=sorted(names))


def trays(views,frame):
    from itertools import combinations
    top = level(frame,1)
    h = top-level(frame,-1)
    candidates = []
    for z in np.linspace(top,top-.12*h,7):
        lines = [line for v in views for line in ceiling_lines(v,z,h)]
        pairs = [[(l,r) for l,r in combinations(ceiling_peaks(lines,k,h*.02),2)
                  if r[0]-l[0]>.35*h] for k in range(2)]
        for (x,left),(u,right) in pairs[0]:
            for (y,bottom),(w,upper) in pairs[1]:
                sides = [side_score(x,u,bottom),side_score(y,w,right),
                         side_score(x,u,upper),side_score(y,w,left)]
                if min(s["coverage"] for s in sides)<.36:
                    continue
                if sum(len(s["views"])>=2 for s in sides)<3:
                    continue
                weight = [s["coverage"]*min(1,len(s["views"])/2) for s in sides]
                score = .7*np.mean(weight)+.3*min(weight)
                candidates.append(dict(rect=[x,y,u,w],z=float(z),sides=sides,score=float(score)))
    # Distinct nested alternatives only. Do not assume a number of tiers.
    selected = []
    for c in sorted(candidates,key=lambda c:-c["score"]):
        def nested(a,b):
            return min(b[0]-a[0],b[1]-a[1],a[2]-b[2],a[3]-b[3])>.035*h
        if all(nested(c["rect"],p["rect"]) or nested(p["rect"],c["rect"]) for p in selected):
            selected.append(c)
    return selected


def projected_samples(v,H,pts):
    uv = transform(H,pts)
    h,w = v["floor"].shape
    valid = (np.einsum("ij,j->i",pts,H[2,:2])+H[2,2]>.01)
    valid &= (uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1)
    return uv,valid


def line_evidence(v,a,b):
    # A nearby edge alone could be clutter. Require a long parallel segment.
    size = np.linalg.norm(b-a)
    if size<1:
        return np.zeros(100,bool)
    u = (b-a)/size
    lines = v["lines"]-a
    along = np.einsum("ijk,k->ij",lines,u)
    offset = np.einsum("ijk,k->ij",lines,u[::-1]*[1,-1])
    close = abs(offset).max(1)<.012*min(v["floor"].shape)
    close &= abs(offset[:,1]-offset[:,0])<.13*abs(along[:,1]-along[:,0])
    grid = np.linspace(0,size,100)
    return np.any((grid>=along[close].min(1)[:,None]) & (grid<=along[close].max(1)[:,None]),axis=0)


def opening_support(v,r):
    quad = np.array(r["quad"])
    floor = v["floor"].astype(np.uint8)
    radius = round(.025*min(floor.shape))
    nearby = cv.dilate(floor,np.ones((radius*2+1,)*2,np.uint8))
    x,y = np.rint(np.linspace(*quad[:2],100)).astype(int).T
    ok = (x>=0)&(x<floor.shape[1])&(y>=0)&(y<floor.shape[0])
    r["floor_proximity"] = float(np.count_nonzero(nearby[y[ok],x[ok]])/100)
    for i,(e,a,b) in enumerate(zip(r["edges"],quad,np.roll(quad,-1,axis=0))):
        hit = line_evidence(v,a,b)
        x,y = np.rint(np.linspace(a,b,len(hit))).astype(int).T
        valid = (x>=0)&(x<floor.shape[1])&(y>=0)&(y<floor.shape[0])
        hidden = np.zeros(len(hit),bool)
        hidden[valid] = v["occluded"][y[valid],x[valid]]
        e["occluded"] = float(hidden.mean())
        hit &= valid & ~hidden
        if i==0 and r["kind"]=="door":
            hit[valid] &= nearby[y[valid],x[valid]]>0
        e["parallel"] = float(hit.mean())
        e["runs"] = np.flatnonzero(np.diff(np.r_[0,hit,0])).reshape(-1,2).tolist()


def curve(rect,index,radius):
    q = corners(rect)
    origin = q[index]
    a,b = q[index-1]-origin,q[(index+1)%4]-origin
    u,v = a/np.linalg.norm(a),b/np.linalg.norm(b)
    t = np.linspace(0,np.pi/2,40)[:,None]
    return origin+radius*((1-np.sin(t))*u+(1-np.cos(t))*v)


def corner_checks(views,c):
    # Compare circular arcs against the corresponding square corner on equal spans.
    checks = []
    x,y,u,w = c["rect"]
    for i in range(4):
        for fraction in [.04,.08,.12,.16]:
            radius = min(u-x,w-y)*fraction
            rounded = curve(c["rect"],i,radius)
            sharp = np.vstack([np.linspace(rounded[0],corners(c["rect"])[i],20),
                               np.linspace(corners(c["rect"])[i],rounded[-1],20)])
            votes = []
            for v in views:
                H = plane(v["P"],2,c["z"])
                uv,ok = projected_samples(v,H,np.vstack([rounded,sharp]))
                if not ok.all() or np.max(np.ptp(uv[:40],axis=0))<.03*min(v["floor"].shape):
                    continue
                a,b = np.rint(uv).astype(int).T
                if v["ceiling"][b,a].mean()<.8:
                    continue
                d = v["distance"][b,a].reshape(2,40)
                arc,square = (d<.004*min(v["floor"].shape)).mean(1)
                votes.append(dict(name=v["name"],arc=float(arc),square=float(square)))
            wins = sum(p["arc"]>.65 and p["arc"]-p["square"]>.2 for p in votes)
            checks.append(dict(corner=i,radius=radius,views=votes,wins=wins))
    return checks


def tray_test(v,c):
    H = plane(v["P"],2,c["z"])
    q = corners(c["rect"])
    hits,total = 0,0
    segments = []
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        uv,ok = projected_samples(v,H,np.linspace(a,b,300))
        if ok.sum()<2:
            continue
        part = uv[ok]
        length = np.linalg.norm(part[0]-part[-1])
        if length<.07*min(v["floor"].shape):
            continue
        segments.append(part[[0,-1]].tolist())
        hits += length*line_evidence(v,part[0],part[-1]).mean()
        total += length
    # A fan box top is only a 2D proxy. It is never used to select a tray.
    proxies = []
    for point in v["fans"]:
        xy = transform(np.linalg.inv(H),[point])[0]
        x,y,u,w = c["rect"]
        inside = x<=xy[0]<=u and y<=xy[1]<=w and H[2,:2]@xy+H[2,2]>0
        proxies.append(dict(pixel=point,inside=bool(inside)))
    return dict(name=v["name"],fan_top_proxies=proxies,segments=segments,visible_px=round(total),aligned=round(float(hits/total),3) if total else None)


def test_trays(views,frame):
    # Keep alternate views out of each line fit. Shared upstream calibration remains.
    folds = []
    for parity in range(2):
        for c in trays(views[parity::2],frame):
            c["test"] = [tray_test(v,c) for v in views[1-parity::2]]
            c["subset"] = parity
            folds.append(c)
    proposals = trays(views,frame)
    for c in proposals:
        c["corners"] = corner_checks(views,c)
        c["test"] = [tray_test(v,c) for v in views]
    return proposals,folds


def run(room):
    from jsonschema import validate
    from try4_outline_review import render
    out = room/"output_try4"
    views,frame = load(room)
    height = level(frame,1)-level(frame,-1)
    if height<=0:
        raise ValueError("Inverted reference planes")
    rows = []
    for v in views:
        for r in opening_candidates(out,v,frame):
            r["height_ratio"] = (r["rect"][3]-r["rect"][1])/height
            H = cv.getPerspectiveTransform(corners(r["rect"]).astype(np.float32),np.array(r["quad"],np.float32))
            r["dividers_px"] = [transform(H,[[c["at"],r["rect"][i]] for i in (1,3)]).tolist() for c in r["cuts"]]
            rows.append(r)
    rows = supported_outlines(rows,height)
    alternatives,folds = test_trays(views,frame)
    data = dict(schema_version="try4.outlines.1",decision="review_required",
                sources={name:sha(out/name) for name in ("plane_candidates.json","consensus.json")},
                units="relative wall coordinates and transport pixels. Recovered camera calibration",
                scope="hypotheses only, no inferred architecture accepted",
                floor=level(frame,-1),ceiling=level(frame,1),openings=rows,
                excluded=[c["name"] for c in read(out/"camera_calibration.json")["cameras"] if not c["connected"]],
                without_candidate=[v["name"] for v in views if not any(r["name"]==v["name"] for r in rows)],
                ceiling_alternatives=alternatives,held_out=folds,
                subset_names=[[v["name"] for v in views[i::2]] for i in range(2)])
    validate(data,read(Path(__file__).resolve().parents[1]/"src/schemas/try4_outlines.schema.json"))
    save(out/"outline_hypotheses.json",data)
    render(out,views,data)
    print(len(rows),"outlines",len(alternatives),"ceiling alternatives",len(folds),"subset fits")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
