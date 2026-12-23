"""Step 5. Recover finite orthogonal wall runs from visible surface measurements."""
import argparse
from pathlib import Path
from collections import defaultdict

import cv2 as cv
import numpy as np

from try4_pixels import read,save,sha,validity
from try4_outlines import projection,transform,plane
from try4_review import load_layer
from try4_segment import photos


def measurements(room):
    from try4_validate import run as validate
    out = room/"output_try4"
    validate(out,4)
    f = read(out/"plane_candidates.json")
    from try4_wall_context import window_regions, adjacent_samples
    windows = window_regions(out)
    cameras = read(out/"camera_calibration.json")["cameras"]
    masks = read(out/"segmentation_evidence.json")["images"]
    basis = np.array(f["basis_rows"])
    views = []
    for (meta,rgb),cam,rec in zip(photos(room),cameras,masks,strict=True):
        if not cam["connected"]:
            continue
        name = meta["name"]
        path = room/"output_try3/alignment"/(Path(name).stem+"_alignment.npz")
        if sha(path)!=meta["points_hash"] or not rec["connected"]:
            raise ValueError("Stale depth or camera")
        with np.load(path) as data:
            raw = data["points"].astype(float)
            valid = validity(raw,data["confidence"])
        if not np.array_equal(valid,cv.imread(str(out/"valid_depth_masks"/(Path(name).stem+".png")),0)>0):
            raise ValueError("Invalid depth mask")
        sem = load_layer(out,rec["semantic_map"],rgb.shape[:2])
        confidence = load_layer(out,rec["confidence_map"],rgb.shape[:2])
        classes = {i["index"]:i["category"] for i in rec["items"] if i["kind"]=="Semantic"}
        def region(label):
            return np.isin(sem,[k for k,v in classes.items() if v==label])
        wall,floor,ceiling = map(region,("wall","floor","ceiling"))
        P,C = projection(cam,meta,f)
        # Always exclude non-structural semantic classes. High-confidence instance
        # conflicts can veto a wall vote, but cannot supply a new surface.
        veto = np.zeros_like(sem,bool)
        for item in rec["items"]:
            if (item["kind"]=="Instance" and item["score"]>=.4 and
                    item["category"] not in ("wall","ceiling","false ceiling","floor")):
                veto |= load_layer(out,item["mask"],sem.shape)>0
        xyz = np.einsum("ijk,lk->ijl",raw-cam["raw_center"],basis@cam["correction"])+C
        keep = cv.erode(valid.astype(np.uint8),np.ones((5,5),np.uint8),
                        borderType=cv.BORDER_CONSTANT,borderValue=0)>0
        v,u = np.where(keep)
        u,v = u[::3],v[::3]
        orig = transform(np.array(meta["map_to_original"]),np.column_stack([u,v]))
        x,y = np.floor((orig+.5)*meta["transport_wh"]/meta["source_wh"]).astype(int).T
        n = np.cross(xyz[v,u+2]-xyz[v,u-2],xyz[v+2,u]-xyz[v-2,u])
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
        p = xyz[v,u]
        clear = (confidence[y,x]>=.4*255)&~veto[y,x]
        horizontal = clear & (abs(n[:,2])>.9)
        vertical = clear & wall[y,x] & (abs(n[:,2])<.27)
        axes = np.full(len(p),-1,np.int8)
        for axis in (0,1):
            axes[vertical & (abs(n[:,axis])>.9)] = axis
        nearby = adjacent_samples(out,[i for i in rec["items"] if i["kind"]=="Instance"],
                                  sem.shape,windows[name],x,y,p,axes)
        img = cv.cvtColor(rgb,cv.COLOR_RGB2BGR)
        lines = cv.createLineSegmentDetector().detect(cv.cvtColor(img,cv.COLOR_BGR2GRAY))[0]
        lines = np.empty((0,2,2)) if lines is None else lines.reshape(-1,2,2)
        lines = lines[np.linalg.norm(lines[:,1]-lines[:,0],axis=1)>.025*min(sem.shape)]
        views.append(dict(name=name,P=P,C=C,rays=(p,axes),window_adjacent=nearby,img=img,lines=lines,wall=wall&~veto,floor=floor,
                          ceiling=ceiling,xy=p[vertical],normals=n[vertical],floor_xyz=p[horizontal&floor[y,x]],
                          ceiling_xyz=p[horizontal&ceiling[y,x]],vetoed=int((veto[y,x]&wall[y,x]).sum())))
    return views,f


def levels(views):
    def height(key):
        votes = [float(np.median(v[key][:,2])) for v in views if len(v[key])>=30]
        if len(votes)<2:
            raise ValueError("Insufficient horizontal support")
        return float(np.median(votes))
    return height("floor_xyz"),height("ceiling_xyz")


def seam_lines(v,floor,top):
    """Require a real image segment between horizontal and wall masks."""
    h,w = v["floor"].shape
    lines = v["lines"]
    delta = lines[:,1]-lines[:,0]
    norm = np.linalg.norm(delta,axis=1)
    perp = delta[:,::-1]*[-1,1]/norm[:,None]
    samples = lines[:,0,None]+np.linspace(.12,.88,9)[None,:,None]*delta[:,None]
    def support(mask,sign):
        x,y = np.rint(samples+sign*.021*min(w,h)*perp[:,None]).astype(int).transpose(2,0,1)
        return ((x>=0)&(x<w)&(y>=0)&(y<h)&mask[y.clip(0,h-1),x.clip(0,w-1)])
    wall = [support(v["wall"],s) for s in [-1,1]]
    result = []
    for key,z in (("floor",floor),("ceiling",top)):
        ok = np.zeros(len(lines),bool)
        for i,s in enumerate([1,-1]):
            ok |= (wall[i]&support(v[key],s)).sum(1)>=5
        H = plane(v["P"],2,z)
        xy = transform(np.linalg.inv(H),lines[ok].reshape(-1,2)).reshape(-1,2,2)
        for pts,pixels in zip(xy,lines[ok]):
            if not np.isfinite(pts).all() or (pts@H[2,:2]+H[2,2]<=0).any():
                continue
            d = abs(pts[1]-pts[0])
            k = int(np.argmin(d))
            if d[k]>.22*d[1-k] or d[1-k]<.05*(top-floor) or d[1-k]>3*(top-floor):
                continue
            result.append(dict(axis=k,offset=float(pts[:,k].mean()),kind=key,
                               interval=sorted(pts[:,1-k].tolist()),pixel=pixels.tolist()))
    return result


def votes(views,floor,top):
    """One depth vote per camera and small wall patch; lines are secondary."""
    step = (top-floor)/14
    grouped = defaultdict(list)
    for vi,v in enumerate(views):
        for k in range(2):
            p = v["xy"]
            p = p[(abs(v["normals"][:,k])>.9)&(p[:,2]>floor)&(p[:,2]<top)]
            if not len(p):
                continue
            cell = np.floor(p[:,[k,1-k]]/step).astype(int)
            order = np.lexsort(cell.T)
            for ids in np.split(order,1+np.flatnonzero(np.any(np.diff(cell[order],axis=0),axis=1))):
                if len(ids)<8:
                    continue
                a,b = np.median(p[ids,:2],axis=0)[[k,1-k]]
                sign = 1 if a>v["C"][k] else -1
                grouped[k,sign].append((a,b,vi,1.,0))
        for s in seam_lines(v,floor,top):
            k,a = s["axis"],s["offset"]
            lo,hi = s["interval"]
            sign = 1 if a>v["C"][k] else -1
            n = max(1,round((hi-lo)/step))
            for b in lo+(np.arange(n)+.5)*(hi-lo)/n:
                grouped[k,sign].append((a,b,vi,.55 if s["kind"]=="floor" else .25,1))
    return {key:np.array(val) for key,val in grouped.items()}


def peaks(rows,step):
    """Discover parallel alternatives without limiting the number of segments."""
    a,b,vi,weights,line = rows.T
    bins = np.floor(b/step)
    ids = np.unique(np.column_stack([bins,vi,line]),axis=0,return_inverse=True)[1].ravel()
    def support(d):
        w = weights*np.maximum(0,1-((a-d)/step)**2)
        best = np.zeros(ids.max()+1)
        np.maximum.at(best,ids,w)
        return float(best.sum())
    candidates = []
    for x in np.unique(np.rint(a[line==0]*6/step))*step/6:
        near = (abs(a-x)<step)&(line==0)
        if len(set(vi[near]))<2 or len(set(bins[near]))<2:
            continue
        candidates.append((support(x),x))
    found = []
    for score,x in sorted(candidates,reverse=True):
        if any(abs(x-p["offset"])<1.35*step for p in found):
            continue
        # Recenter using per-camera, per-cell inliers only.
        d = x
        for _ in range(3):
            w = weights*np.maximum(0,1-((a-d)/step)**2)
            best = np.zeros(ids.max()+1)
            np.maximum.at(best,ids,w)
            d = np.average(a,weights=w*(w==best[ids]))
        near = abs(a-d)<step*.75
        depth = near&(line==0)
        if any(abs(d-p["offset"])<step for p in found):
            continue
        if len(set(vi[depth]))<2 or len(set(bins[depth]))<2:
            continue
        found.append(dict(offset=float(d),strength=round(support(d),2),
                          extent=[float(b[depth].min()),float(b[depth].max())],
                          cameras=sorted(set(vi[depth].astype(int).tolist())),
                          line_cameras=sorted(set(vi[near&(line>0)].astype(int).tolist()))))
    return sorted(found,key=lambda p:-p["strength"])


def fit(views):
    floor,top = levels(views)
    if top<=floor:
        raise ValueError("Invalid reference levels")
    step = (top-floor)/14
    grouped = votes(views,floor,top)
    candidates = {key:peaks(rows,step) for key,rows in grouped.items()}
    # An envelope candidate must contain most cameras. Retain interior alternatives.
    sides = {}
    for (k,sign),planes in candidates.items():
        for p in planes:
            inside = np.mean([sign*(p["offset"]-v["C"][k])>0 for v in views])
            if inside>=.85 and np.ptp(p["extent"])>2*step:
                sides[k,sign] = p["offset"]
                break
    return dict(floor=floor,top=top,step=step,sides=sides,grouped=grouped,candidates=candidates)


def point(k,d,t):
    return [d,t] if k==0 else [t,d]


def contiguous(values):
    indices = np.flatnonzero(values)
    return [g for g in np.split(indices,1+np.flatnonzero(np.diff(indices)>1)) if len(g)]


def runs(rows,offset,lo,hi,step,names):
    a,b,vi,w,line = rows.T
    edges = np.linspace(lo,hi,max(2,1+round((hi-lo)/step)))
    cells = []
    for l,h in zip(edges,edges[1:]):
        near = (abs(a-offset)<step*.75)&(abs(b-(l+h)/2)<step*.8)
        depth = sorted({names[int(i)] for i in vi[near&(line==0)]})
        seams = sorted({names[int(i)] for i in vi[near&(line>0)]})
        state = "repeated" if len(depth)>=2 else "limited" if depth else "gap"
        cells.append(dict(start=float(l),end=float(h),state=state,views=depth,image_lines=seams))
    return cells


def returns(grouped,k,left,right,lo,hi,step):
    """Look for transverse patches running between parallel offsets near a break."""
    faces = []
    for sign in (-1,1):
        rows = grouped.get((1-k,sign))
        if rows is None:
            continue
        a,b,vi,_,line = rows.T
        l,h = sorted([left,right])
        inside = (line==0)&(b>=l-step*.5)&(b<=h+step*.5)&(a>lo+step)&(a<hi-step)
        for d in np.unique(np.round(a[inside]/step))*step:
            near = inside&(abs(a-d)<step*.75)
            cameras = [int(i) for i in np.unique(vi[near]) if
                       np.ptp(b[near&(vi==i)])>=.45*(h-l)]
            if len(cameras)>=2:
                faces.append((float(d),cameras))
    return faces


def alternatives(d,k,sign,lo,hi,views):
    offset = d["sides"][k,sign]
    step = d["step"]
    rows = d["grouped"][k,sign]
    names = [v["name"] for v in views]
    result = []
    for p in d["candidates"][k,sign]:
        other = p["offset"]
        if abs(other-offset)<step or p["extent"][1]<lo or p["extent"][0]>hi:
            continue
        cells = runs(rows,other,lo,hi,step,names)
        for g in contiguous([c["state"]=="repeated" for c in cells]):
            if len(g)<2:
                continue
            l,h = cells[g[0]]["start"],cells[g[-1]]["end"]
            ends = returns(d["grouped"],k,offset,other,lo,hi,step)
            links = [dict(at=x,views=[names[i] for i in ids]) for x,ids in ends
                     if min(abs(x-l),abs(x-h))<=step*1.5]
            chain = [point(k,offset,l),point(k,other,l),point(k,other,h),point(k,offset,h)]
            supported = (any(abs(r["at"]-l)<step for r in links) and
                         any(abs(r["at"]-h)<step for r in links))
            result.append(dict(offset=other,start=l,end=h,transverse=links,
                               path=chain if supported else chain[1:3],
                               status="possible_recess" if supported else "competing_plane"))
    return result


def continuation(views,k,sign,offset,lo,hi,step,floor):
    # Floor beyond the envelope may belong to an adjacent space. Never extend
    # the footprint on the strength of floor visibility alone.
    edges = np.linspace(lo,hi,1+max(1,round((hi-lo)/step)))
    support = []
    for v in views:
        p = v["floor_xyz"]
        p = p[(abs(p[:,2]-floor)<step)&(sign*(p[:,k]-offset)>step)]
        support.append(np.histogram(p[:,1-k],edges)[0]>=10)
    support = np.array(support)
    return [dict(start=float(edges[g[0]]),end=float(edges[g[-1]+1]),
                 views=[v["name"] for v,m in zip(views,support) if m[g].any()])
            for g in contiguous(support.sum(0)>=2)]


def vertical_check(v,xy,floor,top):
    pts = np.column_stack([np.tile(xy,(80,1)),np.linspace(floor,top,80),np.ones(80)])
    rays = np.einsum("ij,kj->ik",pts,v["P"])
    uv = rays[:,:2]/np.maximum(rays[:,2:],1e-9)
    h,w = v["floor"].shape
    ok = (rays[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    if ok.sum()<20:
        return 0.
    from try4_outlines import line_evidence
    return float(line_evidence(v,uv[ok][0],uv[ok][-1]).mean())


def junction(views,d,xy):
    votes = [[],[]]
    step = d["step"]
    for k in (0,1):
        for v in views:
            distance = abs(v["xy"][:,:2]-xy)
            near = ((distance[:,k]<step*.75)&(distance[:,1-k]<step*2)
                    &(abs(v["normals"][:,k])>.9))
            if near.sum()>=20:
                votes[k].append(v["name"])
    shared = set(votes[0])&set(votes[1])
    checks = {v["name"]:vertical_check(v,xy,d["floor"],d["top"])
              for v in views if v["name"] in shared}
    supported = any(value>=.35 for value in checks.values())
    return dict(xy=xy,adjacent=votes,vertical_support=checks,
                status="supported" if supported else "unresolved")


# Cyclic order around a provisional orthogonal envelope. Missing sides stay missing.
ORDER = [(1,-1),(0,1),(1,1),(0,-1)]


def assemble(views,d):
    sides = d["sides"]
    names = [v["name"] for v in views]
    walls = []
    for index,key in enumerate(ORDER,1):
        if key not in sides:
            continue
        k,sign = key
        offset = sides[key]
        p = next(p for p in d["candidates"][key] if p["offset"]==offset)
        lo = sides.get((1-k,-1),p["extent"][0])
        hi = sides.get((1-k,1),p["extent"][1])
        if hi<=lo:
            continue
        cells = runs(d["grouped"][key],offset,lo,hi,d["step"],names)
        repeated = sum(c["state"]=="repeated" for c in cells)/len(cells)
        walls.append(dict(id=f"W{index}",axis=k,side=sign,offset=offset,
                          a=point(k,offset,lo),b=point(k,offset,hi),span=hi-lo,cells=cells,
                          repeated_fraction=repeated,views=[names[i] for i in p["cameras"]],
                          line_views=[names[i] for i in p["line_cameras"]],
                          alternatives=alternatives(d,k,sign,lo,hi,views),
                          beyond=continuation(views,k,sign,offset,lo,hi,d["step"],d["floor"])))
    corners = []
    for a,b in zip(ORDER,ORDER[1:]+ORDER[:1]):
        if a in sides and b in sides:
            corners.append(junction(views,d,point(a[0],sides[a],sides[b])))
    return walls,corners


def metrics(v,fit_sides,floor,top):
    errors = []
    count = 0
    for k in (0,1):
        x = v["xy"][abs(v["normals"][:,k])>.9,k]
        count += len(x)
        for sign in (-1,1):
            if (k,sign) in fit_sides:
                errors.extend(abs(x[sign*(x-v["C"][k])>0]-fit_sides[k,sign]))
    lines = seam_lines(v,floor,top)
    residuals = []
    for s in lines:
        k = s["axis"]
        sign = 1 if s["offset"]>v["C"][k] else -1
        if (k,sign) not in fit_sides:
            continue
        z = floor if s["kind"]=="floor" else top
        a,b = [point(k,fit_sides[k,sign],t) for t in s["interval"]]
        H = plane(v["P"],2,z)
        line = np.cross(H@[*a,1],H@[*b,1])
        length = np.linalg.norm(line[:2])
        if length<1e-8:
            continue
        errors_px = abs(np.array(s["pixel"])@line[:2]+line[2])/length
        residuals.append(float(np.mean(errors_px)))
    return dict(name=v["name"],samples=count,scored=len(errors),
                median_distance=float(np.median(errors)) if errors else None,
                seams=len(lines),scored_seams=len(residuals),
                median_seam_px=float(np.median(residuals)) if residuals else None)


def validation(views,ref):
    results = []
    for i in range(4):
        train = [v for j,v in enumerate(views) if j%4!=i]
        test = views[i::4]
        if len(train)<2 or not test:
            continue
        try:
            d = fit(train)
        except ValueError as exc:
            results.append(dict(test=[v["name"] for v in test],reason=str(exc),scores=[],offsets={}))
            continue
        results.append(dict(test=[v["name"] for v in test],
                            offsets={w["id"]:d["sides"].get((w["axis"],w["side"])) for w in ref},
                            scores=[metrics(v,d["sides"],d["floor"],d["top"]) for v in test]))
    return results


def reconstruct(views):
    d = fit(views)
    walls,joints = assemble(views,d)
    folds = validation(views,walls)
    for w in walls:
        offsets = [f["offsets"].get(w["id"]) for f in folds]
        w["spread"] = float(np.ptp(offsets)) if offsets and None not in offsets else None
        w["stable"] = (len(offsets)==4 and w["spread"] is not None and w["spread"]<=d["step"])
    levels_ok = len(walls)==4 and len(joints)==4
    hypothesis = None
    if levels_ok:
        x,y = walls[0]["span"],walls[1]["span"]
        hypothesis = dict(vertices=[j["xy"] for j in joints],span=[x,y],aspect=max(x,y)/min(x,y),
                          status="provisional_envelope",confirmed_closed=False)
    scores = [s for f in folds for s in f["scores"]]
    def median(key):
        vals = [r[key] for r in scores if r[key] is not None]
        return float(np.median(vals)) if vals else None
    return dict(floor=d["floor"],ceiling_reference=d["top"],cell_size=d["step"],
                envelope=hypothesis,walls=walls,junctions=joints,folds=folds,
                held_out=dict(scored_views=len(scores),median_view_seam_px=median("median_seam_px"),
                              median_view_wall_distance=median("median_distance")),
                views=[dict(name=v["name"],center=v["C"].tolist(),vertical_samples=len(v["xy"]),
                            floor_samples=len(v["floor_xyz"]),instance_vetoes=v["vetoed"]) for v in views])


def run(room):
    from jsonschema import validate
    from try4_wall_review import render
    out = room/"output_try4"
    sources = {k:sha(out/k) for k in ("image_transforms.json","camera_calibration.json",
                                     "plane_candidates.json","segmentation_evidence.json","consensus.json")}
    views,frame = measurements(room)
    data = dict(schema_version="try4.walls.1",decision="review_required",sources=sources,
                units="Relative. Recovered cameras, Step 3 local basis. No metric scale.",
                basis_rows=frame["basis_rows"],origin=frame["origin"],
                excluded=[c["name"] for c in read(out/"camera_calibration.json")["cameras"] if not c["connected"]],
                limitations=["Axis-aligned main envelope only. Alternative runs remain hypotheses.",
                             "Sight lines through openings and flat attachments can vote for different planes.",
                             "Plane evidence at any height does not establish a solid wall or door positions.",
                             "Shared recovered poses, orientation and masks. Fold scores are internal diagnostics."],
                **reconstruct(views))
    from try4_wall_context import compare
    compare(views,data)
    from try4_wall_visibility import inspect
    inspect(views,data["walls"],data["floor"],data["ceiling_reference"],data["cell_size"])
    validate(data,read(Path(__file__).resolve().parents[1]/"src/schemas/try4_walls.schema.json"))
    save(out/"wall_plan.json",data)
    render(out,views,data)
    print("Envelope",data["envelope"],"held out",data["held_out"])
    print("Supported corners",sum(j["status"]=="supported" for j in data["junctions"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
