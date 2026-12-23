"""Diagnostic, wall-relative false ceiling template. No architectural promotion."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read,save,sha
from try4_outlines import load,level,plane,corners,projected_samples

# Dimensionless design defaults. They never compete as evidence for the existence of a tray.
DEFAULT = (.10,.10,.05)  # rim / short span, exposed strip / short span, projection drop / height
SAMPLES = 48


def footprint(frame):
    sides = []
    for sign in (-1,1):
        for axis in (0,1):
            possible = [p for p in frame["planes"] if p["repeatable"] and
                        (p["axis"],p["side"])==(axis,sign)]
            if not possible:
                raise ValueError("Four repeatable wall directions needed for a rectangular preview")
            sides.append(min(possible,key=lambda p:p["rank"])["offset"])
    if min(np.subtract(sides[2:],sides[:2]))<=0:
        raise ValueError("Inverted footprint")
    return sides


def inset(rect,d):
    x,y,u,v = rect
    if d<0 or 2*d>=min(u-x,v-y):
        raise ValueError("Invalid inset")
    return [x+d,y+d,u-d,v-d]


def template(bounds,floor,top,params):
    rim,gap,drop = map(float,params)
    if min(rim,gap)<=0 or not 0<=drop<1 or top<=floor:
        raise ValueError("Invalid tray fractions")
    short = min(np.subtract(bounds[2:],bounds[:2]))
    outside = inset(bounds,rim*short)
    inside = inset(outside,gap*short)
    return dict(wall_box=bounds,band_outer=outside,band_inner=inside,
                rim_fraction=rim,gap_fraction=gap,projection_drop_fraction=drop,
                projection_z=top-drop*(top-floor))


def distance_maps(v):
    """Assign lines to vanishing directions and ignore non-ceiling boundaries."""
    ceiling = v["ceiling"]
    h,w = ceiling.shape
    margin = max(2,round(.004*min(h,w)))
    allowed = cv.erode(ceiling.astype(np.uint8),np.ones((margin*2+1,)*2,np.uint8))
    lines = v["lines"]
    mid = lines.mean(1)
    delta = lines[:,1]-lines[:,0]
    x,y = np.rint(mid).astype(int).T
    maps = []
    for axis in (0,1):
        vanishing = v["P"][:,axis]
        direction = vanishing[:2]-mid*vanishing[2]
        cross = direction[:,0]*delta[:,1]-direction[:,1]*delta[:,0]
        valid = abs(cross)<.12*np.linalg.norm(direction,axis=1)*np.linalg.norm(delta,axis=1)
        valid &= allowed[y,x]>0
        mask = np.zeros_like(allowed)
        for a,b in np.rint(lines[valid]).astype(int):
            cv.line(mask,a,b,1,1)
        maps.append(cv.distanceTransform(1-(mask&allowed),cv.DIST_L2,3))
    return maps


def edge_points(rect):
    q = corners(rect)
    # Omit uncertain corner turns. The template has no observed corner radius.
    t = np.linspace(.06,.94,SAMPLES)[None,:,None]
    return q[:,None,:]*(1-t)+np.roll(q,-1,axis=0)[:,None,:]*t


def sample(v,H,maps,rect,bounds):
    # Use identical wall stations across insets and widths. Compare both
    # predictions along the same cross section, away from corner turns.
    pts = edge_points(bounds)
    for side in range(4):
        pts[side,:,1-side%2] = rect[(1,2,3,0)[side]]
    margin = .02*min(np.subtract(bounds[2:],bounds[:2]))
    stations = np.concatenate([pts[i,:,i%2] for i in range(4)])
    limits = np.repeat(np.array([[rect[i%2],rect[2+i%2]] for i in range(4)]),SAMPLES,axis=0)
    uv,ok = projected_samples(v,H,pts.reshape(-1,2))
    h,w = v["ceiling"].shape
    x,y = np.rint(np.where(ok[:,None],uv,0)).astype(int).T
    ok &= v["ceiling"][y,x] & (stations>limits[:,0]+margin) & (stations<limits[:,1]-margin)
    # Projected line normals make separation insensitive to foreshortening.
    inv = np.linalg.inv(H).T
    lines = np.array([[0,1,-rect[1]],[1,0,-rect[2]],[0,1,-rect[3]],[1,0,-rect[0]]])
    normals = np.einsum("ij,kj->ik",lines,inv)[:,:2]
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
    distance = np.where(np.arange(len(x))//SAMPLES%2==0,maps[0][y,x],maps[1][y,x])
    return uv,ok,distance,np.repeat(normals,SAMPLES,axis=0)


def paired(a,b,tol):
    # No credit for two predictions hitting one image edge.
    x,m,d,u = a
    y,n,e,v = b
    ok = m & n
    idx = np.flatnonzero(ok)
    delta = x[idx]-y[idx]
    for normal in (u,v):
        ok[idx] &= abs(np.einsum("ij,ij->i",delta,normal[idx]))>2*tol
    return np.array([np.count_nonzero(mask.reshape(4,-1),axis=1)
                     for mask in (ok,ok&(d<=tol),ok&(e<=tol),ok&(d<=tol)&(e<=tol))])


def grid():
    return [(i,j,k) for k in range(0,13,2) for i in range(4,19) for j in range(3,17)]


def measure(v,bounds,floor,top,choices):
    maps = distance_maps(v)
    span = min(np.subtract(bounds[2:],bounds[:2]))
    tol = .012*min(v["ceiling"].shape)
    cache = {}
    def get(i,k):
        if (i,k) not in cache:
            H = plane(v["P"],2,top-k*.01*(top-floor))
            cache[i,k] = sample(v,H,maps,inset(bounds,i*.01*span),bounds)
        return cache[i,k]
    return np.stack([paired(get(i,k),get(i+j,k),tol) for i,j,k in choices])


def score(counts):
    # Equal view weights. Penalize fits supported by a tiny visible sliver.
    valid,outer,inner,both = np.moveaxis(counts.sum(-1),-1,0)
    weight = np.maximum(valid,SAMPLES//2)
    return (.6*both+.2*(outer+inner))/weight


def choose(counts):
    return int(np.argmax(score(counts).mean(0)))


def stats(counts):
    valid,outer,inner,both = counts.sum(axis=(0,2))
    return dict(eligible=int(valid),paired=int(both),
                outer=float(outer/max(1,valid)),inner=float(inner/max(1,valid)),
                joint=float(both/max(1,valid)),score=float(score(counts).mean()),
                side_hits=counts[:,3,:].sum(0).tolist())


def evaluate(counts,choices):
    folds = []
    for parity in (0,1):
        test = np.arange(len(counts))%2==parity
        if not test.any() or test.all():
            continue
        idx = choose(counts[~test])
        folds.append(dict(test_parity=parity,params=(np.array(choices[idx])*.01).tolist(),
                          fit=stats(counts[test,idx]),default=stats(counts[test,-1])))
    return folds


def select(folds):
    if len(folds)<2:
        return "default"
    a,b = folds
    stable = np.max(abs(np.subtract(a["params"],b["params"])))<=.03+1e-9
    good = all(f["fit"]["joint"]>=.25 and f["fit"]["score"]>f["default"]["score"]+.02
               and min(f["fit"]["side_hits"])>=5 for f in folds)
    return "estimated" if stable and good else "default"


def run(room):
    from jsonschema import validate
    from try4_ceiling_review import render
    out = room/"output_try4"
    views,frame = load(room)
    bounds = footprint(frame)
    floor,top = level(frame,-1),level(frame,1)
    choices = grid()+[tuple(round(x*100) for x in DEFAULT)]
    counts = np.stack([measure(v,bounds,floor,top,choices) for v in views])
    idx = choose(counts)
    folds = evaluate(counts,choices)
    modes = {}
    for name,index in (("estimated",idx),("default",-1)):
        params = np.array(choices[index])*.01
        modes[name] = dict(shape=template(bounds,floor,top,params),overall=stats(counts[:,index]),
                           per_view=[dict(name=v["name"],**stats(c[[index]])) for v,c in zip(views,counts)])
    data = dict(schema_version="try4.ceiling.1",decision="review_required",preview=select(folds),
                modes=modes,held_out=folds,grid_size=len(choices)-1,
                sources={key:sha(out/key) for key in ("plane_candidates.json","consensus.json")},
                units="Relative, recovered cameras. Fractions of shorter wall span and reference room height.",
                assumptions=["Rectangular envelope from strongest repeatable offsets. Junctions provisional.",
                             "Uniform perimeter and gap. Parallel inner panel. Sharp corners for scoring.",
                             "Projection level is a nuisance parameter. No physical thickness, attachment or tier depth.",
                             "The template assumes a tray for illustration. It does not detect its presence."],
                excluded=[c["name"] for c in read(out/"camera_calibration.json")["cameras"] if not c["connected"]])
    validate(data,read(Path(__file__).resolve().parents[1]/"src/schemas/try4_ceiling.schema.json"))
    save(out/"ceiling_template.json",data)
    render(out,views,data)
    print("Diagnostic preview",data["preview"],"Held-out folds",folds)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room",type=Path)
    run(parser.parse_args().room)
