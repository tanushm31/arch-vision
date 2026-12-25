"""Robust pose corrections with independent validation matches, fixed intrinsics."""
import argparse
import html
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, save, report, sha


def unique_matches(u,v):
    """Order by corresponding pixel locations, ignoring repeated SIFT orientations."""
    coords = np.column_stack((u,v))
    _, ids = np.unique(coords,axis=0,return_index=True)
    # Sort on a subpixel grid to ignore last-bit drift. np.unique supplies
    # a deterministic full-precision tie break. Keep the raw coordinates.
    return ids[np.lexsort(np.round(coords[ids],1).T[::-1])]


def samples(links,names):
    rows = []
    for pair in links:
        i,j = names.index(pair["left"]),names.index(pair["right"])
        X,Y,u,v = [np.array(pair[k]) for k in ("world1","world2","uv1","uv2")]
        ids = unique_matches(u,v)
        if len(ids)>=8:
            rows.append((i,j,X[ids],Y[ids],u[ids],v[ids]))
    return sorted(rows,key=lambda row:row[:2])


def split(rows,fold=None):
    """Hold each match out once, in both directions. None is the final refit."""
    result = []
    for i,j,X,Y,u,v in rows:
        ids = np.arange(len(X))
        held = ids%3==fold if fold is not None else np.zeros(len(ids),bool)
        fit = ids[~held]
        if len(fit)>100:
            fit = fit[np.linspace(0,len(fit)-1,100,dtype=int)]
        result.append((i,j,X,Y,u,v,fit,ids[held]))
    return result


def skew(p):
    x,y,z = p.T
    o = np.zeros(len(x))
    return np.array([[o,-z,y],[z,o,-x],[-y,x,o]]).transpose(2,0,1)


def residual(world,uv,i,j,centers,rotations,K,delta):
    # Translate and rotate each raw point map together with its own camera.
    D, shift = delta
    x = (world-centers[i]) @ D[i].T
    y = x + centers[i]+shift[i]-centers[j]-shift[j]
    P = K[j] @ (D[j] @ rotations[j]).T
    h = y @ P.T
    depth = np.maximum(h[:,2:],.05)
    pred = h[:,:2]/depth
    deriv = (P[:2]-pred[:,:,None]*P[2])/depth[:,:,None]
    return pred-uv, np.concatenate([-deriv@skew(x),deriv],2), np.concatenate([deriv@skew(y),-deriv],2)


def optimize(rows,centers,rotations,K):
    n = len(centers)
    D = np.repeat(np.eye(3)[None],n,axis=0)
    shift = np.zeros_like(centers)
    # Pose priors keep disconnected/weak cameras close to their original poses.
    prior = np.tile([8/.06]*3+[8/.16]*3,n)
    for step in range(12):
        H = np.diag(prior**2)
        g = prior**2 * np.column_stack(([cv.Rodrigues(m)[0].ravel() for m in D],shift)).ravel()
        for i,j,X,Y,u,v,fit,_ in rows:
            for a,b,x,target in [(i,j,X,v),(j,i,Y,u)]:
                err,A,B = residual(x[fit],target[fit],a,b,centers,rotations,K,(D,shift))
                weight = (1+(np.linalg.norm(err,axis=1)/6)**2)**(-.25)
                J = (np.concatenate((A,B),axis=2)*weight[:,None,None]).reshape(-1,12)
                idx = np.r_[6*a:6*a+6,6*b:6*b+6]
                H[np.ix_(idx,idx)] += J.T@J
                g[idx] += J.T@(err*weight[:,None]).ravel()
        update = np.linalg.solve(H,-g).reshape(n,6)
        for i,d in enumerate(update):
            D[i] = cv.Rodrigues(d[:3])[0]@D[i]
            shift[i] += d[3:]
        if np.max(abs(update)) < 1e-6:
            break
    return D,shift


def pair_errors(row,centers,rotations,K,delta):
    i,j,X,Y,u,v,_,test = row
    both = [np.linalg.norm(residual(x[test],t[test],a,b,centers,rotations,K,delta)[0],axis=1)
            for a,b,x,t in [(i,j,X,v),(j,i,Y,u)]]
    return np.maximum(*both)


def cross_validate(rows,centers,rotations,K):
    args = centers,rotations,K
    identity = (np.repeat(np.eye(3)[None],len(centers),axis=0),np.zeros_like(centers))
    before,after = [[] for _ in rows],[[] for _ in rows]
    for fold in range(3):
        held_out = split(rows,fold)
        delta = optimize(held_out,*args)
        for index,row in enumerate(held_out):
            before[index].extend(pair_errors(row,*args,identity))
            after[index].extend(pair_errors(row,*args,delta))
    return [(float(np.median(a)),float(np.median(b))) for a,b in zip(before,after)]


def refine(out):
    raw = read(out/"camera_initial.json")
    if raw["transforms_hash"] != sha(out/"image_transforms.json"):
        raise ValueError("Stale calibration")
    cams = raw["cameras"]
    names = [cam["name"] for cam in cams]
    centers,rotations,K = [np.array([c[k] for c in cams]) for k in ("center","rotation","K")]
    rows = samples(raw["links"],names)
    validation = cross_validate(rows,centers,rotations,K)
    # Never score a training prediction. Only refit after freezing the scores.
    D,shift = optimize(split(rows),centers,rotations,K)
    groups = [{i} for i in range(len(names))]
    scores = []
    for (i,j,X,Y,u,v),errors in zip(rows,validation,strict=True):
        span = min(float(np.linalg.norm(np.ptp(p,axis=0))) for p in (u,v))
        usable = (span>=60 and errors[1]<=12 and max(cams[i]["median_fit_px"],cams[j]["median_fit_px"])<=2)
        if usable:
            group = groups[i]|groups[j]
            for member in group:
                groups[member]=group
        scores.append(dict(left=names[i],right=names[j],test=len(u),span=span,
                           before=errors[0],after=errors[1],supported=usable))
    largest = max(groups,key=len)
    decision = "proceed" if len(largest)>=max(3,.6*len(names)) else "revise"
    for i,c in enumerate(cams):
        c.update(connected=i in largest,raw_center=c["center"],center=(centers[i]+shift[i]).tolist(),
                 rotation=(D[i]@rotations[i]).tolist(),correction=D[i].tolist())
    save(out/"camera_calibration.json",dict(cameras=cams,decision=decision,transforms_hash=raw["transforms_hash"],
         frame="OpenCV camera to world, relative units. Rotate points about raw_center then add corrected center."))
    save(out/"correspondence_report.json",dict(pairs=scores,validation="three_fold_out_of_sample",decision=decision,initial=read(out/"initial_report.json"),
         disconnected=[c["name"] for c in cams if not c["connected"]]))
    table = "".join(f'<tr><td>{html.escape(s["left"])} / {html.escape(s["right"])}</td><td>{s["test"]}</td>'
                    f'<td>{s["before"]:.1f}</td><td>{s["after"]:.1f}</td><td>{"Supported" if s["supported"] else "Weak"}</td></tr>' for s in scores)
    report(out,"correspondence_review.html","Camera agreement",
           f'{len(largest)} of {len(cams)} cameras connected. Each unique match was withheld once across three fits. Errors are in depth pixels. '
           'Support needs a 60 px span and median error at most 12 px. Small samples remain uncertain. '
           '<a href="initial_review.html">See original visual matches</a><table><tr><th>Pair</th><th>Held out</th>'
           '<th>Before</th><th>After</th><th>Result</th></tr>'+table+'</table>')
    print(decision,len(largest),"views",sum(s["supported"] for s in scores),"pairs")
    if decision!="proceed":
        raise SystemExit(1)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    refine(parser.parse_args().output)
