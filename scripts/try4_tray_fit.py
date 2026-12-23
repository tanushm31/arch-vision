"""Parallel tray edges and equal-span corner tests in recovered camera coordinates."""
import numpy as np

from try4_ceiling import (DEFAULT, choose, distance_maps, grid, measure, sample, stats, template)
from try4_fuse import close_views
from try4_outlines import corners, curve, plane, projected_samples

RADII = (0.,.02,.04,.06,.08,.10,.12)
DEFAULT_RADIUS = .06
BORDERS = ('band_outer','band_inner')


def span(rect):
    return float(min(np.subtract(rect[2:],rect[:2])))


def turn(rect,index,fraction):
    """Sample the same two endpoints for every radius, evenly by path length."""
    q = corners(rect)
    origin = q[index]
    a,b = q[index-1]-origin,q[(index+1)%4]-origin
    scale = span(rect)
    length = .14*scale
    if not 0<=fraction<.14:
        raise ValueError('Invalid radius')
    arc = curve(rect,index,fraction*scale) if fraction else [origin]
    pts = np.vstack((origin+length*a/np.linalg.norm(a),arc,origin+length*b/np.linalg.norm(b)))
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,s[-1],81),s,x) for x in pts.T],axis=1)


def corner_scores(view,shape,border):
    """Credit visible edges near a predicted turn. Return only comparable corners."""
    H = plane(view['P'],2,shape['projection_z'])
    tol = .005*min(view['ceiling'].shape)
    rows = []
    for i in range(4):
        paths = np.stack([turn(shape[border],i,r) for r in RADII])
        uv,visible = projected_samples(view,H,paths.reshape(-1,2))
        x,y = np.rint(np.where(visible[:,None],uv,0)).astype(int).T
        visible &= view['ceiling'][y,x] & ~view['occluded'][y,x]
        valid = visible.reshape(len(RADII),-1).all(0)
        if valid.mean()<.8 or not valid[40]:
            continue
        paths = uv.reshape(len(RADII),-1,2)
        # A foreshortened turn can look identical to a right angle.
        if np.linalg.norm(paths[0,40]-paths[-1,40])<2*tol:
            continue
        dist = view['distance'][y,x].reshape(len(RADII),-1)[:,valid]
        rows.append(dict(corner=i,scores=(dist<=tol).mean(1).tolist()))
    return rows


def mean_scores(rows):
    if not rows:
        return None
    return np.mean([r['scores'] for r in rows],axis=0)


def compare_turns(views,shapes,folds,border):
    cache = {}
    def get(idx,i):
        if (idx,i) not in cache:
            cache[idx,i] = corner_scores(views[i],shapes[idx],border)
        return cache[idx,i]
    results = []
    for i,train,idx in folds:
        evidence = [s for j in train if (s:=mean_scores(get(idx,j))) is not None]
        test = get(idx,i)
        r = dict(name=views[i]['name'],training_views=len(evidence),corners=test)
        if len(evidence)>=2 and test:
            k = int(np.argmax(np.mean(evidence,axis=0)[1:]))+1
            scores = mean_scores(test)
            r.update(fraction=RADII[k],rounded=float(scores[k]),square=float(scores[0]),
                     default=float(scores[RADII.index(DEFAULT_RADIUS)]))
        results.append(r)
    scored = [r for r in results if 'fraction' in r]
    means = {k:float(np.mean([r[k] for r in scored])) if scored else None
             for k in ('square','rounded','default')}
    stable = (len(scored)>=4 and np.ptp([r['fraction'] for r in scored])<=.02+1e-9
              and means['rounded']>means['square']+.05
              and sum(r['rounded']>r['square'] for r in scored)>=.75*len(scored))
    return dict(views=results,scored=len(scored),means=means,
                source='estimated' if stable else 'default',
                radius_fraction=float(np.median([r['fraction'] for r in scored])) if stable else DEFAULT_RADIUS)


def matched(view,first,second):
    """Compare both alternatives at the intersection of eligible wall stations."""
    maps = distance_maps(view)
    tol = .012*min(view['ceiling'].shape)
    results = []
    for shape in (first,second):
        H = plane(view['P'],2,shape['projection_z'])
        a,b = [sample(view,H,maps,shape[k],shape['wall_box']) for k in BORDERS]
        valid = a[1]&b[1]
        delta = a[0][valid]-b[0][valid]
        valid[valid] = np.logical_and.reduce([
            abs(np.einsum('ij,ij->i',delta,row[3][valid]))>2*tol for row in (a,b)])
        results.append((valid,a[2]<=tol,b[2]<=tol))
    shared = results[0][0]&results[1][0]
    counts = dict(eligible=int(shared.sum()))
    for key,(_,a,b) in zip(('estimate','default'),results):
        counts[key] = [int(np.count_nonzero(shared&mask)) for mask in (a,b,a&b)]
    return counts


def study(model,views):
    bounds,floor,top = (model[k] for k in ('bounds','floor','top'))
    choices = grid()+[tuple(round(x*100) for x in DEFAULT)]
    counts = np.stack([measure(v,bounds,floor,top,choices) for v in views])
    shapes = [template(bounds,floor,top,np.array(choice)*.01) for choice in choices]
    folds,tests = [],[]
    for i,v in enumerate(views):
        train = [j for j,u in enumerate(views) if not close_views(v,u,top-floor)]
        if len(train)<2:
            tests.append(dict(name=v['name'],status='insufficient'))
            continue
        idx = choose(counts[train]) if counts[train,:,3].any() else -1
        folds.append((i,train,idx))
        tests.append(dict(name=v['name'],train=[views[j]['name'] for j in train],
                          status='fit' if idx!=-1 else 'fallback',prediction=shapes[idx],
                          estimate=stats(counts[[i],idx]),default=stats(counts[[i],-1]),
                          matched=matched(v,shapes[idx],shapes[-1])))
    idx = choose(counts) if counts[:,:,3].any() else -1
    fit = stats(np.stack([counts[i,k] for i,_,k in folds])) if folds else None
    base = stats(counts[[i for i,_,_ in folds],-1]) if folds else None
    stable = (len(folds)>=4 and fit['joint']>=.25 and min(fit['side_hits'])>=5
              and fit['score']>base['score']+.02
              and np.max(np.ptp([choices[k] for _,_,k in folds],axis=0))<=3)
    common = [t['matched'] for t in tests if 'matched' in t]
    comparison = dict(eligible=sum(c['eligible'] for c in common))
    for key in ('estimate','default'):
        comparison[key] = [sum(c[key][i] for c in common) for i in range(3)]
    stable = stable and comparison['estimate'][2]>comparison['default'][2]
    turns = {key:compare_turns(views,shapes,folds,key) for key in BORDERS}
    for result in turns.values():
        if not stable:
            result.update(source='default',radius_fraction=DEFAULT_RADIUS)
    return dict(tests=tests,matched=comparison,estimate=shapes[idx],default=shapes[-1],held_out=fit,control=base,
                profile_source='estimated' if stable else 'default',corners=turns,
                radius_candidates=list(RADII),depth_source='default',drop=DEFAULT[2]*(top-floor),
                baseline_conflicts=model['ceiling_study']['conflicts'],placement='isolated_study')
