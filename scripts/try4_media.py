"""Step 9.2. Visible surface divisions on verified display backings and cabinets."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_camera_render import cameras, verified
from try4_fuse import close_views
from try4_outlines import corners, plane, transform
from try4_pixels import read
from try4_review import load_layer
from try4_handoff import limits
import try4_surround


def groups(model, features):
    """Associate only unique same-wall candidates with overlapping spans and views."""
    selected = {'+'.join(f['tracks']):f for f in features}
    pairs = []
    for node in model['nodes']:
        if node['kind']!='display':
            continue
        panel = selected[node['parent']]
        screen = selected[node['id']]
        px,pz,pu,_ = panel['rect']
        names = {r['name'] for r in panel['views']}
        options = []
        for f in features:
            if f['wall']!=panel['wall'] or f['kind']!='cabinet':
                continue
            x,_,u,z = f['rect']
            overlap = (min(u,pu)-max(x,px))/min(u-x,pu-px)
            if z<=pz and overlap>.5 and len(names & {r['name'] for r in f['views']})>=2:
                options.append(f)
        pairs.append(dict(panel=panel,screen=screen,cabinet=options[0] if len(options)==1 else None))
    ids = [id(p['cabinet']) for p in pairs]
    for item in pairs:
        if ids.count(id(item['cabinet']))>1:
            item['cabinet'] = None
    return pairs


def warp(v,wall,surface,rect,hidden,width=1500):
    """Use a common world direction for every view, retaining invalid and hidden pixels."""
    H = plane(v['P'],wall['axis'],surface)
    height = round(width*(rect[3]-rect[1])/(rect[2]-rect[0]))
    height = max(64,min(2048,height))
    dest = np.float32([[0,height],[width,height],[width,0],[0,0]])
    uv = transform(H,corners(rect))
    native = (uv+.5)*v['scale']-.5
    m = cv.getPerspectiveTransform(native.astype('f'),dest)
    img = cv.warpPerspective(v['original'],m,(width,height))
    m = cv.getPerspectiveTransform(uv.astype('f'),dest)
    visible = cv.warpPerspective((~hidden).astype('uint8'),m,(width,height),flags=cv.INTER_NEAREST)
    visible = cv.erode(visible,np.ones((5,5),np.uint8)).astype(bool)
    return img,visible


def collect(room,plan,pair):
    out = room/'output_try4'
    evidence = {i['name']:i for i in read(out/'segmentation_evidence.json')['images']}
    wall = next(w for w in plan['walls'] if w['id']==pair['panel']['wall'])
    rows = {key:{r['name']:r for r in f['views']} for key,f in pair.items() if f}
    views = []
    for name,v in cameras(room,plan):
        if not v or not any(name in r for r in rows.values()):
            continue
        obs = dict(name=name,P=v['P'],C=v['C'])
        h,w = v['hidden'].shape
        obs['photo'] = cv.resize(v['original'],(w,h),interpolation=cv.INTER_AREA)
        if name in rows['panel']:
            extent = limits(wall,plan)
            img,valid = warp(v,wall,wall['offset'],extent,v['hidden'],2400)
            obs['margins'] = try4_surround.margins(img,valid,extent,pair['panel']['rect'])
        masks = [m for m in evidence[name]['items'] if m['kind']=='Instance']
        for key in ('panel','cabinet'):
            if name not in rows.get(key,{}):
                continue
            f = pair[key]
            hidden = v['hidden'].copy()
            if key=='panel' and name in rows['screen']:
                screen = masks[rows['screen'][name]['proposal']-1]
                hidden |= cv.dilate(load_layer(out,screen['mask'],hidden.shape).astype('uint8'),
                                    np.ones((7,7),np.uint8))>0
            rect = f['rect']
            img,valid = warp(v,wall,f['surface'],rect,hidden)
            obs[key] = dict(img=img,valid=valid,rect=rect)
        views.append(obs)
    return views


def segments(face,axis):
    """Find long, thin seams. Require two-sided contrast to reject ordinary silhouettes."""
    gray = cv.cvtColor(face['img'],cv.COLOR_BGR2GRAY)
    valid = face['valid']
    if axis==1:
        gray,valid = gray.T.copy(),valid.T.copy()
    h,w = gray.shape
    result = []
    lines = cv.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return result
    for x,y,u,v in lines.reshape(-1,4).astype(float):
        if abs(x-u)<.09*w or abs(y-v)>.075*abs(x-u):
            continue
        mid = (y+(v-y)*(w/2-x)/(u-x))/h
        if not .05<mid<.95:
            continue
        X = np.linspace(x,u,100)
        Y = np.linspace(y,v,100)
        col = np.rint(X).astype(int).clip(0,w-1)
        width = max(5,round(.009*min(w,h)))
        row = np.rint(Y+np.arange(-width,width+1)[:,None]).astype(int).clip(0,h-1)
        ok = valid[row,col].all(0)
        length = float(abs(x-u)/w)
        if ok.mean()*length<.07:
            continue
        samples = gray[row,col].astype(float)
        center = samples[1:-1]
        response = np.maximum(np.minimum(samples[0],samples[-1])-center.min(0),
                              center.max(0)-np.maximum(samples[0],samples[-1]))
        strength = float(np.mean(ok & (response>=12))*length)
        if strength>=.06:
            result.append(dict(at=float(mid),strength=strength,start=float(min(x,u)/w),
                               end=float(max(x,u)/w),slope=float((v-y)/(u-x))))
    unique = []
    for line in sorted(result,key=lambda r:-r['strength']):
        if not any(abs(r['at']-line['at'])<.018 for r in unique):
            unique.append(line)
    return unique


def detect(face,kind):
    """An axis indexes the direction of the line, in left-to-right, top-down coordinates."""
    return [[s for s in segments(face,axis)
             if kind!='cabinet' or axis==0 or s['strength']>=.20] for axis in (0,1)]


def consensus(observations):
    result = []
    for lines in observations:
        for line in lines:
            group = []
            for other in observations:
                near = [r for r in other if abs(r['at']-line['at'])<.025]
                if near:
                    group.append(max(near,key=lambda r:r['strength']))
            if len(group)<max(2,.5*len(observations)):
                continue
            at = [g['at'] for g in group]
            result.append(dict(at=float(np.median(at)),votes=len(group),spread=float(np.ptp(at)),
                               source='observed'))
    chosen = []
    for candidate in sorted(result,key=lambda r:(-r['votes'],r['spread'])):
        if all(abs(r['at']-candidate['at'])>.05 for r in chosen):
            chosen.append(candidate)
    return sorted(chosen,key=lambda r:r['at'])


def complete_grid(seams):
    """At most one unverified division, if all supported cuts fit one regular grid."""
    if len(seams)<2:
        return seams
    x = np.array([s['at'] for s in seams])
    for count in (len(x)+1,len(x)+2):
        indices = np.rint(count*x).astype(int)
        if (len(set(indices))!=len(x) or indices.min()<=0 or indices.max()>=count
                or np.max(abs(x-indices/count))>min(.02,.1/count)):
            continue
        missing = sorted(set(range(1,count))-set(indices))
        if missing:
            guess = dict(at=missing[0]/count,votes=0,spread=None,source='spacing_only')
            return sorted([*seams,guess],key=lambda r:r['at'])
        break
    return seams


def fit(observations,kind):
    columns = consensus([obs[1] for obs in observations])
    rows = consensus([obs[0] for obs in observations])
    front = None
    if kind=='cabinet':
        # Estimate the front independently of the visible top plane and shadow.
        intervals = []
        for _,lines in observations:
            matches = [(r['start'],r['end']) for r in lines
                       if any(abs(r['at']-s['at'])<.025 for s in columns)]
            if matches:
                intervals.append(np.median(matches,axis=0))
        if len(intervals)>=2:
            a,b = np.median(intervals,axis=0)
            if b-a>.2:
                front = [float(a),float(b)]
                # Front splits must lie inside the bounds, clear of the top edge.
                rows = [r for r in rows if a+.1*(b-a)<r['at']<b-.1*(b-a)]
        columns = complete_grid(columns)
    return dict(horizontal=rows,vertical=columns,front=front)


def score(obs,face,layout):
    """Predict long seams on unseen images. Count one match per visible prediction."""
    tests = []
    for axis,key in enumerate(('horizontal','vertical')):
        valid = face['valid'] if axis==0 else face['valid'].T
        h,w = valid.shape
        a,b = (layout['front'] or [0.,1.]) if axis else (0.,1.)
        for seam in layout[key]:
            at = seam['at']
            def test(x):
                if not .025<=x<=.975:
                    return None
                window = valid[int(h*(x-.01)):int(h*(x+.01))+1,int(a*w):int(b*w)]
                coverage = float(window.mean()) if window.size else 0.
                if coverage<(.10 if axis==0 else .45):
                    return None
                near = [s for s in obs[axis] if abs(s['at']-x)<=.025]
                return min([abs(s['at']-x) for s in near],default=False)
            # Controls are displaced far enough to avoid overlap with the tested window.
            original = test(at)
            offsets = []
            for x in (at-.065,at+.065):
                if all(abs(x-s['at'])>.05 for s in layout[key]):
                    control = test(x)
                    if control is not None:
                        offsets.append(control is not False)
            hit = None if original is None else original is not False
            tests.append(dict(axis=key,at=at,source=seam['source'],hit=hit,
                              error=original if hit else None,controls=offsets))
    return tests


def evaluate(views,key,height):
    pool = [v for v in views if key in v]
    evidence = [detect(v[key],key) for v in pool]
    tests = []
    for v,obs in zip(pool,evidence):
        train = [j for j,u in enumerate(pool) if not close_views(u,v,height)]
        prediction = fit([evidence[j] for j in train],key)
        checks = score(obs,v[key],prediction)
        tests.append(dict(name=v['name'],train=[pool[j]['name'] for j in train],
                          observation=obs,prediction=prediction,checks=checks,
                          usable=float(v[key]['valid'].mean())))
    return dict(layout=fit(evidence,key),tests=tests)


def summarize(tests):
    trials = [c for row in tests for c in row['checks']]
    result = {}
    for source in ('observed','spacing_only'):
        rows = [t for t in trials if t['source']==source]
        seen = [t for t in rows if t['hit'] is not None]
        shared = [t for t in seen if t['controls']]
        result[source] = dict(visible=len(seen),unscored=len(rows)-len(seen),
                              hits=sum(t['hit'] for t in seen),matched=len(shared),
                              matched_hits=sum(t['hit'] for t in shared),
                              control=float(np.mean([np.mean(t['controls']) for t in shared])) if shared else None)
    return result


def study(room):
    model,plan,features = verified(room)
    result = []
    for pair in groups(model,features):
        views = collect(room,plan,pair)
        studies = {}
        for key in ('panel','cabinet'):
            if not pair[key]:
                continue
            item = evaluate(views,key,model['top']-model['floor'])
            item['scores'] = summarize(item['tests'])
            studies[key] = item
        studies['surround'] = try4_surround.evaluate(views,pair['panel']['rect'],model['top']-model['floor'])
        result.append((pair,views,studies))
    return model,plan,result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    for _,_,studies in study(parser.parse_args().room)[2]:
        for key,d in studies.items():
            if key=='surround':
                print(key,d['layout'],[t['errors'] for t in d['tests']])
                continue
            print(key,d['layout'],d['scores'])
            for t in d['tests']:
                print(t['name'],len(t['train']),[(round(c['at'],3),c['hit'],c['source']) for c in t['checks']])
