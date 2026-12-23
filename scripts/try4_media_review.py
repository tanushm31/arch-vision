"""Build an isolated, versioned media assembly and offline source-camera comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
from jsonschema import validate

from try4_alignment import validate_alignment
from try4_construct import contact, intersects
from try4_fusion_review import encoded
from try4_handoff import SCHEMAS, inside
from try4_media import fit, study, summarize
from try4_outlines import corners, plane, transform
from try4_pixels import read, save, sha
from try4_surround import estimate


def geometry(base,studies):
    """Use local wall coordinates (along wall, back, up). No joins or hidden hardware."""
    pieces = []
    for key,item in base.items():
        x,z,u,t = item['rect']
        back,front = item['depth']
        if key=='cabinet' and studies[key]['layout']['front']:
            a,b = studies[key]['layout']['front']
            z,t = t-b*(t-z),t-a*(t-z)
        if front<=back or not x<u or not z<t:
            raise ValueError('Invalid body')
        body = [x,-front,z,u,-back,t]
        pieces.append(dict(key=key,box=body))
        if key=='screen':
            continue
        layout = studies[key]['layout']
        for axis in ('horizontal','vertical'):
            for seam in layout[axis]:
                r = seam['at']
                if axis=='vertical':
                    pos = x+r*(u-x)
                    start,end = [pos,-front,z],[pos,-front,t]
                else:
                    pos = item['rect'][3]-r*(item['rect'][3]-item['rect'][1])
                    start,end = [x,-front,pos],[u,-front,pos]
                if any(not body[j]<=p[j]<=body[j+3] for p in (start,end) for j in range(3)):
                    raise ValueError('Seam outside front')
                pieces[-1].setdefault('marks',[]).append(dict(start=start,end=end,source=seam['source']))
    boxes = {p['key']:p['box'] for p in pieces}
    if not inside(base['panel']['rect'],base['screen']['rect']) or not contact(boxes['panel'],boxes['screen']):
        raise ValueError('Unattached display')
    for i,a in enumerate(pieces):
        if any(intersects(a['box'],b['box']) for b in pieces[:i]):
            raise ValueError('Overlapping media solids')
    return pieces


def check(data):
    validate(data,read(SCHEMAS/'try4_media.schema.json'))
    for item in data['assemblies']:
        studies,base = item['studies'],item['base']
        for key,d in studies.items():
            by_name = {t['name']:t['observation'] for t in d['tests']}
            if len(by_name)!=len(d['tests']):
                raise ValueError('Repeated camera')
            def infer(rows):
                if key=='surround':
                    return estimate(rows,base['panel']['rect'])
                return fit(rows,key)
            if infer(list(by_name.values()))!=d['layout']:
                raise ValueError('Unsupported layout')
            for t in d['tests']:
                if (t['name'] in t['train'] or len(set(t['train']))!=len(t['train'])
                        or infer([by_name[n] for n in t['train']])!=t['prediction']):
                    raise ValueError('Invalid prediction')
            if key!='surround' and summarize(d['tests'])!=d['scores']:
                raise ValueError('Changed scores')
        if item['pieces']!=geometry(base,studies):
            raise ValueError('Changed assembly')


def package(room):
    out = room/'output_try4'
    alignment = read(out/'camera_alignment.json')
    validate_alignment(alignment)
    sources = dict(alignment['sources'],**{'camera_alignment.json':sha(out/'camera_alignment.json')})
    if any(Path(k).name!=k or sha(out/k)!=v for k,v in sources.items()):
        raise ValueError('Stale baseline')
    model,plan,results = study(room)
    assemblies = []
    for pair,views,studies in results:
        wall = next(w for w in plan['walls'] if w['id']==pair['panel']['wall'])
        base = {}
        for key,f in pair.items():
            if f:
                node = next(n for n in model['nodes'] if n['id']=='+'.join(f['tracks']))
                base[key] = {k:node[k] for k in ('id','rect','depth','status')}
        # The wall-local axis can be reversed relative to a front-facing photograph.
        direction = wall['side']*(1 if wall['axis']==1 else -1)
        assemblies.append(dict(wall=wall['id'],direction=direction,base=base,studies=studies,
                               pieces=geometry(base,studies)))
    data = dict(schema_version='try4.media.1',decision='review_only',sources=sources,
                baseline=alignment['decision'],excluded=alignment['excluded'],assemblies=assemblies,
                units='Relative. Local coordinates along wall, back, up. Recovered camera poses.',
                limits=['Shared planes and calibration','Front bounds estimated from seam endpoints',
                        'Screen and depth from frozen preview','No joinery or concealed structure',
                        'Spacing-only predictions are optional and unverified'])
    check(data)
    save(out/'media_studies.json',data)
    return results,plan


def projected(view,key,t,f,wall):
    """Clip the held-out predictions to valid pixels before drawing the camera overlay."""
    H = plane(view['P'],wall['axis'],f['surface'])
    x,z,u,top = f['rect']
    marks = []
    mask = view[key]['valid']
    h,w = mask.shape
    for c in t['checks']:
        r = c['at']
        a,b = t['prediction']['front'] or (0.,1.)
        p = np.linspace(.002,.998,240)
        X,Y = (p,p*0+r) if c['axis']=='horizontal' else (p*0+r,a+p*(b-a))
        valid = mask[(Y*h).astype(int),(X*w).astype(int)]
        uv = transform(H,np.column_stack((x+X*(u-x),top-Y*(top-z))))
        parts = np.split(uv,np.flatnonzero(np.diff(valid))+1)
        visible = parts[0 if valid[0] else 1::2]
        marks.append(dict(source=c['source'],hit=c['hit'],
                          lines=[s[[0,-1]].round(1).tolist() for s in visible if len(s)>2]))
    return marks


def write(room):
    out = room/'output_try4'
    results,plan = package(room)
    path = out/'media_studies.json'
    data = read(path)
    check(data)
    for item,(pair,views,_) in zip(data['assemblies'],results,strict=True):
        wall = next(w for w in plan['walls'] if w['id']==item['wall'])
        item['photos'] = []
        for v in views:
            marks,regions = [],[]
            for key in ('panel','cabinet'):
                if key in v:
                    H = plane(v['P'],wall['axis'],pair[key]['surface'])
                    pts = corners(pair[key]['rect'])
                    if (pts@H[2,:2]+H[2,2]>.01).all():
                        regions.extend(transform(H,pts))
                    test = next(t for t in item['studies'][key]['tests'] if t['name']==v['name'])
                    marks.extend(projected(v,key,test,pair[key],wall))
            h,w = v['photo'].shape[:2]
            lo,hi = np.zeros(2),np.array([w,h])
            if regions:
                lower = np.maximum(lo,np.min(regions,axis=0))
                upper = np.minimum(hi,np.max(regions,axis=0))
                if (upper>lower).all():
                    pad = .15*max(upper-lower)
                    lo,hi = np.maximum(lo,lower-pad),np.minimum(hi,upper+pad)
            item['photos'].append(dict(name=v['name'],src=encoded(v['photo']),marks=marks,
                                       crop=[*lo.tolist(),*hi.tolist()]))
        item['photos'].sort(key=lambda p:-sum(m['hit'] is True for m in p['marks']))
    data['digest'] = sha(path)
    source = Path(__file__).with_suffix('.html')
    html = source.read_text().replace('__RENDERER__',source.with_name('try4_orbit.js').read_text())
    (out/'media_review.html').write_text(html.replace('__MEDIA__',json.dumps(data).replace('<',r'\u003c')))
    print('Media studies',len(results),data['digest'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    write(parser.parse_args().room)
