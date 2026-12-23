"""Photo-derived board layout in normalized front-face coordinates, top down."""
import cv2 as cv
import numpy as np

from try4_outlines import corners, plane, transform


def rectify(img, P, axis, surface, rect, shape, scale):
    """Rectify native RGB evidence with the recovered transport homography."""
    w, h = shape
    H = plane(P, axis, surface)
    uv = (transform(H, corners(rect))+.5)*scale-.5
    dest = np.float32([[0,h],[w,h],[w,0],[0,0]])
    M = cv.getPerspectiveTransform(uv.astype('f'), dest)
    return cv.warpPerspective(img, M, (w,h), borderMode=cv.BORDER_REPLICATE)


def bands(gray):
    """Find thin bright or dark strips across a rectified image. No spacing prior."""
    h,w = gray.shape
    short = min(h,w)
    # Lines may still tilt slightly because masks include some depth.
    y,x = np.indices((h, min(160,w)), dtype=np.float32)
    x = (x+.5)*(w/x.shape[1])-.5
    best = np.zeros((h,4))
    for slope in np.linspace(-.09,.09,13):
        rotated = cv.remap(gray,x,y+(x-w/2)*float(slope),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        for t in np.unique(np.rint(short*np.linspace(.012,.046,7)).astype(int)):
            if t<2 or 4*t>=h:
                continue
            delta = round(.79*t)
            smooth = cv.blur(rotated,(1,max(1,round(.55*t)))).astype(np.float32)
            core = smooth[delta:-delta]
            left,right = core-smooth[:-2*delta],core-smooth[2*delta:]
            for sign in (-1,1):
                a,b = sign*left,sign*right
                any_hit = np.maximum(a,b)>21
                both = np.minimum(a,b)>13
                # A long printed line on a book is less likely to traverse the cabinet.
                uniform = np.mean(abs(core-core.mean(1,keepdims=True)) < 28,axis=1)
                score = (.57*any_hit.mean(1)+.43*both.mean(1))*(.25+.75*uniform)
                view = best[delta:-delta]
                improve = score>view[:,0]
                view[improve,0] = score[improve]
                view[improve,1:] = [slope,t,sign]
    result = []
    for i in np.argsort(-best[:,0],kind='stable'):
        score,slope,t,sign = best[i]
        if score < .47:
            break
        if min(i,h-i)<max(.02*h,1.2*t):
            continue
        if any(r['sign']==sign and abs(i-r['at']*h)<max(1.6*t,1.6*r['width']*h,.038*short) for r in result):
            continue
        result.append(dict(at=float(i/h), width=float(t/h), score=float(score), slope=float(slope), sign=int(sign)))
    return result


def detect(img):
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    return dict(horizontal=bands(gray), vertical=bands(gray.T.copy()))


def consensus(observations, span, short):
    """One vote per camera. Prefer a coherent finish and resolvable clear gaps."""
    radius = .06*short/span
    candidates = []
    for rows in observations:
        for r in rows:
            group = []
            for other in observations:
                near = [s for s in other if s['sign']==r['sign'] and abs(s['at']-r['at'])<=radius]
                if near:
                    group.append(max(near,key=lambda s:s['score']))
            if len(group)<max(2,.6*len(observations)):
                continue
            at, width, score = [float(np.median([v[k] for v in group])) for k in ('at','width','score')]
            if min(at,1-at)<max(2*width,.085*short/span):
                continue
            candidates.append(dict(at=at,width=width,score=score,sign=r['sign'],votes=len(group),
                                   spread=float(np.ptp([s['at'] for s in group]))))
    result = []
    for c in sorted(candidates,key=lambda r:-(r['votes']*r['score'])):
        if any(abs(c['at']-s['at']) < max(.105*short/span,3*max(c['width'],s['width'])) for s in result):
            continue
        result.append(c)
    return sorted(result,key=lambda r:r['at'])


def support(img, axis, board, start=0., end=1., shift=0.):
    """How much of a proposed board has a similarly colored contrasting face?"""
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    if axis=='vertical':
        gray = gray.T
    h,w = gray.shape
    t = max(1.,board['width']*h)
    x = np.linspace(start*w,end*w,96,endpoint=False).astype('f')
    slope = np.linspace(-.075,.075,11,dtype='f')[:,None]
    center = (board['at']+shift)*h
    scores = []
    for offset in np.linspace(-.8,.8,7):
        y = center+slope*(x-w/2)+float(offset*t)
        def sample(k):
            return cv.remap(gray,np.broadcast_to(x,y.shape),y+float(k*t),cv.INTER_LINEAR,
                            borderMode=cv.BORDER_REPLICATE).astype(float)
        c = sample(0)
        a,b = [board['sign']*(c-sample(k)) for k in (-.85,.85)]
        uniform = np.abs(c-np.median(c,axis=1,keepdims=True))<30
        scores.append(np.mean((np.maximum(a,b)>20)&uniform,axis=1))
    return float(np.max(scores))


def layout(images, detections):
    h,w = images[0].shape[:2]
    short = min(h,w)
    result = {k:consensus([d[k] for d in detections],n,short)
              for k,n in [('horizontal',h),('vertical',w)]}
    cuts = [0.]+[b['at'] for b in result['horizontal']]+[1.]
    for board in result['vertical']:
        board['bays'] = []
        for a,b in zip(cuts,cuts[1:]):
            pad = .13*(b-a)
            strength = float(np.median([support(img,'vertical',board,a+pad,b-pad) for img in images]))
            board['bays'].append(dict(score=strength,active=strength>=.48))
    result['vertical'] = [r for r in result['vertical'] if any(b['active'] for b in r['bays'])]
    return result


def boards(result, width, height):
    """Construct independent contacting solids. Y is front-to-back. Z starts at the base."""
    short = min(width,height)
    gauges = [b['width']*span for k,span in [('horizontal',height),('vertical',width)] for b in result[k]]
    stock = float(np.median(gauges)) if gauges else .025*short
    depth = .32*short
    pieces = []
    def add(kind,x,y,u,v):
        if x>=u or y>=v:
            raise ValueError('Overlapping stock')
        pieces.append(dict(kind=kind,box=[x,0.,height-v,u,depth,height-y]))
    for x in (0.,width-stock):
        add('side',x,0.,x+stock,height)
    for y in (0.,height-stock):
        add('cap',stock,y,width-stock,y+stock)
    gaps = []
    top = stock
    for b in result['horizontal']:
        a = height*(b['at']-b['width']/2)
        bottom = a+height*b['width']
        gaps.append((top,a))
        add('shelf',stock,a,width-stock,bottom)
        top = bottom
    gaps.append((top,height-stock))
    if min(b-a for a,b in gaps)<=0:
        raise ValueError('No clear shelf gap')
    for b in result['vertical']:
        x = width*(b['at']-b['width']/2)
        for (a,v),bay in zip(gaps,b['bays'],strict=True):
            if bay['active']:
                add('divider',x,a,x+b['width']*width,v)
    from try4_construct import contact, intersects
    boxes = [p['box'] for p in pieces]
    for i,box in enumerate(boxes):
        others = boxes[:i]+boxes[i+1:]
        if any(intersects(box,b) for b in others) or sum(contact(box,b) for b in others)<2:
            raise ValueError('Invalid board connections')
    return dict(pieces=pieces, stock=stock, depth=depth, width=width, height=height,
                depth_source='default', stock_source='inferred' if gauges else 'default',
                shell_source='template', clear_heights=[b-a for a,b in gaps])


def score_layout(img, result):
    """Test the predicted pattern against an evenly spaced layout with the same counts."""
    measured, even = [],[]
    for axis in ['horizontal','vertical']:
        rows = result[axis]
        for i,b in enumerate(rows):
            measured.append(support(img,axis,b))
            even.append(support(img,axis,dict(b,at=(i+1)/(len(rows)+1))))
    return [float(np.mean(values)) if values else None for values in (measured,even)]


def study(out, plan, feature, views):
    from try4_fuse import close_views
    from try4_camera_render import cameras
    wall = next(w for w in plan['walls'] if w['id']==feature['wall'])
    width,height = np.subtract(feature['rect'][2:],feature['rect'][:2]).tolist()
    dims = tuple(np.clip(np.rint(np.array([width,height])*270/min(width,height)),32,1800).astype(int))
    faces, fixed, names, quads = [],[],[],[]
    rows = {r['name']:r for r in feature['views']}
    for name,camera in cameras(out.parent,plan):
        if name not in rows:
            continue
        v = views[name]
        names.append(name)
        for dest, rect in [(faces,rows[name]['rect']), (fixed,feature['rect'])]:
            dest.append(rectify(camera['original'],v['P'],wall['axis'],feature['surface'],rect,dims,camera['scale']))
        H = plane(v['P'],wall['axis'],feature['surface'])
        quads.append(transform(H,corners(rows[name]['rect'])).tolist())
    if len(faces)<2:
        raise ValueError('Missing shelf observations')
    detections = [detect(img) for img in faces]
    result = layout(faces,detections)
    tests = []
    for i,name in enumerate(names):
        train = [j for j,other in enumerate(names)
                 if not close_views(views[name],views[other],plan['ceiling_reference']-plan['floor'])]
        if len(train)<2:
            tests.append(dict(name=name,status='insufficient'))
            continue
        estimate = layout([faces[j] for j in train],[detections[j] for j in train])
        normalized, equal = score_layout(faces[i],estimate)
        projected, control = score_layout(fixed[i],estimate)
        tests.append(dict(name=name,train=[names[j] for j in train],status='scored' if normalized is not None else 'no_fit',
                          prediction=estimate, horizontal=len(estimate['horizontal']),vertical=len(estimate['vertical']),
                          normalized=normalized,uniform=equal,projected=projected,projected_uniform=control))
    data = dict(tracks=feature['tracks'], wall=feature['wall'], layout=result,
                assembly=boards(result,width,height) if result['horizontal'] else None, tests=tests, names=names, quads=quads,
                evidence='multi_view_bands',placement='isolated_study',
                origin='normalized left and top of each rectified front face')
    return data, faces


if __name__=='__main__':
    from argparse import ArgumentParser
    from pathlib import Path
    from try4_camera_render import verified
    from try4_outlines import load

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    room = parser.parse_args().room
    _,plan,features = verified(room)
    views = {v['name']:v for v in load(room)[0]}
    for feature in features:
        if feature['kind']=='shelving' and len(feature['views'])>=2:
            data,_ = study(room/'output_try4',plan,feature,views)
            print(data['tracks'], data['layout'])
            for t in data['tests']:
                print({k:v for k,v in t.items() if k!='prediction'})
