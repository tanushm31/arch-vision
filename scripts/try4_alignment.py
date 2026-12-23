"""Step 9. Fixed-model reprojection against independent original-resolution edge profiles."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_camera_render import cameras, geometry, render, stations, verified, visibility
from try4_pixels import read, save, sha

# Fractions of the short image dimension. No camera or item specific tolerances.
TOL = .01
SEARCH = .06
CONTROL = .035
MIN_STATIONS = 25


def profiles(gray, xy, tangent, valid, hidden, scale):
    """Find sustained, signed intensity transitions perpendicular to each prediction.

    Returns the nearest credible offset in native pixels, plus a displaced-line
    control on the identical profiles. Missing transitions stay missing.
    """
    size = min(gray.shape)
    step = max(1, round(size*.0005))
    span = int(np.ceil(SEARCH*size/step))
    offsets = np.arange(-span, span+1)*step
    along = tangent/np.linalg.norm(tangent)
    normal = along[::-1]*[1,-1]
    # Average a few source pixels along the line to suppress isolated fine texture.
    uv = xy[:,None,:]+offsets[None,:,None]*normal
    ix, iy = np.rint((uv+.5)/scale-.5).astype(int).transpose(2,0,1)
    h, w = hidden.shape
    good = (ix>=1)&(ix<w-1)&(iy>=1)&(iy<h-1)
    good[good] &= ~hidden[iy[good],ix[good]]
    good &= valid[:,None]
    samples = np.zeros(good.shape, np.float32)
    for shift in (-step,0,step):
        coords = (uv+shift*along).astype(np.float32)
        samples += cv.remap(gray, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    blurred = cv.GaussianBlur(samples/3, (5,1), .85)
    gradient = np.zeros_like(blurred)
    gradient[:,1:-1] = blurred[:,2:]-blurred[:,:-2]
    # Require a common polarity and support at adjacent stations. Allow a
    # small slope error by testing nearby normal offsets on those stations.
    keep = cv.erode(good.astype(np.uint8), np.ones((1,5),np.uint8)) > 0
    peak = np.abs(gradient)
    supported = np.zeros_like(good)
    for sign in (-1,1):
        strong = ((sign*gradient >= 10) & keep).astype(np.uint8)
        neighbors = cv.dilate(strong, np.ones((1,7),np.uint8))
        votes = cv.boxFilter(neighbors, cv.CV_32F, (1,5), normalize=False, borderType=cv.BORDER_CONSTANT)
        supported |= (strong>0) & (votes>=3)
    supported &= peak >= cv.dilate(peak, np.ones((1,5), np.uint8))
    supported[:,[0,-1]] = False
    distances = np.where(supported, np.abs(offsets), np.inf)
    match = offsets[np.argmin(distances, axis=1)].astype(float)
    match[~supported.any(axis=1)] = np.nan
    controls = []
    for sign in (-1,1):
        center = sign*CONTROL*size
        region = np.abs(offsets-center)<=TOL*size
        trial = np.where(good[:,region].all(axis=1), supported[:,region].any(axis=1).astype(float), np.nan)
        controls.append(trial)
    return match, np.stack(controls, axis=1)


def stats(offsets, controls, tolerance):
    values = abs(offsets[np.isfinite(offsets)])
    # Pair each shifted test with its unshifted counterpart on exactly the
    # same stations. Cropped controls cannot change the comparison population.
    paired = np.isfinite(controls)
    background = controls[paired]
    original = np.broadcast_to((abs(offsets)<=tolerance)[:,None], (len(offsets),2))[paired]
    count = len(offsets)
    hits = int((values<=tolerance).sum())
    return dict(visible=count, hits=hits, missing=count-len(values),
                agreement=hits/count if count else None,
                median_px=float(np.median(values)) if len(values) else None,
                p90_px=float(np.percentile(values,90)) if len(values) else None,
                control_trials=len(background),
                paired_gain=float(original.mean()-background.mean()) if len(background) else None,
                control=float(background.mean()) if len(background) else None)


def measure(view, zbuf, edges):
    tol = min(view['gray'].shape)*TOL
    sides, marks, offsets, controls = [], [], [], []
    for side, line in edges.items():
        result = stations(line,view['P'],view['hidden'].shape,zbuf['near'])
        if result is None:
            sides.append(dict(side=side, status='outside_or_subpixel', fraction=0.))
            continue
        xy, z, uv, fraction = result
        blocked, foreground = visibility(xy,z,view,zbuf)
        valid = ~(blocked | foreground)
        points = (xy+.5)*view['scale']-.5
        tangent = (uv[1]-uv[0])*view['scale']
        distance, control = profiles(view['gray'], points, tangent, valid, view['hidden'], view['scale'])
        offsets.extend(distance[valid])
        controls.extend(control[valid])
        data = stats(distance[valid], control[valid], tol)
        state = 'visible' if valid.any() else 'obscured'
        sides.append(dict(side=side, status=state, fraction=fraction, in_frame=len(xy),
                          blocked=int(blocked.sum()), foreground=int(foreground.sum()), **data))
        code = np.select([blocked, foreground, ~np.isfinite(distance), abs(distance)<=tol], [0,1,2,4], default=3)
        marks.append(dict(ends=uv.round(3).tolist(), states=''.join(map(str,code))))
    summary = stats(np.array(offsets), np.array(controls).reshape(-1,2), tol)
    count = summary['visible']
    return dict(sides=sides, in_frame=sum(s.get('in_frame',0) for s in sides),
                blocked=sum(s.get('blocked',0) for s in sides),
                foreground=sum(s.get('foreground',0) for s in sides),
                scored=count>=MIN_STATIONS, **summary), marks


def aggregate(rows):
    usable = [r for r in rows if r['scored']]
    compare = [r for r in usable if r['control_trials']>=MIN_STATIONS]
    def med(key):
        vals = [r[key] for r in usable if r[key] is not None]
        return float(np.median(vals)) if vals else None
    return dict(views=len(rows), in_frame=sum(r['in_frame']>0 for r in rows), scored=len(usable),
                visible=sum(r['visible'] for r in usable), missing=sum(r['missing'] for r in usable),
                median_agreement=med('agreement'), median_error_px=med('median_px'),
                median_p90_px=med('p90_px'), control_views=len(compare),
                gain=float(np.median([r['paired_gain'] for r in compare])) if compare else None,
                failures=[r['name'] for r in usable if r['agreement']<.4])


def verdict(s):
    if s['scored'] < 2:
        return 'insufficient'
    if s['median_agreement'] < .4:
        return 'reject'
    if s['control_views'] >= 2 and s['gain'] <= -.1 and len(s['failures']) >= 2:
        return 'reject'
    if (s['median_agreement'] >= .65 and s['gain'] is not None and s['gain'] >= .2
            and s['control_views']>=2 and not s['failures']):
        return 'consistent'
    return 'mixed'


def summarize(nodes, views):
    records = []
    for i, n in enumerate(nodes):
        rows = [dict(v['items'][i], name=v['name']) for v in views]
        summary = aggregate(rows)
        result = dict(n, overall=summary, result=verdict(summary))
        if n['feature']:
            for name, seen in (('fusion', True), ('other', False)):
                result[name] = aggregate([r for r in rows if r['used_in_fit']==seen])
            # Contradiction in either subset cannot be hidden by pooling views.
            checks = [verdict(result[k]) for k in ('fusion','other')]
            if 'reject' in checks:
                result['result']='reject'
            elif result['result']=='consistent' and checks != ['consistent','consistent']:
                result['result']='mixed'
        records.append(result)
    return records


def outcome(records):
    if any(r['result']=='reject' for r in records):
        return 'revise'
    if not records or any(r['result']!='consistent' for r in records):
        return 'review_required'
    return 'consistent_pending_review'


def validate_alignment(data):
    from jsonschema import validate
    validate(data, read(Path(__file__).resolve().parents[1]/'src/schemas/try4_alignment.schema.json'))
    names = [v['name'] for v in data['views']+data['excluded']]
    records = data['records']
    keys = [n['id'] for n in records]
    if len(names)!=len(set(names)) or len(keys)!=len(set(keys)):
        raise ValueError('Duplicate camera or boundary')
    for view in data['views']:
        if keys != [r['id'] for r in view['items']]:
            raise ValueError('Incomplete camera comparisons')
        for item in view['items']:
            states = ''.join(mark['states'] for mark in item['marks'])
            if (len(states)!=item['in_frame'] or states.count('0')!=item['blocked']
                    or states.count('1')!=item['foreground'] or states.count('2')!=item['missing']
                    or states.count('4')!=item['hits']
                    or len(states)-item['foreground']-item['blocked']!=item['visible']):
                raise ValueError('Incorrect visibility accounting')
            visible = item['visible']
            if (item['scored'] != (visible>=MIN_STATIONS)
                    or item['agreement'] != (item['hits']/visible if visible else None)):
                raise ValueError('Incorrect score')
    nodes = [{k:n[k] for k in ('id','kind','wall','feature')} for n in records]
    if records!=summarize(nodes,data['views']) or data['decision']!=outcome(records):
        raise ValueError('Incorrect alignment decision')


def run(room):
    out = room/'output_try4'
    model, plan, features = verified(room)
    observations = {'+'.join(f['tracks']):{r['name'] for r in f['views']} for f in features}
    lines = list(geometry(model))
    nodes = [dict(id=key, kind=kind, wall=wall, feature=key in observations) for key,kind,wall,_ in lines]
    views, excluded = [], []
    for name, view in cameras(room, plan):
        if view is None:
            excluded.append(dict(name=name, reason='unsupported_camera'))
            continue
        view['gray'] = cv.cvtColor(view['original'], cv.COLOR_BGR2GRAY)
        zbuf = render(model, view)
        rows = []
        for key, kind, wall, edges in lines:
            row, marks = measure(view, zbuf, edges)
            rows.append(dict(id=key, used_in_fit=name in observations[key] if key in observations else None,
                             marks=marks, **row))
        height, width = view['gray'].shape
        views.append(dict(name=name, photo_sha256=view['hash'], source_wh=[width,height],
                          tolerance_px=min(width,height)*TOL, items=rows))
        print(name, sum(r['scored'] for r in rows), 'scored boundaries', flush=True)
    records = summarize(nodes,views)
    result = dict(schema_version='try4.alignment.1', decision=outcome(records), units='original photo pixels',
                  sources={k+'.json':sha(out/(k+'.json')) for k in
                           ('construction','camera_calibration','image_transforms','segmentation_evidence','surface_fusion','wall_plan')},
                  settings=dict(tolerance=TOL, search=SEARCH, control=CONTROL, minimum_visible=MIN_STATIONS),
                  records=records, views=views, excluded=excluded)
    for n in records:
        s=n['overall']
        print(n['id'], n['result'], s['scored'], s['median_agreement'], s['median_error_px'], s['gain'])
    validate_alignment(result)
    save(out/'camera_alignment.json', result)
    print(result['decision'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    run(parser.parse_args().room)
