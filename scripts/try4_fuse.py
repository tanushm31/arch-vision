"""Step 7. Rank independent cues and check surface estimates with cameras omitted."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_associate import common_plane, inputs, validate_result
from try4_outlines import contour, corners, load, plane, projected_samples, transform
from try4_pixels import read, save, sha
from try4_review import load_layer

OPENINGS = {'door_candidate', 'window_area'}
ATTACHED = {'shelving', 'tv_backing', 'cabinet', 'display'}
TASKS = ('outline', 'depth', 'appearance')
# Each entry indexes a directed side of corners(rect) in x_min,z_min,x_max,z_max order.
SIDES = (3, 0, 1, 2)


def jobs(data):
    """Combine only unambiguous shared-opening candidates. Keep component tracks distinct."""
    tracks = {t['id']: t for t in data['tracks']}
    pending = set(tracks)
    used = Counter(k for a in data['assemblies'] for k in a['tracks'])
    frames = Counter(a['frame_id'] for a in data['assemblies'] if 'frame_id' in a)
    for a in data['assemblies']:
        if frames[a.get('frame_id')] <= 1 and all(used[k] == 1 for k in a['tracks']):
            yield [tracks[k] for k in a['tracks']], a
            pending.difference_update(a['tracks'])
    for key, track in tracks.items():
        if key in pending:
            yield [track], None


def repeated_frame(track, wall, observations):
    """A plain window need not split into separate panel tracks."""
    members = set(track['members'])
    rows = [observations[i] for i in members]
    if any(r.get('alternatives') for r in rows):
        return False
    frames = [r for r in rows if r['decision']=='window_area' and r['outline']=='repeated_shape'
              and r['walls'].get(wall, {}).get('source')=='outline']
    def iou(a,b):
        return common_plane(a['walls'],b['walls']).get(wall,0)
    if not any(a['name']!=b['name'] and iou(a,b)>=.6 for a,b in combinations(frames,2)):
        return False
    # An overlapping second track or wider mask leaves the extent ambiguous.
    return not any(i not in members and r['kind']=='window_area' and any(iou(r,f)>0 for f in frames)
                   for i,r in enumerate(observations))


def support(tracks, assembly, observations=None):
    kind = tracks[0]['kind']
    if kind not in OPENINGS | ATTACHED:
        return None, 'storage_deferred' if kind == 'storage_likely' else 'no_verified_wall_feature'
    if assembly:
        return assembly['wall'], None
    track = tracks[0]
    if kind == 'window_area' and observations is None:
        return None, 'partial_window_no_unique_assembly'
    choices = [w for w, n in track['wall_votes'].items() if 2*n > len(track['members'])]
    if len(choices) != 1:
        return None, 'ambiguous_wall'
    if kind == 'window_area' and not repeated_frame(track,choices[0],observations):
        return None, 'partial_window_no_unique_assembly'
    return choices[0], None


def sample_view(out, v, proposal, wall, opening, scale):
    mask = load_layer(out, v['items'][proposal-1]['mask'], v['floor'].shape)
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape
    boundary = contour(mask)
    rim = np.ones_like(mask)
    rim[boundary[:, 1], boundary[:, 0]] = 0
    distance = cv.distanceTransform(rim, cv.DIST_L2, 5)
    pixels = mask > 0
    gray = cv.cvtColor(v['img'], cv.COLOR_BGR2GRAY)
    # Appearance is a source recommendation only. No colours or textures are fused.
    lap = cv.Laplacian(gray, cv.CV_32F)
    sharp = float(np.mean(np.minimum(np.abs(lap[pixels]), 60)))
    exposed = float(np.mean((gray[pixels] > 8) & (gray[pixels] < 247)))
    size = float(pixels.mean())
    appearance = min(1., np.sqrt(size/.12)) * (.35+.65*exposed) * (.4+.6*sharp/(sharp+6))

    uv, xyz = v['points']
    x, y = uv.T
    if opening:
        # Only the external rim can inform the opening support. Exclude the view through it.
        chosen = (~pixels[y, x] & ~v['occluded'][y, x] & (distance[y, x] < .022*min(w, h)))
    else:
        chosen = pixels[y, x] & (distance[y, x] > .004*min(w, h))
    offsets = (wall['offset']-xyz[chosen, wall['axis']])*wall['side']
    depth, confidence = None, 0.
    if len(offsets) >= 40:
        lo, med, hi = np.percentile(offsets, [10, 50, 90])
        depth = dict(p10=float(lo), median=float(med), p90=float(hi))
        confidence = min(1., np.sqrt(len(offsets)/800)) / (1+(hi-lo)/(.05*scale))
    return dict(v=v, name=v['name'], proposal=proposal, boundary=boundary, distance=distance,
                hidden=v['occluded'] & ~pixels, tolerance=.015*min(w, h),
                depth=depth, samples=len(offsets), depth_score=float(confidence),
                appearance=float(appearance), sharpness=sharp, exposed=exposed, area=size)


def evaluate(sample, H, rect):
    """Score each outer boundary against visible mask contours and image gradients."""
    v = sample['v']
    quad = corners(rect)
    results = []
    for side in SIDES:
        points = np.linspace(quad[side], quad[(side+1) % 4], 100)
        uv, ok = projected_samples(v, H, points)
        h, w = sample['distance'].shape
        margin = sample['tolerance']*.5
        ok &= ((uv > margin) & (uv < [w-margin, h-margin])).all(axis=1)
        x, y = np.rint(uv[ok]).astype(int).T
        visible = ~sample['hidden'][y, x]
        x, y = x[visible], y[visible]
        dist = sample['distance'][y, x]
        hits = dist <= sample['tolerance']
        image = v['distance'][y, x] <= sample['tolerance']*.5
        results.append(dict(visible=len(x), cropped=int((~ok).sum()), hidden=int((~visible).sum()),
                            hits=int(hits.sum()), image_hits=int(image.sum()),
                            median_px=float(np.median(dist)) if len(x) else None))
    return results


def measure(sample, H):
    pts = transform(np.linalg.inv(H), sample['boundary'])
    if not np.isfinite(pts).all() or (np.einsum('ij,j->i', pts, H[2, :2])+H[2, 2] <= 0).any():
        return None
    rect = np.percentile(pts, [1, 99], axis=0).ravel()
    if min(rect[2:]-rect[:2]) <= 0:
        return None
    sides = evaluate(sample, H, rect)
    weights = np.array([(.65*e['hits']+.35*e['image_hits'])/100 for e in sides])
    # A crop edge is not a real boundary. A short visible fragment can still supply one side.
    weights = np.where([e['visible'] >= 18 for e in sides], weights, 0.)
    return dict(name=sample['name'], proposal=sample['proposal'], rect=rect.tolist(), sides=sides,
                weights=weights.tolist(), outline=float(weights.mean()*min(1., np.sqrt(sample['area']/.1))*(.5+.125*np.count_nonzero(weights > .12))),
                depth=sample['depth_score'], appearance=sample['appearance'], offsets=sample['depth'],
                area=sample['area'], sharpness=sample['sharpness'], exposed=sample['exposed'],
                samples=sample['samples'], group=sample['group'])


def median(values, weights):
    order = np.argsort(values, kind='stable')
    total = np.cumsum(np.array(weights)[order])
    if not len(total) or total[-1] <= 0:
        raise ValueError('No positive weight')
    lo, hi = [np.searchsorted(total, total[-1]/2, side=side) for side in ('left', 'right')]
    return float(np.mean(np.array(values)[order[[lo, hi]]]))


def rank(rows):
    return {task: [r['name'] for r in sorted(rows, key=lambda r: -r[task]) if r[task] > 0]
            for task in TASKS}


def close_views(a, b, height):
    distance = np.linalg.norm(a['C']-b['C'])
    x, y = a['P'][2, :3], b['P'][2, :3]
    return bool(distance < .08*height and np.dot(x, y) > np.cos(np.deg2rad(8))*np.linalg.norm(x)*np.linalg.norm(y))


def combine(rows, kind, floor):
    """Fuse sides separately. Partial window groups vote on their own extents."""
    rect, counts = [], []
    for i in range(4):
        votes = [r for r in rows if r['weights'][i] > .12]
        if kind == 'door_candidate' and i == 1:
            rect.append(floor)
            counts.append(len(votes))
            continue
        if not votes:
            return None, counts
        groups = sorted({r['group'] for r in votes}) if kind == 'window_area' and i in (0, 2) else [None]
        estimates = []
        for group in groups:
            eligible = [r for r in votes if group is None or r['group'] == group]
            estimates.append(median([r['rect'][i] for r in eligible],
                                    [r['weights'][i]*(.5+r['outline'])/r['neighbors'] for r in eligible]))
        value = (min if i < 2 else max)(estimates)
        rect.append(value)
        counts.append(len(votes))
    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        return None, counts
    return rect, counts


def fit(samples, kind, wall, plan, depth_key='median'):
    height = plan['ceiling_reference']-plan['floor']
    near = {s['name']:sum(close_views(s['v'], t['v'], height) for t in samples) for s in samples}
    depths = [s for s in samples if s['depth']]
    offset = 0.
    if kind not in OPENINGS:
        if not depths:
            return None
        offset = median([s['depth'][depth_key] for s in depths], [s['depth_score']/near[s['name']] for s in depths])
    surface = wall['offset']-wall['side']*offset
    rows = []
    for s in samples:
        if (surface-s['v']['C'][wall['axis']])*wall['side'] <= 0:
            continue
        H = plane(s['v']['P'], wall['axis'], surface)
        row = measure(s, H)
        if row:
            rows.append(dict(row, neighbors=near[s['name']]))
    rect, counts = combine(rows, kind, plan['floor'])
    if rect is None:
        return None
    return dict(rect=rect, votes=counts, surface=surface, offset=offset, views=rows, rankings=rank(rows))


def verify(samples, kind, wall, plan, depth_key='median'):
    folds = []
    for target in samples:
        height = plan['ceiling_reference']-plan['floor']
        others = [s for s in samples if not close_views(s['v'], target['v'], height)]
        estimate = fit(others, kind, wall, plan, depth_key)
        if not estimate:
            folds.append(dict(name=target['name'], status='no_fit'))
            continue
        H = plane(target['v']['P'], wall['axis'], estimate['surface'])
        sides = evaluate(target, H, estimate['rect'])
        n = sum(e['visible'] for e in sides)
        hits = sum(e['hits'] for e in sides)
        score = hits/n if n >= 60 else None
        delta = target['depth'][depth_key]-estimate['offset'] if target['depth'] else None
        folds.append(dict(name=target['name'], depth_difference=delta, status='scored' if score is not None else 'insufficient_visibility',
                          train=[r['name'] for r in estimate['views']], rect=estimate['rect'],
                          surface=estimate['surface'], sides=sides, visible=n, score=score,
                          tolerance_px=target['tolerance'], image_hits=sum(e['image_hits'] for e in sides)))
    return folds


def summarize(result, wall, plan):
    rect = np.array(result['rect'])
    axis = 1-wall['axis']
    low = np.array([wall['a'][axis], plan['floor']])
    high = np.array([wall['b'][axis], plan['ceiling_reference']])
    overflow = np.maximum(0, np.r_[low-rect[:2], rect[2:]-high])
    scores = [f['score'] for f in result['folds'] if f.get('score') is not None]
    folds = [f for f in result['folds'] if 'rect' in f]
    spread = np.max([abs(rect-f['rect']) for f in folds], axis=0) if folds else None
    flags = []
    if not wall['stable']:
        flags.append('unstable_wall')
    if len(scores) < 3:
        flags.append('few_checks')
    if len(scores) < len(result['folds']):
        flags.append('incomplete_checks')
    if min(result['votes']) < 2:
        flags.append('weak_side')
    if not scores or np.median(scores) < .65 or min(scores) < .4:
        flags.append('boundary_disagreement')
    if overflow.max() > .01*plan['cell_size']:
        flags.append('outside_support')
    if spread is not None and np.any(spread > np.tile(rect[2:]-rect[:2], 2)*.1):
        flags.append('sensitive_to_view')
    if result['offset'] < 0:
        flags.append('behind_wall')
    depths = [r['offsets']['median'] for r in result['views'] if r['offsets']]
    if len(depths) < 2 or np.ptp(depths) > plan['cell_size']:
        flags.append('depth_uncertain')
    if result['kind'] == 'window_area' and not result['assembly']:
        flags.append('single_frame_hypothesis')
    elif result['kind'] == 'window_area':
        flags.append('continuity_hypothesis')
        anchor = next(r for r in result['views'] if r['name'] == result['assembly']['name'])
        alt = np.array(anchor['rect'])
        result['wide_outline'] = dict(rect=alt.tolist(), overflow=np.maximum(0, np.r_[low-alt[:2], alt[2:]-high]).tolist())
        if np.any(alt[:2] < low) or np.any(alt[2:] > high):
            flags.append('wide_mask_outside_support')
    return dict(flags=flags, overflow=overflow.tolist(), checked=len(scores),
                median_hit=float(np.median(scores)) if scores else None,
                shift=spread.tolist() if spread is not None else None)


def shelf_front(base, samples, wall, plan):
    """Open bays can expose the wall. Test a visible front only when the median is ambiguous."""
    if base['kind'] != 'shelving' or set(base['flags']) - {'behind_wall', 'boundary_disagreement'}:
        return base
    rows = [r for r in base['views'] if r['offsets']]
    crossing = sum(1/r['neighbors'] for r in rows if r['offsets']['p10'] < 0 < r['offsets']['p90'])
    if crossing < 3 or crossing <= sum(1/r['neighbors'] for r in rows)/2:
        return base
    centers = [r['offsets']['median'] for r in rows]
    mad = median([abs(x-base['offset']) for x in centers], [r['depth']/r['neighbors'] for r in rows])
    if not min(centers) < 0 < max(centers) or abs(base['offset']) > mad:
        return base

    front = fit(samples, base['kind'], wall, plan, 'p90')
    if not front or not 0 < front['offset'] <= plan['cell_size'] or len(front['views']) != len(samples):
        return base
    # Refit the extent and the depth without each target and its nearby cameras.
    alt = dict(base, **front, folds=verify(samples, base['kind'], wall, plan, 'p90'))
    alt.update(summarize(alt, wall, plan))
    if alt['flags'] or alt['median_hit'] <= base['median_hit']:
        return base
    alt['flags'] = ['provisional_shelf_front']
    alt['depth_hypothesis'] = dict(source='visible_front_p90', raw_offset=base['offset'],
                                   mad=mad, raw_hit=base['median_hit'])
    return alt


def voting_views(tracks, assembly):
    """Include a corroborated separate frame once, without merging track identities."""
    for track in tracks:
        for index in track['members']:
            yield index, track['id']
        if assembly and assembly.get('frame_group') == track['id']:
            yield assembly['frame_id'], track['id']


def fuse(room):
    out = room/'output_try4'
    data = read(out/'associations.json')
    validate_result(data)
    for key, digest in data['sources'].items():
        if Path(key).name != key or sha(out/key) != digest:
            raise ValueError('Stale association inputs')
    plan = inputs(out)['wall_plan']
    views, frame = load(room)
    if any(frame[k] != plan[k] for k in ('origin', 'basis_rows')):
        raise ValueError('Wall coordinate system changed')
    views = {v['name']: v for v in views}
    walls = {w['id']: w for w in plan['walls']}
    features, deferred = [], []
    for tracks, assembly in jobs(data):
        keys = [t['id'] for t in tracks]
        kind = tracks[0]['kind']
        key, reason = support(tracks, assembly, data['observations'])
        if reason:
            deferred.append(dict(tracks=keys, kind=kind, reason=reason))
            continue
        wall = walls[key]
        samples = []
        for i, group in voting_views(tracks, assembly):
            row = data['observations'][i]
            v = views[row['name']]
            proposal = row['representative']
            if assembly and assembly['name'] == row['name']:
                proposal = assembly['proposal']
            s = sample_view(out, v, proposal, wall, kind in OPENINGS, plan['ceiling_reference']-plan['floor'])
            samples.append(dict(s, group=group))
        result = fit(samples, kind, wall, plan)
        if not result or len(result['views']) < 2 or len(result['views']) != len(samples):
            deferred.append(dict(tracks=keys, kind=kind, reason='insufficient_surface_evidence'))
            continue
        result.update(tracks=keys, kind=kind, wall=key, assembly=assembly, status='diagnostic',
                      folds=verify(samples, kind, wall, plan))
        result.update(summarize(result, wall, plan))
        features.append(shelf_front(result, samples, wall, plan))
    frames = {f['assembly'].get('frame_id') for f in features if f['assembly']}
    singletons = [dict(id=i, reason='assembly_frame' if i in frames else
                       'storage_deferred' if data['observations'][i]['kind']=='storage_likely'
                       else 'unlinked') for i in data['singletons']]
    return dict(schema_version='try4.fusion.1', decision='review_required',
                sources={k: sha(out/k) for k in ('associations.json', 'wall_plan.json', 'plane_candidates.json')},
                units='Relative wall coordinates [u_min,z_min,u_max,z_max]. Positive offset faces room. Transport pixels.',
                features=features, deferred=deferred, singletons=singletons, excluded=data['excluded'])


def validate_fusion(data, associations):
    from jsonschema import validate
    validate(data, read(Path(__file__).resolve().parents[1]/'src/schemas/try4_fusion.schema.json'))
    expected = {t['id']: t for t in associations['tracks']}
    keys = [k for f in data['features']+data['deferred'] for k in f['tracks']]
    if sorted(keys) != sorted(expected):
        raise ValueError('Track accounting mismatch')
    if [r['id'] for r in data['singletons']] != associations['singletons'] or data['excluded'] != associations['excluded']:
        raise ValueError('Changed exclusion list')
    for f in data['features']:
        tracks = [expected[k] for k in f['tracks']]
        if f['assembly'] and (f['assembly'] not in associations['assemblies'] or f['assembly']['tracks'] != f['tracks']):
            raise ValueError('Unsupported assembly')
        if (len(tracks)>1) != bool(f['assembly']) or support(tracks, f['assembly'],associations['observations']) != (f['wall'], None):
            raise ValueError('Unsupported track or wall')
        if any(t['kind'] != f['kind'] for t in tracks) or rank(f['views']) != f['rankings']:
            raise ValueError('Inconsistent class or ranking')
        votes = list(voting_views(tracks, f['assembly']))
        rows = [associations['observations'][i] for i, _ in votes]
        if [group for _, group in votes] != [v['group'] for v in f['views']]:
            raise ValueError('Incorrect voting group')
        names = [r['name'] for r in rows]
        if len(set(names)) != len(names) or names != [r['name'] for r in f['views']] or names != [e['name'] for e in f['folds']]:
            raise ValueError('Camera identity mismatch')
        for row, view, fold in zip(rows, f['views'], f['folds'], strict=True):
            a = f['assembly']
            proposal = a['proposal'] if a and a['name'] == row['name'] else row['representative']
            if proposal != view['proposal']:
                raise ValueError('Unexpected mask')
            if fold['status'] == 'no_fit':
                continue
            if not set(fold['train']) < set(names) or fold['name'] in fold['train']:
                raise ValueError('Invalid withheld camera')
            seen = sum(e['visible'] for e in fold['sides'])
            score = sum(e['hits'] for e in fold['sides'])/seen if seen >= 60 else None
            if score != fold['score'] or seen != fold['visible']:
                raise ValueError('Incorrect visibility score')


def run(room):
    out = room/'output_try4'
    data = fuse(room)
    validate_fusion(data, read(out/'associations.json'))
    save(out/'surface_fusion.json', data)
    for f in data['features']:
        print('+'.join(f['tracks']), f['kind'], f['wall'], f['checked'], f['median_hit'], *f['flags'])
    print(len(data['deferred']), 'deferred tracks,', len(data['singletons']), 'unlinked observations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    run(parser.parse_args().room)
