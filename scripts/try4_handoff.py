"""Explicit Step 7 handoff. Approve a subset for experimental construction only."""
import argparse
from pathlib import Path

from try4_associate import inputs, validate_result
from try4_fuse import OPENINGS, validate_fusion
from try4_pixels import read, save, sha

SCHEMAS = Path(__file__).resolve().parents[1]/'src/schemas'


def sources(out):
    plan = inputs(out)['wall_plan']
    data = read(out/'surface_fusion.json')
    links = read(out/'associations.json')
    validate_result(links)
    validate_fusion(data, links)
    for item in (data, links):
        for key, digest in item['sources'].items():
            if key != Path(key).name or sha(out/key) != digest:
                raise ValueError('Stale evidence for construction')
    return plan, data


def inside(a, b):
    return a[0] <= b[0] < b[2] <= a[2] and a[1] <= b[1] < b[3] <= a[3]


def envelope(plan):
    env = plan['envelope']
    if not env:
        raise ValueError('No provisional envelope')
    vertices = [tuple(p) for p in env['vertices']]
    x, y = zip(*vertices)
    bounds = [min(x), min(y), max(x), max(y)]
    if set(vertices) != {(a, b) for a in (min(x), max(x)) for b in (min(y), max(y))}:
        raise ValueError('This preview requires an axis-aligned rectangular hypothesis')
    if min(x) >= max(x) or min(y) >= max(y) or plan['floor'] >= plan['ceiling_reference']:
        raise ValueError('Inverted envelope')
    return bounds


def limits(w, plan):
    k = 1-w['axis']
    return [w['a'][k], plan['floor'], w['b'][k], plan['ceiling_reference']]


def decide(f, wall, plan, provisional):
    if not inside(limits(wall, plan), f['rect']):
        return 'defer', 'outside_support'
    if f['checked'] < 2 or min(f['votes']) < 2 or f['median_hit'] is None:
        return 'defer', 'insufficient_checks'
    if f['kind'] in OPENINGS:
        if f['kind']=='door_candidate' and f['rect'][1] != plan['floor']:
            return 'defer', 'door_above_floor'
        if f['kind']=='window_area' and not f['assembly'] and 'single_frame_hypothesis' not in f['flags']:
            return 'defer', 'no_shared_outline'
        if f['flags'] and not provisional:
            return 'defer', 'opening_review_required'
        if f['flags']:
            return 'provisional', 'reviewed_opening_estimate'
    elif f['offset'] <= 0 or not wall['stable']:
        return 'defer', 'uncertain_attachment'
    if (f['kind'] == 'shelving' and f['flags'] == ['provisional_shelf_front']
            and f.get('depth_hypothesis', {}).get('source') == 'visible_front_p90'
            and f['checked'] >= 3 and f['median_hit'] >= .65):
        return 'provisional', 'depth_from_visible_front'
    if f['checked'] < 3 or f['median_hit'] < .55 or set(f['flags'])-{'boundary_disagreement'}:
        return 'defer', 'poor_transfer'
    if f['flags']:
        return 'provisional', 'repeated_extent_mixed_edges'
    return 'supported', 'repeated_extent'


def handoff(plan, data, hashes, provisional):
    walls = {w['id']:w for w in plan['walls']}
    decisions = []
    for f in data['features']:
        status, reason = decide(f, walls[f['wall']], plan, provisional)
        decisions.append(dict(tracks=f['tracks'], status=status, reason=reason))
    return dict(schema_version='try4.handoff.1', purpose='preview_only', sources=hashes,
                provisional_openings=provisional, decisions=decisions)


def resolve(out, gate):
    from jsonschema import validate
    validate(gate, read(SCHEMAS/'try4_handoff.schema.json'))
    plan, data = sources(out)
    expected = handoff(plan, data, digests(out), gate['provisional_openings'])
    if gate != expected:
        raise ValueError('Changed approval or stale construction handoff')
    approved = [dict(f, approval=row['status']) for row, f in zip(gate['decisions'], data['features'], strict=True)
                if row['status'] != 'defer']
    return plan, approved


def digests(out):
    return {name:sha(out/name) for name in ('surface_fusion.json', 'wall_plan.json')}


def run(room, provisional):
    from jsonschema import validate
    out = room/'output_try4'
    plan, data = sources(out)
    gate = handoff(plan, data, digests(out), provisional)
    validate(gate, read(SCHEMAS/'try4_handoff.schema.json'))
    save(out/'construction_input.json', gate)
    for row in gate['decisions']:
        print('+'.join(row['tracks']), row['status'], row['reason'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    parser.add_argument('--provisional-openings', action='store_true',
                        help='Permit reviewed opening approximations that pass containment and support checks')
    args = parser.parse_args()
    run(args.room, args.provisional_openings)
