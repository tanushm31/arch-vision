"""Step 8. A provisional room shell and evidence-backed wall assemblies."""
import argparse
import math
from itertools import combinations
from pathlib import Path

from try4_ceiling import DEFAULT, template
from try4_fuse import OPENINGS
from try4_handoff import SCHEMAS, envelope, inside, limits, resolve
from try4_pixels import read, save, sha

EPS = 1e-8


def intersects(a, b):
    n = len(a)//2
    return all(min(a[i+n], b[i+n])-max(a[i], b[i]) > EPS for i in range(n))


def contact(a, b):
    lengths = [min(a[i+3], b[i+3])-max(a[i], b[i]) for i in range(3)]
    return min(lengths) >= -EPS and sum(l > EPS for l in lengths)==2


def slab(wall, rect, back, front):
    """Local (u,z,inward depth) to ordered world bounds, on either wall side."""
    k = wall['axis']
    lo, hi = rect[:2], rect[2:]
    lo.insert(k, wall['offset']-wall['side']*front)
    hi.insert(k, wall['offset']-wall['side']*back)
    if wall['side'] < 0:
        lo[k], hi[k] = hi[k], lo[k]
    return lo+hi


def subtract(rect, holes):
    """Split at each jamb and return only the solid spans in each strip."""
    x, y, u, v = rect
    if any(not inside(rect, r) for r in holes) or any(intersects(a, b) for a, b in combinations(holes, 2)):
        raise ValueError('Invalid or overlapping openings')
    cuts = sorted({x, u, *(val for r in holes for val in (r[0], r[2]))})
    for a, b in zip(cuts, cuts[1:]):
        bottom = y
        for _, low, _, high in sorted((r for r in holes if r[0] <= a and r[2] >= b), key=lambda r:r[1]):
            if low > bottom:
                yield [a, bottom, b, low]
            bottom = high
        if bottom < v:
            yield [a, bottom, b, v]


def name(f):
    return '+'.join(f['tracks'])


def frame(rect, door, height):
    x, y, u, v = rect
    # Display-only section, always within the rough opening footprint.
    strip = min(.018*height, .06*(u-x), .06*(v-y))
    clear = [x+strip, y if door else y+strip, u-strip, v-strip]
    return clear, list(subtract(rect, [clear]))


def wall_nodes(w, plan, records, thickness):
    extent = limits(w, plan)
    holes = [r['rect'] for r in records if r['kind'] in OPENINGS]
    panels = list(subtract(extent, holes))
    def area(r):
        return (r[2]-r[0])*(r[3]-r[1])
    if not math.isclose(sum(map(area, holes+panels)), area(extent), abs_tol=EPS):
        raise ValueError('Wall area does not balance')
    ref = w['id']
    wall = dict(id=ref, kind='wall', parent='floor', wall=ref, rect=extent, side=w['side'],
                axis=w['axis'], offset=w['offset'], stable=w['stable'],
                status='supported' if w['stable'] else 'provisional',
                boxes=[slab(w, r, -thickness, 0.) for r in panels])
    nodes = [wall]
    for f in records:
        if f['approval'] not in ('supported','provisional') or not inside(extent, f['rect']):
            raise ValueError('Invalid construction input')
        if abs(f['surface']-(w['offset']-w['side']*f['offset'])) > EPS:
            raise ValueError('Face is inconsistent with support')
        rect = f['rect']
        kind = f['kind']
        node = dict(id=name(f), parent=ref, wall=ref, kind=kind, rect=rect, status=f['approval'],
                    tracks=f['tracks'], flags=f['flags'], score=f['median_hit'], checked=f['checked'],
                    sources={k:values[0] for k, values in f['rankings'].items() if values},
                    shift=f['shift'], boxes=[])
        nodes.append(node)
        if kind in OPENINGS:
            door = kind=='door_candidate'
            if (door and abs(rect[1]-extent[1]) > EPS) or abs(f['offset']) > EPS:
                raise ValueError('Opening contact failed')
            clear, pieces = frame(rect, door, extent[3]-extent[1])
            node.update(clear=clear, void=slab(w, clear, -thickness, 0.))
            nodes.append(dict(id=name(f)+'/frame', parent=name(f), kind='frame', wall=ref,
                              status='illustrative', boxes=[slab(w, r, -thickness, .12*thickness) for r in pieces]))
        else:
            depth = f['offset']
            back = 0.
            if kind=='display':
                supports = [p for p in records if p['kind']=='tv_backing' and inside(p['rect'], rect)]
                if len(supports)!=1:
                    raise ValueError('Display has no unique supported backing')
                node['parent'] = name(supports[0])
                back = supports[0]['offset']
            if depth <= back+EPS:
                raise ValueError('Reversed layer order')
            node.update(depth=[back, depth], boxes=[slab(w, rect, back, depth)])
    return nodes


def check(nodes, bounds, floor, top):
    by_id = {n['id']:n for n in nodes}
    if len(by_id)!=len(nodes):
        raise ValueError('Duplicate node')
    boxes, voids, contacts = [], [], []
    interior = [*bounds[:2], floor, *bounds[2:], top]
    for n in nodes:
        parent = n['parent']
        path = {n['id']}
        while parent is not None:
            if parent in path or parent not in by_id:
                raise ValueError('Broken hierarchy')
            path.add(parent)
            parent = by_id[parent]['parent']
        for b in n['boxes']:
            if not all(map(math.isfinite, b)) or min(b[i+3]-b[i] for i in range(3)) <= EPS:
                raise ValueError('Degenerate solid')
            boxes.append((n['id'], b))
            if 'depth' in n and any(b[i]<interior[i]-EPS or b[i+3]>interior[i+3]+EPS for i in range(3)):
                raise ValueError('Attachment beyond room')
        if 'void' in n:
            voids.append(n['void'])
        if n['kind']=='wall' and not any(contact(b, by_id['floor']['boxes'][0]) for b in n['boxes']):
            raise ValueError('Wall base unsupported')
        if n['kind']=='frame':
            opening = by_id[n['parent']]
            k = by_id[n['wall']]['axis']
            sections = [[b[1-k],b[2],b[4-k],b[5]] for b in n['boxes']]
            if any(not inside(opening['rect'], r) or intersects(r,opening['clear']) for r in sections):
                raise ValueError('Frame outside reveal')
            if any(intersects(r,s) for r,s in combinations(sections,2)):
                raise ValueError('Overlapping frame sections')
            def area(r):
                return (r[2]-r[0])*(r[3]-r[1])
            if not math.isclose(sum(map(area,sections))+area(opening['clear']),area(opening['rect']),abs_tol=EPS):
                raise ValueError('Incomplete frame')
        if n['kind'] in ('floor', 'wall') or 'void' in n:
            continue
        parent = n['wall'] if n['kind']=='frame' else n['parent']
        supports = by_id[parent]['boxes']
        if 'depth' in n and not inside(by_id[parent]['rect'], n['rect']):
            raise ValueError('Attachment exceeds parent')
        remaining = list(n['boxes'])
        while remaining:
            connected = [b for b in remaining if any(contact(b, s) for s in supports)]
            if not connected:
                raise ValueError('Missing contact for '+n['id'])
            remaining = [b for b in remaining if b not in connected]
            if n['kind']=='frame':
                supports = supports+connected
        contacts.append([n['id'], parent])
    for (i, a), (j, b) in combinations(boxes, 2):
        if intersects(a, b):
            raise ValueError('Overlapping solids '+i+' and '+j)
    if any(intersects(v, b) for v in voids for _, b in boxes):
        raise ValueError('Blocked opening')
    return dict(solids=len(boxes), pairs_checked=len(boxes)*(len(boxes)-1)//2,
                clear_openings=len(voids), contacts=contacts, collisions=0)


def ceiling_study(bounds, floor, top, nodes):
    """Separate default illustration. No measured geometry depends on this profile."""
    shape = template(bounds, floor, top, DEFAULT)
    z = shape['projection_z']
    parts = list(subtract(bounds, [shape['band_outer']]))+[shape['band_inner']]
    volumes = [[*r[:2], z, *r[2:], top] for r in parts]
    conflicts = [n['id'] for n in nodes if any(intersects(b, c) for b in n['boxes'] for c in volumes)]
    return dict(status='illustrative_only', profile=shape, conflicts=conflicts, boxes=volumes)


def construct(plan, features):
    bounds = envelope(plan)
    bottom, top = plan['floor'], plan['ceiling_reference']
    thickness = .038*(top-bottom)
    spans = set()
    floor = dict(id='floor', parent=None, kind='floor', status='provisional',
                 boxes=[[bounds[0]-thickness, bounds[1]-thickness, bottom-thickness,
                         bounds[2]+thickness, bounds[3]+thickness, bottom]])
    nodes = [floor]
    for w in plan['walls']:
        k = w['axis']
        if (w['side'] not in (-1,1) or k not in (0,1) or
                abs(w['offset']-bounds[k+(2 if w['side']==1 else 0)]) > EPS or
                abs(w['a'][1-k]-bounds[1-k]) > EPS or abs(w['b'][1-k]-bounds[3-k]) > EPS or
                (k,w['side']) in spans):
            raise ValueError('Unsupported wall span for rectangular preview')
        spans.add((k,w['side']))
        nodes.extend(wall_nodes(w, plan, [f for f in features if f['wall']==w['id']], thickness))
    if {n['id'] for n in nodes if 'tracks' in n} != {name(f) for f in features}:
        raise ValueError('Missing support wall')
    audit = check(nodes, bounds, bottom, top)
    return dict(schema_version='try4.construction.1', decision='preview_only', units='relative',
                bounds=bounds, floor=bottom, top=top, confirmed_closed=False, nodes=nodes,
                checks=audit, ceiling_study=ceiling_study(bounds, bottom, top, nodes),
                assumptions=['The envelope is a provisional reference. Wall ends are unconfirmed.',
                             'Wall and floor thickness and reveal sections are display conventions.',
                             'Openings have no inferred door leaf, glazing or hidden frame detail.',
                             'Attached blocks span the support to the visible face. Internal construction is unknown.',
                             'Ceiling profile is a separate default illustration.'])


def validate(model):
    from jsonschema import validate as schema_check
    schema_check(model, read(SCHEMAS/'try4_construction.schema.json'))
    if model['checks']!=check(model['nodes'], model['bounds'], model['floor'], model['top']):
        raise ValueError('Geometry audit mismatch')


def run(room):
    out = room/'output_try4'
    gate = read(out/'construction_input.json')
    plan, features = resolve(out, gate)
    model = construct(plan, features)
    model['sources'] = dict(gate['sources'], **{'construction_input.json':sha(out/'construction_input.json')})
    validate(model)
    save(out/'construction.json', model)
    print(model['checks'])
    print('Separate default ceiling intersects', model['ceiling_study']['conflicts'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    run(parser.parse_args().room)
