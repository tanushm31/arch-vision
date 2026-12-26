"""Step 6. Diagnostic pair evidence and conservative cross-camera identities."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_consensus import load,correspond,fractions
from try4_pixels import read,save,sha
from try4_outlines import overlap


def inputs(out):
    from jsonschema import validate
    from try4_validate import run as check
    check(out,4)
    tables = {}
    for key,schema in [('wall_plan','walls'),('outline_hypotheses','outlines'),('consensus','consensus')]:
        d = read(out/(key+'.json'))
        validate(d,read(Path(__file__).resolve().parents[1]/'src/schemas'/('try4_'+schema+'.schema.json')))
        for name,digest in d['sources'].items():
            if name!=Path(name).name or sha(out/name)!=digest:
                raise ValueError("Stale source for "+key)
        tables[key] = d
    initial = read(out/'camera_initial.json')
    if initial['transforms_hash']!=sha(out/'image_transforms.json'):
        raise ValueError("Stale feature matches")
    pairs = read(out/'correspondence_report.json')['pairs']
    supported = {(r['left'],r['right']) for r in pairs if r['supported']}
    tables['links'] = {(r['left'],r['right']):r for r in initial['links']
                       if (r['left'],r['right']) in supported}
    return tables


def kind_of(labels,sem,decision,outline):
    if decision=='tv_backing':
        return 'panel_candidate'
    if decision in ('display','window_area','storage_likely'):
        return decision
    if outline:
        return 'door_candidate' if outline['kind']=='door' else 'window_area'
    if decision=='door_area':
        return 'door_candidate'
    if 'television' in labels and sem.get('display',0)>.4:
        return 'display'
    if 'tv wall panel' in labels and max(sem.get(k,0) for k in ('wall','fireplace'))>.35:
        return 'panel_candidate'
    if 'ceiling fan' in labels and sem.get('fan',0)>.2:
        return 'fan'
    if any('bookshelf' in c or 'cabinet' in c for c in labels):
        if sum(sem.get(k,0) for k in ('bookshelf','shelf','book'))>.2:
            return 'shelving'
        if sem.get('storage',0)>.35 and not any('door' in c for c in labels):
            return 'cabinet'
    for label in ['bed','desk','table','chair','stool']:
        if label in labels and sem.get(label,0)>.3:
            return label
    return None


def support(points,cam,plan):
    """Independent tests of all finite planes, allowing attachment stand-off."""
    walls = {}
    step = plan['cell_size']
    for w in plan['walls']:
        k = w['axis']
        if (w['offset']-cam[k])*w['side']<=0:
            continue
        valid = ((points[:,1-k]>=w['a'][1-k]-step)&(points[:,1-k]<=w['b'][1-k]+step)
                 &(points[:,2]>plan['floor']-step)&(points[:,2]<plan['ceiling_reference']+step))
        dist = abs(points[:,k]-w['offset'])
        eligible = valid&(dist<=2*step)
        if eligible.mean()<.45:
            continue
        rect = np.percentile(points[eligible][:,[1-k,2]],[3,97],axis=0).ravel()
        if (rect[2:]-rect[:2]).min()<=0:
            continue
        walls[w['id']] = dict(rect=rect.tolist(),fraction=round(float(eligible.mean()),3),
                              stable=w['stable'])
    return walls


def observation_priority(node):
    r = node['record']
    # A repeated pane can hide the enclosing frame and lose the link to a
    # neighbouring view. Prefer the divided outline only with a geometric peer.
    frame = r['kind']=='window_area' and r.get('cuts') and r.get('outline_peers')
    return (not frame, r['outline']!='repeated_shape', -r['samples'])


def observations(view,tables):
    name = view['cam']['name']
    plan = tables['wall_plan']
    decisions = {r['representative']:r['result'] for r in tables['consensus']['rows'] if r['name']==name}
    outlines = {r['proposal']:r for r in tables['outline_hypotheses']['openings'] if r['name']==name}
    pos = np.array(plan['basis_rows'])
    cam = pos@(np.array(view['cam']['center'])-plan['origin'])
    nodes,omitted = [],[]
    for i,g in view['regions'].items():
        ids = g['ids']
        labels = [view['items'][j-1]['category'] for j in ids]
        mask = view['masks'][i]
        pixels = view['sample'][mask[view['sample']]]
        sem = fractions(view,pixels)
        decision = decisions.get(i+1)
        outline = outlines.get(i+1)
        kind = kind_of(labels,sem,decision,outline)
        if not kind or len(pixels)<60:
            omitted.append(dict(ids=ids,reason='insufficient_depth' if len(pixels)<60 else 'no_clear_family'))
            continue
        local = np.einsum('ij,kj->ik',view['world'][pixels]-plan['origin'],pos)
        walls = {} if kind in ('bed','table','desk','chair','stool','fan') else support(local,cam,plan)
        if outline and kind in ('door_candidate','window_area'):
            for w in plan['walls']:
                if (w['axis']==outline['axis'] and abs(w['offset']-outline['offset'])<2*plan['cell_size']
                        and (w['offset']-cam[w['axis']])*w['side']>0
                        and outline['rect'][2]>w['a'][1-w['axis']] and outline['rect'][0]<w['b'][1-w['axis']]):
                    walls[w['id']] = dict(rect=outline['rect'],source='outline',stable=w['stable'])
        img = mask.reshape(view['valid'].shape).astype(np.uint8)
        border = cv.morphologyEx(img,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        border[[0,-1],:] = 0
        border[:,[0,-1]] = 0
        near = cv.dilate(border,np.ones((9,9),np.uint8))
        node = dict(name=name,representative=i+1,ids=ids,labels=labels,kind=kind,decision=decision,
                    samples=len(pixels),walls=walls,semantic=sem,outline=outline['status'] if outline else None)
        if kind=='window_area' and outline and outline['cuts']:
            node['cuts'] = [c['at'] for c in outline['cuts']]
            node['outline_peers'] = outline['peers']
        nodes.append(dict(record=node,mask=mask,border=border.ravel()>0,near=near.ravel()>0))
    # Only one observation from strongly overlapping alternatives in an image.
    chosen = []
    for node in sorted(nodes,key=observation_priority):
        r = node['record']
        parent = next((n['record'] for n in chosen if r['kind']==n['record']['kind']
                       and containment(node['mask'],n['mask'])>.68),None)
        if parent:
            omitted.append(dict(ids=r['ids'],reason='nested_alternative',primary=parent['representative']))
            if r['outline'] and r['kind']=='window_area':
                cuts = outlines[r['representative']]['cuts']
                if cuts:
                    parent.setdefault('alternatives',[]).append(dict(proposal=r['representative'],
                        cuts=[c['at'] for c in cuts],walls=r['walls']))
        else:
            chosen.append(node)
    return chosen,omitted


def containment(a,b):
    return np.count_nonzero(a&b)/max(1,min(a.sum(),b.sum()))


def common_plane(a,b):
    scores = {}
    for key in sorted(set(a)&set(b)):
        scores[key] = round(overlap(np.array(a[key]['rect']),np.array(b[key]['rect'])),3)
    return scores


def features(link,a,b):
    if not link:
        return None
    ends = []
    for uv,v in zip((link['uv1'],link['uv2']),(a,b)):
        h,w = v['valid'].shape
        x,y = np.rint(uv).astype(int).T
        if np.any((x<0)|(x>=w)|(y<0)|(y>=h)):
            raise ValueError("Invalid correspondence")
        ends.append(y*w+x)
    return tuple(ends)


def directional(x,y,ab):
    a,b = ab
    left,right = x['mask'][a],y['mask'][b]
    n = int(left.sum())
    joint = int((left&right).sum())
    border = x['border'][a]
    return dict(visible=n,shared=joint,coverage=round(n/x['record']['samples'],3),
                iou=round(joint/max(1,int((left|right).sum())),3),
                edge_samples=int(border.sum()),edge_hit=int((border&y['near'][b]).sum()))


def compare(x,y,ab,ba,matches):
    a,b = x['record'],y['record']
    f,r = directional(x,y,ab),directional(y,x,ba)
    planes = common_plane(a['walls'],b['walls'])
    matched = 0
    if matches is not None:
        i,j = matches
        matched = int(np.count_nonzero(x['mask'][i]&y['mask'][j]))
    count = f['edge_samples']+r['edge_samples']
    edge = (f['edge_hit']+r['edge_hit'])/max(count,1)
    iou = min(f['iou'],r['iou'])
    shared = min(f['shared'],r['shared'])
    exposure = min(f['coverage'],r['coverage'])
    plane_score = max(planes.values(),default=0)
    disjoint = bool(a['walls'] and b['walls'] and not planes)
    # Plane fits alone cannot create a link. A large visible mismatch is a veto.
    visible = min(f['visible'],r['visible'])>=40 and exposure>=.12
    conflict = visible and iou<.12
    strong = shared>=40 and exposure>=.12 and iou>=.48 and (
        (count>=12 and edge>=.32) or matched>=3 or plane_score>=.48)
    partial = shared>=25 and iou>=.32 and matched>=4 and count>=8 and edge>=.25
    # A frame and a leaf can differ in fill. Demand reciprocal rim evidence
    # and a common outline on the supporting plane before linking the opening.
    frame = (a['kind']=='door_candidate' and a['outline'] and b['outline']
             and plane_score>=.65 and shared>=40 and exposure>=.15 and iou>=.2
             and all(d['edge_samples']>=20 and d['edge_hit']>=.55*d['edge_samples'] for d in (f,r)))
    reason = ('visible_disagreement' if conflict else 'incompatible_planes' if disjoint
              else 'candidate' if strong or partial or frame else 'weak_overlap' if visible else 'low_visibility')
    score = .55*iou+.2*edge+.15*plane_score+.1*min(matched/8,1)
    return dict(a=a['id'],b=b['id'],forward=f,reverse=r,sift=matched,planes=planes,edge=round(edge,3),
                score=round(score,4),reason=reason,
                cue=('overlap' if strong else 'local_features' if partial else 'opening_rim' if frame else None))


def pair_key(a,b):
    return tuple(sorted((a,b)))


def cluster(nodes,edges):
    """Reciprocal best links with a one-photo constraint and cannot-link checks."""
    by_id = {r['id']:r for r in nodes}
    sets = {i:{i} for i in by_id}
    blocked = set()
    ranks = defaultdict(list)
    for e in edges:
        a,b = e['a'],e['b']
        if e['reason'] in ('visible_disagreement','incompatible_planes'):
            blocked.add(pair_key(a,b))
        if e['reason']=='candidate':
            for i,j in ((a,b),(b,a)):
                ranks[i,by_id[j]['name']].append((e['score'],j))
    def best(i,j):
        choices = sorted(ranks[i,by_id[j]['name']],reverse=True)
        return choices[0][1]==j and (len(choices)==1 or choices[0][0]-choices[1][0]>=.045)
    for e in sorted(edges,key=lambda e:-e['score']):
        if e['reason']!='candidate':
            continue
        a,b = e['a'],e['b']
        left,right = sets[a],sets[b]
        if not (best(a,b) and best(b,a)):
            e['reason']='ambiguous_neighbor'
        elif left is right:
            e['reason']='linked'
        elif {by_id[i]['name'] for i in left}&{by_id[i]['name'] for i in right}:
            e['reason']='same_photo_collision'
        elif any(pair_key(i,j) in blocked for i,j in product(left,right)):
            e['reason']='contradictory_chain'
        else:
            group = left|right
            for i in group:
                sets[i] = group
            e['reason']='linked'
    return [sorted(s) for i,s in sets.items() if i==min(s)]


def associate(room):
    out = room/'output_try4'
    tables = inputs(out)
    meta,cameras,evidence = [read(out/(k+'.json')) for k in
                             ('image_transforms','camera_calibration','segmentation_evidence')]
    views,records,edges,omitted = [],[],[],{}
    for m,c,r in zip(meta['images'],cameras['cameras'],evidence['images'],strict=True):
        if not c['connected']:
            continue
        v = load(room,out,m,c,r)
        v['nodes'],omitted[c['name']] = observations(v,tables)
        for node in v['nodes']:
            node['record']['id'] = len(records)
            records.append(node['record'])
        views.append(v)
    for a,b in combinations(views,2):
        pairs = [(x,y) for x,y in product(a['nodes'],b['nodes']) if x['record']['kind']==y['record']['kind']]
        if not pairs:
            continue
        ab,ba = correspond(a,b),correspond(b,a)
        matches = features(tables['links'].get((a['cam']['name'],b['cam']['name'])),a,b)
        edges.extend(compare(x,y,ab,ba,matches) for x,y in pairs)
    corroborate(edges)
    groups = cluster(records,edges)
    tracks = [describe(f'T{i:03d}',g,records,edges)
              for i,g in enumerate((g for g in groups if len(g)>1),1)]
    singletons = [g[0] for g in groups if len(g)==1]
    files = ['camera_initial','correspondence_report','camera_calibration','image_transforms','segmentation_evidence',
             'consensus','outline_hypotheses','wall_plan']
    excluded = [c['name'] for c in cameras['cameras'] if not c['connected']]
    if excluded!=tables['wall_plan']['excluded']:
        raise ValueError('Camera exclusions changed')
    return dict(schema_version='try4.associations.1',decision='review_required',
                sources={f+'.json':sha(out/(f+'.json')) for f in files},
                observations=records,pairs=edges,tracks=tracks,singletons=singletons,
                assemblies=assemblies(tracks,records,edges),possible_splits=splits(groups,edges,records),
                omitted=omitted,excluded=excluded)


def corroborate(edges):
    """Rescue partial views only through a triangle with a directly supported base."""
    bases = {pair_key(e['a'],e['b']) for e in edges if e['reason']=='candidate'}
    neighbors = defaultdict(dict)
    for e in edges:
        if (e['reason']=='weak_overlap' and max(e['planes'].values(),default=0)>=.35
                and e['edge']>=.18 and all(e[k]['shared']>=40 and e[k]['iou']>=.6
                                            for k in ('forward','reverse'))):
            neighbors[e['a']][e['b']] = neighbors[e['b']][e['a']] = e
    for links in neighbors.values():
        for a,b in combinations(links,2):
            if pair_key(a,b) in bases:
                for e in (links[a],links[b]):
                    e.update(reason='candidate',cue='corroborated_partial')


def describe(key,members,records,edges):
    rows = [records[i] for i in members]
    kind = rows[0]['kind']
    if kind=='panel_candidate':
        kind = 'tv_backing' if any(r['decision']=='tv_backing' for r in rows) else 'unclassified_patch'
    votes = Counter(w for r in rows for w in r['walls'])
    links = [e for e in edges if e['reason']=='linked' and e['a'] in members and e['b'] in members]
    # Delete each observation in turn. Do the other links still connect the track?
    bridges = []
    for skip in members:
        remaining = set(members)-{skip}
        seen = {min(remaining)}
        while True:
            prev = len(seen)
            for e in links:
                pair = {e['a'],e['b']}
                if skip not in pair and pair&seen:
                    seen.update(pair)
            if len(seen)==prev:
                break
        if seen!=remaining:
            bridges.append(skip)
    return dict(id=key,kind=kind,members=members,wall_votes=dict(votes),bridges=bridges,
                links=len(links),weak_edges=sum(e['edge']<.32 for e in links),
                sift_links=sum(e['sift']>=3 for e in links))


def splits(groups,edges,records):
    """Report plausible misses separately. A wall overlap alone is never a match."""
    owner = {i:min(g) for g in groups for i in g}
    photos = {min(g):{records[i]['name'] for i in g} for g in groups}
    possible = {}
    for e in edges:
        key = pair_key(owner[e['a']],owner[e['b']])
        if photos[key[0]]&photos[key[1]] or e['reason'] not in ('weak_overlap','low_visibility'):
            continue
        if (max(e['planes'].values(),default=0)>=.4 or
                all(e[k]['shared']>=15 and e[k]['iou']>=.5 for k in ('forward','reverse'))):
            if key not in possible or possible[key]['score']<e['score']:
                possible[key] = e
    return [[e['a'],e['b']] for e in possible.values()]


def spanning_frames(groups,records,tracked,pairs):
    members = groups[0]+groups[1]
    for r in members:
        for alt in r.get('alternatives',[]):
            yield r['name'],alt,None
    # The broad frame can be a primary mask in a separate view. Require a
    # geometric peer in a component track. Never add it as a track member.
    names = {r['name'] for r in members}
    for r in records:
        if (r['kind']!='window_area' or not r.get('cuts') or r['id'] in tracked
                or r['name'] in names or r['decision']!='window_area'):
            continue
        peers = {(p['name'],p['proposal']) for p in r['outline_peers']}
        links = [(k,m,pairs.get(pair_key(r['id'],m['id'])))
                 for k,g in enumerate(groups) for m in g]
        if any(e and e['reason'] in ('visible_disagreement','incompatible_planes') for _,_,e in links):
            continue
        # Require both rectified outline agreement and reciprocal depth overlap
        # with a single component. Count the frame once in that voting group.
        matched = {k for k,m,e in links if (m['name'],m['representative']) in peers
                   and e and e['reason']=='weak_overlap'
                   and all(e[d]['shared']>=40 for d in ('forward','reverse'))}
        if len(matched)==1:
            alt = dict(proposal=r['representative'],cuts=r['cuts'],walls=r['walls'])
            yield r['name'],alt,(r['id'],matched.pop())


def assemblies(tracks,records,edges=()):
    """A divided frame can span complementary tracks. Preserve both identities."""
    windows = [t for t in tracks if t['kind']=='window_area']
    pairs = {pair_key(e["a"],e["b"]):e for e in edges}
    tracked = {i for t in windows for i in t['members']}
    result = []
    for a,b in combinations(windows,2):
        groups = [[records[i] for i in t['members']] for t in (a,b)]
        if set(r['name'] for r in groups[0]) & set(r['name'] for r in groups[1]):
            continue
        for name,alt,separate in spanning_frames(groups,records,tracked,pairs):
            for wall,w in alt['walls'].items():
                if w.get('source')!='outline':
                    continue
                rect = np.array(w['rect'])
                centers = [covered_centers(g,wall,rect,name) for g in groups]
                if min(map(len,centers))<2:
                    continue
                left,right = sorted(float(np.median(c)) for c in centers)
                if any(left<x<right for x in alt['cuts']):
                    item = dict(tracks=[a['id'],b['id']],name=name,proposal=alt['proposal'],
                                support=list(map(len,centers)),wall=wall,status='possible_shared_opening')
                    if separate:
                        index,group = separate
                        item.update(frame_id=index,frame_group=item['tracks'][group])
                    result.append(item)
    return result


def covered_centers(rows,wall,rect,exclude):
    result = []
    for r in rows:
        if r['name']==exclude or wall not in r['walls']:
            continue
        box = np.array(r['walls'][wall]['rect'])
        size = np.minimum(rect[2:],box[2:])-np.maximum(rect[:2],box[:2])
        if np.prod(np.maximum(size,0))>=.7*np.prod(box[2:]-box[:2]):
            result.append((box[0]+box[2])/2)
    return result


def validate_result(d):
    from jsonschema import validate
    validate(d,read(Path(__file__).resolve().parents[1]/'src/schemas/try4_associations.schema.json'))
    rows = d['observations']
    if any(i!=r['id'] or r['name'] in d['excluded'] for i,r in enumerate(rows)):
        raise ValueError('Observation identity mismatch')
    members = [i for t in d['tracks'] for i in t['members']]+d['singletons']
    if sorted(members)!=list(range(len(rows))):
        raise ValueError('Missing or duplicate track member')
    pairs = {(e['a'],e['b']):e for e in d['pairs']}
    expected = {(a['id'],b['id']) for a,b in combinations(rows,2)
                if a['name']!=b['name'] and a['kind']==b['kind']}
    if set(pairs)!=expected or len(pairs)!=len(d['pairs']):
        raise ValueError('Missing or duplicate comparison')
    grouped = [{i} for i in d['singletons']]+[set(t['members']) for t in d['tracks']]
    linked = [dict(e,reason='candidate' if e['reason']=='linked' else e['reason']) for e in d['pairs']]
    if {frozenset(g) for g in cluster(rows,linked)}!={frozenset(g) for g in grouped}:
        raise ValueError('Disconnected or misplaced identity link')
    for t in d['tracks']:
        group = t['members']
        if len({rows[i]['name'] for i in group})!=len(group):
            raise ValueError('Camera collision')
        if len({rows[i]['kind'] for i in group})!=1:
            raise ValueError('Incompatible families')
        for i,j in combinations(group,2):
            if pairs[pair_key(i,j)]['reason'] in ('visible_disagreement','incompatible_planes'):
                raise ValueError('Conflicting identity')
        if describe(t['id'],group,rows,d['pairs'])!=t:
            raise ValueError('Track evidence mismatch')
    if assemblies(d['tracks'],rows,d['pairs'])!=d['assemblies']:
        raise ValueError('Invalid assembly hypothesis')


def run(room):
    d = associate(room)
    validate_result(d)
    out = room/'output_try4'
    save(out/'associations.json',d)
    print(len(d['observations']),'observations,',len(d['tracks']),'tracks,',len(d['singletons']),'unmatched')
    print(Counter(e['reason'] for e in d['pairs']))
    print(len(d['possible_splits']),'possible splits,',len(d['assemblies']),'possible shared openings')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    run(parser.parse_args().room)
