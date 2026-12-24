"""Step 9.3. Combine the reviewed studies in a separate, provisional world model."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from jsonschema import validate

from try4_architecture import check as check_shelf
from try4_camera_render import verified
from try4_construct import EPS, check, slab
from try4_handoff import SCHEMAS
from try4_media_review import check as check_media
from try4_outlines import corners, curve
from try4_pixels import read, save, sha

# Neutral diagnostic colors shared between the cutaway and projected views.
COLORS = dict(floor=[202,193,173],wall=[238,235,224],frame=[88,114,124],
              shelving=[181,150,109],tv_backing=[247,234,209],display=[28,48,59],
              cabinet=[225,214,191],surround=[188,161,124],stripe=[118,96,68],
              seam=[78,72,62],tray=[244,239,222],ceiling=[141,184,200])


def world(wall,u,z,depth):
    point = [u,z]
    point.insert(wall['axis'],wall['offset']-wall['side']*depth)
    return point


def loop(rect,radius):
    # Arc points in perimeter order, with explicit straight runs between corners.
    return np.concatenate([curve(rect,i,radius)[::3] for i in range(4)])


def roof(profile,radii,top):
    bounds = profile['wall_box']
    z = profile['projection_z']
    faces = []
    edges = {}
    def add(points,kind='tray'):
        faces.append(dict(points=np.asarray(points).tolist(),kind=kind,wall=None))
    def lift(q,h):
        return np.column_stack([q,np.full(len(q),h)])
    add(lift(corners(bounds),top),'ceiling')
    for label in ('band_outer','band_inner'):
        rect = profile[label]
        span = min(rect[2]-rect[0],rect[3]-rect[1])
        radius = radii[label]*span
        if not 0<radius<span/2:
            raise ValueError('Invalid turn')
        ring = loop(rect,radius)
        lower,upper = lift(ring,z),lift(ring,top)
        # Connect each quarter to its corresponding wall corner without filling the gap.
        other = np.repeat(lift(corners(bounds),z),len(ring)//4,axis=0)
        if label=='band_inner':
            add(lower)
        for i in range(len(ring)):
            j = (i+1)%len(ring)
            add([lower[i],lower[j],upper[j],upper[i]])
            if label=='band_outer':
                add([lower[i],lower[j],other[j],other[i]])
            edges[f'{label}_{i}'] = lower[[i,j]].tolist()
    return faces,edges


def shelf_parts(node,assembly,wall,limit,depth):
    """Keep fitted levels fixed. Cap and side cuts are preview-only clearance assumptions."""
    x,z,u,t = node['rect']
    if not np.allclose([u-x,t-z],[assembly['width'],assembly['height']]):
        raise ValueError('Shelf envelope changed')
    cut = max(0.,t-limit)
    if cut and cut>=assembly['clear_heights'][0]-EPS:
        raise ValueError('No clear top bay under the default tray')
    boxes,lines = [],{}
    for i,p in enumerate(assembly['pieces']):
        a,_,b,c,_,d = p['box']
        if p['kind']=='side':
            d -= cut
        if p['kind']=='cap' and abs(d-assembly['height'])<EPS:
            b,d = b-cut,d-cut
        boxes.append(slab(wall,[x+a,z+b,x+c,z+d],0.,depth))
        if p['kind']=='shelf':
            v = z+(b+d)/2
            lines[f'shelf_{i}'] = [world(wall,x+s,v,depth) for s in (a,c)]
        elif p['kind']=='divider':
            v = x+(a+c)/2
            lines[f'divider_{i}'] = [world(wall,v,z+s,depth) for s in (b,d)]
    node.update(boxes=boxes,depth=[0.,depth],rect=[x,z,u,t-cut])
    return cut,lines


def media_parts(item,index,wall,faces,details):
    def panel(rect,depth,kind):
        faces.append(dict(kind=kind,wall=wall['id'],points=[world(wall,x,z,depth) for x,z in corners(rect)]))
    for part in item['pieces']:
        ref = item['base'][part['key']]
        node = index[ref['id']]
        if node['wall']!=wall['id'] or any(node[k]!=ref[k] for k in ('rect','depth','status')):
            raise ValueError('Media reference mismatch')
        x,y,z,u,v,t = part['box']
        rect = [x,z,u,t]
        node.update(rect=rect,boxes=[slab(wall,rect,-v,-y)])
        lines = {}
        for i,mark in enumerate(part.get('marks',[])):
            if mark['source']!='observed':
                continue
            a,b,c = mark['start']
            d,_,e = mark['end']
            lines[str(i)] = [world(wall,a,c,-b),world(wall,d,e,-b)]
            thick = .002*(u-x)
            dx,dz = (thick,0.) if a==d else (0.,thick)
            panel([a-dx,c-dz,d+dx,e+dz],-b,'seam')
        if lines:
            details[node['id']+'/seams'] = dict(kind=node['kind']+'_seams',parent=node['id'],edges=lines)
    surround = item['studies']['surround']['layout']
    if surround:
        x,z,u,t = surround['rect']
        pitch = surround['pitch']
        if pitch<=0 or (u-x)/pitch>2000:
            raise ValueError('Invalid surround spacing')
        # Surface annotation only. Do not extrude grooves or score invented individual marks.
        panel([x,z,u,t],0.,'surround')
        for a in np.arange(x+pitch/2,u,pitch):
            panel([float(a),z,min(u,float(a+.21*pitch)),t],0.,'stripe')
        pid = item['base']['panel']['id']
        details[pid+'/surround'] = dict(kind='surround_sides',parent=pid,
            edges={str(i):[world(wall,a,h,0.) for h in (z,t)] for i,a in enumerate((x,u))})


def integrate(model,architecture,media,primary=True):
    nodes = deepcopy(model['nodes'])
    index = {n['id']:n for n in nodes}
    tray = architecture['ceiling']
    profile = tray['default']
    if profile!=model['ceiling_study']['profile']:
        raise ValueError('Default ceiling reference changed')
    radii = {k:v['radius_fraction'] for k,v in tray['corners'].items()}
    faces,edges = roof(profile,radii,model['top'])
    details = dict(default_tray=dict(kind='tray_edges',parent=None,edges=edges))
    adjustments = []
    for s in architecture['shelving']:
        if not s['assembly']:
            continue
        node = index['+'.join(s['tracks'])]
        if node['kind']!='shelving' or node['wall']!=s['wall']:
            raise ValueError('Unlinked shelving')
        old = node['depth'][1]
        assembly = s['assembly']
        tested = 'provisional_shelf_front' in node.get('flags', [])
        use_front = tested if primary else not tested
        depth = old if use_front else assembly['depth']
        source = ('visible_front_p90' if tested else 'fusion_plane') if use_front else 'illustrative_depth'
        limit = profile['projection_z']
        # A default tray cannot displace an observed board. Leave the conflict for the audit below.
        base, top = node['rect'][1::2]
        highest = max((p['box'][5] for p in assembly['pieces'] if p['kind'] in ('shelf', 'divider')),
                      default=assembly['stock'])
        if limit - assembly['stock'] <= base + highest + EPS:
            limit = top
        cut,lines = shelf_parts(node,assembly,index[node['wall']],limit,depth)
        adjustments.append(dict(id=node['id'],cap_lowered=cut,old_depth=old,depth=depth,source=source))
        details[node['id']+'/boards'] = dict(kind='shelf_boards',parent=node['id'],edges=lines)
    for item in media['assemblies']:
        media_parts(item,index,index[item['wall']],faces,details)
    audit = check(nodes,model['bounds'],model['floor'],model['top'])
    # The whole underside is a conservative clearance bound, including rounded corners.
    conflicts = [n['id'] for n in nodes if n['kind'] not in ('floor','wall')
                 and any(b[5]>profile['projection_z']+EPS for b in n['boxes'])]
    return dict(schema_version='try4.integrated.1',decision='review_only',units='relative',
                floor=model['floor'],top=model['top'],bounds=model['bounds'],nodes=nodes,
                details=details,faces=faces,adjustments=adjustments,audit=audit,
                original_conflicts=model['ceiling_study']['conflicts'],clearance_risks=conflicts,
                tray=dict(profile=profile,radii=radii,source='default'))


def inputs(room):
    out = room/'output_try4'
    model,plan,features = verified(room)
    architecture = read(out/'architecture_studies.json')
    media = read(out/'media_studies.json')
    check_shelf(architecture)
    check_media(media)
    for study in (architecture,media):
        for key,digest in study['sources'].items():
            if key!=Path(key).name or sha(out/key)!=digest:
                raise ValueError('Stale study')
    sources = {k:sha(out/k) for k in ('construction.json','architecture_studies.json','media_studies.json')}
    return model,plan,features,architecture,media,sources


def verify(data):
    validate(data,read(SCHEMAS/'try4_integrated.schema.json'))
    if data['audit']!=check(data['nodes'],data['bounds'],data['floor'],data['top']):
        raise ValueError('Invalid physical checks')
    for f in data['faces']:
        if f['kind'] not in COLORS or not np.isfinite(f['points']).all():
            raise ValueError('Invalid face')


def run(room):
    model,_,_,architecture,media,sources = inputs(room)
    data = dict(integrate(model,architecture,media),sources=sources)
    verify(data)
    save(room/'output_try4/integrated_preview.json',data)
    print(data['adjustments'],data['clearance_risks'],data['audit'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    run(parser.parse_args().room)
