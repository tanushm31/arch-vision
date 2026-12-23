"""Step 9. Fixed perspective cameras and opaque, near-clipped Step 8 solids."""
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_construct import construct, validate
from try4_handoff import resolve
from try4_outlines import corners, projection
from try4_pixels import read, sha
from try4_review import load_layer
from try4_segment import MOVABLE


def verified(room):
    out = room/'output_try4'
    model = read(out/'construction.json')
    validate(model)
    for key, digest in model['sources'].items():
        if key != Path(key).name or sha(out/key) != digest:
            raise ValueError('Stale model')
    plan, features = resolve(out, read(out/'construction_input.json'))
    if model != dict(construct(plan, features), sources=model['sources']):
        raise ValueError('Changed geometry')
    return model, plan, features


def cameras(room, plan):
    out = room/'output_try4'
    meta = read(out/'image_transforms.json')['images']
    cams = read(out/'camera_calibration.json')['cameras']
    evidence = read(out/'segmentation_evidence.json')['images']
    for row, cam, rec in zip(meta, cams, evidence, strict=True):
        name = row['name']
        if not name == cam['name'] == rec['name']:
            raise ValueError('Camera order changed')
        path = room/'input/images'/name
        if name != Path(name).name or sha(path) != row['source_hash']:
            raise ValueError('Original photo changed')
        if not cam['connected']:
            yield name, None
            continue
        original = cv.imread(str(path), cv.IMREAD_COLOR)
        if original is None or list(original.shape[1::-1]) != row['source_wh']:
            raise ValueError('Invalid original image')
        P, C = projection(cam, row, plan)
        w, h = row['transport_wh']
        sem = load_layer(out, rec['semantic_map'], (h, w))
        clutter = MOVABLE | {'plant','lamp','light','fan','vase'}
        mask = np.isin(sem, [r['index'] for r in rec['items']
                              if r['kind']=='Semantic' and r['category'] in clutter])
        yield name, dict(P=P, C=C, original=original, hidden=mask,
                         scale=np.array(row['source_wh'])/[w, h], hash=row['source_hash'])


def clip_z(points, near):
    """Clip in homogeneous pixel coordinates before perspective division."""
    poly = []
    for a, b in zip(np.roll(points, 1, axis=0), points):
        if (a[2] >= near) != (b[2] >= near):
            poly.append(a+(b-a)*((near-a[2])/(b[2]-a[2])))
        if b[2] >= near:
            poly.append(b)
    return np.array(poly)


def render(model, view):
    # A front-facing rectangle is convex after clipping. Interpolate reciprocal
    # depth across each face. The nearest surface wins regardless of node order.
    P, C = view['P'], view['C']
    h, w = view['hidden'].shape
    near = (model['top']-model['floor'])*.001
    inv = np.linalg.inv(P[:, :3])
    depth = np.full((h,w), np.inf, np.float32)
    owner = np.zeros((h,w), np.uint16)
    faces = np.zeros((h,w), np.uint8)
    for idx, n in enumerate(model['nodes'], 1):
        for b in n['boxes']:
            for k in range(3):
                if b[k] <= C[k] <= b[k+3]:
                    continue
                face = b[k] if C[k] < b[k] else b[k+3]
                i, j = (k+1)%3, (k+2)%3
                xyz = np.empty((4,3))
                xyz[:, k] = face
                xyz[:, [i,j]] = corners([b[i], b[j], b[i+3], b[j+3]])
                poly = clip_z(np.einsum('ij,kj->ik', xyz, P[:, :3])+P[:, 3], near)
                if len(poly) < 3:
                    continue
                uv = poly[:, :2]/poly[:, 2:]
                x, y = np.maximum(0, np.floor(uv.min(0)).astype(int))
                r, t = np.minimum([w,h], np.ceil(uv.max(0)).astype(int)+1)
                if x>=r or y>=t:
                    continue
                filled = np.zeros((t-y, r-x), np.uint8)
                cv.fillConvexPoly(filled, np.rint(uv-[x,y]).astype(np.int32), 1)
                a, c, d = inv[k]/(face-C[k])
                iz = a*np.arange(x,r)[None,:]+c*np.arange(y,t)[:,None]+d
                z = np.divide(1., iz, out=np.full_like(iz, np.inf), where=iz>0)
                roi = np.s_[y:t, x:r]
                keep = (filled > 0) & (z >= near) & (z < depth[roi])
                depth[roi][keep] = z[keep]
                owner[roi][keep] = idx
                faces[roi][keep] = k
    return dict(depth=depth, owner=owner, faces=faces, near=near)


def geometry(model):
    """Expected physical boundaries. Do not count synthetic thresholds or wall panel seams."""
    walls = {n['id']:n for n in model['nodes'] if n['kind']=='wall'}
    frames = {n['parent']:n for n in model['nodes'] if n['kind']=='frame'}
    for n in model['nodes']:
        if 'tracks' not in n:
            continue
        wall = walls[n['wall']]
        k, side = wall['axis'], wall['side']
        solid = frames.get(n['id'], n)
        face = solid['boxes'][0][k if side==1 else k+3]
        points = np.insert(corners(n['rect']), k, face, axis=1)
        edges = {}
        for i, label in enumerate(['bottom','high_u','top','low_u']):
            if i==0 and n['kind']=='door_candidate':
                continue
            edges[label] = points[[i,(i+1)%4]]
        yield n['id'], n['kind'], n['wall'], edges
    for w in walls.values():
        k = w['axis']
        x, y, u, v = w['rect']
        # Only actual wall runs touch the floor. Door voids have no threshold.
        runs = sorted((b[1-k],b[4-k]) for b in w['boxes'] if abs(b[2]-y)<1e-7)
        edges = {f'base_{i}':np.insert(np.array([[a,y],[b,y]]), k, w['offset'], axis=1)
                 for i, (a,b) in enumerate(runs)}
        if edges:
            yield w['id']+'/base', 'floor_joint', w['id'], edges
        yield w['id']+'/top', 'wall_top', w['id'], {
            'top':np.insert(np.array([[x,v],[u,v]]), k, w['offset'], axis=1)}
        for other in walls.values():
            if k!=0 or other['axis']!=1:
                continue
            if not (x<=other['offset']<=u and other['rect'][0]<=w['offset']<=other['rect'][2]):
                continue
            a, b = w['offset'], other['offset']
            yield w['id']+'+'+other['id'], 'wall_joint', None, {'vertical':np.array([[a,b,y],[a,b,v]])}


def stations(edge, P, shape, near):
    """Clip to the image frustum and sample uniformly in pixels, not world distance."""
    h, w = shape
    a, b = np.einsum('ij,kj->ik', edge, P[:, :3])+P[:, 3]
    lo, hi = 0., 1.
    def constraints(p):
        x,y,z = p
        return (z-near, x-2*z, y-2*z, (w-3)*z-x, (h-3)*z-y)
    for l, r in zip(constraints(a), constraints(b)):
        if l<0 and r<0:
            return None
        if l<0:
            lo = max(lo, l/(l-r))
        if r<0:
            hi = min(hi, l/(l-r))
    if hi<=lo:
        return None
    ends = a+np.array([lo, hi])[:,None]*(b-a)
    uv = ends[:,:2]/ends[:,2:]
    length = np.linalg.norm(uv[1]-uv[0])
    if length < 2:
        return None
    count = max(2, int(np.ceil(length/(.004*min(h,w)))))
    t = (np.arange(count)+.5)/count
    xy = uv[0]+t[:,None]*(uv[1]-uv[0])
    z = 1/((1-t)/ends[0,2]+t/ends[1,2])
    return xy, z, uv, float(hi-lo)


def visibility(xy, z, view, render_data):
    x, y = np.rint(xy).astype(int).T
    # A half-pixel rasterization error should not let a neighboring face hide a silhouette.
    depth = render_data['depth'][y,x]
    blocked = depth < z*.995
    return blocked, view['hidden'][y,x] & ~blocked
