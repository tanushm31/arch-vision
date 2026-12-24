"""Project the combined model into the original images using the frozen Step 9 tests."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_alignment import (CONTROL, MIN_STATIONS, SEARCH, TOL, measure, outcome, summarize,
                            validate_alignment)
from try4_camera_render import cameras, clip_z, geometry, render
from try4_integrate import COLORS, inputs, integrate, verify
from try4_pixels import read, save, sha


def render_extra(model,view,buffer,paint=True):
    """Rasterize convex tray patches and surface marks against the Step 9 depth buffer."""
    depth = buffer['depth']
    h,w = depth.shape
    near = buffer['near']
    P,C = view['P'],view['C']
    inv = np.linalg.inv(P[:,:3])
    if paint:
        image = np.full((h,w,3),[47,38,29],np.uint8)
        for i,node in enumerate(model['nodes'],1):
            if not node['boxes']:
                continue
            for k,light in enumerate((.92,.84,1.06)):
                take = (buffer['owner']==i)&(buffer['faces']==k)
                image[take] = np.clip(np.array(COLORS[node['kind']][::-1])*light,0,255)
    for face in model['faces']:
        kind = face['kind']
        mark = face['wall'] is not None
        if mark and not paint:
            continue
        xyz = np.array(face['points'],float)
        normal = np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
        length = np.linalg.norm(normal)
        if length<1e-12:
            continue
        normal /= length
        distance = normal@(xyz[0]-C)
        if abs(distance)<1e-9:
            continue
        poly = clip_z(np.einsum('ij,kj->ik',xyz,P[:,:3])+P[:,3],near)
        if len(poly)<3:
            continue
        uv = poly[:,:2]/poly[:,2:]
        x,y = np.maximum(0,np.floor(uv.min(0)).astype(int))
        r,t = np.minimum([w,h],np.ceil(uv.max(0)).astype(int)+1)
        if x>=r or y>=t:
            continue
        mask = np.zeros((t-y,r-x),np.uint8)
        cv.fillConvexPoly(mask,np.rint(uv-[x,y]).astype(np.int32),1)
        a,b,c = normal@inv/distance
        iz = a*np.arange(x,r)[None,:]+b*np.arange(y,t)[:,None]+c
        z = np.divide(1.,iz,out=np.full_like(iz,np.inf),where=iz>0)
        roi = np.s_[y:t,x:r]
        if mark:
            # Never paint a wall mark across an opening or a foreground solid.
            keep = (mask>0)&np.isclose(z,depth[roi],rtol=1e-5)&np.isfinite(z)
        else:
            keep = (mask>0)&(z>=near)&(z<depth[roi])
            depth[roi][keep] = z[keep]
        if paint:
            light = 1. if mark else .72+.28*abs(normal[2])
            image[roi][keep] = np.array(COLORS[kind][::-1])*light
    if paint:
        return image


def boundaries(model,features):
    observations = {'+'.join(f['tracks']):{r['name'] for r in f['views']} for f in features}
    lines = list(geometry(model))
    walls = {n['id']:n.get('wall') for n in model['nodes']}
    for key,d in model['details'].items():
        parent = d['parent']
        if parent:
            observations[key] = observations[parent]
        lines.append((key,d['kind'],walls.get(parent),d['edges']))
    return lines,observations


def experiment(room,alternate=False,images=False):
    out = room/'output_try4'
    model,plan,features,arch,media,sources = inputs(room)
    saved = read(out/'integrated_preview.json')
    verify(saved)
    if saved!=dict(integrate(model,arch,media),sources=sources):
        raise ValueError('Preview differs from verified inputs')
    baseline = read(out/'camera_alignment.json')
    validate_alignment(baseline)
    settings = dict(tolerance=TOL,search=SEARCH,control=CONTROL,minimum_visible=MIN_STATIONS)
    if settings!=baseline['settings']:
        raise ValueError('Baseline tolerances changed')
    scene = integrate(model,arch,media,False) if alternate else saved
    lines,observations = boundaries(scene,features)
    nodes = [dict(id=key,kind=kind,wall=wall,feature=key in observations) for key,kind,wall,_ in lines]
    source = iter(baseline['views'])
    views,excluded,pictures = [],[],[]
    for name,v in cameras(room,plan):
        if v is None:
            excluded.append(dict(name=name,reason='unsupported_camera'))
            continue
        original = next(source)
        if name!=original['name'] or original['photo_sha256']!=v['hash']:
            raise ValueError('Source mismatch')
        v['gray'] = cv.cvtColor(v['original'],cv.COLOR_BGR2GRAY)
        buf = render(scene,v)
        projection = render_extra(scene,v,buf,images)
        if images:
            from try4_alignment_review import neutral
            photo = cv.resize(v['original'],v['hidden'].shape[::-1],interpolation=cv.INTER_AREA)
            pictures.append((photo,projection,neutral(model,render(model,v))))
        items = []
        for key,kind,wall,edges in lines:
            row,marks = measure(v,buf,edges)
            seen = name in observations[key] if key in observations else None
            items.append(dict(id=key,used_in_fit=seen,marks=marks,**row))
        views.append(dict(original,items=items))
    if len(views)!=len(baseline['views']) or excluded!=baseline['excluded']:
        raise ValueError('Camera coverage changed')
    records = summarize(nodes,views)
    name = ','.join(sorted({a['source'] for a in scene['adjustments']})) or 'none'
    paths = dict(baseline['sources'])
    for key in ('integrated_preview.json','camera_alignment.json'):
        paths[key] = sha(out/key)
    result = dict(baseline,views=views,records=records,decision=outcome(records),sources=paths,
                  settings=dict(settings,shelf_depth=name))
    validate_alignment(result)
    path = out/('integrated_thin_check.json' if alternate else 'integrated_alignment.json')
    save(path,result)
    for r in records:
        if r['kind'] in ('floor_joint','wall_joint','door_candidate','window_area','wall_top'):
            continue
        s = r['overall']
        print(name,r['kind'],s['scored'],s['median_agreement'],s['median_error_px'],s['gain'],r['result'])
    return result,pictures


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    room = parser.parse_args().room
    experiment(room)
    experiment(room,alternate=True)
