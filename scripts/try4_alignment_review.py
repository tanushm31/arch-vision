"""Package Step 9 original-photo, projected edge and opaque solid comparisons offline."""
import argparse
import json
from itertools import groupby
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_alignment import validate_alignment
from try4_camera_render import cameras, render, verified
from try4_fusion_review import encoded
from try4_pixels import read, sha

# BGR in OpenCV. The colors describe diagnostic states, not materials.
STATES = [(0,0,0), (175,168,162), (145,78,255), (64,178,255), (173,234,43)]
PALETTE = dict(wall=(232,241,243), floor=(174,196,207), frame=(131,124,106),
               shelving=(140,140,125), cabinet=(150,166,175), display=(63,54,41),
               tv_backing=(172,192,202))
BG = (36,27,20)
WHITE = (245,241,235)


def neutral(model, zbuf):
    ids = zbuf['owner']
    img = np.full((*ids.shape,3), BG, np.uint8)
    for i,n in enumerate(model['nodes'],1):
        if not n['boxes']:
            continue
        for k, light in enumerate([.95,.84,1.05]):
            color = np.clip(np.array(PALETTE[n['kind']])*light,0,255)
            img[(ids==i)&(zbuf['faces']==k)] = color
    return img


def draw_marks(image, items, width):
    for item in items:
        for mark in item['marks']:
            states = mark['states']
            endpoints = np.rint(np.linspace(*mark['ends'],len(states)+1)).astype(int)
            start = 0
            for label, run in groupby(states):
                end = start+sum(1 for _ in run)
                if label not in ('0','1'):
                    cv.line(image, endpoints[start], endpoints[end], STATES[int(label)], width, cv.LINE_AA)
                start = end


def board(cards, columns, size):
    w,h = size
    imgs = []
    for name, desc, photo in cards:
        panel = np.full((h+64,w+8,3),BG,np.uint8)
        scale = min(w/photo.shape[1],h/photo.shape[0])
        img = cv.resize(photo,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        y, x = (h-img.shape[0])//2,(w+8-img.shape[1])//2
        panel[y:y+img.shape[0],x:x+img.shape[1]] = img
        cv.putText(panel,name,(12,h+24),0,.59,WHITE,1,cv.LINE_AA)
        cv.putText(panel,desc,(12,h+48),0,.51,(204,190,174),1,cv.LINE_AA)
        imgs.append(panel)
    imgs += [np.full_like(imgs[0],BG)]*((-len(imgs))%columns)
    rows = [np.hstack(imgs[i:i+columns]) for i in range(0,len(imgs),columns)]
    top = np.full((60,rows[0].shape[1],3),BG,np.uint8)
    for i, text in enumerate(['Within tolerance','Displaced','No edge found']):
        cv.putText(top,text,(14+i*top.shape[1]//3,37),0,min(.68,top.shape[1]/1100),STATES[4-i],2,cv.LINE_AA)
    return np.vstack([top]+rows)


def gallery(out, data, photos):
    records = data['records']
    cards, best = [], {}
    for view, photo in zip(data['views'],photos,strict=True):
        items = view['items']
        seen = [item for rec,item in zip(records,items) if rec['feature'] and item['scored']]
        preview = photo.copy()
        draw_marks(preview,seen,6)
        cards.append((view['name'],str(len(seen))+' features scored',preview))
        for wall in sorted({n['wall'] for n in records if n['feature']}):
            group = [item for rec,item in zip(records,items)
                     if rec['wall']==wall and rec['feature'] and item['scored'] and item['used_in_fit']]
            count = sum(item['visible'] for item in group)
            if count and (wall not in best or count>best[wall][0]):
                pic = photo.copy()
                draw_marks(pic,group,5)
                desc = ' + '.join(item['id'] for item in group)
                best[wall] = (count, (wall+'   /   '+view['name'],desc,pic))
    if cards and not cv.imwrite(str(out/'alignment_sheet.jpg'),board(cards,4,(366,482))):
        raise IOError('Failed to write alignment sheet')
    if best:
        examples = [best[k][1] for k in sorted(best)]
        if not cv.imwrite(str(out/'alignment_examples.jpg'),board(examples,2,(640,520))):
            raise IOError('Failed to write wall examples')


def run(room):
    out = room/'output_try4'
    model, plan, _ = verified(room)
    data = read(out/'camera_alignment.json')
    validate_alignment(data)
    for key, digest in data['sources'].items():
        if key!=Path(key).name or sha(out/key)!=digest:
            raise ValueError('Stale camera comparison')
    photos, images = [], []
    rows = iter(data['views'])
    skipped = []
    for name, view in cameras(room,plan):
        if not view:
            skipped.append(name)
            continue
        row = next(rows)
        if name!=row['name'] or row['photo_sha256']!=view['hash']:
            raise ValueError('Mismatched source photo')
        photo = cv.resize(view['original'],view['hidden'].shape[::-1],interpolation=cv.INTER_AREA)
        projection = neutral(model, render(model,view))
        photos.append(photo)
        images.append(dict(photo=encoded(photo),model=encoded(projection)))
    if next(rows,None) is not None or skipped != [r['name'] for r in data['excluded']]:
        raise ValueError('Mismatched camera sets')
    gallery(out,data,photos)
    payload = dict(data=data,images=images,digest=sha(out/'camera_alignment.json'))
    html = Path(__file__).with_name('try4_alignment_review.html').read_text()
    path = out/'alignment_review.html'
    path.write_text(html.replace('/*DATA*/',json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')))
    print(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    run(parser.parse_args().room)
