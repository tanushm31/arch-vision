"""Offline combined cutaway, camera comparisons and diagnostic results."""
import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_alignment import validate_alignment
from try4_fusion_review import encoded
from try4_integrate import COLORS, inputs, integrate
from try4_integrated_alignment import experiment
from try4_pixels import read, sha


def contact_sheet(out,views,photos):
    """All registered cameras in manifest order, without filtering by agreement."""
    cols = max(1,math.ceil(math.sqrt(len(views))))
    rows = math.ceil(len(views)/cols)
    bg = (48,36,25)
    result = np.full((rows*418+76,cols*552,3),bg,np.uint8)
    def label(text,x,y,size=.65,color=(242,240,231)):
        cv.putText(result,text,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,color,1,cv.LINE_AA)
    label('Step 9.3    /    Source photograph    +    Combined projection',16,45,.86,(189,229,140))
    for i,(v,(photo,proj,_)) in enumerate(zip(views,photos,strict=True)):
        x,y = i%cols*552,i//cols*418+76
        label(v['name'],x+12,y+22)
        label(str(sum(t['scored'] for t in v['items']))+' boundaries scored',x+287,y+22,.55,(211,195,177))
        for j,img in enumerate((photo,proj)):
            h,w = img.shape[:2]
            ratio = min(262/w,350/h)
            tile = cv.resize(img,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
            h,w = tile.shape[:2]
            a,b = x+j*270+(280-w)//2,y+36+(350-h)//2
            result[b:b+h,a:a+w] = tile
    if not cv.imwrite(str(out/'integrated_cameras.jpg'),result):
        raise IOError('Unable to save comparison')


def pack(room):
    out = room/'output_try4'
    model,_,_,arch,media,_ = inputs(room)
    thin = integrate(model,arch,media,False)
    preview = read(out/'integrated_preview.json')
    baseline = read(out/'camera_alignment.json')
    validate_alignment(baseline)
    full,photos = experiment(room,images=True)
    flat,alt = experiment(room,alternate=True,images=True)
    results = []
    for row,(pic,proj,old),(_,compressed,_) in zip(full['views'],photos,alt,strict=True):
        # Single photo and baseline per camera. All imagery stays in the same pixel frame.
        results.append(dict(name=row['name'],photo=encoded(pic),full=encoded(proj),
                            thin=encoded(compressed),baseline=encoded(old)))
    contact_sheet(out,full['views'],photos)
    variants = dict(full=full,thin=flat,baseline=baseline)
    def prune(data):
        return dict(decision=data['decision'],records=data['records'],views=[dict(name=v['name'],items=[
            {k:r[k] for k in ('id','visible','scored','agreement','marks','used_in_fit','median_px','blocked','foreground')}
            for r in v['items']]) for v in data['views']])
    bodies = dict(full=preview['nodes'],thin=thin['nodes'],baseline=model['nodes'])
    data = dict(variants={k:prune(v) for k,v in variants.items()},images=results,bodies=bodies,
                faces=preview['faces'],colors=COLORS,adjustments=preview['adjustments'],
                height=preview['top']-preview['floor'],excluded=full['excluded'],
                risks=preview['clearance_risks'],digest=sha(out/'integrated_preview.json'))
    return data


def write(room):
    out = room/'output_try4'
    data = pack(room)
    path = Path(__file__).with_suffix('.html')
    html = path.read_text().replace('__ORBIT__',path.with_name('try4_orbit.js').read_text())
    (out/'integrated_review.html').write_text(html.replace('__DATA__',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')))
    print(len(data['images']),'camera comparisons')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    write(parser.parse_args().room)
