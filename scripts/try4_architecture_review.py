"""Build a standalone local review alongside the versioned Step 9.1 studies."""
import argparse
import json
from pathlib import Path

import numpy as np

from try4_architecture import check, run
from try4_fusion_review import encoded
from try4_pixels import read, sha


def write(room):
    out = room/'output_try4'
    generated,photos,views = run(room)
    path = out/'architecture_studies.json'
    data = read(path)
    check(data)
    if data!=generated or any(sha(out/k)!=v for k,v in data['sources'].items()):
        raise ValueError('Changed evidence')
    for item,pics in zip(data['shelving'],photos,strict=True):
        item['photos'] = [encoded(img) for img in pics]
    for test,view in zip(data['ceiling']['tests'],views,strict=True):
        if test['name']!=view['name']:
            raise ValueError('Wrong camera')
        # Retain the original pixel frame, cropping only below ceiling evidence.
        y = np.nonzero(view['ceiling'])[0]
        h = len(view['img'])
        end = int(np.clip(np.percentile(y,99.8)+.05*h,.22*h,h)) if y.size else h
        test.update(photo=encoded(view['img'][:end]),camera=view['P'].tolist())
    data['digest'] = sha(path)
    html = Path(__file__).with_suffix('.html').read_text()
    html = html.replace('__RENDERER__',Path(__file__).with_name('try4_orbit.js').read_text())
    (out/'architecture_review.html').write_text(html.replace('__STUDIES__',json.dumps(data).replace('<',r'\u003c')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    write(parser.parse_args().room)
