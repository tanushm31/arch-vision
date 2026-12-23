"""Step 9.1. Compare isolated parametric studies with controls, preserving Step 9."""
import argparse
from pathlib import Path

from jsonschema import validate

from try4_alignment import validate_alignment
from try4_camera_render import verified
from try4_outlines import load
from try4_pixels import read, save, sha
from try4_shelving import boards, study as shelving
from try4_tray_fit import BORDERS, study as ceiling

SCHEMA = Path(__file__).resolve().parents[1]/'src/schemas/try4_architecture.schema.json'


def check(data):
    validate(data,read(SCHEMA))
    tray = data['ceiling']
    names = [r['name'] for r in tray['tests']]
    if len(set(names))!=len(names):
        raise ValueError('Duplicate view')
    for item in [tray,*data['shelving']]:
        for row in item['tests']:
            if row['name'] in row.get('train',[]) or row['name'] not in names:
                raise ValueError('Invalid test view')
    for item in data['shelving']:
        assembly = item['assembly']
        if bool(assembly)!=bool(item['layout']['horizontal']):
            raise ValueError('Missing or unsupported shelving')
        if assembly and assembly!=boards(item['layout'],assembly['width'],assembly['height']):
            raise ValueError('Changed assembly')
    for key in ('estimate','default'):
        shape = tray[key]
        outer = shape['wall_box']
        for border in BORDERS:
            inner = shape[border]
            if not all(outer[i]<inner[i]<inner[i+2]<outer[i+2] for i in (0,1)):
                raise ValueError('Invalid tray nesting')
            outer = inner
        shared = [r['matched'] for r in tray['tests'] if 'matched' in r]
        if (tray['matched']['eligible']!=sum(r['eligible'] for r in shared)
                or tray['matched'][key]!=[sum(r[key][i] for r in shared) for i in range(3)]):
            raise ValueError('Invalid paired comparison')


def run(room):
    out = room/'output_try4'
    model,plan,features = verified(room)
    baseline = read(out/'camera_alignment.json')
    validate_alignment(baseline)
    sources = dict(baseline['sources'])
    for key,digest in sources.items():
        if Path(key).name!=key or sha(out/key)!=digest:
            raise ValueError('Stale alignment')
    for key in ('camera_alignment.json','plane_candidates.json','consensus.json'):
        sources[key] = sha(out/key)
    views,frame = load(room)
    cameras = {v['name']:v for v in views}
    if (any(frame[key]!=plan[key] for key in ('basis_rows','origin'))
            or list(cameras)!=[r['name'] for r in baseline['views']]):
        raise ValueError('Changed coordinate frame or cameras')
    studies,faces,skipped = [],[],[]
    for f in features:
        if f['kind']!='shelving':
            continue
        if len(f['views'])<2:
            skipped.append(dict(tracks=f['tracks'],reason='insufficient_views'))
            continue
        d,pics = shelving(out,plan,f,cameras)
        studies.append(d)
        faces.append(pics)
    tray = ceiling(model,views)
    data = dict(schema_version='try4.architecture.1',decision='review_only',sources=sources,
                units='Relative scale, recovered cameras. Shelf boxes use right, back, up.',
                excluded=baseline['excluded'],skipped=skipped,baseline=baseline['decision'],
                shelving=studies,ceiling=tray)
    check(data)
    save(out/'architecture_studies.json',data)
    print(len(studies),'shelf studies, ceiling comparison',tray['matched'],tray['profile_source'])
    return data,faces,views


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    run(parser.parse_args().room)
