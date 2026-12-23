"""Make a portable Step 8 review from the verified construction."""
import argparse
import json
from pathlib import Path

from try4_construct import construct, validate
from try4_handoff import resolve
from try4_pixels import read, sha
from try4_fusion_review import encoded, key as feature_key, render_images


def run(room):
    out = room/'output_try4'
    model = read(out/'construction.json')
    validate(model)
    for key, digest in model['sources'].items():
        if Path(key).name != key or sha(out/key) != digest:
            raise ValueError('Stale construction')
    gate = read(out/'construction_input.json')
    plan, features = resolve(out, gate)
    if model != dict(construct(plan, features), sources=model['sources']):
        raise ValueError('Geometry differs from the approved source records')
    page = Path(__file__).with_name('try4_construction_review.html').read_text()
    # Source crops are inspection aids only. Regenerating them cannot affect the model.
    panels = render_images(room, out, {'features':features}, plan)
    examples = {}
    for f in features:
        if not f['rankings']['outline']:
            continue
        picture = panels[feature_key(f), f['rankings']['outline'][0]]
        examples[feature_key(f)] = {mode:encoded(picture[mode]) for mode in ('photo', 'fit')}
    payload = dict(model=model, examples=examples, digest=sha(out/'construction.json'), deferred=[
        row for row in gate['decisions'] if row['status']=='defer'])
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    path = out/'construction_review.html'
    path.write_text(page.replace('/*DATA*/', data))
    print(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    run(parser.parse_args().room)
