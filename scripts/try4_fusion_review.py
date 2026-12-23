"""Offline Step 7 review. Toggle withheld predictions and all-view fits."""
import argparse
import base64
from html import escape
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_associate import validate_result
from try4_fuse import OPENINGS, TASKS, validate_fusion
from try4_outlines import corners, plane, projection, transform
from try4_pixels import read, report, sha
from try4_review import load_layer
from try4_segment import photos

MINT = (184, 227, 68)
GOLD = (95, 188, 255)
BLUE = (255, 175, 132)
BG = (41, 31, 22)
WHITE = (244, 243, 239)


def pct(value):
    return '—' if value is None else f'{value:.0%}'


def key(f):
    return '+'.join(f['tracks'])


def label(f):
    return f['kind'].replace('_', ' ').capitalize().replace('Tv ', 'TV ')


def source_picture(img, mask, P, wall, feature, fold):
    x, y, width, height = cv.boundingRect(mask)
    margin = round(.26*max(width, height))
    left, top = max(0, x-margin), max(0, y-margin)
    patch = img[top:y+height+margin, left:x+width+margin]
    scale = min(600/patch.shape[1], 500/patch.shape[0])
    base = cv.resize(patch, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    inside = cv.resize(mask[top:y+height+margin, left:x+width+margin], base.shape[1::-1],
                       interpolation=cv.INTER_NEAREST_EXACT)
    curves = cv.findContours(inside, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    clean = base.copy()
    cv.drawContours(base, curves, -1, MINT, 3, cv.LINE_AA)
    def project(result):
        copy = base.copy()
        if 'rect' in result:
            H = plane(P, wall['axis'], result['surface'])
            points = corners(result['rect'])
            if np.all(np.einsum('ij,j->i', points, H[2, :2])+H[2, 2] > 0):
                quad = (transform(H, points)-[left, top])*scale
                cv.polylines(copy, [np.rint(quad).astype(np.int32)], True,
                             BLUE if result is feature else GOLD, 2, cv.LINE_AA)
        return copy
    return dict(test=project(fold), fit=project(feature), mask=base, photo=clean)


def render_images(room, out, data, plan):
    cams = read(out/'camera_calibration.json')['cameras']
    evidence = read(out/'segmentation_evidence.json')['images']
    walls = {w['id']:w for w in plan['walls']}
    panels = {}
    for (m, rgb), cam, rec in zip(photos(room), cams, evidence, strict=True):
        if not cam['connected']:
            continue
        if m['name'] != cam['name'] or m['name'] != rec['name']:
            raise ValueError('Mismatched camera')
        items = [i for i in rec['items'] if i['kind']=='Instance']
        P, _ = projection(cam, m, plan)
        for f in data['features']:
            for r, fold in zip(f['views'], f['folds'], strict=True):
                if r['name'] != m['name']:
                    continue
                mask = load_layer(out, items[r['proposal']-1]['mask'], rgb.shape[:2])
                panels[key(f), r['name']] = source_picture(rgb[:, :, ::-1], mask, P, walls[f['wall']], f, fold)
    return panels


def encoded(img):
    ok, buf = cv.imencode('.jpg', img, [cv.IMWRITE_JPEG_QUALITY, 87])
    if not ok:
        raise IOError('Encoding failed')
    return 'data:image/jpeg;base64,'+base64.b64encode(buf).decode('ascii')


def elevation(wall, features, plan):
    # Horizontal direction as seen from the room. Retain raw out-of-bounds proposals.
    j = 1-wall['axis']
    a, b = wall['a'][j], wall['b'][j]
    low, high = plan['floor'], plan['ceiling_reference']
    span = b-a
    scale = min(460/span, 218/(high-low))
    def box(rect, color, dash='', title=''):
        x, y, u, z = rect
        start = (x-a) if (wall['axis']*2-1)*wall['side'] > 0 else (b-u)
        return f"""<rect x="{70+start*scale:.2f}" y="{32+(high-z)*scale:.2f}"
width="{(u-x)*scale:.2f}" height="{(z-y)*scale:.2f}" fill="{color}" fill-opacity=".08"
stroke="{color}" stroke-width="2" stroke-dasharray="{dash}"><title>{escape(title)}</title></rect>"""
    body = [box([a, low, b, high], '#96aabc', title='Provisional extent')]
    links = []
    for f in features:
        color = '#f6bc65' if f['flags'] else '#5fdcc1'
        tag = key(f)
        if 'wide_outline' in f:
            body.append(box(f['wide_outline']['rect'], '#ef879a', '6 5', 'Wider source mask'))
        body.append(f'<a href="#{tag}">'+box(f['rect'], color, title=tag+' '+label(f))+'</a>')
        links.append(f'<a style="color:{color}" href="#{tag}">{tag} {label(f)}</a>')
    status = 'Repeats across subsets' if wall['stable'] else 'Unstable support'
    return f"""<div class="wall"><header><b>{escape(wall['id'])}</b><small>{status}</small></header>
<svg viewBox="0 0 {140+span*scale} {64+(high-low)*scale}" role="img" aria-label="Wall elevation">
{''.join(body)}</svg><footer>{' &nbsp; '.join(links) or 'No fused features'}</footer></div>"""


def card(f, panels):
    tag = key(f)
    images, rows = [], []
    for r, fold in zip(f['views'], f['folds'], strict=True):
        name = escape(r['name'])
        variants = panels[tag, r['name']]
        sources = ' '.join(f'data-{k}="{encoded(img)}"' for k, img in variants.items())
        winner = ' · '.join(k for k in TASKS if f['rankings'][k][:1] == [r['name']])
        score = pct(fold.get('score'))
        images.append(f"""<figure><img alt="{name} {label(f)}" {sources}>
<figcaption>{name} · #{r['proposal']} <b>{score}</b></figcaption><small>{winner or ' '}</small></figure>""")
        ranks = ''.join(f"<td>{r[k]:.2f}</td>" for k in TASKS)
        delta = fold.get('depth_difference')
        depth = '—' if delta is None else f'{delta:+.3f}'
        edges = pct(fold['image_hits']/fold['visible']) if fold.get('score') is not None else '—'
        train = ', '.join(escape(n) for n in fold.get('train', [])) or 'No fit'
        rows.append(f"""<tr><td>{name}</td>{ranks}<td>{depth}</td><td>{fold.get('visible',0)}/400</td>
<td>{score}</td><td>{edges}</td><td>{train}</td></tr>""")
    reasons = ' · '.join(s.replace('_',' ') for s in f['flags']) or 'No diagnostic flags'
    front = 'Opening on reference wall' if f['kind'] in OPENINGS else f"Visible face offset {f['offset']:+.3f}"
    width, height = np.array(f['rect'][2:])-f['rect'][:2]
    note = ''
    if f['assembly']:
        alt = f['wide_outline']
        note = f"""<p>One continuous opening remains a hypothesis. The wider proposal from {escape(f['assembly']['name'])}
spans {alt['rect'][2]-alt['rect'][0]:.2f} units. Its largest overrun past the support is
{max(alt['overflow']):.2f}. Blinds and partial masks leave the true frame uncertain.</p>"""
    shift = '—' if f['shift'] is None else f"{max(f['shift']):.3f}"
    return f"""<article id="{tag}"><header><h2>{f['wall']} &nbsp; {label(f)} <small>{tag}</small></h2>
<strong>{pct(f['median_hit'])} <small>median edge agreement</small></strong></header>
<p>{width:.2f} × {height:.2f} relative units &nbsp; · &nbsp; {front} &nbsp; · &nbsp; Largest withheld side shift {shift}</p>
<div class="flags">{reasons}</div>{note}<div class="gallery">{''.join(images)}</div>
<details><summary>View scores and withheld checks</summary><div class="scroll">
<table><tr><th>Photo</th><th>Outline</th><th>Depth</th><th>Appearance</th><th>Depth Δ</th>
<th>Visible</th><th>Mask hits</th><th>Photo edges</th><th>Fit from</th></tr>{''.join(rows)}</table></div></details>
<label>Development review <select data-key="{tag}"><option value="">Unreviewed</option>
<option>Keep approximation</option><option>Revise</option><option>Defer</option></select></label></article>"""


STYLE = """<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{background:#101820;max-width:1290px;padding:2vw;color:#edf2f6}
h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.035em;margin:.5em 0 .25em}
p,li{color:#bdcbd8;margin:8px 0 14px}h2{margin:0;font-size:22px}
a,summary{color:#83e3ce}a{text-decoration:none}a:hover{text-decoration:underline}
article,.wall{background:#192632;padding:17px;border:1px solid #344351;border-radius:14px}
article{margin:18px 0;scroll-margin-top:100px}
header,nav,footer{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between}
footer{justify-content:flex-start;font-size:14px}small,label{color:#b4c7d9;font-size:14px;font-weight:400}
strong{font-size:22px}nav{background:#101820f5;position:sticky;top:0;z-index:1;padding:10px 0}
select,button{background:#213346;font:inherit;font-size:14px;padding:7px;color:#e9f7ff;border:1px solid #537084;border-radius:7px}
button,summary,select{cursor:pointer}details{margin:14px 0}.scroll{overflow:auto}
td,th{white-space:nowrap;padding:8px;font-size:14px}
.walls{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:12px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(198px,100%),1fr));gap:10px}
figure{margin:0;max-width:385px}img{width:100%;height:216px;object-fit:contain;background:#111b26;border-radius:7px}
figcaption{font-size:14px}figcaption b{float:right}.flags{color:#f5bf77;margin:10px 0;font-size:15px}
svg{width:100%;height:235px}.mint{color:#5fe3bd}.gold{color:#ffbc5f}.blue{color:#84afff}
</style>"""


def write_page(out, d, plan, panels):
    fs = d['features']
    walls = [elevation(w, [f for f in fs if f['wall']==w['id']], plan) for w in plan['walls']]
    deferred = ', '.join(key(t)+' '+label(t)+' ('+t['reason'].replace('_',' ')+')' for t in d['deferred'])
    content = f"""{STYLE}<p>TRY 4 &nbsp; / &nbsp; STEP 7 &nbsp; · &nbsp; PROVISIONAL &nbsp; · &nbsp; RELATIVE SCALE</p>
<h2>{len(fs)} surface estimates &nbsp; · &nbsp; {sum(f['checked'] for f in fs)} withheld projections</h2>
<p>Wall elevations face outward from inside the room. Select an outline to inspect it.
<span class="mint">Mint</span> indicates no flags, <span class="gold">amber</span> marks uncertainty
and dashed pink shows an alternative. All walls remain provisional.</p>
<div class="walls" id="walls">{''.join(walls)}</div>
<nav><a href="#walls">↑ Elevations</a>
<select id="mode" aria-label="Photo overlay"><option value="test">Withheld prediction</option>
<option value="fit">All-view estimate</option><option value="mask">Source outline</option>
<option value="photo">Original crop</option></select>
<span><span class="mint">Mint · source mask</span> &nbsp; <span id="legend" class="gold">Gold · other views</span></span>
<button id="save">Save review JSON</button></nav>
<p>Percentages always refer to withheld checks. The words below a crop identify its highest-ranked uses.</p>
<details><summary>How to interpret the scores</summary>
<p>Each prediction omits this camera and nearby poses from the feature fit. The cameras, walls and tracks are shared.
We sample 100 points per side and count visible predictions within 1.5% of the shorter image dimension of a mask edge.
Cropped and detected foreground regions abstain. A partial mask can miss an outer edge.
The separate photo-edge column checks for any image gradient within half that tolerance.
Clutter can raise this count. The headline percentages measure agreement with masks. They cannot establish dimensional accuracy.</p>
<p>Source ranking scores range from 0 to 1. Outline favors complete, visible edges.
Depth favors low spread and more valid samples. Appearance favors area, focus and exposure.
Depth Δ is the observed median minus the withheld face offset, or the external rim offset for openings.
Selections are optional and saved separately for evaluation only.</p></details>"""
    content += ''.join(card(f, panels) for f in fs)
    content += f"""<h2>Deferred</h2><p>{deferred}</p><p>{len(d['singletons'])} unlinked observations,
including {sum(r['reason']=='storage_deferred' for r in d['singletons'])} deferred storage proposals.
Excluded cameras &nbsp; {escape(', '.join(d['excluded']) or 'none')}.</p>"""
    content += """<script>
const mode=document.getElementById('mode'), legend=document.getElementById('legend');
function change(){
  for (const img of document.images) img.src=img.dataset[mode.value];
  legend.className=mode.value==='fit'?'blue':'gold';
  legend.textContent=({test:'Gold · other views',fit:'Blue · combined fit'})[mode.value]||'';
  legend.parentNode.hidden=mode.value==='photo';
}
mode.onchange=change;change();
document.getElementById('save').onclick=()=>{
  const answers={};
  for(const el of document.querySelectorAll('[data-key]')) if(el.value) answers[el.dataset.key]=el.value;
  const data={schema_version:'try4.fusion_qa.1',evaluation_only:true,fusion_hash:'%s',answers};
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='fusion_qa.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
</script>""" % sha(out/'surface_fusion.json')
    report(out, 'fusion_review.html', 'Surface fusion review', content)


def overview(out, data, panels):
    def draw(img, text, x, y, size=.62, color=WHITE):
        cv.putText(img, text, (x, y), 0, size, color, 1, cv.LINE_AA)
    lines = [np.full((70, 1080, 3), BG, np.uint8)]
    draw(lines[0], 'HELD-OUT PHOTO CHECKS', 16, 43, .75)
    draw(lines[0], 'Source mask', 500, 43, .65, MINT)
    draw(lines[0], 'Prediction from other photos', 696, 43, .65, GOLD)
    for f in data['features']:
        folds = sorted([e for e in f['folds'] if e.get('score') is not None], key=lambda e:e['score'])
        line = np.full((225, 1080, 3), BG, np.uint8)
        line[0] = (72, 63, 55)
        draw(line, f['wall']+'   '+key(f), 16, 50, .55)
        draw(line, label(f), 16, 87)
        draw(line, pct(f['median_hit'])+' median', 16, 132, .7, GOLD if f['flags'] else MINT)
        draw(line, str(len(folds))+' views checked', 16, 169, .51)
        for i, idx in enumerate(np.linspace(0, len(folds)-1, min(3, len(folds)), dtype=int)):
            fold = folds[idx]
            img = panels[key(f), fold['name']]['test']
            scale = min(272/img.shape[1], 175/img.shape[0])
            crop = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            x = 219+i*286+(286-crop.shape[1])//2
            line[10:10+crop.shape[0], x:x+crop.shape[1]] = crop
            draw(line, fold['name']+'   '+pct(fold['score']), 257+i*286, 209, .53)
        lines.append(line)
    if not cv.imwrite(str(out/'fusion_checks.jpg'), np.vstack(lines)):
        raise IOError('Could not export sheet')


def run(room):
    out = room/'output_try4'
    d, data, plan = [read(out/(k+'.json')) for k in ('surface_fusion', 'associations', 'wall_plan')]
    validate_result(data)
    validate_fusion(d, data)
    for item in (d, data):
        for name, digest in item['sources'].items():
            if Path(name).name != name or sha(out/name) != digest:
                raise ValueError('Stale inputs')
    panels = render_images(room, out, d, plan)
    overview(out, d, panels)
    write_page(out, d, plan, panels)
    print(out/'fusion_review.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room', type=Path)
    run(parser.parse_args().room)
