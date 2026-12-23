"""Offline cross-camera identity review. All masks are from the inference run."""
import argparse
import base64
from html import escape
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read,report,sha
from try4_associate import validate_result
from try4_segment import photos
from try4_review import load_layer

BG=(37,28,21)
WHITE=(245,242,232)
MINT=(192,229,79)


def tile(rgb,mask,r):
    h,w = mask.shape
    x,y,u,v = cv.boundingRect(mask)
    margin = int(max(u,v)*.31)
    left,top = max(0,x-margin),max(0,y-margin)
    right,bottom = min(w,x+u+margin),min(h,y+v+margin)
    crop = rgb[top:bottom,left:right,::-1]
    layer = mask[top:bottom,left:right]
    scale = min(270/crop.shape[1],226/crop.shape[0])
    image = cv.resize(crop,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    small = cv.resize(layer,image.shape[1::-1],interpolation=cv.INTER_NEAREST_EXACT)
    image[small>0] = .82*image[small>0]+.18*np.array(MINT)
    cv.drawContours(image,cv.findContours(small,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0],-1,MINT,1,cv.LINE_AA)
    panel = np.full((268,284,3),BG,np.uint8)
    x,y = (284-image.shape[1])//2,34+(226-image.shape[0])//2
    panel[y:y+image.shape[0],x:x+image.shape[1]] = image
    cv.putText(panel,r['name']+'   #'+str(r['representative']),(9,23),0,.56,WHITE,1,cv.LINE_AA)
    return panel


def tiles(room,d):
    out = room/'output_try4'
    records = {r['name']:r for r in read(out/'segmentation_evidence.json')['images']}
    result = {}
    extras = [dict(id=('alt',i),representative=a['proposal'],name=a['name'])
              for i,a in enumerate(d.get('assemblies',[]))]
    for m,rgb in photos(room):
        name = m['name']
        items = [i for i in records[name]['items'] if i['kind']=='Instance']
        for r in d['observations']+extras:
            if r['name']==name:
                mask = load_layer(out,items[r['representative']-1]['mask'],rgb.shape[:2])
                result[r['id']] = tile(rgb,mask,r)
    return result


def sheet(out,tracks,images,filename):
    strips = []
    for t in tracks:
        members = t['members']
        banner = np.full((56,284*5,3),(51,39,29),np.uint8)
        desc = t['id']+'    '+t['kind'].replace('_',' ')+'    /    '+str(len(members))+' views'
        cv.putText(banner,desc,(14,36),0,.85,WHITE,2,cv.LINE_AA)
        strips.append(banner)
        for start in range(0,len(members),5):
            line = [images[i] for i in members[start:start+5]]
            line.extend([np.full_like(line[0],BG)]*(5-len(line)))
            strips.append(np.hstack(line))
    if strips and not cv.imwrite(str(out/filename),np.vstack(strips)):
        raise IOError("Failed to write track gallery")


def photo(image,label):
    ok,buffer = cv.imencode('.jpg',image,[cv.IMWRITE_JPEG_QUALITY,90])
    if not ok:
        raise IOError('JPEG encoding failed')
    src = base64.b64encode(buffer).decode('ascii')
    return f'<img width="284" height="268" alt="{escape(label)}" src="data:image/jpeg;base64,{src}">'


def evidence(edges,rows):
    cells = []
    for e in edges:
        a,b = rows[e['a']],rows[e['b']]
        sides = e['forward'],e['reverse']
        def metric(key):
            return ' / '.join(f"{r[key]:.0%}" for r in sides)
        cue = e['cue'] if e['reason']=='linked' else e['reason']
        plane = ' · '.join(f'{escape(k)} {v:.0%}' for k,v in e['planes'].items())
        cells.append(f"""<tr><td>{escape(a['name'])} → {escape(b['name'])}</td>
<td>{metric('coverage')}</td><td>{metric('iou')}</td><td>{e['edge']:.0%}</td>
<td>{plane or '—'}</td><td>{e['sift']}</td><td>{escape(cue.replace('_',' '))}</td></tr>""")
    return f"""<div class="scroll"><table><thead><tr><th>Photos</th><th>Visible</th><th>Mask IoU</th>
<th>Edge hits</th><th>Plane IoU</th><th>SIFT</th><th>Evidence</th></tr></thead>
<tbody>{''.join(cells)}</tbody></table></div>"""


def vote(key,options):
    return (f'<label>Review <select data-key="{escape(key)}"><option value="">Unreviewed</option>'+
            ''.join(f'<option>{v}</option>' for v in options)+'</select></label>')


def track_card(t,rows,pairs,images):
    ids = t['members']
    edges = [e for e in pairs if e['a'] in ids and e['b'] in ids]
    notes = [f"{len(ids)} views",f"{t['links']} of {len(edges)} pairs linked"]
    for wall,n in t['wall_votes'].items():
        stable = all(rows[i]['walls'].get(wall,{}).get('stable',True) for i in ids)
        notes.append(f"{escape(wall)} in {n} views"+('' if stable else ' (unstable)'))
    if t['weak_edges']:
        notes.append(f"{t['weak_edges']} links with weak edges")
    if t['bridges']:
        notes.append('Depends on '+', '.join(escape(rows[i]['name']) for i in t['bridges']))
    if len(ids)==2:
        notes.append("No third view")
    if t['kind']=='door_candidate':
        notes.append('Opening candidate only · door vs storage unverified')
    labels = ''.join(f"<li>{escape(rows[i]['name'])} · {escape(', '.join(rows[i]['labels']))}</li>" for i in ids)
    return f"""<article id="{t['id']}" data-kind="{t['kind']}">
<header><h2><small>{t['id']}</small> {t['kind'].replace('_',' ').capitalize()}</h2>
{vote(t['id'],['Same feature','Wrong merge','Mask or label issue','Unsure'])}</header>
<p>{' &nbsp;·&nbsp; '.join(notes)}</p>
<div class="grid">{''.join(images[i] for i in ids)}</div>
<details><summary>Pair evidence and source labels</summary>{evidence(edges,rows)}
<ul>{labels}</ul></details></article>"""


STYLE = """<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{background:#0e161e;max-width:1240px;padding:2vw;color:#edf2f6}
h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.035em;margin:.5em 0 .25em}
h2{font-size:21px;margin:0}small{color:#59e3c2;font:600 15px monospace;margin-right:10px}
p,li{color:#bacad6;font-size:15px;margin:8px 0 14px}article,.notice{padding:18px;
background:#192531;border:1px solid #324555;border-radius:14px;margin:16px 0}
.notice{border-left:4px solid #edbb71}img{width:100%;height:auto;display:block;border-radius:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(204px,100%),1fr));gap:9px}
.grid>*{max-width:284px}header,nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px;justify-content:space-between}
nav{justify-content:flex-start;padding:12px 0;position:sticky;top:0;background:#0e161ef7;z-index:1}
select,button{background:#1e3040;color:#e6f5fe;font:inherit;font-size:14px;padding:7px;border-radius:7px;border:1px solid #506678}
button,summary,select{cursor:pointer}summary{color:#89dce5}details{margin-top:14px}
.scroll{overflow:auto}table{font-size:14px;width:100%;white-space:nowrap}th{color:#9ce4d3}
td,th{padding:7px}label,figcaption{font-size:14px;color:#b8ccdf}figure{margin:0}
a{color:#82e9d5}article,div[id]{scroll-margin-top:95px}button{margin-left:auto}
</style>"""


def write_review(out,d,panels):
    rows,tracks,pairs = d['observations'],d['tracks'],d['pairs']
    images = {i:photo(panels[i],r['name']+' '+r['kind']) for i,r in enumerate(rows)}
    owners = {i:t['id'] for t in tracks for i in t['members']}
    def caption(i):
        desc = owners.get(i,'Unmatched')+' · '+rows[i]['kind'].replace('_',' ')
        return f'<figure>{images[i]}<figcaption>{escape(desc)}</figcaption></figure>'
    options = ''.join(f'<option value="{s}">{s.replace("_"," ").capitalize()}</option>'
                      for s in sorted({t['kind'] for t in tracks}))
    content = [STYLE,f"""<p>TRY 4 &nbsp; / &nbsp; STEP 6 &nbsp; · &nbsp; PROVISIONAL IDENTITIES &nbsp; · &nbsp; RELATIVE SCALE</p>
<header><h2>{len(tracks)} tracks &nbsp; · &nbsp; {len(owners)} of {len(rows)} observations linked</h2>
<span>{len(d['omitted'])} connected photos &nbsp; · &nbsp; {len(pairs)} comparisons</span></header>
<p>Mint outlines show the original masks. Each track proposes one feature seen across cameras.
The number after each photo identifies its source proposal. Wall votes indicate possible support only.
Excluded cameras &nbsp; {escape(', '.join(d['excluded']) or 'none')}.</p>
<nav><select aria-label="Filter tracks" id="filter"><option value="">All tracks</option>{options}</select>
<a href="#assemblies">Openings</a> <a href="#misses">{len(d['possible_splits'])} possible splits</a>
<a href="#singles">{len(d['singletons'])} unmatched</a><button id="save">Save QA decisions</button></nav>
<details><summary>How to read this check</summary>
<p>Visible and mask intersection over union (IoU) are reported in both directions after depth checks.
Edge hits measure how often a projected rim falls near the other mask boundary. SIFT counts matched image features,
some also used to fit cameras. A missing view can reflect cropping, occlusion or unreliable depth.
Review selections are local to this page. Save them to download a separate evaluation file.
No selection changes the reconstruction.</p></details><div id="assemblies">"""]
    for i,a in enumerate(d['assemblies']):
        names = ' + '.join(f'<a href="#{key}">{key}</a>' for key in a['tracks'])
        examples = [f'<figure>{photo(panels["alt",i],"Wider window proposal")}<figcaption>Wider proposal</figcaption></figure>']
        for key in a['tracks']:
            members = next(t['members'] for t in tracks if t['id']==key)
            best = max((j for j in members if rows[j]['name']!=a['name']),key=lambda j:rows[j]['samples'])
            examples.append(caption(best))
        content.append(f"""<div class="notice"><header><h2>Possible shared window opening &nbsp; {names}</h2>
{vote('assembly-'+str(i),['One opening','Separate openings','Unsure'])}</header>
<p>A wider mask spans both groups on {escape(a['wall'])}. A divider falls between their centers.
Other views supporting each side &nbsp; {a['support'][0]} and {a['support'][1]}.
The frame may be hidden. Both groups remain separate.</p>
<div class="grid">{''.join(examples)}</div></div>""")
    content.append('</div>')
    content.extend(track_card(t,rows,pairs,images) for t in tracks)
    content.append("""<div id="misses"><h2>Possible missed matches</h2>
<p>These pairs come from separate groups. Their masks or wall rectangles overlap, but the evidence is too weak to join them.</p>""")
    lookup = {(e['a'],e['b']):e for e in pairs}
    for i,j in d['possible_splits']:
        content.append(f"""<article><header><h2>{rows[i]['kind'].replace('_',' ').capitalize()}</h2>
{vote(f'pair-{i}-{j}',['Same feature','Different features','Unsure'])}</header>
<div class="grid">{caption(i)}{caption(j)}</div>{evidence([lookup[i,j]],rows)}</article>""")
    content.append('</div><div id="singles"><h2>Unmatched observations</h2><p>Each crop has no accepted link to another camera.</p>')
    content.append('<div class="grid">'+''.join(caption(i) for i in d['singletons'])+'</div></div>')
    content.append("""<script>
const filter = document.querySelector('#filter');
function update() {
  for (const card of document.querySelectorAll('[data-kind]'))
    card.hidden = !!filter.value && card.dataset.kind !== filter.value;
}
filter.onchange = update;
for (const a of document.querySelectorAll('a')) a.onclick=()=>{filter.value=''; update()};
document.querySelector('#save').onclick = () => {
  const answers = {};
  for (const s of document.querySelectorAll('[data-key]')) if(s.value) answers[s.dataset.key]=s.value;
  const data = {schema_version:'try4.track_qa.1',evaluation_only:true,associations_hash:'%s',answers};
  const file = new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
  const a = document.createElement('a');
  a.href=URL.createObjectURL(file); a.download='track_qa.json'; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
</script>""" % sha(out/'associations.json'))
    report(out,'association_review.html','Cross-view feature review',''.join(content))


def opening_sheet(out,d,panels):
    """Show diverse camera views for each opening, with the wider mask last."""
    strips = []
    for t in d['tracks']:
        if t['kind'] not in ('window_area','door_candidate'):
            continue
        ids = t['members']
        sample = [ids[i] for i in np.linspace(0,len(ids)-1,min(3,len(ids)),dtype=int)]
        tiles = [panels[i] for i in sample]
        row = np.full((268,1050,3),BG,np.uint8)
        for i,img in enumerate(tiles):
            row[:,198+i*284:198+(i+1)*284] = img
        for y,text,color in [(88,t['id'],MINT),(130,t['kind'].split('_')[0].title(),WHITE),
                             (168,f"{len(ids)} views",WHITE)]:
            cv.putText(row,text,(18,y),0,.8,color,2,cv.LINE_AA)
        strips.append(row)
    for i,a in enumerate(d['assemblies']):
        row = np.full((268,1050,3),BG,np.uint8)
        row[:,198:482] = panels['alt',i]
        cv.putText(row,'Wider mask',(18,130),0,.8,MINT,2,cv.LINE_AA)
        cv.putText(row,' + '.join(a['tracks']),(515,110),0,.8,WHITE,2,cv.LINE_AA)
        cv.putText(row,'Possible shared opening',(515,150),0,.8,WHITE,1,cv.LINE_AA)
        strips.append(row)
    if strips and not cv.imwrite(str(out/'association_openings.jpg'),np.vstack(strips)):
        raise IOError('Failed to write opening examples')


def run(room):
    out = room/'output_try4'
    d = read(out/'associations.json')
    validate_result(d)
    for name,digest in d['sources'].items():
        if Path(name).name!=name or sha(out/name)!=digest:
            raise ValueError('Stale association input')
    panels = tiles(room,d)
    write_review(out,d,panels)
    opening_sheet(out,d,panels)
    sheet(out,d['tracks'],panels,'association_tracks.jpg')
    print(out/'association_review.html')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    run(parser.parse_args().room)
