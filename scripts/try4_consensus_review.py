"""Offline visual audit. Source mask on left, independent camera evidence on right."""
from collections import Counter
from pathlib import Path
from html import escape

import cv2 as cv
import numpy as np

from try4_pixels import preview,report
from try4_segment import photos

TITLES = {"display":"TV screen","tv_backing":"TV backing","window_area":"Window area",
          "door_area":"Door area","storage_likely":"Likely storage","ceiling_only":"Ceiling only",
          "unresolved":"Unresolved","unsupported":"Unsupported camera"}


def metrics(data):
    return escape(" · ".join(f"{k} {v:.0%}" for k,v in data.items() if v>=.01) or "—")


def make_tile(photo,mask,boxes,caption):
    tile = np.full((340,420,3),(34,28,23),np.uint8)
    h,w = photo.shape[:2]
    scale = min(414/w,300/h)
    pic = cv.resize(photo,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    if mask is not None:
        small = cv.resize(mask,pic.shape[1::-1],interpolation=cv.INTER_NEAREST_EXACT)
        color = (58,211,251)
        pic[small>0] = .78*pic[small>0]+.22*np.array(color)
        cv.drawContours(pic,cv.findContours(small,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,color,2,cv.LINE_AA)
    for box in boxes:
        a,b,c,d = np.rint(np.array(box)*scale).astype(int)
        cv.rectangle(pic,(a-2,b-2),(c+2,d+2),(221,252,72),2)
    x,y = (420-pic.shape[1])//2,32+(300-pic.shape[0])//2
    tile[y:y+pic.shape[0],x:x+pic.shape[1]] = pic
    cv.putText(tile,caption,(10,21),0,.52,(244,242,233),1,cv.LINE_AA)
    return tile


def render(room,views,rows,correspond):
    out = room/"output_try4"
    by_name = {v["cam"]["name"]:v for v in views}
    pictures = {r["name"]:rgb[:,:,::-1].copy() for r,rgb in photos(room)}
    counts = Counter(r["result"] for r in rows)
    buttons = ''.join(f'<button onclick="show(\'{k}\')">{v} ({counts[k]})</button>' for k,v in TITLES.items())
    intro = f"""<style>button{{padding:8px 12px;margin:3px;cursor:pointer}}article{{border-top:1px solid #465262;padding:14px 0}}
    summary{{cursor:pointer;color:#a6e4dc}}.bar{{background:#111820;padding:10px 0;position:sticky;top:0}}table{{font-size:13px}}</style>
    <p>Step 4 development review · {len(rows)} per-photo mask groups. These are class hypotheses.
    No wall cuts, heights or object counts are inferred. Disconnected cameras abstain.</p>
    <p>Gold shows the source mask. Cyan shows depth-checked samples projected into another photo,
    or paired pull boxes for appearance-only comparisons. Sparse dots indicate partial coverage.
    Open the evidence table to see disagreements. Percentages refer to samples or detector scores, never accuracy.</p>
    <div class="bar"><button onclick="show('')">All</button>{buttons}</div>
    <script>function show(k){{for(const a of document.querySelectorAll('article'))a.hidden=!!k&&a.dataset.kind!==k}}</script>"""
    cards,tiles = [],[]
    cache = {}
    for row in rows:
        name,k = row["name"],row["result"]
        a = by_name[name]
        i = row["representative"]-1
        mask = cv.imread(str(out/a["items"][i]["mask"]["file"]),0)
        local,remote = [],[]
        target = None
        if row["hardware"]:
            target,pair = next(iter(row["hardware"].items()))
            local = [a["items"][j-1]["box"] for j in pair["local"]]
            remote = [by_name[target]["items"][j-1]["box"] for j in pair["remote"]]
            caption = "pull style only"
        elif row["others"]:
            def rank(v):
                sem = v["semantic"]
                key = {"display":"display","tv_backing":"backing","door_area":"door",
                       "window_area":"glazing","ceiling_only":"ceiling"}.get(k)
                support = sem.get(key,0)+v["scores"].get(key,0)
                if k=="window_area":
                    support += sem.get("cover",0)
                return support*v["coverage"],v["coverage"]
            peer = max(row["others"],key=rank)
            target = peer["name"]
            caption = f'{peer["coverage"]:.0%} of valid samples'
        left = make_tile(pictures[name],mask,local,f'{name}   #{row["representative"]}')
        panel = left
        if target:
            photo = pictures[target].copy()
            if not remote:
                b = by_name[target]
                if (name,target) not in cache:
                    cache[name,target] = correspond(a,b)
                src,dst = cache[name,target]
                xy = b["uv"].reshape(-1,2)[dst[a["masks"][i][src]]]
                dots = np.zeros(photo.shape[:2],np.uint8)
                dots[xy[:,1],xy[:,0]]=255
                select = cv.dilate(dots,np.ones((7,7),np.uint8))>0
                photo[select] = .3*photo[select]+.7*np.array([221,252,72])
            panel = np.hstack((left,make_tile(photo,None,remote,f"{target}   {caption}")))
        labels = escape(" / ".join(dict.fromkeys(row["labels"])))
        table = ""
        for v in [row,*row["others"]]:
            table += (f'<tr><td>{escape(v["name"])}</td><td>{v["samples"]}</td>'
                      f'<td>{v.get("coverage",1):.0%}</td><td>{v.get("iou",1):.2f}</td>'
                      f'<td>{escape(str(v["ids"]))} {metrics(v["scores"])}</td><td>{metrics(v["semantic"])}</td></tr>')
        stability = ""
        if k not in ("unsupported","unresolved"):
            stability = ("Decision changes without "+escape(", ".join(row["sensitive_to"])) if row["sensitive_to"]
                         else "Same result after removing any one peer vote")
        cards.append(f'<article data-kind="{k}"><h2>{TITLES[k]} · {escape(name)} {row["ids"]}</h2>'
                     f'{labels}<p>{escape(row["reason"])}</p>{preview(panel)}<p>{stability}</p>'
                     '<details><summary>Camera evidence</summary>First row is the reference. Overlap is the best mask IoU on shared rays. '
                     'Below 0.55 the target detector abstains. Semantic fractions below 1% are hidden.'
                     f'<div style="overflow:auto"><table><tr><th>View</th><th>Samples</th><th>Coverage</th><th>Overlap</th>'
                     f'<th>IDs and scores</th><th>Semantic fractions</th></tr>{table}</table></div></details></article>')
        if k not in ("unsupported","unresolved"):
            thumb = cv.resize(left,(294,238),interpolation=cv.INTER_AREA)
            tile = np.full((268,294,3),(34,28,23),np.uint8)
            tile[:238] = thumb
            cv.putText(tile,TITLES[k],(8,258),0,.58,(186,223,251),1,cv.LINE_AA)
            tiles.append(tile)
    report(out,"consensus_review.html","Multi-view mask review",intro+"".join(cards))
    if tiles:
        while len(tiles)%5:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[j:j+5]) for j in range(0,len(tiles),5)])
        if not cv.imwrite(str(out/"consensus_gallery.jpg"),grid):
            raise IOError("Cannot save gallery")


def examples(out,requests):
    """Select already-rendered examples after inference. Never read by the validator."""
    import base64
    import re
    from try4_pixels import read
    data = read(out/"consensus.json")
    panels = re.findall(r'<img [^>]*src="data:image/jpeg;base64,([^"]+)"', (out/"consensus_review.html").read_text())
    tiles = []
    pairs = list(zip(data["rows"],panels,strict=True))
    for spec in requests:
        name,index = spec.rsplit("/",1)
        row,encoded = next((r,p) for r,p in pairs if r["name"]==name and int(index) in r["ids"])
        panel = cv.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),cv.IMREAD_COLOR)
        tile = np.full((396,840,3),(34,28,23),np.uint8)
        tile[50:390,:panel.shape[1]] = panel
        title = TITLES[row["result"]]
        if row["result"] in ("unsupported","unresolved"):
            subtitle = row["reason"]
        elif row["hardware"]:
            subtitle = "Appearance only   /   No depth match"
        elif row["sensitive_to"]:
            subtitle = "Depends on a supporting view"
        else:
            subtitle = "Stable when any one peer vote is removed"
        cv.putText(tile,title,(12,34),0,.83,(116,224,255),2,cv.LINE_AA)
        cv.putText(tile,subtitle,(278,32),0,.56,(221,229,232),1,cv.LINE_AA)
        tiles.append(tile)
    if not cv.imwrite(str(out/"consensus_examples.jpg"),np.vstack(tiles)):
        raise IOError("Cannot save examples")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    parser.add_argument("examples",nargs="+")
    args = parser.parse_args()
    examples(args.room/"output_try4",args.examples)
