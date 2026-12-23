"""Rendered, development-only boundary guesses. No geometry exports."""
import argparse
from html import escape
from pathlib import Path

import cv2 as cv
import numpy as np

from try4_pixels import read, report, preview
from try4_segment import photos

INK = (36,27,20)
WHITE = (249,241,231)
MINT = (188,240,80)
GOLD = (57,189,255)
BLUE = (255,182,106)


def stroke(img,a,b,color,dash=False):
    length = np.linalg.norm(b-a)
    if length<1:
        return
    n = int(np.ceil(length/23)) if dash else 1
    for j in range(n):
        x = np.rint(a+(b-a)*j/n).astype(int)
        y = np.rint(a+(b-a)*(j+(.6 if dash else 1))/n).astype(int)
        cv.line(img,x,y,(24,27,29),7,cv.LINE_AA)
        cv.line(img,x,y,color,4,cv.LINE_AA)


def opening(img,r):
    q = np.array(r["quad"])
    for i,(a,b,e) in enumerate(zip(q,np.roll(q,-1,axis=0),r["edges"])):
        stroke(img,a,b,GOLD,True)
        for start,end in e["runs"]:
            stroke(img,a+(b-a)*start/100,a+(b-a)*end/100,MINT)
    for a,b in r["dividers_px"]:
        stroke(img,np.array(a),np.array(b),BLUE,True)


def tray(img,segments):
    for a,b in segments:
        stroke(img,np.array(a),np.array(b),GOLD,True)


def fit(img,width):
    return cv.resize(img,(width,round(img.shape[0]*width/img.shape[1])),interpolation=cv.INTER_AREA)


def label(img,text,xy,scale=.65,color=WHITE):
    cv.putText(img,text,xy,cv.FONT_HERSHEY_SIMPLEX,scale,color,1,cv.LINE_AA)


def render(out,views,data):
    by_name = {v["name"]:v for v in views}
    cards = []
    for r in sorted(data["openings"],key=lambda r:(r["kind"],-len(r["cuts"]),-len(r["peers"]))):
        img = by_name[r["name"]]["img"].copy()
        opening(img,r)
        desc = (f'Floor near {r["floor_proximity"]:.0%} of base · estimated height {r["height_ratio"]:.0%} of floor-to-ceiling gap'
                if r["kind"]=="door" else f'{len(r["cuts"])} divider candidates · concealed opening unknown')
        peers = ", ".join(f'{escape(p["name"])} #{p["proposal"]} ({p["iou"]:.0%})' for p in r["peers"])
        cards.append(f'<article><h2>{escape(r["name"])} #{r["proposal"]} · {r["kind"]}?</h2>'
                     f'{r["status"].replace("_"," ")} · previous class {r["classification"].replace("_"," ")}<br>'
                     f'{desc}<br>{preview(fit(img,515))}<p>Other outlines with overlap in plane coordinates: {peers or "none"}</p></article>')
    trays = []
    for j,c in enumerate(data["ceiling_alternatives"]):
        tiles = []
        for t in c["test"]:
            if not t["visible_px"]:
                continue
            img = by_name[t["name"]]["img"].copy()
            tray(img,t["segments"])
            crop = img[:round(.55*len(img))]
            tiles.append(f'<article>{escape(t["name"])} · {t["aligned"]:.0%} parallel line support<br>{preview(fit(crop,480))}</article>')
        trays.append(f'<details><summary>Alternative {j+1} · {len(tiles)} projections</summary><section>{"".join(tiles)}</section></details>')
    report(out,"outline_review.html","Opening and ceiling hypotheses",
           '<style>article{width:515px}summary{cursor:pointer;font-size:20px;padding:12px}</style>'
           '<a href="#ceil">Jump to ceiling tests</a> · Development only. No accepted geometry.'
           '<p>Mint marks nearby parallel lines. Amber dashes are extrapolation. Blue dashes are possible dividers. '
           'A line can belong to furniture or a blind. A door base uses a provisional floor plane. '
           'Overlaps compare rough plane rectangles before local image adjustment. Multiple candidates can describe the same object.</p>'
           f'<section>{"".join(cards)}</section><h2 id="ceil">Competing ceiling fits</h2>'
           '<p>Each alternative is tested separately. No tier count or corner radius is established. '
           'Images show upper crops. Scores cover all visible segments in the full photo.</p>'+"".join(trays))


def examples(room,specs):
    # Explicit post-run selections only. No data flows back to fitting.
    out = room/"output_try4"
    data = read(out/"outline_hypotheses.json")
    panels = []
    imgs = {r["name"]:rgb[:,:,::-1].copy() for r,rgb in photos(room)}
    for spec in specs:
        name,ids = spec.split("/")
        img = imgs[name].copy()
        if ids.startswith("c"):
            index = int(ids[1:])-1
            c = data["ceiling_alternatives"][index]
            test = next(t for t in c["test"] if t["name"]==name)
            tray(img,test["segments"])
            img = img[:round(.48*len(img))]
            title = f'Ceiling alternative {index+1}   /   {test["aligned"]:.0%} line support'
        else:
            chosen = [next(r for r in data["openings"] if r["name"]==name and r["proposal"]==int(i)) for i in ids.split(",")]
            for r in chosen:
                opening(img,r)
            q = np.vstack([r["quad"] for r in chosen])
            a,b = np.maximum(0,np.floor(q.min(0)-.14*min(img.shape[:2])).astype(int))
            x,y = np.ceil(q.max(0)+.14*min(img.shape[:2])).astype(int)
            img = img[b:y,a:x]
            title = ("Door hypotheses   /   floor-based" if chosen[0]["kind"]=="door"
                     else f'Window area   /   {len(chosen[0]["cuts"])} possible dividers')
        panel = np.full((490,570,3),INK,np.uint8)
        pic = fit(img,min(552,round(406*img.shape[1]/img.shape[0])))
        x,y = (570-pic.shape[1])//2,74+(406-len(pic))//2
        panel[y:y+len(pic),x:x+pic.shape[1]] = pic
        label(panel,title,(14,30),.72)
        label(panel,name,(14,58),.55,BLUE)
        panels.append(panel)
    if len(panels)%2:
        panels.append(np.full_like(panels[0],INK))
    legend = np.full((62,1140,3),INK,np.uint8)
    for x,text,color in [(18,"Parallel image line",MINT),(385,"Inferred outline",GOLD),(745,"Possible divider",BLUE)]:
        stroke(legend,np.array([x,30]),np.array([x+60,30]),color,color!=MINT)
        label(legend,text,(x+75,38),.65)
    grid = np.vstack([legend]+[np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)])
    if not cv.imwrite(str(out/"outline_examples.jpg"),grid):
        raise IOError("Cannot save gallery")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("room",type=Path)
    p.add_argument("examples",nargs="+")
    args = p.parse_args()
    examples(args.room,args.examples)
