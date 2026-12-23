"""Local wall plan and offline camera inspection. Draw only the diagnostic fit."""
import base64
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#101c26"
PANEL = "#182937"
TEXT = "#eff6f9"
FAINT = "#a5bbcc"
MINT = "#4ce0bf"
AMBER = "#ffc368"
PINK = "#f28ab2"
BLUE = "#84b5fd"


def loc(w,t,d=None):
    offset = w["offset"] if d is None else d
    return [offset,t] if w["axis"]==0 else [t,offset]


def plan(out,views,data):
    scale = 2
    im = Image.new("RGB",(1240*scale,1000*scale),BG)
    draw = ImageDraw.Draw(im)
    def text(x,y,value,size=17,color=TEXT,bold=False,anchor="lm"):
        name = "Arial Bold.ttf" if bold else "Arial.ttf"
        try:
            font = ImageFont.truetype(str(Path("/System/Library/Fonts/Supplemental")/name),size*scale)
        except OSError:
            font = ImageFont.load_default(size=size*scale)
        draw.text((x*scale,y*scale),value,color,font=font,anchor=anchor)
    def box(rect,fill,r=12):
        draw.rounded_rectangle(tuple(a*scale for a in rect),r*scale,fill)
    box([32,120,818,918],PANEL)
    walls = data["walls"]
    text(38,37,"TRY 4     /     STEP 05                                      WALL AND FLOOR EVIDENCE",15,MINT,True)
    text(36,82,"Floor plan hypothesis",36,TEXT,True)
    text(1200,80,"Relative scale   /   No confirmed enclosure",19,AMBER,False,"rm")
    points = [p for w in walls for p in (w["a"],w["b"])] + [v["C"][:2] for v in views]
    lower,upper = np.min(points,0),np.max(points,0)
    center = (lower+upper)/2
    ratio = min(596/max(1e-6,upper[0]-lower[0]),574/max(1e-6,upper[1]-lower[1]))
    def xy(p):
        return (np.array([425,477])+(np.array(p)[:2]-center)*[ratio,-ratio])*scale
    def line(a,b,color,width=1):
        draw.line([tuple(xy(a)),tuple(xy(b))],color,width*scale)
    for key,color in [("floor_xyz","#4273a1"),("xy","#5c7482")]:
        p = np.vstack([v[key] for v in views])
        if key=="floor_xyz":
            p = p[abs(p[:,2]-data["floor"])<data["cell_size"]]
        pts = (np.array([425,477])+(p[:,:2]-center)*[ratio,-ratio])
        inside = (pts[:,0]>48)&(pts[:,0]<800)&(pts[:,1]>135)&(pts[:,1]<842)
        coords = np.unique(np.rint(pts[inside]*scale).astype(int),axis=0)
        for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
            draw.point(list(map(tuple,coords+[dx,dy])),color)
    for w in walls:
        k = w["axis"]
        line(w["a"],w["b"],"#91a4ac",2)
        for alt in w["alternatives"]:
            for a,b in zip(alt["path"],alt["path"][1:]):
                line(a,b,PINK,3)
        for c in w["cells"]:
            if c["state"]!="gap":
                line(loc(w,c["start"]),loc(w,c["end"]),MINT if c["state"]=="repeated" else AMBER,6)
        for seg in w["beyond"]:
            offset = w["offset"]+w["side"]*.6*data["cell_size"]
            line(loc(w,seg["start"],offset),loc(w,seg["end"],offset),BLUE,5)
        mid = (xy(w["a"])+xy(w["b"]))/(2*scale)
        mid[k] += w["side"]*(53 if k==0 else -40)
        x,y = mid
        box([x-35,y-25,x+35,y+25],BG,7)
        text(x,y-8,w["id"],17,TEXT,True,"mm")
        text(x,y+11,f'{w["span"]:.2f}',15,FAINT,False,"mm")
    for j in data["junctions"]:
        x,y = xy(j["xy"])
        ok = j["status"]=="supported"
        draw.ellipse((x-19,y-19,x+19,y+19),MINT if ok else BG,outline=MINT if ok else AMBER,width=5)
    for v in views:
        x,y = xy(v["C"])
        draw.ellipse([x-8,y-8,x+8,y+8],TEXT,BG,2)
    text(54,865,"Dots mark camera positions. Blue points show observed floor.",17)
    text(54,893,"Grey points show vertical samples. Distant samples are clipped.",16,FAINT)
    x = 852
    text(x,144,"Wall repeatability",24,TEXT,True)
    text(x,181,"Shift across four camera splits",17,FAINT)
    for i,w in enumerate(walls):
        y = 229+76*i
        box([x,y-24,x+350,y+41],PANEL,8)
        text(x+14,y,w["id"],20,TEXT,True)
        text(x+70,y,"Stable" if w["stable"] else "Uncertain",18,MINT if w["stable"] else AMBER,True)
        text(x+330,y,"n/a" if w["spread"] is None else f'{w["spread"]:.2f}',19,TEXT,True,"rm")
        text(x+14,y+24,f'{len(w["views"])} depth views    /    {len(w["line_views"])} line views',15,FAINT)
    text(x,542,"Evidence key",22,TEXT,True)
    for i,(color,title) in enumerate([(MINT,"Wall plane in multiple views"),(AMBER,"Plane in one view"),("#91a4ac","No local depth votes"),(PINK,"Competing wall position"),(BLUE,"Floor beyond envelope")]):
        y = 588+36*i
        box([x,y-3,x+27,y+3],color,3)
        text(x+42,y,title,17)
    text(x,800,"Corners",21,TEXT,True)
    for i,(c,desc) in enumerate([(MINT,"Two faces and a vertical line"),(AMBER,"Unresolved intersection")]):
        y = 843+i*36
        draw.ellipse([x*2,y*2-13,x*2+26,y*2+13],c if i==0 else BG,c,4)
        text(x+40,y,desc,17)
    text(38,959,"Plane support can come from above an opening. The drawing does not establish solid walls or door locations.",18,FAINT)
    im.resize((1240,1000),Image.Resampling.LANCZOS).save(out/"wall_plan.png")


def image_uri(raw,mime):
    return "data:image/"+mime+";base64,"+base64.b64encode(raw).decode()


def render(out,views,data):
    plan(out,views,data)
    elevations(out,data)
    payload = dict(data=data,elevations=image_uri((out/"wall_elevations.png").read_bytes(),"png"),plan=image_uri((out/"wall_plan.png").read_bytes(),"png"),sources=[])
    for v in views:
        h,w = v["floor"].shape
        scale = min(1,900/max(w,h))
        img = cv.resize(v["img"],None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        ok,raw = cv.imencode(".jpg",img,[cv.IMWRITE_JPEG_QUALITY,88])
        if not ok:
            raise IOError("Cannot store camera")
        pts = []
        for key in ("floor_xyz","xy"):
            a = v[key]
            a = a[abs(a[:,2]-data["floor"])<data["cell_size"]] if key=="floor_xyz" else a
            pts.append(a[::max(1,len(a)//1600)].round(3).tolist())
        payload["sources"].append(dict(name=v["name"],photo=image_uri(raw,"jpeg"),cloud=pts,
                                       P=(np.diag([scale,scale,1])@v["P"]).tolist()))
    page = Path(__file__).with_name("try4_wall_review.html").read_text()
    (out/"wall_review.html").write_text(page.replace("/*DATA*/",json.dumps(payload,allow_nan=False).replace("<",r"\u003c")))


def elevations(out,data):
    colors = ["#243848","#71554c","#5e798e","#36877f",MINT,BLUE,"#ef7597","#41426a"]
    labels = ["Unseen","Nearer surface","Other surface at plane","One wall vote",
              "Repeated wall","Deeper in 2+ views","Wall and deeper rays","One deeper vote"]
    n = (len(data["walls"])+1)//2
    page = Image.new("RGB",(1280,240+n*445),BG)
    draw = ImageDraw.Draw(page)
    def label(x,y,s,size=18,color=TEXT):
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf",size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x,y),s,fill=color,font=font,anchor="lm")
    label(32,40,"Wall elevations   /   depth agreement",32)
    label(32,84,"Top to bottom runs from upper reference to floor. Horizontal order follows increasing plan coordinates.",19,FAINT)
    for i,(color,s) in enumerate(zip(colors,labels)):
        x,y = 32+i%4*308,128+i//4*36
        draw.rectangle([x,y-10,x+21,y+11],fill=color)
        label(x+32,y,s)
    for i,w in enumerate(data["walls"]):
        x,y = 32+i%2*620,215+i//2*445
        g = np.array(w["visibility"]["grid"])
        size = min(575/g.shape[1],335/g.shape[0])
        label(x,y,w["id"]+"    /    "+("Stable position" if w["stable"] else "Uncertain position"),22)
        for (j,k),code in np.ndenumerate(g):
            a,b = x+round(k*size),y+28+round(j*size)
            draw.rectangle([a,b,max(a,x+round((k+1)*size)-2),max(b,y+28+round((j+1)*size)-2)],fill=colors[code])
        label(x,y+388,f'{(g==4).mean():.0%} repeated wall support     /     {(g==6).mean():.0%} conflicting cells',18,FAINT)
    label(32,page.height-29,"A deeper ray can indicate an opening, a different plane or camera drift. No openings are assigned.",18,FAINT)
    page.save(out/"wall_elevations.png")
