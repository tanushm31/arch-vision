"""Standalone ceiling review with local-only preview controls."""
import base64
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from try4_outlines import plane,transform

# BGR preview colours
COLORS = np.array([[93,151,30],[233,147,23],[81,80,199]],np.uint8)
BG = (35,27,20)
TEXT = (245,241,236)


def uri(image,fmt):
    ok,data = cv.imencode("."+fmt,image)
    if not ok:
        raise IOError("Review encoding failed")
    return "data:image/"+fmt+";base64,"+base64.b64encode(data).decode()


def crop(v):
    h,w = v["ceiling"].shape
    ys = np.where(v["ceiling"].mean(1)>.1)[0]
    bottom = min(h,max(round(w*.43),int(ys[-1]+.075*h))) if len(ys) else h
    scale = min(1,950/w)
    size = round(w*scale),round(bottom*scale)
    img = cv.resize(v["img"][:bottom],size,interpolation=cv.INTER_AREA)
    mask = cv.resize(v["ceiling"][:bottom].astype(np.uint8)*255,size,interpolation=cv.INTER_NEAREST)
    P = np.diag([size[0]/w,size[1]/bottom,1])@v["P"]
    return img,mask,P


def overlay(view,shape):
    img,mask,P = crop(view)
    y,x = np.where(mask)
    H = plane(P,2,shape["projection_z"])
    xy = transform(np.linalg.inv(H),np.column_stack([x,y]))
    z = np.einsum("ij,j->i",xy,H[2,:2])+H[2,2]
    a,b,c,d = shape["wall_box"]
    distance = np.minimum(xy-[a,b],[c,d]-xy).min(1)/min(c-a,d-b)
    valid = (distance>=0)&(z>0)
    rim,gap = shape["rim_fraction"],shape["gap_fraction"]
    color = COLORS[np.digitize(distance,[rim,rim+gap])]
    img[y[valid],x[valid]] = .57*img[y[valid],x[valid]]+.43*color[valid]
    return img


def text(img,x,y,s,scale=.59,color=TEXT):
    cv.putText(img,s,(x,y),cv.FONT_HERSHEY_SIMPLEX,scale,color,1,cv.LINE_AA)


def sheet(out,views,data):
    modes = data["modes"]
    scores = modes["estimated"]["per_view"]
    order = sorted([i for i,s in enumerate(scores) if s["eligible"]>=12],key=lambda i:scores[i]["joint"])
    if not order:
        order = list(range(len(views)))
    indices = [order[-1],order[len(order)//2],order[0]]
    page = np.full((1330,1200,3),BG,np.uint8)
    text(page,28,44,"Ceiling template    /    diagnostic preview",.94)
    for i,label in enumerate(["Perimeter tray","Exposed ceiling","Inner panel"]):
        x = 30+360*i
        cv.rectangle(page,(x,73),(x+24,96),COLORS[i].tolist(),-1)
        text(page,x+38,93,label,.66)
    for j,mode in enumerate(["default","estimated"]):
        x = 22+j*594
        s = modes[mode]["shape"]
        title = ("Fallback" if mode=="default" else "Photo fit")+("   /   selected" if mode==data["preview"] else "   /   comparison")
        text(page,x,146,title,.76)
        text(page,x,178,f'Rim {s["rim_fraction"]:.0%}    Gap {s["gap_fraction"]:.0%}    of shorter room span')
        a,b,c,d = s["wall_box"]
        scale = min(536/max(c-a,d-b),237/min(c-a,d-b))
        width,height = np.rint(np.array([max(c-a,d-b),min(c-a,d-b)])*scale).astype(int)
        x0,y0 = x+(560-width)//2,201+(237-height)//2
        for k,f in enumerate([0,s["rim_fraction"],s["rim_fraction"]+s["gap_fraction"]]):
            t = round(f*height)
            cv.rectangle(page,(x0+t,y0+t),(x0+width-t,y0+height-t),COLORS[k].tolist(),-1)
        for row,i in enumerate(indices):
            y = 468+row*282
            r = modes[mode]["per_view"][i]
            text(page,x,y,f'{r["name"]}    {r["paired"]}/{r["eligible"]} paired samples',.59)
            img = overlay(views[i],s)
            scale = min(560/img.shape[1],238/img.shape[0])
            pic = cv.resize(img,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
            left = x+(560-pic.shape[1])//2
            page[y+11:y+11+len(pic),left:left+pic.shape[1]] = pic
    if not cv.imwrite(str(out/"ceiling_comparison.jpg"),page):
        raise IOError("Cannot save preview")


def render(out,views,data):
    sheet(out,views,data)
    records = []
    for v in views:
        img,mask,P = crop(v)
        records.append(dict(name=v["name"],photo=uri(img,"jpeg"),mask=uri(mask,"png"),
                            inverse={k:np.linalg.inv(plane(P,2,m["shape"]["projection_z"])).ravel().tolist()
                                     for k,m in data["modes"].items()}))
    template = Path(__file__).with_name("try4_ceiling_review.html").read_text()
    payload = json.dumps(dict(report=data,views=records),allow_nan=False).replace("<",r"\u003c")
    (out/"ceiling_review.html").write_text(template.replace("/*PAYLOAD*/",payload))
