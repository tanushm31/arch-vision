"""Readable per-view contact sheets for development QA. No geometry or acceptance."""
from pathlib import Path
import argparse

import cv2 as cv
import numpy as np

from try4_pixels import read, sha, save
from try4_review import load_layer, topics
from try4_segment import photos


def choose(rows):
    # Intentionally different diagnostic questions, no selection for fitting.
    windows = [i for i,r in enumerate(rows) if "window" in r["category"].split()]
    doors = [i for i,r in enumerate(rows) if "Doors" in topics(r["category"]) and "handle" not in r["category"]]
    panels = [i for i,r in enumerate(rows) if "tv wall panel" in r["category"]]
    ceilings = [i for i,r in enumerate(rows) if r["category"]=="false ceiling"]
    def best(ids):
        return sorted(ids,key=lambda i:-rows[i]["score"])[:1]
    def width(i):
        return rows[i]["box"][2]-rows[i]["box"][0]
    separate = []
    for i in sorted(doors,key=lambda i:-rows[i]["score"]):
        box = rows[i]["box"]
        if all(min(box[2],rows[j]["box"][2])-max(box[0],rows[j]["box"][0]) < .4*min(width(i),width(j))
               for j in separate):
            separate.append(i)
    return [sorted(windows,key=width,reverse=True)[:1],separate,best(panels),best(ceilings)]


def comparison(dest,requests):
    """Explicit QA examples supplied after inference, never read by reconstruction."""
    columns = {"window":0,"doors":1,"panel":2,"ceiling":3}
    page = np.full((((len(requests)+1)//2)*660,1120,3),(29,23,18),np.uint8)
    for index,spec in enumerate(requests):
        name,kind = spec.split("/")
        if Path(name).name!=name or kind not in columns:
            raise ValueError("Expected a photo filename followed by /window, /doors, /panel or /ceiling")
        img = cv.imread(str(dest/name))
        w,h = (img.shape[1]-36)//2,(img.shape[0]-72)//2
        i = columns[kind]
        x,y = 12+(i%2)*(w+12),72+(i//2)*h
        crop = img[y:y+h,x:x+w]
        scale = min(536/w,603/h)
        tile = cv.resize(crop,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        x,y = index%2*560+12,index//2*660
        cv.putText(page,name,(x,y+31),0,.72,(168,218,254),2,cv.LINE_AA)
        page[y+44:y+44+tile.shape[0],x:x+tile.shape[1]] = tile
    if not cv.imwrite(str(dest/"comparison.jpg"),page):
        raise IOError("Comparison failed")


def run(room,requests):
    out = room/"output_try4"
    dest = out/"checks"
    dest.mkdir(exist_ok=True)
    data = read(out/"segmentation_evidence.json")
    if data["artifacts"]["mask"]!=sha(out/"mask.json"):
        raise ValueError("Stale segmentation")
    evidence = {r["name"]:r for r in read(out/"mask.json")["images"]}
    colors = [(235,186,34),(70,171,255),(209,102,254),(113,228,130)]
    diagnostics = []
    for row,rgb in photos(room):
        name = row["name"]
        rows = evidence[name]["instances"]
        picks = choose(rows)
        labels = ["Widest window box","Separate door boxes","TV panel","Ceiling detail"]
        width = 590 if rgb.shape[0]>rgb.shape[1] else 750
        size = width,round(rgb.shape[0]*width/rgb.shape[1])
        h = size[1]+58
        sheet = np.full((2*h+72,2*width+36,3),(29,23,18),np.uint8)
        cv.putText(sheet,name+"   /   Candidate masks only",(12,30),0,.77,(245,245,245),2,cv.LINE_AA)
        cv.putText(sheet,"Box width for windows, horizontal separation for doors, highest score for panel and ceiling. No geometry accepted.",
                   (12,55),0,.5,(205,203,197),1,cv.LINE_AA)
        for j,ids in enumerate(picks):
            x,y=12+(j%2)*(width+12),72+(j//2)*h
            photo=cv.resize(rgb[:,:,::-1],size,interpolation=cv.INTER_AREA)
            text = labels[j]+"   "+("  ".join("#"+str(i+1) for i in ids) or "No proposal")
            cv.putText(sheet,text,(x,y+30),0,.67,(248,245,245),1,cv.LINE_AA)
            for k,i in enumerate(ids):
                color = colors[(j+k)%len(colors)]
                mask = load_layer(out,rows[i]["mask"],rgb.shape[:2])
                mask = cv.resize(mask,size,interpolation=cv.INTER_NEAREST_EXACT)
                photo[mask>0] = .69*photo[mask>0]+.31*np.array(color)
                contours = cv.findContours(mask,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
                cv.drawContours(photo,contours,-1,color,2,cv.LINE_AA)
            sheet[y+42:y+42+size[1],x:x+width] = photo
        if not cv.imwrite(str(dest/name),sheet):
            raise IOError(name)
        diagnostics.append(dict(name=name,proposal_numbers={k:[i+1 for i in v] for k,v in zip(labels,picks)}))
    save(dest/"index.json",dict(images=diagnostics,purpose="development comparison only"))
    if requests:
        comparison(dest,requests)
    print("Sheets",len(diagnostics))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("room",type=Path)
    parser.add_argument("--compare",nargs="+")
    args = parser.parse_args()
    run(args.room,args.compare)
