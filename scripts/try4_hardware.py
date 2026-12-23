"""Compare repeated hardware styles where point maps may be cropped.

These matches concern appearance only. Identical pulls can occur on different
leaves, so they must never become geometric correspondences or instance IDs.
"""
from itertools import combinations

import cv2 as cv
import numpy as np

from try4_pixels import sha


def handle_pairs(items):
    handles = []
    for i,item in enumerate(items):
        if item["category"]!="door handle":
            continue
        x,y,u,v = item["box"]
        if v-y>=2.5*(u-x)>0:
            handles.append((i,np.array([(u+x)/2,(v+y)/2]),v-y))
    for left,right in combinations(sorted(handles,key=lambda p:p[1][0]),2):
        delta = right[1]-left[1]
        size = max(left[2],right[2])
        if (delta[0]>size and abs(delta[1])<.45*size
                and min(left[2],right[2])>.6*size):
            yield left,right


def describe(gray,center,height,width):
    x,y = center
    a,b = max(0,int(x-width/2-.2*height)),max(0,int(y-.7*height))
    patch = gray[b:int(y+.7*height),a:int(x+width/2+.2*height)]
    keys,desc = cv.SIFT_create(contrastThreshold=.012,edgeThreshold=15).detectAndCompute(patch,None)
    xy = (np.array([p.pt for p in keys]).reshape(-1,2)+[a,b]-center)/height
    return xy,desc


def consistent(a,b):
    x,f = a
    y,g = b
    if min(len(x),len(y))<2:
        return False
    def matches(u,v):
        return {(p.queryIdx,p.trainIdx) for p,q in cv.BFMatcher().knnMatch(u,v,k=2)
                if p.distance<.75*q.distance}
    reverse = matches(g,f)
    pairs = [(i,j) for i,j in matches(f,g) if (j,i) in reverse
             and np.linalg.norm(x[i]-y[j])<.2 and abs(x[i,0])<.2 and abs(y[j,0])<.2]
    return any(min(abs(x[i,1]-x[k,1]),abs(y[j,1]-y[l,1]))>.25
               for (i,j),(k,l) in combinations(pairs,2))


def contains(item,handle):
    _,(x,y),h = handle
    a,b,c,d = item["box"]
    return (a-.1*h<=x<=c+.1*h and b<y<d and .12<h/(d-b)<.55)


def review_hardware(room,views,results):
    arrangements = []
    for v in views:
        if not v["cam"]["connected"]:
            continue
        pairs = list(handle_pairs(v["items"]))
        if not pairs:
            continue
        meta = v["meta"]
        path = room/"input/images"/meta["name"]
        if sha(path)!=meta["source_hash"]:
            raise ValueError("Original photo changed")
        gray = cv.imread(str(path),0)
        if list(gray.shape[::-1])!=meta["source_wh"]:
            raise ValueError("Original orientation mismatch")
        scale = np.array(meta["source_wh"])/meta["transport_wh"]
        descriptors = {}
        for pair in pairs:
            for i,center,h in pair:
                if i not in descriptors:
                    box = v["items"][i]["box"]
                    descriptors[i] = describe(gray,center*scale,h*scale[1],(box[2]-box[0])*scale[0])
            arrangements.append((v,pair,[descriptors[p[0]] for p in pair]))
    for (a,p,f),(b,q,g) in combinations(arrangements,2):
        if a is b or not all(consistent(x,y) for x,y in zip(f,g)):
            continue
        for source,pulls,target,other in [(a,p,b,q),(b,q,a,p)]:
            # Require local storage proposals at both ends. Repeated door
            # handles alone cannot distinguish a wardrobe from double doors.
            if not all(any("storage" in region["scores"] and contains(view["items"][i],handle)
                           for i,region in view["regions"].items())
                       for view,handles in [(source,pulls),(target,other)] for handle in handles):
                continue
            for i,row in results[source["cam"]["name"]].items():
                if "door" not in row["scores"] or not any(contains(source["items"][i],h) for h in pulls):
                    continue
                row["hardware"].setdefault(target["cam"]["name"],
                    dict(local=[h[0]+1 for h in pulls],remote=[h[0]+1 for h in other]))
