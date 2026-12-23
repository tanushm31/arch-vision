"""Test a provisional wall against the first measured surface along each camera ray."""
import numpy as np

STATES = ["unseen","nearer","surface","single","repeated","beyond","conflict","weak_beyond"]


def trace(view,wall,floor,top,tol,shape):
    """Project valid rays into a wall elevation. Each camera gets one vote per cell."""
    ny,nx = shape
    k,sign = wall["axis"],wall["side"]
    center = view["C"]
    p,axes = view["rays"]
    limit = sign*(wall["offset"]-center[k])
    if limit<=0:
        return np.zeros(shape,np.uint8)
    delta = p-center
    forward = sign*delta[:,k]
    usable = forward>.25*np.linalg.norm(delta,axis=1)
    scale = limit/forward[usable]
    tangential = center[1-k]+scale*delta[usable,1-k]
    z = center[2]+scale*delta[usable,2]
    u = (tangential-wall["a"][1-k])/wall["span"]
    v = (top-z)/(top-floor)
    valid = (u>=0)&(u<1)&(v>=0)&(v<1)
    cell = np.floor(v[valid]*ny).astype(int)*nx+np.floor(u[valid]*nx).astype(int)
    distance = forward[usable][valid]-limit
    # Depth coincidence on a cabinet, opening or clutter is not a wall vote.
    is_wall = axes[usable][valid]==k
    label = np.select([distance < -tol,distance > tol,is_wall],[1,5,3],default=2)
    counts = np.bincount(cell*6+label,minlength=nx*ny*6).reshape(ny,nx,6)
    vote = counts.argmax(2)
    vote[(counts.max(2)<3)|(counts.max(2)<=counts.sum(2)/2)] = 0
    return vote.astype(np.uint8)


def combine(votes):
    counts = [(votes==i).sum(0) for i in range(6)]
    depth,through = counts[3],counts[5]
    # A nearer furniture observation in one view need not conflict with a
    # visible wall in another. A deeper ray across a wall proposal does.
    return np.select([(depth>0)&(through>0),through>=2,depth>=2,depth==1,
                      through==1,counts[2]>0,counts[1]>0],[6,5,4,3,7,2,1],default=0).astype(np.uint8)


def inspect(views,walls,floor,top,step):
    for wall in walls:
        shape = (42,max(1,round(42*wall["span"]/(top-floor))))
        traces = np.stack([trace(v,wall,floor,top,.75*step,shape) for v in views])
        state = combine(traces)
        for alt in wall["alternatives"]:
            # Compare the same longitudinal interval at both proposed positions.
            # A shift can turn a conflict into foreground without confirming a wall.
            a = wall["a"][1-wall["axis"]]
            x = a+(np.arange(shape[1])+.5)*wall["span"]/shape[1]
            region = (x>=alt["start"]) & (x<alt["end"])
            changed = dict(wall,offset=alt["offset"])
            other = combine(np.stack([trace(v,changed,floor,top,.75*step,shape) for v in views]))
            alt["evidence"] = {key:{s:int((array[:,region]==i).sum()) for i,s in enumerate(STATES)}
                               for key,array in [("main",state),("alternate",other)]}
        wall["visibility"] = dict(
            tolerance=.75*step,codes=STATES,grid=state.tolist(),
            counts={s:int((state==i).sum()) for i,s in enumerate(STATES)},
            per_view=[dict(name=v["name"],nearer=int((g==1).sum()),other=int((g==2).sum()),
                           wall=int((g==3).sum()),beyond=int((g==5).sum()))
                      for v,g in zip(views,traces)])
