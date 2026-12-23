"""Check vertical repetition in exposed wall strips bordering a panel."""
import cv2 as cv
import numpy as np


def period(strip,mask):
    """First strong repeating lag after high-pass filtering, allowing for harmonics."""
    h,w = strip.shape
    selected = mask.all(axis=1)
    if selected.sum()<max(8,.65*h) or w<32:
        return None
    data = strip[selected].astype(float)
    data -= cv.GaussianBlur(data,(0,1),w/24)
    if np.std(data)<3:
        return None
    power = np.abs(np.fft.rfft(data,2*w,axis=1))**2
    corr = np.fft.irfft(power.mean(axis=0),2*w)[:w//4]
    corr /= corr[0]
    peaks = np.flatnonzero((corr[1:-1]>corr[:-2])&(corr[1:-1]>corr[2:]))+1
    peaks = peaks[(peaks>=4)&(corr[peaks]>.40)]
    if not len(peaks):
        return None
    lag = peaks[corr[peaks]>=.85*corr[peaks].max()][0]
    return float(lag),float(corr[lag])


def margins(image,valid,wall,rect):
    """Scan for contiguous texture outside each edge. Never extend behind a crop."""
    h,w = image.shape[:2]
    gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    sx,sy = w/(wall[2]-wall[0]),h/(wall[3]-wall[1])
    x,z,u,t = rect
    panel = (u-x)*sx
    length = max(32,round(.085*panel))
    stride = max(4,length//5)
    step = max(16,round(.065*(t-z)*sy))
    result = []
    for side,edge in [(-1,x),(1,u)]:
        patches = []
        for dx in range(0,round(.6*panel),stride):
            center = round((edge-wall[0])*sx)+side*(length//2+dx)
            a,b = center-length//2,center+length//2
            if a<0 or b>w:
                break
            frequencies = []
            for y in range(0,h-step+1,step):
                evidence = period(gray[y:y+step,a:b],valid[y:y+step,a:b])
                if evidence:
                    frequencies.append((y,evidence[0]))
            if len(frequencies)>=max(3,.25*(t-z)*sy/step):
                patches.append((center,frequencies))
            elif patches or dx>=length:
                break
        if not patches:
            result.append(None)
            continue
        rows = np.array([item for _,patch in patches for item in patch])
        pitch = np.median(rows[:,1])
        matching = rows[abs(rows[:,1]-pitch)<=.2*pitch]
        if len(matching)<.55*len(rows):
            result.append(None)
            continue
        end = patches[-1][0]+side*length/2
        result.append(dict(edge=float(wall[0]+end/sx),pitch=float(pitch/sx),
                           top=float(wall[3]-matching[:,0].min()/sy),
                           bottom=float(wall[3]-(matching[:,0].max()+step)/sy),
                           patches=len(patches)))
    # The flank can end early behind furniture. Look for the same spacing in
    # independent exposed windows under the backing, stopping at a break.
    pitches = [r['pitch']*sx for r in result if r]
    if pitches:
        pitch = np.median(pitches)
        band = max(8,step//2)
        left = max(0,round((x-wall[0])*sx))
        right = min(w,round((u-wall[0])*sx))
        for y in range(max(0,round((wall[3]-z)*sy)),h-band+1,band):
            matches = 0
            for a in range(left,right-length+1,length):
                patch = np.s_[y:y+band,a:a+length]
                found = period(gray[patch],valid[patch])
                if found and abs(found[0]-pitch)<.2*pitch:
                    matches += 1
            if matches<2:
                break
            for r in result:
                if r:
                    r['bottom'] = min(r['bottom'],float(wall[3]-(y+band)/sy))
    return result


def estimate(observations,rect):
    """Only show a schematic when both flanks have repeated support at similar pitches."""
    sides = []
    for i in (0,1):
        rows = [pair[i] for pair in observations if pair[i]]
        if len(rows)<2:
            return None
        sides.append({k:float(np.median([r[k] for r in rows])) for k in ('edge','pitch','top','bottom')})
    a,b = sides
    top,bottom = min(a['top'],b['top']),max(a['bottom'],b['bottom'])
    if (max(a['pitch'],b['pitch'])>1.2*min(a['pitch'],b['pitch'])
            or not (a['edge']<rect[0]<rect[2]<b['edge'] and bottom<rect[1]<rect[3]<top)):
        return None
    return dict(rect=[a['edge'],bottom,b['edge'],top],pitch=(a['pitch']+b['pitch'])/2,
                source='visible_rhythm_only')


def evaluate(views,rect,height):
    from try4_fuse import close_views
    pool = [v for v in views if 'margins' in v]
    obs = [v['margins'] for v in pool]
    tests = []
    for i,v in enumerate(pool):
        train = [j for j,u in enumerate(pool) if not close_views(v,u,height)]
        fit = estimate([obs[j] for j in train],rect)
        errors = []
        for side,r in enumerate(obs[i]):
            if fit and r:
                errors.append(dict(side=side,pitch_error=abs(fit['pitch']/r['pitch']-1),
                                   extent_error=abs(fit['rect'][side*2]-r['edge'])/(rect[2]-rect[0])))
        tests.append(dict(name=v['name'],train=[pool[j]['name'] for j in train],
                          observation=obs[i],prediction=fit,errors=errors))
    return dict(layout=estimate(obs,rect),tests=tests)
