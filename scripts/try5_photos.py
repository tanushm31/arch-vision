"""Freeze working photos for new alignment without consulting a recording."""
from pathlib import Path
import shutil
import zipfile

import cv2 as cv

from try5_replay import MODEL, digest, write


def inspect_photos(folder):
    paths = {}
    for source in sorted(folder.iterdir()):
        if not source.is_file() or source.name.startswith('.'):
            continue
        ext = source.suffix.lower()
        if ext in ('.heic','.heif'):
            raise ValueError('Convert HEIC/HEIF to working JPEGs with scripts/prepare_room.py')
        if ext in ('.jpg','.jpeg','.png','.webp'):
            # Internal names prevent collisions between equal stems and keep
            # original filenames out of the model and generated review pages.
            paths[f'image_{len(paths)+1:06d}{ext}'] = source
    if len(paths)<2:
        raise ValueError('At least two working photos are required')
    return dict(version='try5.photos.1',model=MODEL,
                photos={n:digest(p) for n,p in paths.items()},
                originals={n:p.name for n,p in paths.items()}),paths


def freeze(folder,identity,paths):
    images = folder/'images'
    images.mkdir(parents=True)
    rows = []
    for name,path in paths.items():
        dest = images/name
        shutil.copyfile(path,dest)
        if digest(dest)!=identity['photos'][name]:
            raise ValueError('Photo changed during intake')
        rows.append(dict(filename=name,working_sha256=identity['photos'][name]))
    write(folder/'manifest.json',dict(images=rows,image_count=len(rows)))


def transport(source,manifest,dest,work):
    """Encode each transport image once for both inference and camera checks."""
    paths,sizes = [],[]
    with zipfile.ZipFile(dest/'images.zip','w') as archive:
        for row in manifest['images']:
            name = row['filename']
            path = source/'images'/name
            if digest(path)!=row['working_sha256']:
                raise ValueError('Working photo no longer matches manifest')
            image = cv.imread(str(path))
            if image is None:
                raise ValueError('Cannot decode '+name)
            h,w = image.shape[:2]
            scale = min(1.,1600/max(h,w))
            if scale<1:
                image = cv.resize(image,(round(w*scale),round(h*scale)),interpolation=cv.INTER_AREA)
            ok,buf = cv.imencode('.jpg',image,[cv.IMWRITE_JPEG_QUALITY,86])
            if not ok:
                raise ValueError('Cannot encode '+name)
            raw = buf.tobytes()
            archive.writestr(zipfile.ZipInfo('images/'+name),raw)
            temp = work/(Path(name).stem+'.jpg')
            temp.write_bytes(raw)
            paths.append(str(temp))
            sizes.append(((w,h),image.shape[1::-1]))
    return paths,sizes
