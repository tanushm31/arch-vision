"""Phase A input adapter for a recorded MapAnything alignment, with no fitted data."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from try4_pixels import read, validity

MODEL = 'facebook/map-anything-apache'
ARCHIVE = 'try3_alignment_input_compact.zip'
EXTENSIONS = {'.jpg','.jpeg','.png','.webp','.heic','.heif'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def inspect(images,recording):
    metadata = read(recording/'alignment/alignment_metadata.json')
    if metadata['schema_version']=='try5.alignment.1':
        # A completed photo job can supply just its raw alignment. Never load
        # its recovered cameras, segmentation, decisions or geometry.
        from try5_align import validate
        manifest_file = 'job/input/manifest.json'
        archive_file = 'alignment/images.zip'
        manifest = read(recording/manifest_file)
        frozen = {r['filename']:r['working_sha256'] for r in manifest['images']}
        names = list(frozen)
        if len(names)!=len(manifest['images']) or len(names)!=manifest['image_count'] or len(names)<3:
            raise ValueError('Inconsistent working photo manifest')
        if any(Path(n).name!=n for n in names):
            raise ValueError('Unsafe filename')
        validate(recording/'alignment',frozen)
    else:
        manifest_file,archive_file = 'frozen_manifest.json',ARCHIVE
        manifest = read(recording/manifest_file)
        if metadata['model']!=MODEL or metadata['schema_version']!='0.1':
            raise ValueError('Unsupported alignment model or version')
        names = [r['filename'] for r in manifest['images']]
        if (len(names)<2 or len(names)!=manifest['image_count'] or len(names)!=metadata['image_count']
                or names!=metadata['input_images'] or names!=[c['filename'] for c in metadata['cameras']]):
            raise ValueError('Inconsistent image order or count in recorded alignment')
        frozen = {r['filename']:r['working_sha256'] for r in manifest['images']}
        if frozen!=manifest['freeze']['frozen_image_sha256']:
            raise ValueError('Inconsistent frozen image hashes')
    if (len(set(Path(n).stem.casefold() for n in names))!=len(names)
            or any(Path(n).name!=n or Path(n).suffix.lower() not in EXTENSIONS for n in names)):
        raise ValueError('Unsafe filename or duplicated image stem')
    # Match by content so a renamed folder or different enumeration order is harmless.
    by_hash = {}
    for path in sorted(images.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            by_hash.setdefault(digest(path),[]).append(path)
    paths = {}
    for name in names:
        matches = by_hash.get(frozen[name])
        if not matches:
            raise ValueError(f'No exact match for {name}. A new photo set requires fresh alignment.')
        paths[name] = matches.pop()
    if any(by_hash.values()):
        raise ValueError('Extra photos are not covered by this recorded alignment')
    raw = [manifest_file,archive_file,'alignment/alignment_metadata.json']
    raw += ['alignment/'+Path(n).stem+'_alignment.npz' for n in names]
    for pose in metadata['cameras']:
        for k,size in [('cam_trans',3),('cam_quats',4)]:
            v = np.asarray(pose[k],float)
            if v.shape!=(size,) or not np.isfinite(v).all() or (size==4 and not np.linalg.norm(v)>0):
                raise ValueError('Invalid camera '+k)
    return dict(version='try5.replay.1',model=MODEL,photos=frozen,
                recording={k:digest(recording/k) for k in raw}),paths


def stage(dest,recording,identity,paths):
    """Create the legacy reader layout using only the allowed input channels."""
    photos = dest/'input/images'
    legacy = dest/'output_try3'
    align = legacy/'alignment'
    for folder in (photos,align):
        folder.mkdir(parents=True,exist_ok=True)
    rows = [dict(filename=n,working_sha256=h) for n,h in identity['photos'].items()]
    manifest = dict(images=rows,image_count=len(rows))
    write(dest/'input/manifest.json',manifest)
    write(legacy/'frozen_manifest.json',manifest)
    raw = read(recording/'alignment/alignment_metadata.json')
    cameras = [{k:c[k] for k in ('filename','cam_trans','cam_quats')} for c in raw['cameras']]
    write(align/'alignment_metadata.json',dict(input_images=list(paths),cameras=cameras,model=MODEL))
    archive = ARCHIVE if ARCHIVE in identity['recording'] else 'alignment/images.zip'
    with zipfile.ZipFile(recording/archive) as original, zipfile.ZipFile(legacy/ARCHIVE,'w') as clean:
        for name,source in paths.items():
            shutil.copyfile(source,photos/name)
            if digest(photos/name)!=identity['photos'][name]:
                raise ValueError('Photo changed during intake')
            key = 'images/'+name
            if original.namelist().count(key)!=1:
                raise ValueError('Expected exactly one transport image for '+name)
            clean.writestr(zipfile.ZipInfo(key),original.read(key))
            file = Path(name).stem+'_alignment.npz'
            with np.load(recording/'alignment'/file,allow_pickle=False) as arrays:
                points,confidence = arrays['points'],arrays['confidence']
                if confidence.ndim!=2 or not validity(points,confidence).any():
                    raise ValueError('Unusable alignment for '+name)
                np.savez_compressed(align/file,points=points,confidence=confidence)
    if any(digest(recording/k)!=h for k,h in identity['recording'].items()):
        raise ValueError('Alignment changed during intake')
