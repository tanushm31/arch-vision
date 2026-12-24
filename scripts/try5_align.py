"""MapAnything image-only worker. No prior poses, masks or geometry."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

from try4_pixels import crop_transform, read, validity
from try4_weights import ROOT
from try5_photos import transport
from try5_replay import MODEL, digest, write

REVISION = '00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a'
ENCODER = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
HASHES = {
    'config.json':'65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5',
    'model.safetensors':'fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201',
}


def load_model(device):
    import torch
    from safetensors import safe_open
    from mapanything.models import MapAnything

    folder = ROOT/REVISION
    for name,expected in HASHES.items():
        if digest(folder/name)!=expected:
            raise ValueError('Incorrect MapAnything checkpoint file '+name)
    config = read(folder/'config.json')
    config['encoder_config']['torch_hub_pretrained'] = False
    # UniCeption otherwise asks Torch Hub to fetch the latest DINO code.
    hub_load = torch.hub.load
    def local(repo,name,**kwargs):
        if repo!='facebookresearch/dinov2' or kwargs.get('pretrained'):
            raise ValueError('Unexpected encoder request')
        return hub_load(str(ROOT/('dinov2-'+ENCODER)),name,source='local',pretrained=False)

    # Allocate only the actual checkpoint. Its metadata identifies shared layers.
    with patch.object(torch.hub,'load',local), torch.device('meta'):
        model = MapAnything(**config)
    with safe_open(folder/'model.safetensors',framework='pt',device='cpu') as file:
        weights = {k:file.get_tensor(k) for k in file.keys()}
        weights.update({k:weights[v] for k,v in (file.metadata() or {}).items() if v in weights})
        model.load_state_dict(weights,strict=True,assign=True)
    return model.eval().to(device)


def export_view(dest,row,size,pred):
    def array(key):
        value = pred[key]
        if hasattr(value,'detach'):
            value = value.detach().float().cpu().numpy()
        return np.asarray(value,dtype=np.float32).squeeze(axis=0)

    points,confidence = array('pts3d'),array('conf')
    if confidence.ndim==3 and confidence.shape[-1]==1:
        confidence = confidence[...,0]
    valid = validity(points,confidence)
    mask = array('mask')
    if mask.shape!=(*valid.shape,1):
        raise ValueError('Unexpected model validity mask')
    valid &= mask[...,0]>0
    if not valid.any():
        raise ValueError('No usable depth for '+row['filename'])
    points[~valid] = 0
    h,w = valid.shape
    transform,_,_ = crop_transform(*size,(w,h))
    camera = dict(filename=row['filename'],source_sha256=row['working_sha256'],
                  source_wh=size[0],transport_wh=size[1],map_wh=(w,h),
                  original_to_map=transform.tolist(),valid=int(valid.sum()))
    for field,shape in [('cam_trans',(3,)),('cam_quats',(4,)),('intrinsics',(3,3))]:
        value = array(field)
        if value.shape!=shape or not np.isfinite(value).all():
            raise ValueError('Invalid '+field)
        camera[field] = value.tolist()
    if min(camera['intrinsics'][i][i] for i in range(2))<=0 or not np.isclose(
            np.linalg.norm(camera['cam_quats']),1,atol=.01):
        raise ValueError('Invalid calibration')
    path = dest/(Path(row['filename']).stem+'_alignment.npz')
    np.savez_compressed(path,points=points,confidence=confidence,valid=valid)
    camera['array_sha256'] = digest(path)
    return camera


def validate(dest,photos):
    from jsonschema import validate as check

    data = read(dest/'alignment_metadata.json')
    check(data,read(ROOT.parent/'src/schemas/try5_alignment.schema.json'))
    if data['revision']!=REVISION or data['encoder_revision']!=ENCODER:
        raise ValueError('Alignment version mismatch')
    if data['input_images']!=list(photos) or [c['filename'] for c in data['cameras']]!=list(photos):
        raise ValueError('Alignment order mismatch')
    if digest(dest/'images.zip')!=data['transport_sha256']:
        raise ValueError('Changed transport images')
    for cam in data['cameras']:
        name = cam['filename']
        path = dest/(Path(name).stem+'_alignment.npz')
        if photos[name]!=cam['source_sha256'] or digest(path)!=cam['array_sha256']:
            raise ValueError('Changed alignment input or map '+name)
        with np.load(path,allow_pickle=False) as arrays:
            valid = validity(arrays['points'],arrays['confidence'])
            if (list(valid.shape[::-1])!=cam['map_wh'] or valid.sum()!=cam['valid']
                    or not np.array_equal(valid,arrays['valid'])):
                raise ValueError('Invalid depth mask '+name)
        transform,_,_ = crop_transform(cam['source_wh'],cam['transport_wh'],cam['map_wh'])
        if not np.allclose(transform,cam['original_to_map']):
            raise ValueError('Invalid crop '+name)


def run(room,device):
    sys.path.insert(0,str(ROOT/'align-runtime'))
    import torch
    from mapanything.utils.image import load_images

    start = time.monotonic()
    source = room/'input'
    manifest = read(source/'manifest.json')
    dest = room/'output_try4/alignment'
    dest.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        paths,sizes = transport(source,manifest,dest,Path(tmp))
        views = load_images(paths,resolution_set=518,norm_type='dinov2',patch_size=14)
    if len(views)!=len(paths):
        raise ValueError('Model skipped one or more images')
    print('Loading',MODEL,device,len(paths),'photos')
    model = load_model(device)
    print('Running joint inference',round(time.monotonic()-start,2))
    with torch.inference_mode():
        predictions = model.infer(views,memory_efficient_inference=True,minibatch_size=1,
            use_amp=device=='cuda',amp_dtype='bf16' if device=='cuda' and torch.cuda.is_bf16_supported() else 'fp16',
            apply_mask=True,mask_edges=True,apply_confidence_mask=False)
    print('Exporting',round(time.monotonic()-start,2))
    cameras = [export_view(dest,r,size,p) for r,size,p in
               zip(manifest['images'],sizes,predictions,strict=True)]
    data = dict(schema_version='try5.alignment.1',model=MODEL,revision=REVISION,encoder_revision=ENCODER,
                device=device,torch=torch.__version__,mapanything=version('mapanything'),
                units='relative',frame='camera to world, quaternion xyzw, intrinsics in map pixels',
                input_images=[c['filename'] for c in cameras],cameras=cameras,
                transport_sha256=digest(dest/'images.zip'),seconds=round(time.monotonic()-start,3))
    write(dest/'alignment_metadata.json',data)
    print(len(cameras),'cameras,',sum(c['valid'] for c in cameras),'valid pixels in',data['seconds'],'s')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('room',type=Path)
    parser.add_argument('--device',default='cpu',choices=('cpu','mps','cuda'))
    args = parser.parse_args()
    run(args.room,args.device)
