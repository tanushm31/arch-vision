"""Photo-only intake and fresh alignment checks with tiny synthetic inputs."""
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try5_photos import inspect_photos, freeze, transport
from try5_replay import read


class Photos(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root/'test photos'
        self.images.mkdir()
        for name,shape in [('odd.JPEG',(75,55)),('odd.png',(40,80)),('z.jpg',(100,1700))]:
            cv.imwrite(str(self.images/name),np.full(shape,120,np.uint8))

    def test_only_images_and_preserve_order(self):
        (self.images/'review.json').write_text('ignore')
        identity,paths = inspect_photos(self.images)
        self.assertEqual(list(identity['originals'].values()),['odd.JPEG','odd.png','z.jpg'])
        source = self.root/'input'
        freeze(source,identity,paths)
        manifest = read(source/'manifest.json')
        photos,sizes = transport(source,manifest,self.root,self.root)
        self.assertEqual(sizes,[((55,75),(55,75)),((80,40),(80,40)),((1700,100),(1600,94))])
        with zipfile.ZipFile(self.root/'images.zip') as z:
            self.assertEqual(z.namelist(),['images/'+n for n in paths])
            self.assertEqual([z.read(n) for n in z.namelist()],[Path(p).read_bytes() for p in photos])

    def test_changed_photo_and_minimum(self):
        identity,paths = inspect_photos(self.images)
        (self.images/'odd.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):
            freeze(self.root/'input',identity,paths)
        with self.assertRaisesRegex(ValueError,'two working photos'):
            inspect_photos(self.root)

    def test_fresh_alignment_contract_and_pixel_handoff(self):
        from try5_align import ENCODER, REVISION, export_view, validate
        from try5_replay import MODEL, digest, write
        from reconstruct import CONTRACT
        identity,paths = inspect_photos(self.images)
        CONTRACT.validate(identity)
        self.assertNotIn('recording',identity)
        freeze(self.root/'input',identity,paths)
        manifest = read(self.root/'input/manifest.json')
        dest = self.root/'alignment'
        dest.mkdir()
        _,sizes = transport(self.root/'input',manifest,dest,self.root)
        pred = dict(pts3d=np.ones((1,8,12,3)),conf=np.ones((1,8,12)),mask=np.ones((1,8,12,1)),
                    cam_trans=np.zeros((1,3)),cam_quats=np.array([[0,0,0,1]]),intrinsics=np.eye(3)[None])
        pred['mask'][0,0,0] = 0
        pred['conf'][0,0,1] = np.nan
        cameras = [export_view(dest,row,size,pred) for row,size in zip(manifest['images'],sizes,strict=True)]
        self.assertEqual(cameras[0]['valid'],94)
        data = dict(schema_version='try5.alignment.1',model=MODEL,revision=REVISION,encoder_revision=ENCODER,
                    device='cpu',torch='fixture',mapanything='fixture',units='relative',frame='fixture',
                    input_images=list(paths),cameras=cameras,transport_sha256=digest(dest/'images.zip'),seconds=1)
        path = dest/'alignment_metadata.json'
        write(path,data)
        validate(dest,identity['photos'])
        from try5_replay import inspect, stage
        (self.root/'job').mkdir()
        (self.root/'input').rename(self.root/'job/input')
        write(self.root/'camera_calibration.json', {'forbidden': True})
        replay, originals = inspect(self.images,self.root)
        self.assertEqual(replay['photos'],identity['photos'])
        self.assertNotIn('camera_calibration.json',replay['recording'])
        stage(self.root/'replayed',self.root,replay,originals)
        for raw in (self.root/'replayed/output_try3/alignment').glob('*.npz'):
            with np.load(raw) as arrays:
                self.assertEqual(set(arrays.files),{'points','confidence'})
        write(path,dict(data,cameras=cameras[::-1]))
        with self.assertRaisesRegex(ValueError,'order'):
            validate(dest,identity['photos'])
        write(path,data)
        next(dest.glob('*.npz')).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'Changed alignment'):
            validate(dest,identity['photos'])
        pred['cam_quats'][:] = 0
        with self.assertRaisesRegex(ValueError,'calibration'):
            export_view(dest,manifest['images'][0],sizes[0],pred)

    def test_fresh_cli_has_no_replay_dependency(self):
        import reconstruct as pipeline
        from argparse import Namespace
        from unittest.mock import patch
        args = Namespace(run_id='separate',input=self.images,replay=None,geometry_python=sys.executable,
                         stop_after='intake',resume=False)
        with patch.object(pipeline,'RUNS',self.root), patch.object(pipeline,'inspect',side_effect=AssertionError):
            pipeline.run(args)
            out = self.root/'separate/output_try4'
            self.assertTrue((out/'job/input/images').is_dir())
            self.assertFalse((out/'job/recorded').exists())
            self.assertEqual(read(out/'job/manifest.json')['version'],'try5.photos.1')
            args.resume = True
            pipeline.run(args)
            self.assertEqual(read(out/'job/status.json')['reused'],['intake'])
