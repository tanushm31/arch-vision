"""Synthetic replay bundle, independent of development room files and GPU weights."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try5_replay import ARCHIVE, MODEL, digest, inspect, stage, write


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = self.root/'photos'
        self.images.mkdir()
        self.record = self.root/'raw'
        align = self.record/'alignment'
        align.mkdir(parents=True)
        rows,cameras = [],[]
        with zipfile.ZipFile(self.record/ARCHIVE,'w') as z:
            for name in ('second.png','first.png','other.jpg'):
                p = self.images/name
                p.write_bytes(name.encode())
                rows.append(dict(filename=name,working_sha256=digest(p)))
                cameras.append(dict(filename=name,cam_trans=[0,0,1],cam_quats=[1,0,0,0],other='unused'))
                z.writestr('images/'+name,p.read_bytes())
                z.writestr('structural_masks/'+name,b'forbidden')
                np.savez(align/(p.stem+'_alignment.npz'),points=np.ones((2,3,3)),
                         confidence=np.ones((2,3)),structural_mask=np.zeros((2,3)))
        self.meta = align/'alignment_metadata.json'
        write(self.meta,dict(model=MODEL,schema_version='0.1',cameras=cameras,
                             input_images=[r['filename'] for r in rows],image_count=len(rows)))
        write(self.record/'frozen_manifest.json',dict(images=rows,image_count=len(rows),
              freeze=dict(frozen_image_sha256={r['filename']:r['working_sha256'] for r in rows})))
        write(self.record/'room_feedback.json',{'review':'forbidden'})

    def test_renamed_images_and_no_old_predictions(self):
        expected,_ = inspect(self.images,self.record)
        (self.images/'other.jpg').rename(self.images/'new.jpeg')
        identity,paths = inspect(self.images,self.record)
        self.assertEqual(identity,expected)
        dest = self.root/'new'
        stage(dest,self.record,identity,paths)
        legacy = dest/'output_try3'
        with zipfile.ZipFile(legacy/ARCHIVE) as z:
            self.assertEqual(z.namelist(),['images/'+n for n in paths])
        self.assertFalse((legacy/'room_feedback.json').exists())
        for f in (legacy/'alignment').glob('*.npz'):
            with np.load(f) as m:
                self.assertEqual(set(m.files),{'points','confidence'})
        meta = json.loads((legacy/'alignment/alignment_metadata.json').read_text())
        self.assertEqual(list(paths),meta['input_images'])
        self.assertNotIn('other',meta['cameras'][0])

    def test_extra_and_replaced_images(self):
        path = self.images/'extra.jpg'
        path.write_bytes(b'other.jpg')
        with self.assertRaisesRegex(ValueError,'Extra photos'):
            inspect(self.images,self.record)
        (self.images/'first.png').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'exact match'):
            inspect(self.images,self.record)

    def test_settings_camera_and_order(self):
        saved = json.loads(self.meta.read_text())
        for change in [dict(model='different'),dict(input_images=saved['input_images'][::-1]),
                       dict(cameras=[dict(c,cam_quats=[0]*4) for c in saved['cameras']])]:
            write(self.meta,dict(saved,**change))
            with self.assertRaises(ValueError):
                inspect(self.images,self.record)

    def test_raw_change_during_staging(self):
        identity,paths = inspect(self.images,self.record)
        self.meta.write_text(self.meta.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'changed during'):
            stage(self.root/'new',self.record,identity,paths)
