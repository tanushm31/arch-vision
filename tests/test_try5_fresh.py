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
