"""Assembly studies using synthetic photographs and normalized geometry."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_shelving import boards, consensus, detect, layout, score_layout


class ShelfTests(unittest.TestCase):
    def test_uneven_and_partial(self):
        img = np.full((420,200,3),190,np.uint8)
        img[84:90] = img[244:250] = 20
        img[90:,130:136] = 20
        rows = detect(img)
        fit = layout([img,img],[rows,rows])
        np.testing.assert_allclose([r['at'] for r in fit['horizontal']],[.207,.588],atol=.012)
        self.assertEqual(len(fit['vertical']),1)
        self.assertEqual([r['active'] for r in fit['vertical'][0]['bays']],[False,True,True])
        self.assertEqual(len(boards(fit,2,4.2)['pieces']),8)
        score,control = score_layout(img,fit)
        self.assertGreater(score,control)

    def test_one_camera_cannot_vote_twice(self):
        row = dict(at=.2,width=.02,sign=1,score=.91)
        self.assertFalse(consensus([[row,row],[]],400,200))
        self.assertFalse(consensus([[row],[dict(row,sign=-1)]],400,200))

    def test_empty_and_duplicate_stock(self):
        self.assertEqual(detect(np.zeros((120,170,3),np.uint8)),dict(horizontal=[],vertical=[]))
        with self.assertRaises(ValueError):
            boards(dict(horizontal=[dict(at=.25,width=.04)]*2,vertical=[]),1,3)
