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


from try4_architecture import check
from try4_tray_fit import BORDERS, RADII, corner_scores, template, turn, study
import cv2 as cv


class TrayTests(unittest.TestCase):
    def test_equal_endpoints(self):
        for i in range(4):
            square = turn([0,0,6,4],i,0.)
            rounded = turn([0,0,6,4],i,.1)
            np.testing.assert_allclose(square[[0,-1]],rounded[[0,-1]])
            self.assertGreater(np.linalg.norm(square[40]-rounded[40]),.1)

    def test_turn_discrimination_and_occlusion(self):
        mask = np.ones((700,700),bool)
        P = np.array([[100.,0,0,50],[0,100.,0,50],[0,0,0,1.]])
        v = dict(ceiling=mask,occluded=~mask,floor=~mask,P=P)
        shape = template([0,0,6,6],0,4,(.1,.09,.05))
        for key in BORDERS:
            for r in (0.,.10):
                img = np.ones(mask.shape,np.uint8)
                for i in range(4):
                    pts = np.rint(100*turn(shape[key],i,r)+50).astype('i')
                    cv.polylines(img,[pts],False,0,1)
                v['distance'] = cv.distanceTransform(img,cv.DIST_L2,5)
                rows = corner_scores(v,shape,key)
                self.assertEqual(len(rows),4)
                for row in rows:
                    self.assertGreater(row['scores'][RADII.index(r)],row['scores'][RADII.index(.10-r)])
        self.assertEqual(corner_scores(dict(v,occluded=mask),shape,key),[])

    def test_no_evidence_contract(self):
        model = dict(bounds=[0,0,8,5],floor=0,top=3,ceiling_study=dict(conflicts=[]))
        mask = np.zeros((80,80),bool)
        view = dict(ceiling=mask,floor=mask,P=np.array([[10.,0,0,1],[0,10.,0,1],[0,0,0,1.]]),
                    lines=np.empty((0,2,2)),C=np.zeros(3),name='synthetic')
        tray = study(model,[view])
        self.assertEqual(tray['profile_source'],'default')
        self.assertIsNone(tray['held_out'])
        data = dict(schema_version='try4.architecture.1',decision='review_only',baseline='revise',
                    units='relative',sources={'camera_alignment.json':'a'*64,'construction.json':'b'*64},
                    skipped=[],excluded=[],shelving=[],ceiling=tray)
        check(data)
        tray['default']['band_inner'][0] = -1
        with self.assertRaises(ValueError):
            check(data)
