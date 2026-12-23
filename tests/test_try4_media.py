"""Synthetic checks for shared media-wall surface detail."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_media import complete_grid, consensus, detect, fit, groups, score


def fixture():
    img = np.full((240,800,3),190,np.uint8)
    img[60:224,185:188] = img[60:224,500:503] = 25
    return dict(img=img,valid=np.ones(img.shape[:2],bool))


class SurfaceTests(unittest.TestCase):
    def test_uneven_front(self):
        face = fixture()
        obs = detect(face,'cabinet')
        layout = fit([obs,obs],'cabinet')
        np.testing.assert_allclose([s['at'] for s in layout['vertical']],[.233,.627],atol=.01)
        np.testing.assert_allclose(layout['front'],[.25,.93],atol=.03)
        self.assertEqual([r['hit'] for r in score(obs,face,layout)],[True,True])

    def test_no_extra_votes_or_false_completion(self):
        r = dict(at=.23,strength=.7)
        self.assertFalse(consensus([[r,r],[]]))
        self.assertFalse(consensus([[r],[dict(r,at=.54)]]))
        self.assertEqual(complete_grid([r]),[r])
        proposed = complete_grid([dict(at=.25),dict(at=.75)])
        self.assertEqual(proposed[1]['source'],'spacing_only')
        self.assertEqual(proposed[1]['votes'],0)

    def test_hidden_and_flat(self):
        face = fixture()
        obs = detect(face,'cabinet')
        layout = fit([obs,obs],'cabinet')
        face['valid'][:, :300] = False
        view = detect(face,'cabinet')
        self.assertEqual([r['hit'] for r in score(view,face,layout)],[None,True])
        face['img'][:] = 190
        self.assertEqual(detect(face,'panel'),[[],[]])

    def test_panel_split_behind_occluder(self):
        img = np.full((400,520,3),200,np.uint8)
        img[105:108] = 40
        img[145:345,80:440] = 0
        valid = np.ones(img.shape[:2],bool)
        valid[130:360,65:455] = False
        obs = detect(dict(img=img,valid=valid),'panel')
        self.assertEqual(len(obs[0]),1)
        self.assertAlmostEqual(obs[0][0]['at'],.265,delta=.01)
        self.assertFalse(obs[1])

    def test_ambiguous_cabinets_are_deferred(self):
        model = dict(nodes=[dict(kind='display',id='screen',parent='board')])
        common = dict(views=[dict(name='a'),dict(name='b')],wall='any')
        panel = dict(tracks=['board'],rect=[1,2,4,5],kind='tv_backing',**common)
        screen = dict(tracks=['screen'],kind='display',**common)
        lower = dict(tracks=['low'],rect=[1,0,4,1],kind='cabinet',**common)
        self.assertIs(groups(model,[screen,panel,lower])[0]['cabinet'],lower)
        self.assertIsNone(groups(model,[screen,panel,lower,dict(lower,tracks=['other'])])[0]['cabinet'])


class SurroundTests(unittest.TestCase):
    def test_repeat_and_missing(self):
        from try4_surround import period
        patch = np.tile(100+35*np.cos(np.arange(108)*np.pi/6),(40,1))
        mask = np.ones(patch.shape,bool)
        self.assertEqual(period(patch,mask)[0],12.)
        self.assertIsNone(period(patch,~mask))
        self.assertIsNone(period(np.full_like(patch,50.),mask))
        self.assertIsNone(period(np.random.default_rng(42).normal(128,8,patch.shape),mask))

    def test_both_boundaries_required(self):
        from try4_surround import estimate
        a = dict(edge=-1,pitch=.03,top=4.,bottom=0.)
        rect = [0.,1.,2.,3.]
        self.assertIsNone(estimate([[a,None]]*3,rect))
        self.assertIsNone(estimate([[a,dict(a,edge=3.,pitch=.06)]]*3,rect))
        result = estimate([[a,dict(a,edge=3.)]]*2,rect)
        self.assertEqual(result['rect'],[-1.,0.,3.,4.])
