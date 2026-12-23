"""Synthetic near-plane, visibility, native edge and rejection checks."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_alignment import (aggregate, measure, outcome, profiles, stats, summarize,
                            validate_alignment, verdict)
from try4_camera_render import clip_z, render, stations


def fixture():
    view = dict(C=np.zeros(3), P=np.array([[140.,0,100,0],[0,140.,100.,0],[0,0,1.,0]]),
                scale=np.array([2.,2.]), hidden=np.zeros((200,200), bool), gray=np.zeros((400,400),np.uint8))
    view['gray'][:,200:] = 200
    model = dict(floor=-1., top=2., nodes=[dict(boxes=[[-.8,-.8,4,.8,.8,4.2]]),
                                          dict(boxes=[[-.2,-.2,2,.2,.2,2.3]])])
    return view,model


class Alignment(unittest.TestCase):
    def test_nearest_surface_wins(self):
        view, model = fixture()
        a = render(model,view)
        self.assertEqual(a['depth'][100,100], 2)
        self.assertEqual(a['depth'][100,120], 4)
        self.assertTrue(np.isinf(a['depth'][0,0]))
        model['nodes'].reverse()
        np.testing.assert_array_equal(a['depth'], render(model,view)['depth'])

    def test_clip_behind_camera(self):
        p = clip_z(np.array([[0.,0,-1],[1.,0,1],[1.,1,1],[0.,1,-1]]),.1)
        self.assertEqual(len(p),4)
        self.assertAlmostEqual(p[:,2].min(),.1)
        view,_ = fixture()
        self.assertIsNone(stations(np.array([[0.,0,-1],[0.,1,-2]]),view['P'],(200,200),.1))
        xy,z,_,fraction = stations(np.array([[0.,-1,-1],[0.,1,3]]),view['P'],(200,200),.1)
        self.assertTrue((z>0).all() and (xy>=1).all() and (xy<199).all())
        self.assertLess(fraction,1.)

    def test_depth_interpolation(self):
        view,_ = fixture()
        xy,z,_,_ = stations(np.array([[0.,0,1],[1.,0,2]]),view['P'],(200,200),.1)
        np.testing.assert_allclose((xy[:,0]-100)/140, (z-1)/z)

    def test_source_pixel_transition_and_flat_patch(self):
        v,_=fixture()
        xy = np.column_stack([np.full(40,190.), np.arange(40)*4+100])
        args = [v['gray'],xy,np.array([0.,1.]),np.ones(40,bool),v['hidden'],v['scale']]
        d,c = profiles(*args)
        self.assertTrue(np.all(abs(d-10)<=1))
        self.assertEqual(stats(d,c,4)['agreement'],0)
        args[0][:]=100
        d,c = profiles(*args)
        result = stats(d,c,4)
        self.assertIsNone(result['median_px'])
        self.assertEqual(result['missing'],40)
        self.assertEqual(result['agreement'],0)

    def test_control_uses_same_stations(self):
        s = stats(np.array([0., 50., np.nan]), np.array([[np.nan,np.nan],[1.,0.],[np.nan,1.]]), 5.)
        self.assertEqual(s['paired_gain'],-2/3)
        self.assertEqual(s['agreement'],1/3)

    def test_occlusion_and_lost_views(self):
        v,m = fixture()
        line = dict(edge=np.array([[0.,-1.5,4],[0.,1.5,4]]))
        zbuf = render(m,v)
        r,_ = measure(v,zbuf,line)
        self.assertGreater(r['blocked'],0)
        self.assertGreater(r['agreement'],.95)
        v['hidden'][:]=True
        r,_ = measure(v,zbuf,line)
        self.assertFalse(r['scored'])
        self.assertGreater(r['foreground'],0)
        self.assertEqual(r['blocked']+r['foreground'],r['in_frame'])
        self.assertIsNone(r['agreement'])

    def test_reject_contradictions_and_missing_coverage(self):
        self.assertEqual(verdict(aggregate([])),'insufficient')
        s = dict(scored=5,median_agreement=.5,gain=-.2,control_views=4,failures=['a','b'])
        self.assertEqual(verdict(s),'reject')
        self.assertEqual(outcome([]),'review_required')
        self.assertEqual(outcome([dict(result='reject')]),'revise')

    def test_schema_and_accounting(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest('Install requirements-try4.txt')
        v,m = fixture()
        row,marks = measure(v,render(m,v),dict(side=np.array([[0.,-1.,4],[0.,1.,4]])))
        row.update(id='feature',used_in_fit=False,marks=marks)
        views = [dict(name='camera',photo_sha256='0'*64,source_wh=[400,400],tolerance_px=4,items=[row])]
        records = summarize([dict(id='feature',kind='display',wall='side',feature=True)],views)
        files = 'construction camera_calibration image_transforms segmentation_evidence surface_fusion wall_plan'
        data = dict(schema_version='try4.alignment.1',decision=outcome(records),units='original photo pixels',
                    sources={k+'.json':'0'*64 for k in files.split()}, views=views, excluded=[], records=records,
                    settings=dict(tolerance=.01,control=.035,search=.06,minimum_visible=25))
        validate_alignment(data)
        with self.assertRaises(jsonschema.ValidationError):
            validate_alignment(dict(data,decision='export'))
        row['visible']+=1
        with self.assertRaises(ValueError):
            validate_alignment(data)


class Review(unittest.TestCase):
    def test_projection_keeps_void_and_uses_nearest_color(self):
        from try4_alignment_review import neutral, BG, PALETTE
        view, model = fixture()
        for n, kind in zip(model['nodes'], ('wall','display')):
            n['kind']=kind
        pixels = neutral(model, render(model,view))
        np.testing.assert_array_equal(pixels[0,0], BG)
        self.assertLess(pixels[100,100].mean(),pixels[100,120].mean())
        self.assertGreater(pixels[100,120].mean(),np.mean(PALETTE['display']))

    def test_overlay_ignores_hidden_segments(self):
        from try4_alignment_review import draw_marks
        base=np.zeros((40,160,3),np.uint8)
        draw_marks(base,[dict(marks=[dict(ends=[[10,20],[150,20]],states='0143')])],3)
        self.assertFalse(base[:,:70].any())
        self.assertTrue(base[:,90:].any())
