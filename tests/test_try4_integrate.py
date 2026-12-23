"""Construction and camera checks for synthetic combined previews."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_ceiling import template, DEFAULT
from try4_integrate import integrate, roof, shelf_parts, verify, world
from try4_shelving import boards


class AssemblyTests(unittest.TestCase):
    def test_cap_only_clearance(self):
        layout = dict(horizontal=[dict(at=.3,width=.02)],vertical=[])
        parts = boards(layout,1,2)
        for axis in (0,1):
            for sign in (-1,1):
                wall = dict(axis=axis,side=sign,offset=1.)
                node = dict(rect=[0.,0.,1.,2.])
                cut,lines = shelf_parts(node,parts,wall,1.9,.25)
                self.assertAlmostEqual(cut,.1)
                self.assertAlmostEqual(max(b[5] for b in node['boxes']),1.9)
                for pt in next(iter(lines.values())):
                    self.assertAlmostEqual(pt[2],1.4)
                    self.assertAlmostEqual(pt[axis],1.-sign*.25)
                with self.assertRaises(ValueError):
                    shelf_parts(dict(rect=[0.,0.,1.,2.]),parts,wall,1.,.25)

    def test_contract_and_closed_turns(self):
        profile = template([0,0,5,4],0,3,DEFAULT)
        model = dict(bounds=profile['wall_box'],nodes=[dict(id='floor',kind='floor',parent=None,
                     boxes=[[0,0,-.1,5,4,0]])],floor=0.,top=3.,ceiling_study=dict(profile=profile,conflicts=[]))
        arch = dict(shelving=[],ceiling=dict(default=profile,corners={
            k:dict(radius_fraction=.06) for k in ('band_outer','band_inner')}))
        data = integrate(model,arch,dict(assemblies=[]))
        data['sources'] = {k+'.json':'a'*64 for k in ('construction','architecture_studies','media_studies')}
        verify(data)
        for label in ('band_outer','band_inner'):
            edges = [v for k,v in data['details']['default_tray']['edges'].items() if k.startswith(label)]
            for a,b in zip(edges,edges[1:]+edges[:1]):
                self.assertEqual(a[1],b[0])
        self.assertEqual(data['clearance_risks'],[])


class ProjectionTests(unittest.TestCase):
    def test_recess_stays_open_and_foreground_wins(self):
        from try4_integrated_alignment import render_extra
        from try4_camera_render import render
        profile = template([0,0,4,4],0,3,DEFAULT)
        faces,_ = roof(profile,{k:.06 for k in ('band_outer','band_inner')},3.)
        model = dict(nodes=[],floor=0.,top=3.,faces=faces)
        view = dict(P=np.array([[100.,0,100,-200],[0,100.,100,-200],[0,0,1.,0]]),
                    C=np.array([2.,2.,0.]),hidden=np.zeros((201,201),bool))
        buf = render(model,view)
        buf['depth'][100,100] = 1.
        render_extra(model,view,buf,False)
        self.assertEqual(buf['depth'][100,100],1.)
        self.assertAlmostEqual(float(buf['depth'][100,50]),3.,places=5)
        for col in [37,85]:
            self.assertAlmostEqual(float(buf['depth'][100,col]),profile['projection_z'],places=5)

    def test_marks_require_surface(self):
        from try4_integrated_alignment import render_extra
        from try4_camera_render import render
        view = dict(P=np.array([[100.,0,100,0],[0,100.,100,0],[0,0,1.,0]]),
                    C=np.zeros(3),hidden=np.zeros((201,201),bool))
        model = dict(floor=0.,top=3.,nodes=[],faces=[dict(wall='any',kind='stripe',
            points=[[-1,-1,2],[1,-1,2],[1,1,2],[-1,1,2]])])
        buf = render(model,view)
        buf['depth'][100,100:102] = [1.,2.]
        img = render_extra(model,view,buf)
        np.testing.assert_array_equal(img[100,100],img[100,102])
        self.assertFalse(np.array_equal(img[100,101],img[100,100]))
