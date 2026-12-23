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
