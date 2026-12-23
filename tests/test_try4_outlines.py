import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from try4_outlines import (compare_rectangles, corners, curve, divisions, opening_support,
                           overlap, plane, transform, trays)


class Outlines(unittest.TestCase):
    def test_perspective_rectangle(self):
        P = np.array([[80,0,40,0],[0,80,30,0],[0,0,1,0]],float)
        H = plane(P,1,2)
        q = corners([0,-1,2,3])
        np.testing.assert_allclose(transform(np.linalg.inv(H),transform(H,q)),q,atol=1e-8)

    def test_variable_dividers_and_short_clutter(self):
        for positions in [[],[30],[20,40,60,80]]:
            segments = [[[x,10],[x,90]] for p in positions for x in [p-1,p+1]]
            segments.extend([[[51,1],[51,12]],[[1,4],[89,4]]])
            cuts = divisions(dict(lines=np.array(segments)),np.eye(3),[0,0,100,100])
            self.assertEqual(len(cuts),len(positions))

    def test_same_view_and_different_height(self):
        def row(name,h):
            return dict(name=name,proposal=1,kind="door",axis=1,offset=0,rect=[0,0,1,h])
        rows = [row("a",2),row("a",2),row("b",2.6),row("c",2.04)]
        compare_rectangles(rows,3)
        self.assertEqual(rows[2]["status"],"partial_overlap")
        self.assertEqual(rows[0]["status"],"repeated_shape")
        self.assertEqual(len(rows[0]["peers"]),2)
        self.assertEqual(rows[2]["rect"][-1],2.6)
        self.assertEqual(overlap(np.array([0,0,2,2]),np.array([2,0,4,2])),0)

    def test_floor_and_clutter(self):
        floor = np.zeros((200,200),bool)
        floor[150:]=True
        v = dict(floor=floor,occluded=np.zeros_like(floor),lines=np.array([[[10,150],[190,150]]]))
        r = dict(quad=corners([10,150,190,30]),edges=[{} for _ in range(4)],kind="door")
        opening_support(v,r)
        self.assertEqual(r["edges"][0]["parallel"],1)
        v["occluded"][:,100:] = True
        opening_support(v,r)
        self.assertEqual(r["edges"][0]["parallel"],.5)
        floor[:]=False
        opening_support(v,r)
        self.assertEqual(r["edges"][0]["parallel"],0)

    def test_ceiling_abstention_and_radius(self):
        frame = dict(planes=[dict(axis=2,side=s,rank=1,offset=s,repeatable=True) for s in (-1,1)])
        self.assertEqual(trays([],frame),[])
        pts = curve([0,0,4,6],0,.5)
        np.testing.assert_allclose(np.linalg.norm(pts-[.5,.5],axis=1),.5)

    def test_diagnostic_contract(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("Install requirements-try4.txt for schema checks")
        from try4_pixels import read
        schema = read(Path(__file__).resolve().parents[1]/"src/schemas/try4_outlines.schema.json")
        sources = {k:"0"*64 for k in schema["properties"]["sources"]["required"]}
        data = dict(schema_version="try4.outlines.1",decision="review_required",sources=sources,
                    units="relative",floor=0,ceiling=3,openings=[],ceiling_alternatives=[],
                    held_out=[],excluded=[],without_candidate=[],subset_names=[[],[]])
        jsonschema.validate(data,schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(data,decision="proceed"),schema)
