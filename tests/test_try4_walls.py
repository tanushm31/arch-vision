"""Synthetic surface tests. No evaluation photos or room-specific expectations."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from try4_wall_context import compare
from try4_wall_visibility import combine, inspect, trace
from try4_walls import (alternatives, continuation, levels, peaks,
                        reconstruct, runs, seam_lines)


def fixture(missing=False):
    # Same artificial orthogonal planes with four small pose-independent offsets.
    result = []
    for i in range(4):
        xyz,normals = [],[]
        for k in range(2):
            for sign in (-1,1):
                if missing and k==0 and sign==1:
                    continue
                p = np.zeros((400,3))
                p[:,k] = sign*(1+k*.5+i*.001)
                p[:,1-k] = np.repeat(np.linspace(-1.2+.4*k,1.2-.4*k,20),20)
                p[:,2] = np.tile(np.linspace(-.8,.8,20),20)
                xyz.extend(p)
                normals.extend(np.tile(np.eye(3)[k],(len(p),1)))
        empty = np.zeros((64,64),bool)
        result.append(dict(name=f"synthetic-{i}",C=np.zeros(3),xy=np.array(xyz),normals=np.array(normals),
                           rays=(np.array(xyz),np.argmax(np.array(normals)[:,:2],axis=1)),
                           P=np.array([[50.,0,32,0],[0,50,32,0],[0,0,1,0]]),
                           floor_xyz=np.tile([0.,0.,-1.],(40,1)),ceiling_xyz=np.tile([0.,0.,1.],(40,1)),
                           floor=empty,ceiling=empty,wall=empty,lines=np.empty((0,2,2)),vetoed=0))
    return result


class Walls(unittest.TestCase):
    def test_reconstruct_and_withhold(self):
        views = fixture()
        data = reconstruct(views)
        np.testing.assert_allclose(data["envelope"]["span"],[2,3],atol=.02)
        self.assertFalse(data["envelope"]["confirmed_closed"])
        self.assertTrue(all(w["stable"] for w in data["walls"]))
        self.assertEqual([f["test"][0] for f in data["folds"]],[v["name"] for v in views])
        self.assertTrue(all(j["status"]=="unresolved" for j in data["junctions"]))
        views[0]["xy"] *= 2
        self.assertEqual(reconstruct(views)["folds"][0]["offsets"],data["folds"][0]["offsets"])

    def test_missing_face_stays_open(self):
        result = reconstruct(fixture(missing=True))
        self.assertIsNone(result["envelope"])
        self.assertEqual(len(result["walls"]),3)
        with self.assertRaises(ValueError):
            levels(fixture()[:1])

    def test_seams_need_mask_transition(self):
        v = fixture()[0]
        v["lines"] = np.array([[[5.,32.],[55.,32.]]])
        self.assertFalse(seam_lines(v,-1,1))
        v["wall"] = np.indices((64,64))[0]<32
        v["ceiling"] = ~v["wall"]
        self.assertEqual(len(seam_lines(v,-1,1)),1)

    def test_one_camera_cannot_supply_multiple_votes(self):
        rows = np.array([[2,x,i,1,0] for x in [.5,1.5,2.5] for i in [0,0]],float)
        self.assertFalse(peaks(rows,1))
        cells = runs(rows,2,0,4,1,["a"])
        self.assertEqual([r["state"] for r in cells],["limited"]*3+["gap"])

    def test_recess_requires_two_return_faces(self):
        key = (1,1)
        rows = np.array([[6,x,i,1,0] for i in range(2) for x in (2.5,3.5,4.5,5.5)])
        d = dict(sides={key:3},candidates={key:[dict(offset=6,extent=[2,6])]},
                 grouped={key:rows},step=1)
        def status():
            return alternatives(d,1,1,0,8,fixture()[:2])[0]["status"]
        self.assertEqual(status(),"competing_plane")
        for sign,x in [(-1,2),(1,6)]:
            d["grouped"][0,sign] = np.array([[x,y,i,1,0] for i in range(2) for y in [3,4,5,6]])
            self.assertEqual(status(),"competing_plane" if sign<0 else "possible_recess")

    def test_floor_continuation_requires_second_camera(self):
        views = fixture()[:2]
        views[0]["floor_xyz"][:,0] = 3
        self.assertEqual(continuation(views,0,1,1,-1,1,.25,-1),[])
        views[1]["floor_xyz"][:,0] = 3
        self.assertEqual(len(continuation(views,0,1,1,-1,1,.25,-1)),1)

    def test_ray_visibility(self):
        wall = dict(axis=0,side=1,offset=2,a=[2,-1],span=2)
        for distance,axis,expected in [(2,0,3),(2,-1,2),(1,0,1),(3,0,5),(-2,0,0)]:
            rays = (np.tile([distance,0,0],(8,1)),np.full(8,axis))
            vote = trace(dict(rays=rays,C=np.zeros(3)),wall,-1,1,.1,(1,1))
            self.assertEqual(vote.item(),expected)

    def test_occlusion_and_depth_conflict(self):
        votes = np.array([[[3,3,3,5,1,2,0,5]],[[1,3,5,5,1,1,0,0]]])
        np.testing.assert_array_equal(combine(votes),[[3,4,6,5,1,2,0,7]])

    def test_window_context_is_a_cross_check_only(self):
        views = fixture()
        data = reconstruct(views)
        original = [w["offset"] for w in data["walls"]]
        for v,d in zip(views,[.99,1.01,.98,1.6]):
            v["window_adjacent"] = [(0,np.tile([d,0,0],(40,1)))]
        compare(views,data)
        self.assertEqual(original,[w["offset"] for w in data["walls"]])
        checks = [w["window_context"] for w in data["walls"] if w["window_context"]["views"]]
        self.assertEqual(len(checks),1)
        self.assertEqual(checks[0]["status"],"mixed")
        self.assertAlmostEqual(checks[0]["median_offset"],1)

    def test_contract(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("Install requirements-try4.txt for schema checks")
        from try4_pixels import read
        schema = read(Path(__file__).resolve().parents[1]/"src/schemas/try4_walls.schema.json")
        data = dict(schema_version="try4.walls.1",decision="review_required",units="relative",
                    sources={k:"a"*64 for k in schema["properties"]["sources"]["required"]},
                    origin=[0,0,0],basis_rows=np.eye(3).tolist(),excluded=[],limitations=["synthetic"],
                    **reconstruct(fixture()))
        compare(fixture(),data)
        inspect(fixture(),data["walls"],data["floor"],data["ceiling_reference"],data["cell_size"])
        jsonschema.validate(data,schema)
        data["envelope"]["confirmed_closed"] = True
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(data,schema)
