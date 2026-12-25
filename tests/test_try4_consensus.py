import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from try4_hardware import consistent, handle_pairs
from try4_consensus import correspond, decide, groups, sensitivity


def view(depth):
    y,x = np.indices((12,16))
    xyz = np.stack([x*depth,y*depth,np.full_like(x,depth)],axis=-1)
    return dict(cam=dict(center=[0,0,0],rotation=np.eye(3),K=np.eye(3)),
                sample=np.arange(x.size),valid=x>=0,world=xyz.reshape(-1,3))


def fixture():
    other = dict(name="peer",scores={"display":.8},semantic={"display":.9},
                 ids=[2],coverage=.7,iou=.9,samples=140)
    return dict(name="anchor",representative=1,ids=[1,3],labels=["window","television"],
                connected=True,samples=200,semantic={"fireplace":.95},
                scores={"window":.4,"display":.75},others=[other],hardware={})


class Consensus(unittest.TestCase):
    def test_glazed_peer_can_corroborate_a_cropped_window(self):
        row = fixture()
        row.update(scores={"window":.7},semantic={"glazing":.3,"cover":.7})
        peer = row["others"][0]
        peer.update(scores={"window":.5},semantic={"wall":.85,"glazing":.15},
                    mask_semantic={"glazing":.8})
        row["result"] = decide(row)[0]
        self.assertEqual(row["result"],"window_area")
        self.assertEqual(sensitivity(row),["peer"])
        for change in [dict(scores={}), dict(iou=.2), dict(name=row["name"]),
                       dict(semantic={"display":.8}), dict(mask_semantic={"cover":.95}),
                       dict(scores={"window":.5,"display":.8})]:
            self.assertEqual(decide(dict(row,others=[dict(peer,**change)]))[0],"unresolved")
        self.assertEqual(decide(dict(row,semantic={"cover":1}))[0],"unresolved")

    def test_occlusion_invalid_and_behind_camera(self):
        a,b = view(3),view(3)
        b["valid"][0,0] = False
        src,dst = correspond(a,b)
        np.testing.assert_array_equal(src,np.arange(1,192))
        np.testing.assert_array_equal(src,dst)
        for z in [1,5,-3]:
            self.assertFalse(len(correspond(a,view(z))[0]))
        b["cam"]["center"] = [0,0,4]
        self.assertFalse(len(correspond(a,b)[0]))

    def test_duplicate_prompts_are_one_region(self):
        mask = np.ones((20,20),np.uint8)
        items = [dict(category=k,pixels=400,score=.5) for k in ["window","window","television"]]
        self.assertEqual(groups(items,[mask]*3),{0:dict(ids=[1,2,3],scores=dict(window=.5,display=.5))})

    def test_screen_needs_peer_and_no_glazing_contradiction(self):
        r = fixture()
        r["result"] = decide(r)[0]
        self.assertEqual(r["result"],"display")
        self.assertEqual(sensitivity(r),["peer"])
        r["others"].append(dict(r["others"][0],name="third"))
        self.assertEqual(sensitivity(r),[])
        r["others"][0]["semantic"] = {"glazing":.9}
        self.assertEqual(decide(r)[0],"unresolved")
        r["others"] = []
        self.assertEqual(decide(r)[0],"unresolved")
        r["connected"] = False
        self.assertEqual(decide(r)[0],"unsupported")

    def test_cover_is_not_opening_and_ceiling_is_not_profile(self):
        r = fixture()
        r.update(scores={"window":.5},semantic={"cover":1})
        r["others"][0].update(scores={},semantic={"glazing":.8})
        self.assertEqual(decide(r)[0],"window_area")
        r.update(scores={"profile":.8},semantic={"ceiling":1})
        r["others"][0]["semantic"] = {"ceiling":1}
        self.assertEqual(decide(r)[0],"ceiling_only")

    def test_storage_conflicts(self):
        r = fixture()
        r.update(scores={"door":.7},semantic={"door":.8},hardware={"peer":{}})
        r["others"][0].update(scores={"door":.6},semantic={"storage":1})
        self.assertEqual(decide(r)[0],"unresolved")
        r["semantic"] = {"wall":.8}
        self.assertEqual(decide(r)[0],"storage_likely")

    def test_repeated_hardware(self):
        pulls = [dict(category="door handle",box=[x,0,x+4,30]) for x in [0,2,55]]
        self.assertEqual(len(list(handle_pairs(pulls[:2]))),0)
        self.assertEqual(len(list(handle_pairs(pulls))),2)
        f = np.eye(3,dtype=np.float32)
        a = np.array([[0.,-.4],[0.,.3],[.8,.1]])
        self.assertTrue(consistent((a,f),(a,f)))
        self.assertFalse(consistent((a,f),(a[::-1],f)))
        self.assertFalse(consistent((a*0,f),(a*0,f)))

    def test_review_only_contract(self):
        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            self.skipTest("Install requirements-try4.txt for contract checks")
        from try4_pixels import read
        schema = read(Path(__file__).resolve().parents[1]/"src/schemas/try4_consensus.schema.json")
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        r = fixture()
        r["result"],r["reason"] = decide(r)
        sources = {k:"0"*64 for k in schema["properties"]["sources"]["required"]}
        data = dict(schema_version="try4.consensus.1",decision="review_required",sources=sources,
                    rows=[r],summary={"display":1})
        validator.validate(data)
        self.assertFalse(validator.is_valid(dict(data,decision="proceed")))
        r["others"][0]["coverage"] = 1.1
        self.assertFalse(validator.is_valid(data))
