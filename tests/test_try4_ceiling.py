import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from try4_ceiling import DEFAULT,SAMPLES,template,footprint,paired,select,evaluate,stats


class CeilingTemplate(unittest.TestCase):
    def test_offsets_and_scale(self):
        for w,h in [(5,10),(8,3),(20,20)]:
            rect = [-3,2,w-3,h+2]
            s = template(rect,-1,2,DEFAULT)
            self.assertEqual(s["wall_box"],rect)
            for a,b in [(rect,s["band_outer"]),(s["band_outer"],s["band_inner"])]:
                np.testing.assert_allclose(np.subtract(b,a),np.array([1,1,-1,-1])*.1*min(w,h))
        with self.assertRaises(ValueError):
            template([0,0,2,4],0,2,(.25,.25,.1))

    def test_unobserved_wall(self):
        with self.assertRaises(ValueError):
            footprint(dict(planes=[]))

    def test_separation_and_visibility(self):
        n = 4*SAMPLES
        def line(x,y,visible=True):
            return np.tile([x,y],(n,1)),np.full(n,visible),np.zeros(n),np.tile([1.,0],(n,1))
        for b in [line(1,200),line(10,0,False)]:
            self.assertEqual(paired(line(0,0),b,1).sum(),0)
        self.assertEqual(paired(line(0,0),line(3,0),1)[3].sum(),n)

    def test_no_evidence_and_stability(self):
        choices = [(5,7,2),(10,10,5)]
        empty = np.zeros((6,2,4,4),int)
        self.assertEqual(select(evaluate(empty,choices)),"default")
        empty[:,0,:,:]=10
        folds = evaluate(empty,choices)
        self.assertEqual(select(folds),"estimated")
        folds[1]["params"][0]+=.08
        self.assertEqual(select(folds),"default")
        folds[1]["params"][0]-=.08
        folds[0]["fit"]["side_hits"][1]=0
        self.assertEqual(select(folds),"default")

    def test_held_out(self):
        counts = np.zeros((8,2,4,4),int)
        counts[::2,0,:,:]=20
        counts[1::2,1,:,:]=20
        folds = evaluate(counts,[(4,7,0),(10,10,5)])
        self.assertTrue(all(f["fit"]["paired"]==0 for f in folds))
        self.assertEqual(select(folds),"default")

    def test_review_only(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("Install requirements-try4.txt for schema checks")
        from try4_pixels import read
        schema = read(Path(__file__).resolve().parents[1]/"src/schemas/try4_ceiling.schema.json")
        sources = {k:"0"*64 for k in schema["properties"]["sources"]["required"]}
        mode = dict(shape=template([0,0,5,8],-1,2,DEFAULT),overall=stats(np.zeros((1,4,4),int)),per_view=[])
        data = dict(schema_version="try4.ceiling.1",decision="review_required",preview="default",
                    modes=dict(estimated=mode,default=mode),sources=sources,held_out=[],
                    units="relative",assumptions=["rectangular"],excluded=[])
        jsonschema.validate(data,schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(data,decision="proceed"),schema)
