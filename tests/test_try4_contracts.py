"""Small in-memory fixtures for inter-stage contracts."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

try:
    import jsonschema
except ImportError:
    jsonschema = None


@unittest.skipUnless(jsonschema, "Install requirements-try4.txt to validate JSON Schema fixtures")
class Contracts(unittest.TestCase):
    def test_stage_fixtures(self):
        from try4_validate import validator
        h = "2"*64
        v = [0,0,0]
        m = [[1,0,0],[0,1,0],[0,0,1]]
        photo = dict(name="view.jpg",source_wh=[200,300],transport_wh=[100,150])
        layer = dict(file="test.png",sha256=h)
        fixtures = [
            dict(archive_hash=h,camera_hash=h,images=[dict(**photo,map_wh=[8,12],valid=96,
                 source_hash=h,points_hash=h,transport_hash=h,original_to_map=m,map_to_original=m)]),
            dict(transforms_hash=h,frame="relative",cameras=[dict(name=photo["name"],connected=True,
                 K=m,rotation=m,center=v,raw_center=v,correction=m)]),
            dict(calibration_hash=h,origin=v,basis_rows=m,planes=[dict(axis=2,side=-1,
                 offset=-1,views=[0,1],repeatable=True)],splits=[],corners=[]),
            dict(input_hash=h,models={},thresholds=[.22,.2],artifacts={},images=[dict(**photo,
                 connected=True,no_evidence={},semantic_map=layer,confidence_map=layer,items=[
                 dict(kind="Instance",category="door",raw="door",pixels=128,role="unverified",
                      score=.5,mask=layer,mask_quality=.8,box=[1,2,9,18])])])
        ]
        for i,fixture in enumerate(fixtures):
            fixture.update(schema_version="try4.1",decision="review_required" if i==3 else "proceed")
            validator.validate(fixture)
            del fixture[["camera_hash","transforms_hash","origin","input_hash"][i]]
            self.assertFalse(validator.is_valid(fixture))
