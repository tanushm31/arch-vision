"""Synthetic construction fixtures. No room photographs or known assignments."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_handoff import SCHEMAS, decide, envelope, handoff
from try4_pixels import read


def fixture():
    vertices = [[0, 0], [5, 0], [5, 4], [0, 4]]
    walls = []
    for i, (a, b) in enumerate(zip(vertices, vertices[1:]+vertices[:1])):
        k = int(a[1]==b[1])
        walls.append(dict(id=f'side-{i}', axis=k, offset=a[k], side=1 if a[k] else -1,
                          a=min(a, b), b=max(a, b), stable=True))
    return dict(floor=0., ceiling_reference=3., envelope=dict(vertices=vertices), walls=walls)


def feature(kind='door_candidate', rect=(1, 0, 2, 2), offset=0., name='test'):
    return dict(kind=kind, wall='side-0', rect=list(rect), votes=[3]*4, flags=[], tracks=[name],
                shift=[0.]*4, checked=3, median_hit=.8, offset=offset, approval='supported',
                rankings={}, assembly=None, surface=offset)


class Handoff(unittest.TestCase):
    def test_approval_constrained_to_supported_openings(self):
        plan = fixture()
        w = plan['walls'][0]
        f = dict(feature('window_area', (.2, 1, 3, 2)), flags=['sensitive_to_view'], assembly={'status':'possible'})
        self.assertEqual(decide(f, w, plan, False)[0], 'defer')
        self.assertEqual(decide(f, w, plan, True)[0], 'provisional')
        for bad in [dict(f, assembly=None), dict(f, votes=[1,3,2,3]), dict(f, rect=[1,1,9,2]),
                    dict(f, kind='display', offset=.1), dict(f, kind='door_candidate')]:
            self.assertEqual(decide(bad, w, plan, True)[0], 'defer')

    def test_missing_footprint_rejected(self):
        self.assertRaises(ValueError, envelope, dict(fixture(), envelope=None))

    def test_preview_only(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest('Install requirements-try4.txt')
        schema = read(SCHEMAS/'try4_handoff.schema.json')
        hashes = {name:'a'*64 for name in ['surface_fusion.json','wall_plan.json']}
        gate = handoff(fixture(), dict(features=[feature()]), hashes, False)
        jsonschema.validate(gate, schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(dict(gate, purpose='accepted_geometry'), schema)
