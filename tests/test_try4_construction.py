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


from try4_construct import check, construct, frame, intersects, slab, subtract, validate


class Construction(unittest.TestCase):
    def test_stacked_openings_and_frame_clearance(self):
        rect = [0, 0, 5, 5]
        holes = [[1, 0, 3, 2], [1, 3, 4, 4]]
        pieces = list(subtract(rect, holes))
        self.assertEqual(sum((u-x)*(v-y) for x,y,u,v in pieces), 18)
        self.assertFalse(any(intersects(p,h) for h in holes for p in pieces))
        clear, jambs = frame(holes[0], True, 5)
        self.assertEqual(clear[1], 0)
        self.assertFalse(any(intersects(clear,j) for j in jambs))

    def test_sides_face_inward(self):
        for w in fixture()['walls']:
            k = w['axis']
            block = slab(w, [0, .5, 1, 2], 0, .25)
            self.assertAlmostEqual((w['offset']-(block[k]+block[k+3])/2)*w['side'], .125)

    def test_conflicts_fail_closed(self):
        for other in [feature(rect=[1.9,0,3,2],name='second'),
                      feature(kind='cabinet', rect=[1,1,3,2],offset=.2,name='second')]:
            with self.assertRaises(ValueError):
                construct(fixture(), [feature(), other])
        with self.assertRaises(ValueError):
            construct(fixture(), [feature(rect=[1,.2,2,2])])

    def test_approved_only(self):
        with self.assertRaises(ValueError):
            construct(fixture(), [dict(feature(), approval='defer')])
        with self.assertRaises(ValueError):
            construct(fixture(), [dict(feature(), wall='unknown')])

    def test_nested_layers_and_order(self):
        screen = feature('display',[2,1,3,2],.2,'s')
        board = feature('tv_backing',[1,.5,4,2.5],.1,'b')
        model = construct(fixture(), [screen,board])
        self.assertIn(['s','b'], model['checks']['contacts'])
        with self.assertRaises(ValueError):
            construct(fixture(), [screen,dict(board,offset=.21,surface=.21)])
        with self.assertRaises(ValueError):
            construct(fixture(), [screen])

    def test_separate_ceiling_study(self):
        model = construct(fixture(), [feature('shelving',[1,0,2,2.98],.1)])
        self.assertEqual(model['ceiling_study']['conflicts'], ['test'])

    def test_provisional_shelf_survives_default_tray_conflict(self):
        from try4_integrate import integrate
        from try4_shelving import boards
        shelf = dict(feature('shelving', [1,0,2,2.98], .1), approval='provisional',
                     flags=['provisional_shelf_front'])
        model = construct(fixture(), [shelf])
        assembly = boards(dict(horizontal=[dict(at=.035,width=.01)], vertical=[]), 1, 2.98)
        arch = dict(ceiling=dict(default=model['ceiling_study']['profile'], corners={
            k:dict(radius_fraction=.06) for k in ('band_outer','band_inner')}),
            shelving=[dict(tracks=['test'], wall=shelf['wall'], assembly=assembly)])
        for primary in (True, False):
            scene = integrate(model, arch, dict(assemblies=[]), primary)
            self.assertEqual(scene['clearance_risks'], ['test'])
            self.assertEqual(scene['audit']['clear_openings'], 0)
            self.assertEqual(scene['audit']['collisions'], 0)
            node = next(n for n in scene['nodes'] if n['kind']=='shelving')
            self.assertEqual(node['depth'], [0., .1 if primary else assembly['depth']])
            self.assertEqual(node['rect'], shelf['rect'])
            self.assertEqual(len(node['boxes']), len(assembly['pieces']))

        # A tall top bay may still have a divider meeting the cap.
        layout = dict(horizontal=[], vertical=[dict(at=.5, width=.03, bays=[dict(active=True)])])
        arch['shelving'][0]['assembly'] = boards(layout, 1, 2.98)
        scene = integrate(model, arch, dict(assemblies=[]))
        self.assertEqual(scene['adjustments'][0]['cap_lowered'], 0)
        self.assertEqual(scene['clearance_risks'], ['test'])
        self.assertEqual(model['checks']['collisions'], 0)

    def test_provisional_window_is_one_void(self):
        model = construct(fixture(), [dict(feature('window_area',[.3,1,4.5,2.5]), approval='provisional')])
        self.assertEqual(model['checks']['clear_openings'], 1)
        frames = [n for n in model['nodes'] if n['kind']=='frame']
        self.assertEqual(len(frames[0]['boxes']), 4)
        frames[0]['boxes'] = [[0.,0.,.1,.1,.1,.2]]
        with self.assertRaises(ValueError):
            check(model['nodes'],model['bounds'],0,3)

    def test_preview_contract(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest('Install requirements-try4.txt')
        model = construct(fixture(), [feature()])
        model['sources'] = {k+'.json':'a'*64 for k in ['surface_fusion','wall_plan','construction_input']}
        validate(model)
        with self.assertRaises(jsonschema.ValidationError):
            validate(dict(model, confirmed_closed=True))


class PreviewIntegrity(unittest.TestCase):
    def test_tampered_or_outdated_approval_is_rejected(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest('Install requirements-try4.txt')
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from try4_handoff import digests, resolve
        with TemporaryDirectory() as folder:
            out = Path(folder)
            for key in ('surface_fusion.json', 'wall_plan.json'):
                (out/key).write_text('{}')
            plan = fixture()
            data = dict(features=[feature(), dict(feature('display', name='uncertain'), flags=['depth_uncertain'])])
            gate = handoff(plan, data, digests(out), False)
            with patch('try4_handoff.sources', return_value=(plan, data)):
                self.assertEqual(len(resolve(out, gate)[1]), 1)
                gate['decisions'][1]['status'] = 'supported'
                with self.assertRaises(ValueError):
                    resolve(out, gate)
                gate['decisions'][1]['status'] = 'defer'
                (out/'surface_fusion.json').write_text('changed')
                with self.assertRaises(ValueError):
                    resolve(out, gate)
