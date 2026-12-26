"""Synthetic wall coordinates, cropped masks, competing surfaces and camera exclusions."""
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from try4_fuse import (combine, evaluate, fit, jobs, median, rank, shelf_front, summarize, support,
                       validate_fusion, verify)
from try4_handoff import decide


WALL = dict(id='wall', axis=1, side=1, offset=3., a=[-2., 3.], b=[2., 3.], stable=True)
PLAN = dict(floor=-1., ceiling_reference=1., cell_size=.1)


def sample(name, center, depth=.12):
    # Camera facing along Y. The synthetic rectangle is drawn in transport pixels.
    P = np.array([[110., 100., 0., -110*center], [0., 100., -110., 0.], [0., 1., 0., 0.]])
    mask = np.ones((200, 200), np.uint8)
    cv.rectangle(mask, (round(70-40*center), 68), (round(130-40*center), 132), 0, 1)
    boundary = np.argwhere(mask == 0)[:, ::-1]
    distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
    v = dict(P=P, C=np.array([center, 0., 0.]), floor=mask, distance=distance)
    return dict(v=v, name=name, group='t', proposal=1, boundary=boundary, distance=distance,
                hidden=np.zeros_like(mask, bool), tolerance=3., depth=dict(median=depth),
                samples=100, depth_score=.8, appearance=.5, sharpness=5., exposed=.8, area=.1)


def row(rect, group='a', weights=(1., 1., 1., 1.)):
    return dict(rect=rect, weights=weights, group=group, outline=1., neighbors=1)


class Fusion(unittest.TestCase):
    def test_plain_window_repeats_without_requiring_a_divider(self):
        track = dict(id='one', kind='window_area', members=[0,1,2],wall_votes={'wall':3})
        def window(name, x):
            return dict(kind='window_area', name=name, decision='window_area', outline='repeated_shape',
                        walls={'wall':dict(source='outline',rect=[x,0,x+1,1])})
        rows = [window('a',0),window('b',.1),window('c',.05)]
        self.assertEqual(support([track],None,rows),('wall',None))
        self.assertIsNone(support([track],None,rows+[window('d',.5)])[0])
        self.assertIsNone(support([track],None,[dict(r,name='a') for r in rows])[0])
        self.assertIsNone(support([track],None,[dict(r,outline='single_view') for r in rows])[0])
        self.assertIsNone(support([track],None,[window(str(i),i) for i in range(3)])[0])
        samples = [sample(n,x) for n,x in zip('abc',[-.5,0.,.5])]
        f = fit(samples,'window_area',WALL,PLAN)
        f.update(kind='window_area',assembly=None,folds=verify(samples,'window_area',WALL,PLAN))
        f.update(summarize(f,WALL,PLAN))
        self.assertEqual(decide(f,WALL,PLAN,True)[0],'provisional')
        self.assertEqual(decide(f,WALL,PLAN,False)[0],'defer')
        self.assertEqual(decide(dict(f,votes=[1,3,3,3]),WALL,PLAN,True)[0],'defer')

    def test_three_separate_rankings(self):
        rows = [dict(name='a', outline=.9, depth=.4, appearance=.1),
                dict(name='b', outline=.7, depth=0., appearance=.8),
                dict(name='c', outline=.1, depth=.5, appearance=.4)]
        ranks = rank(rows)
        self.assertEqual([r[0] for r in ranks.values()], ['a', 'c', 'b'])
        self.assertNotIn('b', ranks['depth'])

    def test_median_outlier_and_tie(self):
        self.assertEqual(median([1., 2., 90.], [1., 1., .2]), 2.)
        self.assertEqual(median([1., 2.], [1., 1.]), 1.5)

    def test_cropped_side_abstains_and_door_floor_is_explicit(self):
        rows = [row([0, .2, 3, 4]), row([2, .1, 3, 4], weights=[0, 1, 1, 1])]
        rect, counts = combine(rows, 'door_candidate', -1.)
        self.assertEqual(rect, [0, -1., 3, 4])
        self.assertEqual(counts[0], 1)
        self.assertIsNone(combine(rows[1:], 'display', -1.)[0])

    def test_separate_window_extents(self):
        rect, _ = combine([row([-2., 0, .5, 1]), row([.1, 0, 2., 1], 'b')], 'window_area', -2)
        self.assertEqual(rect, [-2., 0, 2., 1])

    def test_ambiguous_assemblies_not_merged(self):
        tracks = [dict(id=k, kind='window_area') for k in 'abc']
        groups = list(jobs(dict(tracks=tracks, assemblies=[dict(tracks=['a','b']), dict(tracks=['a','c'])])))
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(support(g, a)[0] is None for g, a in groups))

    def test_frame_cannot_be_reused_for_another_opening(self):
        tracks = [dict(id=k, kind='window_area') for k in 'abcd']
        assemblies = [dict(tracks=list(keys), frame_id=0) for keys in ('ab','cd')]
        groups = list(jobs(dict(tracks=tracks, assemblies=assemblies)))
        self.assertEqual(len(groups), 4)
        self.assertTrue(all(a is None for _,a in groups))

    def test_storage_and_uncertain_support_deferred(self):
        track = dict(kind='storage_likely', members=[0, 1], wall_votes={'p': 2})
        self.assertIsNone(support([track], None)[0])
        track.update(kind='display', wall_votes={'p': 1, 'q': 1})
        self.assertIsNone(support([track], None)[0])

    def test_occlusion_abstains(self):
        s = sample('camera', 0.)
        s['hidden'][:] = True
        sides = evaluate(s, np.eye(3), [70, 68, 130, 132])
        self.assertTrue(all(e['hidden']==100 and e['visible']==0 and e['median_px'] is None for e in sides))

    def test_openings_never_use_object_depth(self):
        samples = [sample('a', 0.), sample('b', .4)]
        self.assertAlmostEqual(fit(samples, 'display', WALL, PLAN)['surface'], 2.88)
        self.assertEqual(fit(samples, 'door_candidate', WALL, PLAN)['surface'], 3.)

    def test_no_leak_from_target_or_near_duplicate(self):
        samples = [sample('a', 0.), sample('b', .01), sample('c', .5)]
        fold = verify(samples, 'display', WALL, PLAN)[0]
        self.assertEqual(fold['train'], ['c'])
        samples[0]['depth']['median'] = .9
        samples[1]['depth']['median'] = .7
        samples[0]['boundary'][:] = 100
        changed = verify(samples, 'display', WALL, PLAN)[0]
        self.assertEqual(fold['surface'], changed['surface'])
        self.assertEqual(fold['rect'], changed['rect'])
        self.assertEqual(verify(samples[:2], 'display', WALL, PLAN)[0]['status'], 'no_fit')

    def test_diagnostic_contract(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest('Install requirements-try4.txt')
        samples = [sample('a', 0.), sample('b', .5)]
        f = fit(samples, 'display', WALL, PLAN)
        f.update(kind='display', tracks=['t'], wall='wall', assembly=None, status='diagnostic',
                 folds=verify(samples, 'display', WALL, PLAN))
        f.update(summarize(f, WALL, PLAN))
        data = dict(schema_version='try4.fusion.1', decision='review_required', units='relative',
                    sources={k+'.json':'0'*64 for k in ['associations','wall_plan','plane_candidates']},
                    features=[f], deferred=[], singletons=[], excluded=[])
        links = dict(tracks=[dict(id='t', members=[0, 1], kind='display', wall_votes={'wall':2})],
                     observations=[dict(name=k, representative=1) for k in 'ab'], singletons=[], excluded=[])
        validate_fusion(data, links)
        with self.assertRaises(jsonschema.ValidationError):
            validate_fusion(dict(data, decision='proceed'), links)
        f['folds'][0]['train'] = ['a']
        with self.assertRaises(ValueError):
            validate_fusion(data, links)


class ShelfFront(unittest.TestCase):
    def trial(self, centers=(-1.6, -.8, 0, .8, 1.6), depths=(-.02, .03, -.001, .01, -.03),
              fronts=(.25,)*5, kind='shelving', wall=WALL):
        plan = dict(PLAN, cell_size=.3)
        samples = []
        for i, (x, depth, front) in enumerate(zip(centers, depths, fronts, strict=True)):
            s = sample(str(i), x, depth)
            s['depth'].update(p10=-.1, p90=front)
            samples.append(s)
        base = fit(samples, kind, wall, plan)
        base.update(kind=kind, folds=verify(samples, kind, wall, plan))
        base.update(summarize(base, wall, plan))
        return base, shelf_front(base, samples, wall, plan)

    def test_open_bays_recover_only_provisional_depth(self):
        base, alt = self.trial()
        self.assertEqual(decide(base, WALL, PLAN, False)[0], 'defer')
        self.assertEqual(decide(alt, WALL, PLAN, False)[0], 'provisional')
        self.assertEqual(alt['depth_hypothesis']['raw_offset'], base['offset'])
        self.assertAlmostEqual(alt['offset'], .25)
        self.assertGreater(alt['median_hit'], base['median_hit'])
        self.assertTrue(all(f['name'] not in f['train'] for f in alt['folds']))
        self.assertEqual(decide(dict(alt, offset=0), WALL, PLAN, False)[0], 'defer')

    def test_reject_displaced_or_unstable_support_and_other_classes(self):
        for options in [dict(depths=(-.06, -.08, -.07, .01, -.09)), dict(depths=(-.01,)*5),
                        dict(wall=dict(WALL, stable=False)), dict(kind='cabinet')]:
            with self.subTest(options=options):
                base, alt = self.trial(**options)
                self.assertIs(alt, base)

    def test_reject_sparse_front_or_no_transfer_improvement(self):
        for options in [dict(fronts=(-.01, .25, -.0005, .25, -.01)),
                        dict(centers=(-1.3, -.65, 0, .65, 1.3)), dict(fronts=(.45,)*5)]:
            with self.subTest(options=options):
                base, alt = self.trial(**options)
                self.assertIs(alt, base)


class Review(unittest.TestCase):
    def test_comparison_does_not_paint_original_or_target_mask(self):
        from try4_fusion_review import source_picture
        s = sample('source', 0.)
        image = np.zeros((200, 200, 3), np.uint8)
        mask = np.zeros((200, 200), np.uint8)
        cv.rectangle(mask, (70, 68), (130, 132), 255, -1)
        f = dict(rect=[-.8, -.8, .8, .8], surface=3.)
        fold = dict(f, rect=[-.5, -.5, .5, .5])
        crops = source_picture(image, mask, s['v']['P'], WALL, f, fold)
        self.assertFalse(crops['photo'].any())
        self.assertTrue(crops['mask'].any())
        self.assertFalse(np.array_equal(crops['test'], crops['fit']))
        unknown = source_picture(image, mask, s['v']['P'], WALL, f, {})
        np.testing.assert_array_equal(unknown['test'], crops['mask'])
