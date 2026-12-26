"""Cross-camera identity fixtures with no room-dependent input."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from try4_associate import (assemblies, cluster, compare, corroborate, describe,
                             kind_of, observation_priority, splits, validate_result)


def nodes(names):
    return [dict(id=i,name=name,kind='door_candidate',representative=1,ids=[1],labels=['door'],
                 samples=200,walls={'plane':dict(rect=[0,0,1,2],stable=False)},outline='single_view',
                 decision=None,semantic={}) for i,name in enumerate(names)]


def candidate(a,b,score=.8,reason='candidate'):
    return dict(a=a,b=b,score=score,reason=reason)


def compare_masks(cut=False,visible=200,disjoint=False):
    a,b = nodes('ab')
    if cut:
        b['samples'] = 50
    if disjoint:
        b['walls']['other'] = b['walls'].pop('plane')
    rim = np.arange(200)<50
    full = np.ones(200,bool)
    x = dict(record=a,mask=full,border=rim,near=rim)
    y = dict(record=b,mask=rim if cut else full,border=rim,near=rim)
    coords = (np.arange(visible),)*2
    return compare(x,y,coords,coords,(np.arange(8),)*2)


class Association(unittest.TestCase):
    def test_supported_divided_frame_precedes_its_repeated_pane(self):
        pane = dict(kind='window_area',outline='repeated_shape',samples=120)
        frame = dict(pane,outline='partial_overlap',samples=240,cuts=[1],
                     outline_peers=[dict(name='elsewhere',proposal=1)])
        def first(a,b):
            return min([dict(record=a),dict(record=b)],key=observation_priority)['record']
        self.assertIs(first(pane,frame),frame)
        self.assertIs(first(frame,pane),frame)
        for change in [dict(cuts=[]),dict(outline_peers=[]),dict(kind='door_candidate')]:
            self.assertIs(first(dict(frame,**change),pane),pane)

    def test_missing_visibility_vetoes_features_and_wall(self):
        self.assertEqual(compare_masks(visible=9)['reason'],'low_visibility')
        self.assertEqual(compare_masks(disjoint=True)['reason'],'incompatible_planes')

    def test_frame_fill_can_differ(self):
        e = compare_masks(cut=True)
        self.assertEqual(e['cue'],'opening_rim')
        self.assertEqual(e['reason'],'candidate')

    def test_conflicting_chain(self):
        edges = [candidate(0,1),candidate(1,2),candidate(0,2,0,'visible_disagreement')]
        self.assertEqual(cluster(nodes('abc'),edges),[[0,1],[2]])
        self.assertEqual(edges[1]['reason'],'contradictory_chain')

    def test_different_objects_in_one_photo(self):
        edges = [candidate(0,1),candidate(1,2),candidate(2,3)]
        self.assertEqual(cluster(nodes('abca'),edges),[[0,1,2],[3]])
        self.assertEqual(edges[-1]['reason'],'same_photo_collision')

    def test_ambiguous_neighbors_abstain(self):
        edges = [candidate(0,1),candidate(0,2,.78)]
        self.assertEqual(cluster(nodes('abb'),edges),[[0],[1],[2]])

    def test_partial_requires_supported_triangle(self):
        weak = dict(reason='weak_overlap',planes={'p':.4},edge=.2,score=.51,
                    forward=dict(shared=80,iou=.7),reverse=dict(shared=80,iou=.7))
        edges = [dict(a=0,b=1,**weak),dict(a=0,b=2,**weak)]
        corroborate(edges)
        self.assertTrue(all(e['reason']=='weak_overlap' for e in edges))
        self.assertEqual(len(splits([[0],[1],[2]],edges,nodes('abc'))),2)
        edges.append(candidate(1,2))
        corroborate(edges)
        self.assertEqual(cluster(nodes('abc'),edges),[[0,1,2]])

    def test_label_and_bridge(self):
        rows = nodes('abc')
        for r in rows:
            r['kind'] = kind_of(['tv wall panel'],{'wall':1},None,None)
        edges = [dict(a=i,b=i+1,reason='linked',edge=.8,sift=0) for i in range(2)]
        t = describe('group',[0,1,2],rows,edges)
        self.assertEqual(t['bridges'],[1])
        self.assertEqual(t['kind'],'unclassified_patch')
        rows[0]['decision'] = 'tv_backing'
        self.assertEqual(describe('group',[0,1,2],rows,edges)['kind'],'tv_backing')

    def test_assembly_requires_other_views_and_divider(self):
        rows = nodes('abcde')
        for r in rows[3:]:
            r['walls']['plane']['rect'] = [1,0,2,2]
        tracks = [dict(id=str(g[0]),kind='window_area',members=g) for g in ([0,1,2],[3,4])]
        alt = dict(proposal=2,cuts=[],walls={'plane':dict(rect=[0,0,2,2],source='outline')})
        rows[0]['alternatives'] = [alt]
        self.assertFalse(assemblies(tracks,rows))
        alt['cuts'] = [1]
        self.assertEqual(assemblies(tracks,rows)[0]['support'],[2,2])
        rows[4]['walls'] = {}
        self.assertFalse(assemblies(tracks,rows))

    def test_independent_frame_requires_peer_cut_and_two_tracks(self):
        rows = nodes('abcde')
        for r in rows:
            r.update(kind='window_area',decision='window_area')
        for r in rows[2:4]:
            r['walls']['plane']['rect'] = [1,0,2,2]
        tracks = [dict(id=str(g[0]),kind='window_area',members=g) for g in ([0,1],[2,3])]
        frame = rows[-1]
        frame.update(cuts=[1],outline_peers=[dict(name='a',proposal=1)])
        frame['walls']['plane'].update(rect=[0,0,2,2],source='outline')
        edge = dict(a=0,b=4,reason='weak_overlap',forward=dict(shared=80),reverse=dict(shared=75))
        self.assertFalse(assemblies(tracks,rows))
        result, = assemblies(tracks,rows,[edge])
        self.assertEqual(result['support'],[2,2])
        self.assertEqual((result['frame_id'],result['frame_group']),(4,'0'))
        from try4_fuse import voting_views
        self.assertEqual(list(voting_views(tracks,result)),[(0,'0'),(1,'0'),(4,'0'),(2,'2'),(3,'2')])
        self.assertEqual(tracks[0]['members'],[0,1])
        self.assertFalse(assemblies(tracks,rows,[dict(edge,reverse=dict(shared=10))]))
        self.assertFalse(assemblies(tracks,rows,[edge,dict(edge,a=3,reason='visible_disagreement')]))
        self.assertFalse(assemblies(tracks[:1],rows))
        for change in [dict(name='b'),dict(cuts=[.1]),dict(outline_peers=[]),
                       dict(decision='unresolved'),dict(walls={}),
                       dict(outline_peers=[dict(name='a',proposal=3)])]:
            self.assertFalse(assemblies(tracks,rows[:-1]+[dict(frame,**change)],[edge]))

    def test_diagnostic_contract(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("Install requirements-try4.txt")
        files = 'camera_initial correspondence_report camera_calibration image_transforms segmentation_evidence consensus outline_hypotheses wall_plan'
        rows = nodes('ab')
        edges = [compare_masks()]
        cluster(rows,edges)
        d = dict(schema_version='try4.associations.1',decision='review_required',observations=rows,
                 sources={k+'.json':'0'*64 for k in files.split()},omitted={},excluded=[],
                 tracks=[describe('a',[0,1],rows,edges)],singletons=[],pairs=edges,assemblies=[],possible_splits=[])
        validate_result(d)
        with self.assertRaises(jsonschema.ValidationError):
            validate_result(dict(d,decision='proceed'))
        with self.assertRaises(ValueError):
            validate_result(dict(d,excluded=['a']))
        with self.assertRaises(ValueError):
            validate_result(dict(d,tracks=[],singletons=[0,1]))


class Review(unittest.TestCase):
    def test_singleton_gallery_is_offline_and_escaped(self):
        from tempfile import TemporaryDirectory
        from try4_track_review import write_review
        rows = nodes(['<untrusted>'])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            (out/'associations.json').write_text('{}')
            data = dict(observations=rows,pairs=[],tracks=[],singletons=[0],excluded=[],
                        assemblies=[],possible_splits=[],omitted={rows[0]['name']:[]})
            write_review(out,data,{0:np.zeros((8,8,3),np.uint8)})
            html = (out/'association_review.html').read_text()
            self.assertNotIn('<untrusted>',html)
            self.assertIn('&lt;untrusted&gt;',html)
            self.assertIn('data:image/jpeg;base64,',html)
            self.assertIn('evaluation_only:true',html)
