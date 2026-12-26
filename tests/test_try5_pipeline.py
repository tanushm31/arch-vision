"""Exercise the job boundary without model weights or development-room files."""
from argparse import Namespace
import csv
from contextlib import redirect_stdout
import io
import sys
import unittest
from unittest.mock import patch

import test_try5_replay
import reconstruct as pipeline
from try5_reports import openings
from try5_replay import read, write


class Pipeline(unittest.TestCase):
    def setUp(self):
        fixture = test_try5_replay.Replay()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.args = Namespace(run_id='trial', input=fixture.images, replay=fixture.record,
                              geometry_python=sys.executable, device='cpu', stop_after='publish', resume=False)
        runs = fixture.root/'jobs'
        self.out = runs/'trial/output_try4'
        steps = [pipeline.STEPS[0], ('measure','try4_pixels',(),('measured.json',)),
                 ('publish','try4_planes',(),('scene.json',))]
        self.enterContext(patch.object(pipeline,'RUNS',runs))
        self.enterContext(patch.object(pipeline,'STEPS',steps))
        self.enterContext(patch.object(pipeline,'runtime',return_value='test'))
        self.worker = self.enterContext(patch.object(pipeline.subprocess,'run',side_effect=self.produce))
        self.enterContext(redirect_stdout(io.StringIO()))

    def produce(self,cmd,**kwargs):
        room = cmd[3]
        self.assertTrue((room/'input/images').is_dir())
        self.assertFalse((room/'output_try3/room_feedback.json').exists())
        dest = 'measured.json' if cmd[2].stem=='try4_pixels' else 'scene.json'
        write(room/'output_try4'/dest,dict(schema_version='test.1'))

    def job(self):
        job = read(self.out/'job/status.json')
        pipeline.CONTRACT.validate(job)
        return job

    def test_unplaced_opening_retains_evidence_without_geometry(self):
        self.out.mkdir(parents=True)
        write(self.out/'associations.json',dict(tracks=[dict(id='w',members=[0,1])],
                                               observations=[dict(name='a'),dict(name='b')]))
        write(self.out/'surface_fusion.json',dict(features=[],deferred=[
            dict(kind='window_area',tracks=['w'],reason='ambiguous_wall')]))
        write(self.out/'construction_input.json',dict(decisions=[]))
        write(self.out/'integrated_alignment.json',dict(records=[]))
        row, = openings(self.out)['hypotheses']
        self.assertEqual(row['views'],['a','b'])
        self.assertEqual(row['reason'],'ambiguous_wall')
        self.assertEqual(row['geometry'],'defer')
        self.assertEqual(row['placement'],'unscored')

    def test_resume_after_interrupt(self):
        self.worker.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            pipeline.run(self.args)
        self.assertEqual(self.job()['steps']['measure']['status'],'interrupted')
        self.worker.side_effect = self.produce
        self.args.resume = True
        pipeline.run(self.args)
        self.assertEqual(self.job()['reused'],['intake'])
        self.assertEqual(self.job()['status'],'paused')
        self.assertEqual(len(list((self.out/'job/attempts').glob('*.json'))),1)
        with (self.out/'job/timings.csv').open() as stream:
            failed, resumed = csv.DictReader(stream)
        self.assertEqual(failed['status'],'interrupted')
        self.assertEqual(resumed['reused'],'1')
        self.assertEqual(resumed['intake_s'],'')
        self.assertEqual(resumed['device'],'cpu')
        self.assertTrue(resumed['measure_s'] and resumed['elapsed_s'])
        pipeline.run(self.args)
        self.assertEqual(self.job()['reused'],['intake','measure','publish'])

    def test_corruption_invalidates_downstream_even_if_repair_is_identical(self):
        pipeline.run(self.args)
        (self.out/'measured.json').write_text('corrupt')
        self.args.resume = True
        self.args.stop_after = 'measure'
        pipeline.run(self.args)
        self.assertEqual(self.job()['reused'],['intake'])
        self.assertNotIn('publish',self.job()['steps'])
        self.assertFalse((self.out/'scene.json').exists())
        self.args.stop_after = 'publish'
        pipeline.run(self.args)
        self.assertEqual(self.job()['reused'],['intake','measure'])
        self.assertTrue((self.out/'scene.json').is_file())

    def test_staged_photo_repaired_and_changed_recording_refused(self):
        pipeline.run(self.args)
        staged = self.out/'job/recorded/input/images/first.png'
        staged.write_bytes(b'wrong')
        self.args.resume = True
        pipeline.run(self.args)
        self.assertEqual(self.job()['reused'],[])
        self.assertEqual(staged.read_bytes(),(self.args.input/'first.png').read_bytes())
        meta = self.args.replay/'alignment/alignment_metadata.json'
        meta.write_text(meta.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'alignment changed'):
            pipeline.run(self.args)
        self.assertEqual(self.job()['status'],'failed')
        self.assertEqual(self.job()['current'],'preflight')

    def test_workspace_isolation(self):
        pipeline.run(self.args)
        with self.assertRaises(FileExistsError):
            pipeline.run(self.args)
        self.args.run_id = '../escape'
        with self.assertRaisesRegex(ValueError,'simple run ID'):
            pipeline.run(self.args)
        self.assertEqual(self.job()['status'],'paused')

    def test_result_cannot_promote_a_completed_preview(self):
        pipeline.run(self.args)
        (self.out/'job/audit').mkdir()
        write(self.out/'job/audit/capture_report.json',dict(status='review_required'))
        write(self.out/'construction_input.json',dict(provisional_openings=True,decisions=[
            dict(tracks=['a'],status='provisional'),dict(tracks=['b'],status='defer')]))
        write(self.out/'integrated_alignment.json',dict(decision='revise',views=[{}],excluded=[],
              records=[dict(id='a',result='reject')]))
        result = pipeline.summary(self.out)
        pipeline.CONTRACT.validate(result)
        self.assertEqual(result['rejected'],['a'])
        self.assertEqual(result['deferred'],[['b']])
        self.assertFalse(pipeline.CONTRACT.is_valid(dict(result,review_only=False)))
        job = dict(self.job(),status='completed',quality='revise',current=None)
        pipeline.CONTRACT.validate(job)
        job['steps']['measure']['status'] = 'failed'
        self.assertFalse(pipeline.CONTRACT.is_valid(job))

    def test_comparison_allows_only_source_digest_changes(self):
        from verify_try5 import compare_record
        pipeline.run(self.args)
        first,second = self.out/'a.json',self.out/'b.json'
        write(first,dict(sources={'input':'old'},geometry=[1]))
        write(second,dict(sources={'input':'new'},geometry=[1]))
        compare_record(first,second)
        write(second,dict(sources={'different':'new'},geometry=[1]))
        with self.assertRaisesRegex(ValueError,'source names'):
            compare_record(first,second)
        write(second,dict(sources={'input':'new'},geometry=[2]))
        with self.assertRaisesRegex(ValueError,'Changed reconstruction'):
            compare_record(first,second)
