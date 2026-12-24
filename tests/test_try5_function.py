"""Check the public entry point without weights or room fixtures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import ValidationError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import reconstruction as api


class FunctionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/'src').symlink_to(api.ROOT/'src',target_is_directory=True)
        self.enterContext(patch.object(api,'ROOT',self.root))
        self.photos = self.root/'working photos'
        self.photos.mkdir()
        self.output = self.root/'data/runs/example/output_try4'
        (self.output/'job').mkdir(parents=True)
        self.report = dict(schema_version='try5.result.1',mode='fresh_alignment',
            preview='integrated_review.html',geometry='integrated_preview.json',
            alignment='integrated_alignment.json',status='job/status.json',manifest='job/manifest.json',
            capture_report='job/audit/capture_report.json',source_cameras='integrated_cameras.jpg',
            alternative='integrated_thin_check.json',units='relative',provisional_openings=True,
            decision='revise',review_only=True,connected=4,excluded=[],capture='review_required',
            provisional=[['A']],deferred=[['B']],rejected=['A'])
        self.geometry = dict(schema_version='try4.integrated.1',decision='review_only',units='relative',
            bounds=[0,0,5,3],floor=0,top=2,details={},adjustments=[],faces=[],
            tray=dict(source='default',profile={},radii={}),original_conflicts=[],clearance_risks=[],
            sources={k+'.json':'a'*64 for k in ('construction','architecture_studies','media_studies')},
            nodes=[dict(id='base',kind='floor',parent=None,boxes=[[0,0,-.2,5,3,0]])],
            audit=dict(collisions=0,pairs_checked=0,clear_openings=0))

    def write(self,output):
        step = dict(status='done',started=1,seconds=1,key='1'*64,files={'file':'2'*64})
        job = dict(schema_version='try5.job.1',run_id=output.parent.name,status='completed',quality='revise',
                   started=1,current=None,reused=[],steps={'review':step})
        (output/'job/status.json').write_text(json.dumps(job))
        (output/'result.json').write_text(json.dumps(self.report))
        (output/self.report['geometry']).write_text(json.dumps(self.geometry))
        (output/self.report['preview']).write_text('<html>Test preview</html>')

    def test_calls_always_start_fresh_and_keep_uncertainty(self):
        def runner(cmd,**kwargs):
            self.assertIn('--fresh',cmd)
            self.assertNotIn('--replay',cmd)
            self.assertNotIn('--resume',cmd)
            self.assertNotIn('--stop-after',cmd)
            self.assertEqual(cmd[cmd.index('--input')+1],self.photos.resolve())
            output = self.root/'data/runs'/cmd[cmd.index('--run-id')+1]/'output_try4'
            (output/'job').mkdir(parents=True)
            self.write(output)
            return api.subprocess.CompletedProcess(cmd,0)
        with patch.object(api.subprocess,'run',side_effect=runner):
            first = api.reconstruct_room(str(self.photos))
            second = api.reconstruct_room(self.photos)
        self.assertNotEqual(first.preview,second.preview)
        self.assertEqual(first.geometry,self.geometry)
        self.assertEqual(first.report,self.report)
        self.assertTrue(first.preview.is_file())

    def test_reject_replay_and_promoted_results(self):
        self.report['mode'] = 'recorded_alignment'
        self.write(self.output)
        with self.assertRaises(ValueError):
            api._load(self.output)
        self.report.update(mode='fresh_alignment',review_only=False)
        self.write(self.output)
        with self.assertRaises(ValidationError):
            api._load(self.output)

    def test_no_preview_for_collision_or_missing_file(self):
        self.geometry['audit']['collisions'] = 1
        self.write(self.output)
        with self.assertRaises(ValidationError):
            api._load(self.output)
        self.geometry['audit']['collisions'] = 0
        self.write(self.output)
        (self.output/self.report['preview']).unlink()
        with self.assertRaisesRegex(ValueError,'Missing offline'):
            api._load(self.output)
