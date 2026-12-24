"""Local room upload contract, exercised without a listening socket or model weights."""
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import room_ui as ui


def picture(color):
    photo = BytesIO()
    Image.new('RGB', (12, 9), color).save(photo, format='PNG')
    return photo.getvalue()


def multipart(photos):
    # Equal names with directory components cannot choose server paths or overwrite each other.
    header = (b'--example\r\nContent-Disposition: form-data; name="photos"; '
              b'filename="../../same.jpg"\r\nContent-Type: image/jpeg\r\n\r\n')
    return b''.join(header + data + b'\r\n' for data in photos) + b'--example--\r\n'


class UploadTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.object(ui, 'RUNS', self.root))
        self.enterContext(patch.object(ui.Handler, 'log_message'))
        self.scans = ui.Scans()
        self.job = 'try5-123456abcdef'
        self.url = '/api/jobs/'+self.job
        self.photos = [picture(x) for x in ['red', 'blue', 'yellow']]

    def request(self, path='/api/jobs', photos=None, host='127.0.0.1:8765', origin=None, extra=''):
        method = 'GET' if photos is None else 'POST'
        payload = b'' if photos is None else multipart(photos)
        if origin:
            extra += f'Origin: {origin}\r\n'
        data = (f'{method} {path} HTTP/1.0\r\nHost: {host}\r\n{extra}'
                'X-Room-Upload: 1\r\nContent-Type: multipart/form-data; boundary=example\r\n'
                f'Content-Length: {len(payload)}\r\n\r\n').encode()+payload
        output = BytesIO()
        socket = SimpleNamespace(makefile=lambda *args:BytesIO(data), sendall=output.write,
                                 settimeout=lambda seconds:None)
        ui.Handler(socket, ('127.0.0.1',123), SimpleNamespace(server_port=8765, scans=self.scans))
        headers, body = output.getvalue().split(b'\r\n\r\n',1)
        return int(headers.split()[1]), body

    def test_reject_before_inference(self):
        with patch.object(ui.reconstruction, 'reconstruct_room') as worker:
            for photos in [self.photos[:2], self.photos + [b'bad']]:
                code, message = self.request(photos=photos)
                self.assertEqual(code, 400)
                self.assertIn('error', json.loads(message))
                self.assertFalse(self.scans.busy.locked())
            worker.assert_not_called()

    def test_heic_uses_existing_converter_in_an_isolated_folder(self):
        data = b'\x00\x00\x00\x18ftypheic' + b'payload'
        body = multipart([data, *self.photos[1:]]).replace(b'same.jpg', b'original.HEIC')
        converted = []
        def convert(source, dest):
            self.assertEqual(source.read_bytes(), data)
            self.assertEqual(source.name, 'upload.heic')
            self.assertNotEqual(dest.parent, self.root)
            dest.write_bytes(self.photos[0])
            converted.append(source)
        with patch.object(ui, 'convert_or_copy', convert):
            ui.unpack('multipart/form-data; boundary=example', body, self.root)
        self.assertEqual(len(converted), 1)
        self.assertFalse(converted[0].exists())
        self.assertEqual([p.read_bytes() for p in sorted(self.root.iterdir())], self.photos)

    def test_stale_status_does_not_poll_forever(self):
        import fcntl
        job = ui.output_for(self.job)/'job'
        job.mkdir(parents=True)
        (job/'status.json').write_text(json.dumps(dict(run_id=self.job, status='running',
            current='align', started=1, steps={})))
        with (job/'lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(json.loads(self.request(self.url)[1])['status'], 'running')
        self.assertEqual(json.loads(self.request(self.url)[1])['status'], 'interrupted')

    def test_loopback_and_fixed_routes_only(self):
        self.assertEqual(self.request(host='outside.invalid')[0],403)
        self.assertEqual(self.request(photos=self.photos, origin='https://outside.invalid')[0],403)
        for path in ['/../AGENTS.md', self.url+'/job/status.json', self.url+'/geometry', '/api/jobs/../../viewer']:
            self.assertEqual(self.request(path)[0],404)

    def test_local_file_entry_only_opens_the_landing_page(self):
        cross = 'Sec-Fetch-Site: cross-site\r\n'
        nav = cross+'Sec-Fetch-Mode: navigate\r\nSec-Fetch-Dest: document\r\n'
        code, html = self.request('/', extra=nav)
        self.assertEqual(code, 200)
        self.assertIn(b'href="./style.css"', html)
        self.assertIn(b'src="./app.js"', html)
        self.assertEqual(self.request('/', extra=cross)[0], 403)
        self.assertEqual(self.request('/', host='outside.invalid', extra=nav)[0], 403)
        self.assertEqual(self.request('/', extra=nav.replace('document','iframe'))[0], 403)
        self.assertEqual(self.request(extra=nav)[0], 403)
        self.assertEqual(self.request(self.url+'/viewer', extra=nav)[0], 403)
        self.assertEqual(self.request(photos=self.photos, extra=nav)[0], 403)

    def test_worker_receives_original_bytes_progress_and_exclusive_access(self):
        finish = Event()
        seen = []
        def worker(photos, on_start):
            seen.extend(f.read_bytes() for f in sorted(Path(photos).iterdir()))
            on_start(self.job)
            finish.wait(5)
        with patch.object(ui.reconstruction, 'reconstruct_room',worker):
            try:
                status, body = self.request(photos=self.photos)
                self.assertEqual(status,202)
                self.assertEqual(json.loads(body)['id'],self.job)
                self.assertEqual(seen,self.photos)
                self.assertEqual(json.loads(self.request()[1])['active']['count'],3)
                self.assertEqual(self.request(photos=self.photos)[0],409)
                out = ui.output_for(self.job)
                (out/'job').mkdir(parents=True)
                (out/'job/status.json').write_text(json.dumps(dict(run_id=self.job, status='running',
                    current='align', started=1, steps=dict(intake=dict(status='done'),align=dict(status='running')))))
                self.assertEqual(json.loads(self.request(self.url)[1])['done'],1)
                self.assertEqual(self.request(self.url+'/viewer')[0],404)
            finally:
                finish.set()
            self.assertTrue(self.scans.busy.acquire(timeout=2))
            self.scans.busy.release()

    def test_completed_needs_a_valid_fresh_result(self):
        out = ui.output_for(self.job)
        (out/'job').mkdir(parents=True)
        (out/'job/status.json').write_text(json.dumps(dict(run_id=self.job, status='completed',
            current=None, started=1, steps={})))
        (out/'result.json').write_text('{}')
        (out/'integrated_review.html').write_text('unverified')
        self.assertEqual(json.loads(self.request()[1])['history'],[])
        self.assertEqual(self.request(self.url+'/viewer')[0],404)
