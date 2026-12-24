"""Loopback-only upload and review app. No inference or fitting logic lives here."""
import argparse
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from queue import Queue
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
import traceback

from PIL import Image
from jsonschema import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import reconstruction
from prepare_room import convert_or_copy
from reconstruct import workflow

RUNS = ROOT/'data/runs'
WEB = ROOT/'viewer'
RUN_ID = r'try5-[0-9a-f]{12}'
MAX_BODY = 256 * 1024 * 1024
STAGES = [step[0] for step in workflow(True)]
OUTPUTS = {
    'viewer': ('integrated_review.html', 'text/html; charset=utf-8'),
    'geometry': ('integrated_preview.json', 'application/json'),
    'report': ('result.json', 'application/json'),
    'photos': ('integrated_cameras.jpg', 'image/jpeg'),
}


def working_photo(part, index):
    data = part.get_payload(decode=True)
    suffix = Path(part.get_filename('')).suffix.lower()
    # Some browsers already transcode the file before sending it.
    if suffix in ('.heic', '.heif') and data[4:8] == b'ftyp':
        with TemporaryDirectory(prefix='room-convert-') as path:
            source = Path(path)/('upload'+suffix)
            dest = Path(path)/'working.jpg'
            source.write_bytes(data)
            try:
                convert_or_copy(source, dest)
                data = dest.read_bytes()
            except (OSError, RuntimeError, subprocess.CalledProcessError):
                raise ValueError(f'Could not convert photo {index}. Export it as a still JPEG and retry.') from None
    return data


def unpack(content_type, body, folder):
    """Read a browser FormData submission. Never use client-provided names as paths."""
    if not content_type.startswith('multipart/form-data;') or '\n' in content_type or '\r' in content_type:
        raise ValueError('Choose photos using the upload form.')
    message = BytesParser().parsebytes(b'Content-Type: '+content_type.encode('latin1')+b'\r\n\r\n'+body)
    if message.defects or not message.is_multipart() or message.get_content_type() != 'multipart/form-data':
        raise ValueError('Incomplete upload. Please select the photos again.')
    parts = message.get_payload()
    if len(parts) < 3:
        raise ValueError('Choose at least three overlapping photos of one room.')
    formats = {'JPEG': 'jpg', 'PNG': 'png', 'WEBP': 'webp'}
    for i, part in enumerate(parts, 1):
        if part.get_param('name', header='content-disposition') != 'photos' or part.is_multipart():
            raise ValueError('Only photo files can be uploaded.')
        data = working_photo(part, i)
        try:
            with Image.open(BytesIO(data), formats=list(formats)) as photo:
                if photo.width * photo.height > Image.MAX_IMAGE_PIXELS or getattr(photo, 'is_animated', False):
                    raise ValueError()
                suffix = formats[photo.format]
                photo.load()
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            raise ValueError(f'Photo {i} could not be read. Use a still JPEG, PNG or WebP.') from None
        (folder/f'photo_{i:06d}.{suffix}').write_bytes(data)
    return len(parts)


def read(path):
    return json.loads(path.read_text())


def output_for(run):
    if not re.fullmatch(RUN_ID, run):
        raise FileNotFoundError()
    out = RUNS/run/'output_try4'
    if out.parent.is_symlink() or out.is_symlink():
        raise FileNotFoundError()
    return out


class Scans:
    def __init__(self):
        self.busy = Lock()
        self.active = None
        self.errors = {}

    def start(self, folder, count):
        # The worker owns the temporary upload and lock until the public call returns.
        started = Queue()

        def register(run):
            self.active = dict(id=run, count=count, status='running', current='preflight', done=0)
            started.put(run)

        def worker():
            try:
                reconstruction.reconstruct_room(folder.name, on_start=register)
            except Exception as error:
                traceback.print_exc()
                if self.active:
                    self.errors[self.active['id']] = ('coverage' if isinstance(error, reconstruction.InsufficientEvidence)
                                                      else 'worker')
                else:
                    started.put(None)
            finally:
                self.active = None
                self.busy.release()
                folder.cleanup()

        Thread(target=worker, name='room-worker').start()
        return started.get()

    def describe(self, run):
        out = output_for(run)
        active = self.active
        status = out/'job/status.json'
        if not status.is_file():
            if active and active['id'] == run:
                return active
            if run in self.errors:
                return dict(id=run, status='failed', current='startup')
            raise FileNotFoundError()
        job = read(status)
        if job['run_id'] != run:
            raise FileNotFoundError()
        meta = out/'job/manifest.json'
        count = len(read(meta)['photos']) if meta.is_file() else (active or {}).get('count', 0)
        row = dict(id=run, status=job['status'], current=job['current'], count=count,
                   started=job['started'], done=sum(s['status']=='done' for s in job['steps'].values()))
        if run in self.errors:
            row.update(status='failed', error=self.errors[run])
        elif row['status']=='running' and (not active or active['id'] != run):
            # A force-quit can leave a running status on disk after the worker has gone.
            import fcntl
            lock = out/'job/lock'
            if lock.is_file():
                with lock.open() as handle:
                    try:
                        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        row.update(status='interrupted')
        elif row['status']=='completed':
            room = reconstruction._load(out)
            row.update(decision=room.report['decision'], connected=room.report['connected'],
                       rejected=len(room.report['rejected']), risks=len(room.geometry['clearance_risks']))
        return row

    def history(self):
        rows = []
        for directory in RUNS.glob('try5-*/output_try4/result.json'):
            run = directory.parents[1].name
            if re.fullmatch(RUN_ID, run):
                try:
                    row = self.describe(run)
                    if row['status']=='completed':
                        rows.append(row)
                except (OSError, ValueError, KeyError, ValidationError):
                    continue
        return sorted(rows, key=lambda r: r['started'], reverse=True)


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        port = self.server.server_port
        host = self.headers.get('Host')
        # Browsers mark a link from file:// as cross-site. Only the static
        # landing document can be reached this way, never a scan or upload.
        landing = (self.command == 'GET' and self.path == '/'
                   and self.headers.get('Sec-Fetch-Mode') == 'navigate'
                   and self.headers.get('Sec-Fetch-Dest') == 'document')
        if (host not in (f'127.0.0.1:{port}', f'localhost:{port}')
                or self.headers.get('Origin', 'http://'+host) != 'http://'+host
                or (self.headers.get('Sec-Fetch-Site') == 'cross-site' and not landing)):
            self.send_error(403)
            return False
        return True

    def headers_for(self, status, mime, size):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')

    def reply(self, data, code=200):
        payload = json.dumps(data).encode()
        self.headers_for(code, 'application/json', len(payload))
        self.end_headers()
        self.wfile.write(payload)

    def file(self, path, mime, download=None):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError()
        with path.open('rb') as source:
            self.headers_for(200, mime, path.stat().st_size)
            if download:
                self.send_header('Content-Disposition', f'attachment; filename="{download}"')
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)

    def do_GET(self):
        if not self.allowed():
            return
        scans = self.server.scans
        try:
            if self.path == '/':
                return self.file(WEB/'index.html', 'text/html; charset=utf-8')
            if self.path in ('/app.js', '/style.css'):
                return self.file(WEB/self.path[1:], 'text/javascript' if self.path.endswith('js') else 'text/css')
            if self.path == '/api/jobs':
                return self.reply(dict(history=scans.history(), active=scans.active, stages=STAGES))
            match = re.fullmatch(r'/api/jobs/('+RUN_ID+r')(?:/(viewer|geometry|report|photos|offline))?', self.path)
            if not match:
                raise FileNotFoundError()
            run, kind = match.groups()
            row = scans.describe(run)
            if not kind:
                return self.reply(row)
            if row['status'] != 'completed':
                raise FileNotFoundError()
            name, mime = OUTPUTS['viewer' if kind=='offline' else kind]
            return self.file(output_for(run)/name, mime, run+'-'+name if kind in ('offline','geometry','report') else None)
        except (FileNotFoundError, KeyError, ValueError, ValidationError):
            self.reply(dict(error='Scan or file unavailable.'), 404)

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != '/api/jobs' or self.headers.get('X-Room-Upload') != '1':
            return self.reply(dict(error='Use the local upload page.'), 400)
        scans = self.server.scans
        if not scans.busy.acquire(blocking=False):
            return self.reply(dict(error='Another scan is running. Wait for it to finish.'), 409)
        folder = None
        submitted = False
        try:
            folder = TemporaryDirectory(prefix='room-photos-')
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BODY:
                return self.reply(dict(error='Choose photos totaling less than 256 MB.'), 413)
            self.connection.settimeout(90)
            count = unpack(self.headers.get('Content-Type',''), self.rfile.read(length), Path(folder.name))
            run = scans.start(folder, count)
            submitted = True
        except (ValueError, OSError) as error:
            return self.reply(dict(error=str(error)), 400)
        finally:
            if not submitted:
                scans.busy.release()
                if folder:
                    folder.cleanup()
        if not run:
            return self.reply(dict(error='The reconstruction worker could not start.'), 500)
        self.reply(dict(id=run), 202)


def serve(port, open_browser=False):
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        server.scans = Scans()
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'ArchVision  {url}', flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true', help='Open the app in the default browser')
    args = parser.parse_args()
    try:
        serve(args.port, args.open)
    except KeyboardInterrupt:
        print('Stopped the local server.')
