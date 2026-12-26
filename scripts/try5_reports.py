"""Read-only diagnostics for a room job. No fitted values feed inference."""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def openings(out):
    """Track existence evidence separately from construction and camera checks."""
    a = read(out/'associations.json')
    fusion = read(out/'surface_fusion.json')
    gate = read(out/'construction_input.json')
    records = read(out/'integrated_alignment.json')['records']
    tracks = {t['id']: t for t in a['tracks']}
    decisions = {tuple(d['tracks']): d for d in gate['decisions']}
    checks = {r['id']: r['result'] for r in records}
    rows = []
    for f in fusion['features'] + fusion['deferred']:
        if f['kind'] not in ('door_candidate', 'window_area'):
            continue
        keys = f['tracks']
        decision = decisions.get(tuple(keys), {})
        views = {a['observations'][i]['name'] for key in keys for i in tracks[key]['members']}
        if f.get('assembly'):
            views.add(f['assembly']['name'])
        rows.append(dict(kind=f['kind'], tracks=keys, views=sorted(views),
                         geometry=decision.get('status', 'defer'),
                         reason=decision.get('reason', f.get('reason')),
                         placement=checks.get('+'.join(keys), 'unscored'),
                         wall=f.get('wall'), flags=f.get('flags', [])))
    return dict(schema_version='try5.openings.1', review_only=True, hypotheses=rows)


def attempts(out):
    """One row per invocation. Old stage durations survive resume in status.json."""
    folder = out/'job'
    manifest = folder/'manifest.json'
    identity = read(manifest) if manifest.exists() else {}
    photos = identity.get('photos', {})
    key = hashlib.sha256(json.dumps(sorted(photos.values())).encode()).hexdigest()[:16]
    for path in [*sorted((folder/'attempts').glob('*.json')), folder/'status.json']:
        if path.name.endswith('-result.json'):
            continue
        job = read(path)
        started = job['started']
        times = {k: s['seconds'] for k,s in job['steps'].items()
                 if k not in job['reused'] and s['started'] >= started and 'seconds' in s}
        slow = max(times, key=times.get, default=None)
        device = job.get('inference_device')
        if not device and path.name=='status.json' and (out/'semantic.json').is_file():
            device = read(out/'semantic.json').get('device')
        yield dict(run=job['run_id'], started_utc=datetime.fromtimestamp(started, timezone.utc).isoformat(),
                   photoset=key if photos else None, photos=len(photos), mode=identity.get('version'),
                   device=device, status=job['status'], verdict=job.get('quality'),
                   elapsed_s=job.get('elapsed_seconds'), reused=len(job['reused']),
                   slowest=slow, slowest_s=times.get(slow),
                   **{k+'_s':v for k,v in times.items()})


def report(outputs, stream):
    rows = [r for out in outputs for r in attempts(out)]
    columns = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r:r['started_utc']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outputs', nargs='*', type=Path, help='output_try4 folders, defaults to all Try 5 jobs')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]/'data/runs'
    report(args.outputs or [p.parent.parent for p in sorted(root.glob('*/output_try4/job/status.json'))], sys.stdout)
