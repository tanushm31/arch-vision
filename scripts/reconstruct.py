"""Reconstruct a diagnostic room from photos with fresh or recorded alignment."""
import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid
from importlib.metadata import version

from jsonschema import Draft202012Validator, ValidationError

from try4_pixels import read
from try4_weights import MODELS, ROOT as WEIGHTS
from try5_replay import digest, inspect, stage, write
from try5_photos import freeze, inspect_photos
from try5_reports import openings, report

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
RUNS = ROOT/'data/runs'
SCHEMA = read(ROOT/'src/schemas/try5_job.schema.json')
Draft202012Validator.check_schema(SCHEMA)
CONTRACT = Draft202012Validator(SCHEMA)
# Name, script, arguments after room, required checkpoint outputs.
STEPS = [
    ('intake',None,(),('job/recorded',)),
    ('capture','audit_capture',(),('job/audit',)),
    ('pixels','try4_pixels',(),('image_transforms.json','processed','valid_depth_masks')),
    ('cameras','try4_cameras',(),('camera_initial.json','initial_report.json','camera_calibration.json','correspondence_report.json')),
    ('planes','try4_planes',(),('plane_candidates.json',)),
    ('semantic','try4_segment',('semantic',),('semantic.json','semantic','confidence')),
    ('detector','try4_segment',('detector',),('detector.json',)),
    ('mask','try4_segment',('mask',),('mask.json','instances')),
    ('evidence','try4_review',('--no-launcher',),('segmentation_evidence.json',)),
    ('consensus','try4_consensus',(),('consensus.json',)),
    ('outlines','try4_outlines',(),('outline_hypotheses.json',)),
    ('walls','try4_walls',(),('wall_plan.json',)),
    ('associate','try4_associate',(),('associations.json',)),
    ('fuse','try4_fuse',(),('surface_fusion.json',)),
    ('handoff','try4_handoff',('--provisional-openings',),('construction_input.json',)),
    ('construct','try4_construct',(),('construction.json',)),
    ('alignment','try4_alignment',(),('camera_alignment.json',)),
    ('architecture','try4_architecture',(),('architecture_studies.json',)),
    ('media','try4_media_review',(),('media_studies.json','media_review.html')),
    ('integrate','try4_integrate',(),('integrated_preview.json',)),
    ('review','try4_integrated_review',(),('integrated_alignment.json','integrated_thin_check.json',
                                          'integrated_review.html','integrated_cameras.jpg')),
]


def workflow(fresh):
    if not fresh:
        return STEPS
    return [('intake',None,(),('job/input',)), STEPS[1],
            ('align','try5_align',(),('alignment',)), *STEPS[2:]]


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def publish(path,data):
    CONTRACT.validate(data)
    write(path,data)


def code_files(script):
    pending,files = [script],{}
    while pending:
        name = pending.pop()
        if name in files:
            continue
        path = SCRIPTS/(name+'.py')
        files[name] = digest(path)
        page = path.with_suffix('.html')
        if page.is_file():
            files[page.name] = digest(page)
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n,ast.ImportFrom) and n.module and n.module.startswith('try4_'):
                pending.append(n.module)
            if isinstance(n,ast.Import):
                pending.extend(k.name for k in n.names if k.name.startswith('try4_'))
    if script in ('try4_media_review','try4_integrated_review'):
        files['orbit'] = digest(SCRIPTS/'try4_orbit.js')
    return files


def inventory(out,outputs):
    hashes = {}
    for name in outputs:
        path = out/name
        if path.is_symlink():
            raise ValueError('Linked output '+name)
        files = sorted(p for p in path.rglob('*') if p.is_file() or p.is_symlink()) if path.is_dir() else [path]
        if not files:
            raise ValueError('Empty output '+name)
        for f in files:
            if f.is_symlink():
                raise ValueError('Linked file '+str(f))
            if not f.stat().st_size:
                raise ValueError('Empty file '+str(f))
            hashes[str(f.relative_to(out))] = digest(f)
    return hashes


def cached(out,outputs,record,key):
    if not record or record['status']!='done' or record['key']!=key:
        return False
    try:
        if record['files']!=inventory(out,outputs):
            return False
        # A checkpoint revision alone does not fix the inference runtime.
        if outputs[0] in {name+'.json' for name in MODELS}:
            result = read(out/outputs[0])
            return all(result[p]==version(p) for p in ('torch','transformers'))
        return True
    except (OSError,ValueError):
        return False


def runtime(exe):
    probe = 'import cv2, numpy, sys;print(sys.executable, sys.version, cv2.__version__, numpy.__version__)'
    return subprocess.check_output([exe,'-c',probe],text=True).strip()


def verify_step(out,name,outputs,identity):
    for file in outputs:
        if file.endswith('.json'):
            data = read(out/file)
            if not data.get('schema_version'):
                raise ValueError('Unversioned artifact '+file)
            for source,expected in data.get('sources',{}).items():
                if Path(source).name!=source or digest(out/source)!=expected:
                    raise ValueError('Stale source '+source+' in '+file)
    if name=='capture':
        report = read(out/'job/audit/capture_report.json')
        if (len(report['images'])!=len(identity['photos']) or
                {r['filename']:r['sha256'] for r in report['images']}!=identity['photos']):
            raise ValueError('Capture file mismatch')
    if name=='intake':
        original = out/outputs[0]/('images' if identity['version']=='try5.photos.1' else 'input/images')
        if any(digest(original/k)!=v for k,v in identity['photos'].items()):
            raise ValueError('Changed working photos')
    if name=='align':
        from try5_align import validate
        validate(out/'alignment',identity['photos'])
    if name=='pixels' and identity['version']=='try5.photos.1':
        cameras = read(out/'alignment/alignment_metadata.json')['cameras']
        for row,cam in zip(read(out/'image_transforms.json')['images'],cameras,strict=True):
            if any(row[k]!=cam[k] for k in ('source_wh','transport_wh','map_wh','original_to_map','valid')):
                raise ValueError('Pixel handoff disagrees with fresh alignment')
    if name in ('pixels','cameras','planes','evidence'):
        from try4_validate import run
        run(out,('pixels','cameras','planes','evidence').index(name)+1)
    if name in MODELS:
        from try4_review import validate
        validate(out,name)
    if name=='review':
        from try4_alignment import validate_alignment
        for file in outputs[:2]:
            data = read(out/file)
            validate_alignment(data)
            names = [v['name'] for v in data['views']+data['excluded']]
            if sorted(names)!=sorted(identity['photos']):
                raise ValueError('Incomplete camera accounting')
            if any(v['photo_sha256']!=identity['photos'][v['name']] for v in data['views']):
                raise ValueError('Alignment scored a different photo')


def summary(out,mode='recorded_alignment'):
    data = read(out/'integrated_alignment.json')
    gate = read(out/'construction_input.json')
    return dict(schema_version='try5.result.1',mode=mode,preview='integrated_review.html',
                geometry='integrated_preview.json',alignment='integrated_alignment.json',
                status='job/status.json',manifest='job/manifest.json',capture_report='job/audit/capture_report.json',
                source_cameras='integrated_cameras.jpg',alternative='integrated_thin_check.json',
                units='relative',provisional_openings=gate['provisional_openings'],
                decision=data['decision'],review_only=True,connected=len(data['views']),
                excluded=data['excluded'],capture=read(out/'job/audit/capture_report.json')['status'],
                provisional=[r['tracks'] for r in gate['decisions'] if r['status']=='provisional'],
                deferred=[r['tracks'] for r in gate['decisions'] if r['status']=='defer'],
                rejected=[r['id'] for r in data['records'] if r['result']=='reject'])


def execute(args,out,identity,paths,job):
    folder = out/'job'
    status = folder/'status.json'
    fresh = identity['version']=='try5.photos.1'
    recorded = folder if fresh else folder/'recorded'
    steps = workflow(fresh)
    runtimes = {exe:runtime(exe) for exe in {args.geometry_python,sys.executable}}
    chain = fingerprint(identity)
    with tempfile.TemporaryDirectory(prefix='try5-') as temp:
        # The frozen readers expect these three sibling directories. Expose only
        # the sanitized copies and this job's own outputs, never the recording.
        room = Path(temp)
        (room/'input').symlink_to(recorded/'input',target_is_directory=True)
        legacy = room/'output_try3'
        if fresh:
            # Confine historical names to this temporary adapter for the frozen readers.
            legacy.mkdir()
            (legacy/'alignment').symlink_to(out/'alignment',target_is_directory=True)
            (legacy/'try3_alignment_input_compact.zip').symlink_to(out/'alignment/images.zip')
            (legacy/'frozen_manifest.json').symlink_to(recorded/'input/manifest.json')
        else:
            legacy.symlink_to(recorded/'output_try3',target_is_directory=True)
        (room/'output_try4').symlink_to(out,target_is_directory=True)
        for i,(name,script,extra,outputs) in enumerate(steps,1):
            job['current'] = name
            exe = args.geometry_python if name in ('pixels','cameras','planes','evidence') else sys.executable
            settings = dict(previous=chain,runtime=runtimes[exe],code=code_files(script or ('try5_photos' if fresh else 'try5_replay')),
                            args=extra,outputs=outputs,stage=name)
            if name=='align':
                settings.update(device=args.device,torch=version('torch'))
                extra = ('--device',args.device)
            if name in MODELS:
                path = WEIGHTS/MODELS[name][1]
                if not path.is_dir():
                    raise ValueError('Install pinned weights with scripts/try4_weights.py')
                settings.update(device=args.device,model=MODELS[name],
                                weights={p.name:digest(p) for p in path.iterdir() if p.is_file()})
                extra = (*extra,'--device',args.device)
            key = fingerprint(settings)
            previous = job['steps'].get(name)
            if cached(out,outputs,previous,key):
                verify_step(out,name,outputs,identity)
                print(f'[{i}/{len(steps)}] {name} cached',flush=True)
                job['reused'].append(name)
            else:
                print(f'[{i}/{len(steps)}] {name}',flush=True)
                invalid = []
                for later,_,_,targets in steps[i-1:]:
                    job['steps'].pop(later,None)
                    invalid.extend(targets)
                info = job['steps'][name] = dict(status='running',key=key,started=time.time())
                publish(status,job)
                # Do not let incomplete or invalid artifacts satisfy the next check.
                for target in invalid:
                    prior = out/target
                    if prior.exists() or prior.is_symlink():
                        archive = folder/'retired'/str(job['started'])/target
                        archive.parent.mkdir(parents=True,exist_ok=True)
                        prior.rename(archive)
                log = folder/'logs'/(name+'.log')
                with log.open('a') as f:
                    print('Start',info['started'],name,extra,file=f,flush=True)
                    if script is None and fresh:
                        freeze(recorded/'input',identity,paths)
                    elif script is None:
                        stage(recorded,args.replay,identity,paths)
                    else:
                        argv = [room,*extra]
                        if name=='capture':
                            argv = [recorded/'input',folder/'audit']
                        cmd = [exe,'-u',SCRIPTS/(script+'.py'),*argv]
                        subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,
                                       env=dict(os.environ,PYTHONHASHSEED='0',HF_HUB_OFFLINE='1'))
                verify_step(out,name,outputs,identity)
                info.update(status='done',seconds=round(time.time()-info['started'],3),files=inventory(out,outputs))
                publish(status,job)
                print(f"  verified in {info['seconds']}s",flush=True)
            chain = fingerprint([key,job['steps'][name]['files']])
            if args.stop_after==name:
                job.update(status='paused',current=name)
                return
    result = summary(out,'fresh_alignment' if fresh else 'recorded_alignment')
    write(folder/'openings.json',openings(out))
    publish(out/'result.json',result)
    job.update(status='completed',current=None,quality=result['decision'])
    print('Preview:',out/result['preview'],'\nQuality:',result['decision'],flush=True)


def run(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',args.run_id):
        raise ValueError('Use a simple run ID')
    root = RUNS/args.run_id
    out = root/'output_try4'
    folder = out/'job'
    if not args.resume:
        root.mkdir(parents=True,exist_ok=False)
        (folder/'logs').mkdir(parents=True)
    if any(d.is_symlink() for d in (root,out,folder,folder/'logs')) or not (folder/'logs').is_dir():
        raise ValueError('Not a Try 5 job')
    status = folder/'status.json'
    manifest = folder/'manifest.json'
    if args.resume and not status.is_file():
        raise ValueError('No status for this run. Use a new run ID.')
    print('Run:',args.run_id,flush=True)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job = dict(schema_version='try5.job.1',run_id=args.run_id,steps={})
        if status.exists():
            job = read(status)
            CONTRACT.validate(job)
            if job['run_id']!=args.run_id:
                raise ValueError('Job identity mismatch')
            history = folder/'attempts'
            history.mkdir(exist_ok=True)
            write(history/(str(job['started'])+'.json'),job)
            if (out/'result.json').exists():
                (out/'result.json').rename(history/(str(job['started'])+'-result.json'))
        job.update(status='running',started=time.time(),current='preflight',reused=[],
                   inference_device=getattr(args,'device',None))
        for k in ('quality','error','elapsed_seconds'):
            job.pop(k,None)
        publish(status,job)
        try:
            identity,paths = inspect_photos(args.input) if args.replay is None else inspect(args.input,args.replay)
            CONTRACT.validate(identity)
            # The frozen camera gate needs at least three connected views.
            if args.replay is None and len(paths)<3:
                raise ValueError('Camera validation needs at least three overlapping photos.')
            if manifest.exists():
                if read(manifest)!=identity:
                    raise ValueError('Inputs or alignment changed. Use a new run ID.')
            elif job['steps']:
                raise ValueError('Missing job manifest. Use a new run ID.')
            else:
                publish(manifest,identity)
            execute(args,out,identity,paths,job)
        except (Exception,KeyboardInterrupt) as err:
            job['status'] = 'interrupted' if isinstance(err,KeyboardInterrupt) else 'failed'
            job['error'] = str(err) or type(err).__name__
            if isinstance(err,subprocess.CalledProcessError) and job['current']!='preflight':
                log = folder/'logs'/(job['current']+'.log')
                print('Stage log:',log,file=sys.stderr)
                print('\n'.join(log.read_text(errors='replace').splitlines()[-6:]),file=sys.stderr)
            active = job['steps'].get(job['current'])
            if active and active['status']=='running':
                active.update(status=job['status'],seconds=round(time.time()-active['started'],3))
            raise
        finally:
            job['elapsed_seconds'] = round(time.time()-job['started'],3)
            publish(status,job)
            try:
                with (folder/'timings.csv.tmp').open('w',newline='') as stream:
                    report([out],stream)
                (folder/'timings.csv.tmp').replace(folder/'timings.csv')
            except (OSError, ValueError, KeyError) as error:
                # The authoritative per-stage log is already in status.json.
                print('Timing CSV unavailable',error,file=sys.stderr)
            print(job['status'],status,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Folder of working photos')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay',type=Path,help='Recorded alignment bundle directory')
    mode.add_argument('--fresh',action='store_true',help='Compute new alignment from working photos')
    parser.add_argument('--run-id',help='Defaults to a unique ID for a new job')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    parser.add_argument('--geometry-python',default=sys.executable,help='Interpreter for recovered calibration and image preparation')
    parser.add_argument('--stop-after',choices=[s[0] for s in workflow(True)])
    args = parser.parse_args()
    if args.stop_after=='align' and not args.fresh:
        parser.error('--stop-after align requires --fresh')
    if args.resume and not args.run_id:
        parser.error('--resume requires --run-id')
    args.run_id = args.run_id or 'try5-'+uuid.uuid4().hex[:12]
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError,ValueError,KeyError,ValidationError,subprocess.CalledProcessError) as e:
        print(e,file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
