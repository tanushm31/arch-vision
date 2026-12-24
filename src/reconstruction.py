"""Public photo-only entry point for the local room preview."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import uuid

from jsonschema import validate

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RoomPreview:
    geometry: dict
    report: dict
    preview: Path


class ReconstructionError(RuntimeError):
    """A run failed before it could return a validated diagnostic preview."""

    def __init__(self, stage, reason, output):
        self.stage = stage
        self.output = output
        super().__init__(f'{stage} failed. {reason} See {output}/job')


class InsufficientEvidence(ReconstructionError):
    """The input or cross-view checks ruled out a reliable room estimate."""


def _read(path):
    return json.loads(path.read_text())


def _failure(output,code):
    status = output/'job/status.json'
    if not status.is_file():
        return ReconstructionError('startup',f'Runner exited with code {code}.',output)
    job = _read(status)
    stage = job['current']
    reason = job.get('error','No preview available.')
    if stage=='preflight' and reason.startswith(('At least two working photos','Camera validation needs')):
        return InsufficientEvidence(stage,'Provide at least three overlapping room photos.',output)
    # An execution error alone cannot establish that a room needs more photos.
    checks = {
        'cameras':('camera_calibration.json','Too few connected cameras. Include overlapping views.'),
        'planes':('plane_candidates.json','The dominant planes disagree across views.'),
    }
    if stage in checks:
        filename,message = checks[stage]
        path = output/filename
        if path.is_file() and _read(path)['decision']=='revise':
            return InsufficientEvidence(stage,message,output)
    log = output/'job/logs'/f'{stage}.log'
    if log.is_file():
        lines = log.read_text(errors='replace').strip().splitlines()
        if lines:
            reason = lines[-1]
    return ReconstructionError(stage,reason,output)


def _load(output):
    job = _read(output/'job/status.json')
    report = _read(output/'result.json')
    schema = _read(ROOT/'src/schemas/try5_job.schema.json')
    validate(job,schema)
    validate(report,schema)
    if (job['status']!='completed' or job['run_id']!=output.parent.name
            or report['mode']!='fresh_alignment' or job['quality']!=report['decision']):
        raise ValueError('Missing completed fresh reconstruction or inconsistent verdict')
    geometry = _read(output/report['geometry'])
    validate(geometry,_read(ROOT/'src/schemas/try4_integrated.schema.json'))
    preview = output/report['preview']
    if not preview.is_file() or not preview.stat().st_size:
        raise ValueError('Missing offline preview')
    return RoomPreview(geometry,report,preview)


def reconstruct_room(photos: str | Path, *, on_start=None) -> RoomPreview:
    """Build a relative-scale, review-only preview from a folder of working photos.

    Runs fresh inference in a new folder. A completed preview can still receive
    a 'revise' decision. Check report before using any provisional geometry.
    Optional on_start receives the new run ID for monitoring job/status.json.
    """
    run_id = 'try5-'+uuid.uuid4().hex[:12]
    if on_start is not None:
        on_start(run_id)
    output = ROOT/'data/runs'/run_id/'output_try4'
    command = [sys.executable,ROOT/'scripts/reconstruct.py','--fresh',
               '--input',Path(photos).expanduser().resolve(),'--run-id',run_id]
    result = subprocess.run(command,cwd=ROOT)
    if result.returncode:
        raise _failure(output,result.returncode)
    return _load(output)
