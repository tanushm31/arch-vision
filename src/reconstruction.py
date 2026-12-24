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


def _read(path):
    return json.loads(path.read_text())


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


def reconstruct_room(photos: str | Path) -> RoomPreview:
    """Build a relative-scale, review-only preview from a folder of working photos.

    Runs fresh inference in a new folder. A completed preview can still receive
    a 'revise' decision. Check report before using any provisional geometry.
    """
    run_id = 'try5-'+uuid.uuid4().hex[:12]
    output = ROOT/'data/runs'/run_id/'output_try4'
    command = [sys.executable,ROOT/'scripts/reconstruct.py','--fresh',
               '--input',Path(photos).expanduser().resolve(),'--run-id',run_id]
    result = subprocess.run(command,cwd=ROOT)
    if result.returncode:
        status = output/'job/status.json'
        if not status.is_file():
            raise ReconstructionError('startup',f'Runner exited with code {result.returncode}.',output)
        job = _read(status)
        stage = job['current']
        reason = job.get('error','No preview available.')
        log = output/'job/logs'/f'{stage}.log'
        if log.is_file():
            reason = log.read_text(errors='replace').strip().splitlines()[-1]
        raise ReconstructionError(stage,reason,output)
    return _load(output)
