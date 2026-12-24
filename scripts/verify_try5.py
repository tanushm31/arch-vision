"""Verify a finished room job. Optionally compare a replay with its reference."""
import argparse
from pathlib import Path

from reconstruct import CONTRACT, digest, inventory, read, summary, verify_step, workflow

# Compare all structured artifacts preserved in the geometry freeze.
RECORDS = ('construction_input', 'construction', 'camera_alignment', 'architecture_studies',
           'media_studies', 'integrated_preview', 'integrated_alignment', 'integrated_thin_check')


def compare_record(current, reference):
    actual, expected = read(current), read(reference)
    # Digests change transitively when old masks are removed at intake. The job
    # has already checked each new digest against its actual source on disk.
    if set(actual.pop('sources')) != set(expected.pop('sources')):
        raise ValueError('Different source names in '+current.name)
    if actual != expected:
        raise ValueError('Changed reconstruction in '+current.name)


def verify(out, reference=None):
    if reference and out.resolve() == reference.resolve():
        raise ValueError('Supply a separate frozen reference')
    status = read(out/'job/status.json')
    manifest = read(out/'job/manifest.json')
    result = read(out/'result.json')
    for data in (status,manifest,result):
        CONTRACT.validate(data)
    fresh = manifest['version']=='try5.photos.1'
    mode = 'fresh_alignment' if fresh else 'recorded_alignment'
    if status['status']!='completed' or status['quality']!=result['decision'] or summary(out,mode)!=result:
        raise ValueError('Missing completion or inconsistent verdict')
    steps = workflow(fresh)
    if set(status['steps'])!={step[0] for step in steps}:
        raise ValueError('Unexpected workflow for '+mode)
    for name,_,_,outputs in steps:
        if status['steps'][name]['files']!=inventory(out,outputs):
            raise ValueError('Changed artifacts for '+name)
        verify_step(out,name,outputs,manifest)
    print(mode,len(steps),'stages verified. Camera verdict:',result['decision'])
    if reference is None:
        return
    for stem in RECORDS:
        name = stem+'.json'
        compare_record(out/name, reference/name)
        print(name,'matches except for source digests')
    sheet = result['source_cameras']
    if digest(out/sheet)!=digest(reference/sheet):
        raise ValueError('Camera sheet differs')
    print(sheet,'byte-identical')
    print('Reference reproduced. Camera verdict:',result['decision'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('reference',type=Path,nargs='?')
    args = parser.parse_args()
    verify(args.output,args.reference)
