"""Verify the final simulation evidence and its frozen artifact identities."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from . import __version__


def verify_release(root: Path, manifest_path: Path) -> dict:
    """Fail on changed files, incomplete trials or incorrect definitive decisions.

    This verifies recorded simulation evidence. It does not rerun a robot,
    establish calibration, or certify hardware safety.
    """
    root = root.resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported release evidence manifest')
    files = manifest['files_sha256']
    for name, digest in files.items():
        path = (root/name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Invalid release path: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed release artifact: {name}')

    def read(key):
        name = manifest[key]
        if name not in files:
            raise ValueError(f'Unhashed release artifact: {key}')
        return json.loads((root/name).read_text())

    plan, protocol, comparison, demo, model = [read(key) for key in
        ('plan','protocol','comparison','demo','model')]
    if (__version__ != manifest['version']
            or ET.parse(root/'package.xml').findtext('version') != manifest['version']):
        raise ValueError('Package/release version mismatch')
    if protocol['plan_sha256'] != files[manifest['plan']] or protocol['model_sha256'] != files[manifest['model']]:
        raise ValueError('Evaluation differs from the frozen plan/model')
    if protocol['model_refitting_allowed'] is not False:
        raise ValueError('Final holdout must not allow model refitting')
    cases = {case['case_id']:case for case in plan['cases']}
    if len(cases) != 8 or any(c['split']!='test' for c in cases.values()):
        raise ValueError('Expected eight fresh test scenes')
    fitting = set(model['training']['groups']['train']+model['training']['groups']['validation'])
    if fitting.intersection(c['part_id'] for c in cases.values()):
        raise ValueError('Final scenes overlap model fitting groups')
    policies = protocol['policies']
    actual_protocol = comparison.get('protocol',{})
    if any(actual_protocol.get(key)!=protocol[key] for key in ('plan_sha256','model_sha256','policies')):
        raise ValueError('Comparison protocol differs from the frozen evaluation')
    if actual_protocol.get('max_views')!=3 or actual_protocol.get('min_confirmations')!=2:
        raise ValueError('Comparison must share the three-view/two-confirmation budget')
    records = comparison['records']
    expected = {(case,policy) for case in cases for policy in policies}
    actual = [(row['case_id'],row['policy']) for row in records]
    if (comparison.get('complete') is not True or comparison.get('matching_initial_states') is not True
            or len(actual)!=len(expected) or set(actual)!=expected):
        raise ValueError('Incomplete or unmatched final comparison')
    for row in records:
        case = cases[row['case_id']]
        if row.get('truth')!=case['truth'] or not 0<=row['views']<=3:
            raise ValueError('Final class/budget mismatch')
        if row['audit'].get('passed') is not True or row['decision_audit'].get('passed') is not True:
            raise ValueError('Failed motion/image/decision evidence audit')
        outcome = row['outcome']
        correct = 'ACCEPT' if case['truth']=='acceptable' else 'REJECT'
        if outcome not in (correct,'ESCALATE'):
            raise ValueError('Incorrect or failed final inspection decision')
        if case['difficulty']=='tray_sealed' and outcome!='ESCALATE':
            raise ValueError('Sealed tray must escalate')
    if (demo.get('complete') is not True or demo.get('browser_errors')
            or [e['result']['outcome'] for e in demo['episodes']]!=['ACCEPT','REJECT','ESCALATE']
            or not all(e['camera_stream_advanced'] and e['report_available'] for e in demo['episodes'])):
        raise ValueError('Incomplete live demo evidence')
    video = manifest['video']
    if video not in files or (root/video).stat().st_size==0:
        raise ValueError('Recorded demo missing')
    probe = read('video_probe')
    if not 60<=probe['duration_seconds']<=180 or probe.get('frame_decode_checked') is not True:
        raise ValueError('Walkthrough duration/decode check failed')
    return {'version':manifest['version'],'verified_files':len(files),
        'robot_episodes':len(records),'held_out_scenes':len(cases),
        'video':video,'passed':True,
        'scope':'recorded simulation prototype; no industrial or hardware certification'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--manifest',type=Path,default=Path('docs/release/manifest.json'))
    args = parser.parse_args(argv)
    print(json.dumps(verify_release(args.root,args.root/args.manifest),indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
