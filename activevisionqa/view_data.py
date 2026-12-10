"""Seeded grouped scenes and real robot-camera exploration for view learning."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess

import numpy as np

from .config import Config
from .dataset import file_sha256, write_json
from .learned_views import FEATURE_VERSION, feature_vector
from .recording import RunRecorder, json_value
from .view_selection import SelectionParameters, visibility_features


def make_view_plan(seed: int, counts=(6, 3, 3)) -> dict:
    """Freeze train/validation/test worlds before exploration or model fitting."""
    if len(counts) != 3 or any(type(n) is not int or not 1 <= n <= 100 for n in counts):
        raise ValueError('Provide three positive bounded scene counts')
    rng = np.random.default_rng(seed)
    numbers = rng.choice(np.arange(1000,10000), size=2*sum(counts), replace=False)
    cases = []
    for split,count in zip(('train','validation','test'),counts):
        for i in range(count):
            index = len(cases)
            family = i % 6 if split == 'train' else (i+1) % 6
            dx,dy = rng.uniform(-.009,.009),rng.uniform(-.006,.006)
            x,y,z = .5+dx,dy,.242
            boxes = []
            distance,height = rng.uniform(.066,.082),rng.uniform(.13,.16)
            width = float(rng.uniform(.18,.21))
            if family in (1,2,4):
                boxes.append((x,y-distance,z+.098,width,.012,height))
            if family in (1,2):
                boxes.append((x,y+distance,z+.098,width,.012,height))
            if family == 2:
                boxes.append((x,y,z+float(rng.uniform(.18,.21)),.10,.08,.012))
            if family == 3:
                boxes.append((x,y,z+.0275,.21,.12,.035))
            if family == 5:
                boxes.append((x-.068,y,z+.098,.012,.19,.15))
            expected = f'AVQ-{numbers[2*index]}'
            surface = expected if index % 2 == 0 else f'AVQ-{numbers[2*index+1]}'
            base = Config.load(Path(__file__).resolve().parent.parent/'config/advanced_inspection.json')
            positions = tuple((p[0]+dx,p[1]+dy,p[2]) for p in base.camera_positions)
            config = replace(base,expected_text=expected,surface_text=surface,target=(x,y,z),
                camera_positions=positions,extra_boxes=tuple(boxes),
                marking_yaw_rad=float(rng.uniform(-.14,.14)),light_scale=float(rng.uniform(.65,1.15)))
            goals = config.viewpoints()
            exploration = tuple(goals[j].camera_pose.position for j in (0,1,2,3,4,8,10,17))
            capture = replace(config,candidate_mode='fixed',camera_positions=exploration,max_views=8,min_confirmations=1)
            cases.append({'case_id':f'{split}_{i:03d}','part_id':f'part_{index:04d}',
                'split':split,'scenario':'custom','config':config.to_dict(),'capture_config':capture.to_dict(),
                'truth':'acceptable' if expected==surface else 'defective'})
    return {'schema_version':1,'seed':seed,'feature_version':FEATURE_VERSION,'cases':cases,
            'scope':'known-box synthetic workcells; grouped scene holdout; frozen OCR exact transcription is a proxy label',
            'unobserved_candidate_outcomes':'unknown','planning_failure_is_negative_label':False}


def make_tray_plan(seed: int, counts=(3,3,3)) -> dict:
    """Freeze a tray curriculum with independent layout seeds in each split."""
    from .tray import tray_boxes, tray_profile
    plan=make_view_plan(seed,counts)
    levels=('tray_easy','tray_hard','tray_sealed')
    for index,case in enumerate(plan['cases']):
        level=levels[int(case['case_id'].split('_')[-1]) % len(levels)]
        original=Config.from_dict(case['config'])
        layout_seed=(seed+1009*index) % (2**31)
        config=tray_profile(original,level,layout_seed)
        # Keep independently generated part IDs; labels remain supervision only.
        config=replace(config,surface_text=original.surface_text,
            extra_boxes=tuple(tuple(box['position']+box['size']) for box in tray_boxes(level,config.target,layout_seed)))
        goals=config.viewpoints()
        positions=tuple(goals[j].camera_pose.position for j in (0,1,2,3,4,8,10,17))
        capture=replace(config,candidate_mode='fixed',camera_positions=positions,max_views=8,min_confirmations=1)
        case.update(config=config.to_dict(),capture_config=capture.to_dict(),
                    part_id=f'tray_{seed}_part_{index:04d}',difficulty=level,layout_seed=layout_seed)
    plan.update(use_case='incoming_part_ID_in_transport_tray',curriculum=list(levels),
                scope='seeded tray curriculum; frozen OCR proxy labels, simulated registered geometry')
    return plan


def load_plan(path: Path) -> dict:
    """Check schema, identities, split isolation and validated workcell geometry."""
    plan = json.loads(path.read_text())
    if plan.get('schema_version') != 1 or plan.get('feature_version') != FEATURE_VERSION:
        raise ValueError('Unsupported view dataset plan')
    ids,words,parts = set(),set(),set()
    for case in plan['cases']:
        if (case['split'] not in ('train','validation','test') or case['case_id'] in ids
                or not re.fullmatch(case['split']+r'_\d{3}',case['case_id']) or case['part_id'] in parts):
            raise ValueError('Invalid/duplicate case split or ID')
        ids.add(case['case_id'])
        parts.add(case['part_id'])
        c = Config.from_dict(case['config'])
        Config.from_dict(case['capture_config'])
        labels = {c.expected_text,c.surface_text}
        if words.intersection(labels):
            raise ValueError('Part/text identities overlap between planned scenes')
        words.update(labels)
    return plan


def capture_scene(case: dict, directory: Path, ocr_model: Path) -> int:
    """Execute controlled exploration; labels exist only after real capture."""
    import rclpy
    from .ros_backend import RosBackend
    from .ocr import LineRecognizer
    from .text_inspection import TextInspector
    from .policy import validate_viewpoint
    from .geometry import pose_error
    config = Config.from_dict(case['capture_config'])
    rclpy.init(args=[])
    backend = None
    rows,failures = [],[]
    try:
        with RunRecorder(directory,{'config':config.to_dict(),'case_id':case['case_id'],
                'split':case['split'],'simulation_only':True,'backend':'gazebo_moveit'}) as recorder:
            try:
                backend = RosBackend(config,'custom')
                info=backend.camera_info
                if any(abs(value)>1e-10 for value in info.d):
                    raise ValueError('Exploration requires the registered distortion-free camera')
                recorder.write_json('camera_info.json',{'frame_id':info.header.frame_id,'k':list(info.k),
                    'd':list(info.d),'width':info.width,'height':info.height,'distortion_model':info.distortion_model})
                recognizer = LineRecognizer.load(ocr_model)
                inspector = TextInspector(config,recognizer,list(backend.camera_info.k))
                recorder.write_json('ocr_model.json',recognizer.metadata)
                recorder.event('START',task='controlled_view_exploration')
                for view in config.viewpoints():
                    validate_viewpoint(view,config)
                    features = visibility_features(view,backend.view_context(),SelectionParameters.from_config(config))
                    recorder.event('MOTION_REQUEST',viewpoint=view)
                    motion = backend.move_to(view)
                    recorder.event('MOTION_RESULT',viewpoint=view.name,motion=motion)
                    if not motion.ok:
                        failures.append({'viewpoint':view.name,'phase':motion.phase,'reason':motion.reason,'label':None})
                        if motion.phase != 'plan':
                            break
                        continue
                    observation = backend.capture(motion.arrived_at,config.image_timeout)
                    distance,angle = pose_error(observation.camera_pose,view.camera_pose)
                    if (observation.frame_id != config.optical_frame or observation.timestamp <= motion.arrived_at
                            or distance>config.position_tolerance or angle>config.orientation_tolerance):
                        raise ValueError('Invalid exploration image time/frame/pose')
                    crop = inspector.prepare_observation(observation)
                    evidence = inspector.inspect(crop)
                    image = recorder.image(observation.image,view.name+'.png')
                    roi = recorder.image(crop,view.name+'_roi.png') if crop is not None else None
                    label = int(evidence.text == config.surface_text)
                    # Feature extraction can fail for out-of-frame candidates;
                    # retain their captures but do not fabricate model inputs.
                    if roi is None or 'predicted_visible_fraction' not in features:
                        failures.append({'viewpoint':view.name,'phase':'feature_extraction','label':None})
                        continue
                    feature_vector(features)
                    row = {'case_id':case['case_id'],'part_id':case['part_id'],'split':case['split'],
                        'viewpoint':view.name,'features':features,'label':label,
                        'label_definition':'frozen_ocr_exact_surface_transcription',
                        'observed_text':evidence.text,'surface_text':config.surface_text,
                        'image':image,'image_sha256':file_sha256(directory/image),
                        'roi':roi,'roi_sha256':file_sha256(directory/roi),
                        'timestamp':observation.timestamp,'pose':observation.camera_pose.to_dict(),
                        'motion_checks':motion.checks}
                    recorder.event('CAPTURE',sample=row)
                    rows.append(row)
                    print(f"{case['case_id']} {view.name}: observed={evidence.text}, proxy_label={label}",flush=True)
            except Exception as exc:
                failures.append({'phase':'capture_or_startup','reason':f'{type(exc).__name__}: {exc}','label':None})
                recorder.event('EXCEPTION',reason=str(exc))
            result = {'samples':len(rows),'failures':failures,'complete':not any(f['phase'] not in ('plan','feature_extraction') for f in failures)}
            recorder.write_json('samples.json',rows)
            recorder.write_json('capture_result.json',result)
            recorder.event('FINISH',result=result)
            return 0 if result['complete'] and rows else 2
    finally:
        if backend:
            backend.close()
        rclpy.try_shutdown()


def collect(plan_path: Path, directory: Path, ocr_model: Path) -> int:
    """Launch one owned fresh workcell per scene, retaining failed exploration."""
    from .validate_simulation import stop_owned_process
    plan = load_plan(plan_path)
    directory = directory.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    write_json(directory/'plan.json',plan)
    for name in ('captures','logs','configs','worlds'):
        (directory/name).mkdir()
    project = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env['AVQA_ROS_DOMAIN_ID'] = env.get('AVQA_VIEW_DATA_DOMAIN','81')
    env['AVQA_GZ_PARTITION'] = 'avqa_exploration_'+env['AVQA_ROS_DOMAIN_ID']
    statuses=[]
    with (directory/'samples.jsonl').open('x') as manifest:
        for case in plan['cases']:
            name=case['case_id']
            cfg=directory/'configs'/f'{name}.json'
            write_json(cfg,case['capture_config'])
            command=['bash',str(project/'scripts/run_simulation.sh'),'gui:=false','scenario:=custom',
                'config:='+str(cfg),'output_root:='+str(directory/'worlds')]
            print('Exploring '+name,flush=True)
            with (directory/'logs'/f'{name}_sim.log').open('x') as log:
                process=subprocess.Popen(command,cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    command=['bash',str(project/'scripts/view_data.sh'),'capture','--plan',str(directory/'plan.json'),
                        '--case',name,'--ocr-model',str(ocr_model.resolve()),'--output',str(directory/'captures'/name)]
                    with (directory/'logs'/f'{name}_capture.log').open('x') as log:
                        try:
                            code=subprocess.run(command,cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=420).returncode
                        except subprocess.TimeoutExpired:
                            code=124
                    path=directory/'captures'/name/'samples.json'
                    rows=json.loads(path.read_text()) if path.exists() else []
                    for row in rows:
                        row['capture_directory']=f'captures/{name}'
                        manifest.write(json.dumps(row,allow_nan=False)+'\n')
                    manifest.flush()
                    statuses.append({'case_id':name,'exit_code':code,'samples':len(rows)})
                    print(json.dumps(statuses[-1]),flush=True)
                finally:
                    stop_owned_process(process)
                if code != 0:
                    break
    complete=len(statuses)==len(plan['cases']) and all(s['exit_code']==0 for s in statuses)
    write_json(directory/'dataset.json',{'complete':complete,'statuses':statuses,
        'plan_sha256':file_sha256(directory/'plan.json'),'samples_sha256':file_sha256(directory/'samples.jsonl'),
        'label_definition':'frozen_ocr_exact_surface_transcription','feature_version':FEATURE_VERSION})
    return 0 if complete else 2


def read_samples(directory: Path) -> tuple[list[dict],dict]:
    """Verify grouping, hashes and original captured evidence before fitting."""
    plan=load_plan(directory/'plan.json')
    metadata=json.loads((directory/'dataset.json').read_text())
    if not metadata['complete']:
        raise ValueError('View collection is incomplete')
    for name,key in [('plan.json','plan_sha256'),('samples.jsonl','samples_sha256')]:
        if file_sha256(directory/name)!=metadata[key]:
            raise ValueError('View dataset hash mismatch')
    cases={c['case_id']:c for c in plan['cases']}
    rows=[json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
    events={}
    for row in rows:
        case=cases[row['case_id']]
        if row['split']!=case['split'] or row['part_id']!=case['part_id'] or row['surface_text']!=case['config']['surface_text']:
            raise ValueError('View dataset group/label mismatch')
        capture=directory/row['capture_directory']
        if capture.resolve().parent!=(directory/'captures').resolve():
            raise ValueError('Invalid capture path')
        if capture not in events:
            events[capture]=[e['sample'] for e in map(json.loads,(capture/'events.jsonl').read_text().splitlines()) if e['stage']=='CAPTURE']
        original={k:v for k,v in row.items() if k!='capture_directory'}
        if original not in events[capture]:
            raise ValueError('Sample differs from original capture evidence')
        for name,key in [('image','image_sha256'),('roi','roi_sha256')]:
            path=capture/row[name]
            if path.parent!=capture or file_sha256(path)!=row[key]:
                raise ValueError('View image hash mismatch')
        if row['label']!=int(row['observed_text']==row['surface_text']):
            raise ValueError('Invalid OCR proxy label')
        checks=row['motion_checks']
        if (not all(checks.get(name) for name in ('robot_motion_verified','joint_limits_checked','collision_checked'))
                or checks.get('state_validity_samples',0)<1):
            raise ValueError('Training capture lacks verified motion checks')
        feature_vector(row['features'])
    if len({(r['case_id'],r['viewpoint']) for r in rows})!=len(rows):
        raise ValueError('Duplicate captured sample')
    return rows,metadata


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    plan=sub.add_parser('plan')
    plan.add_argument('--seed',type=int,default=20261210)
    plan.add_argument('--counts',type=int,nargs=3,default=[6,3,3])
    plan.add_argument('--use-case',choices=('diagnostic','tray'),default='diagnostic')
    plan.add_argument('--output',type=Path,required=True)
    for name in ('collect','capture'):
        child=sub.add_parser(name)
        child.add_argument('--plan',type=Path,required=True)
        child.add_argument('--output',type=Path,required=True)
        child.add_argument('--ocr-model',type=Path,required=True)
        if name=='capture':
            child.add_argument('--case',required=True)
    args=parser.parse_args(argv)
    if args.command=='plan':
        factory=make_tray_plan if args.use_case=='tray' else make_view_plan
        write_json(args.output,factory(args.seed,tuple(args.counts)))
        return 0
    if args.command=='collect':
        return collect(args.plan,args.output,args.ocr_model)
    cases={c['case_id']:c for c in load_plan(args.plan)['cases']}
    return capture_scene(cases[args.case],args.output,args.ocr_model)


if __name__=='__main__':
    raise SystemExit(main())
