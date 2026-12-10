"""Frozen held-out comparisons with matched starts and stronger fixed sequences."""

import argparse
from dataclasses import replace
import html
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from .active_benchmark import audit_decisions, matching_starts, summarize_episode
from .config import Config
from .dataset import file_sha256, write_json
from .evaluation import summarize
from .learned_views import ViewModel
from .validate_simulation import stop_owned_process
from .validation import audit_run
from .view_data import load_plan

POLICIES=('sequence_overhead','sequence_side','geometric','learned')


def wilson(success: int, total: int) -> list[float] | None:
    """Wilson 95% binomial interval; retain the denominator beside it."""
    if not total:
        return None
    z=1.959963984540054
    p=success/total
    denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [max(0.,center-half),min(1.,center+half)]


def policy_config(base: Config, name: str, confirmations: int) -> Config:
    """All policies share observations, geometry, candidates and view budgets."""
    if name not in (*POLICIES,'prior_model'):
        raise ValueError('Unknown research policy')
    order=(0,4,2) if name=='sequence_overhead' else (0,2,4)
    return replace(base,selection_policy='sequence' if name.startswith('sequence') else 'next_best_view',
        sequence_order=order if name.startswith('sequence') else (),min_confirmations=confirmations,max_views=3)


def summary(records: list[dict]) -> dict:
    """Keep every outcome, including failures and uncompleted decisions."""
    policies={}
    for policy in dict.fromkeys(r['policy'] for r in records):
        rows=[r for r in records if r['policy']==policy]
        metric=summarize(rows)
        metric['correct_definitive_wilson95']=wilson(metric['correct_definitive_decisions'],len(rows))
        metric['false_accept_wilson95']=wilson(metric['false_accepts'],metric['defective_cases'])
        metric['false_reject_wilson95']=wilson(metric['false_rejects'],metric['acceptable_cases'])
        metric['mean_inspection_seconds']=float(np.mean([r['elapsed_seconds'] for r in rows]))
        metric['median_inspection_seconds']=float(np.median([r['elapsed_seconds'] for r in rows]))
        metric['latency_scope']='planning/previews/execution/inspection; startup/readiness excluded'
        policies[policy]=metric
    paired={}
    for baseline in ('sequence_overhead','sequence_side','geometric','prior_model'):
        a={r['case_id']:r for r in records if r['policy']=='learned'}
        b={r['case_id']:r for r in records if r['policy']==baseline}
        ids=sorted(set(a)&set(b))
        if not ids:
            continue
        def correct(row):
            return int(row['outcome']==('ACCEPT' if row['truth']=='acceptable' else 'REJECT'))
        delta=np.array([correct(a[key])-correct(b[key]) for key in ids],float)
        rng=np.random.default_rng(20261210)
        draws=delta[rng.integers(0,len(ids),size=(2000,len(ids)))].mean(axis=1)
        paired[baseline]={'paired_scenes':len(ids),'correct_decision_fraction_difference':float(delta.mean()),
            'paired_scene_bootstrap95':np.quantile(draws,[.025,.975]).tolist(),
            'scope':'small-scene descriptive interval; not proof of general superiority'}
    return {'policies':policies,'learned_minus_baseline':paired}


def render(directory: Path, report: dict):
    esc=lambda x:html.escape(str(x),quote=True)
    rows=[]
    for name,value in report['summary']['policies'].items():
        rows.append(f"<tr><td>{esc(name)}</td><td>{value['correct_definitive_decisions']}/{value['cases']}</td>"
            f"<td>{value['false_accepts']}/{value['defective_cases']}</td><td>{value['false_rejects']}/{value['acceptable_cases']}</td>"
            f"<td>{value['outcomes'].get('ESCALATE',0)}</td><td>{value['mean_views']:.2f}</td>"
            f"<td>{value['mean_inspection_seconds']:.2f}</td></tr>")
    cases=[]
    for row in report['records']:
        cases.append(f"<tr><td>{esc(row['case_id'])}</td><td>{esc(row['policy'])}</td><td>{esc(row['outcome'])}</td>"
            f"<td>{esc(row['reason'])}</td><td><a href='{esc(row['run_directory'])}/report.html'>Evidence</a></td></tr>")
    text="<!doctype html><meta charset='utf-8'><title>ActiveVisionQA held-out comparison</title><style>body{font:15px system-ui;max-width:1200px;margin:40px auto;padding:20px}table{width:100%;border-collapse:collapse}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}p{line-height:1.6}</style>"
    text+="<h1>Held-out scene comparison</h1><p>Known box workcells, generated camera goals, frozen learned models. All policies receive a three-observation budget and the same confirmation requirement. Escalations remain in denominators. These few synthetic scenes do not establish industrial performance.</p>"
    text+="<table><tr><th>Policy</th><th>Correct/all</th><th>False accept/wrong ID</th><th>False reject/correct ID</th><th>Escalated</th><th>Mean views</th><th>Mean inspection s</th></tr>"+''.join(rows)+"</table>"
    text+="<h2>Recorded episodes</h2><table><tr><th>Scene</th><th>Policy</th><th>Outcome</th><th>Reason</th><th>Run</th></tr>"+''.join(cases)+"</table><p><a href='comparison.json'>Full metrics, intervals and audit results</a> · <a href='protocol.json'>Frozen protocol</a></p>"
    (directory/'comparison.html').write_text(text)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--ocr-model',type=Path,required=True)
    parser.add_argument('--view-model',type=Path,required=True)
    parser.add_argument('--policies',nargs='+',choices=(*POLICIES,'prior_model'),default=list(POLICIES))
    parser.add_argument('--prior-view-model',type=Path,help='Optional frozen prior model for before/after learning comparisons')
    parser.add_argument('--confirmations',type=int,choices=(1,2),default=2)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    plan=load_plan(args.plan)
    model=ViewModel.load(args.view_model)
    compared_models=[model]
    if 'prior_model' in args.policies:
        if args.prior_view_model is None:
            parser.error('prior_model policy needs --prior-view-model')
        compared_models.append(ViewModel.load(args.prior_view_model))
    cases=[c for c in plan['cases'] if c['split']=='test']
    for compared in compared_models:
        fitting=set(compared.data['training']['groups']['train']+compared.data['training']['groups']['validation'])
        if fitting.intersection(c['part_id'] for c in cases):
            raise ValueError('Benchmark scenes overlap model training/validation')
    if len(set(args.policies))!=len(args.policies):
        raise ValueError('Duplicate policies')
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    for name in ('logs','runs','configs','worlds'):
        (output/name).mkdir()
    protocol={'plan_sha256':file_sha256(args.plan),'model_sha256':file_sha256(args.view_model),
        'prior_model_sha256':file_sha256(args.prior_view_model) if args.prior_view_model else None,
        'policies':args.policies,'case_ids':[c['case_id'] for c in cases],
        'split':'test','max_views':3,'min_confirmations':args.confirmations,'bootstrap_seed':20261210,
        'fresh_world_per_policy':True,'scope':'predeclared grouped synthetic scene holdout'}
    protocol['case_difficulties']={c['case_id']:c.get('difficulty','diagnostic') for c in cases}
    write_json(output/'protocol.json',protocol)
    project=Path(__file__).resolve().parent.parent
    env=os.environ.copy()
    env['AVQA_ROS_DOMAIN_ID']=env.get('AVQA_RESEARCH_DOMAIN','82')
    env['AVQA_GZ_PARTITION']='avqa_research_'+env['AVQA_ROS_DOMAIN_ID']
    records=[]
    for case in cases:
        for policy in args.policies:
            name=case['case_id']+'_'+policy
            config=policy_config(Config.from_dict(case['config']),policy,args.confirmations)
            cfg=output/'configs'/f'{name}.json'
            write_json(cfg,config.to_dict())
            directory=output/'runs'/name
            print('Evaluating '+name,flush=True)
            with (output/'logs'/f'{name}_sim.log').open('x') as log:
                process=subprocess.Popen(['bash',str(project/'scripts/run_simulation.sh'),'gui:=false','scenario:=custom',
                    'config:='+str(cfg),'output_root:='+str(output/'worlds')],cwd=project,env=env,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    command=['bash',str(project/'scripts/inspect_robot.sh'),'--config',str(cfg),'--scenario','custom',
                        '--ocr-model',str(args.ocr_model.resolve()),'--output',str(directory)]
                    if policy in ('learned','prior_model'):
                        selected_model=args.view_model if policy=='learned' else args.prior_view_model
                        command.extend(['--view-model',str(selected_model.resolve())])
                    with (output/'logs'/f'{name}_inspect.log').open('x') as log:
                        try:
                            code=subprocess.run(command,cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300).returncode
                        except subprocess.TimeoutExpired:
                            code=124
                    result=json.loads((directory/'result.json').read_text()) if (directory/'result.json').is_file() else {
                        'outcome':'ERROR','reason':'missing_result','views':0,'motion_attempts':0,'elapsed_seconds':300.,'backend':'gazebo_moveit'}
                    audit=audit_run(directory,result['outcome'],code,result['views'])
                    decisions=audit_decisions(directory) if (directory/'events.jsonl').is_file() else {'passed':False,'errors':['no_events']}
                    episode=summarize_episode(directory) if (directory/'events.jsonl').is_file() else {}
                    row={**result,'case_id':case['case_id'],'part_id':case['part_id'],'truth':case['truth'],
                        'difficulty':case.get('difficulty','diagnostic'),
                        'policy':policy,'audit':audit,'decision_audit':decisions,'exit_code':code,'episode':episode,
                        'run_directory':directory.relative_to(output).as_posix()}
                    records.append(row)
                    report={'protocol':protocol,'complete':len(records)==len(cases)*len(args.policies),
                        'records':records,'summary':summary(records),
                        'matching_initial_states':all(matching_starts([r for r in records if r['case_id']==c]) for c in {r['case_id'] for r in records})}
                    (output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                    render(output,report)
                    print(json.dumps({key:row[key] for key in ('case_id','policy','outcome','views','reason')}),flush=True)
                finally:
                    stop_owned_process(process)
    return 0 if all(r['audit']['passed'] and r['decision_audit']['passed'] for r in records) and report['matching_initial_states'] else 2


if __name__=='__main__':
    raise SystemExit(main())
