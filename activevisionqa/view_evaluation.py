"""Explicit follow-up evaluation of a frozen view model, without refitting."""

import argparse
import json
from pathlib import Path

from .dataset import file_sha256, write_json
from .learned_views import ViewModel
from .train_views import binary_metrics
from .view_data import load_plan, make_view_plan, read_samples


def followup(original: dict, seed: int) -> tuple[dict,dict]:
    """Add clear/front/side coverage to the initial panels/roof/cover holdout.

    Selection uses scene-family indices only, never OCR/model outcomes. Keep
    all original failures and label this as a subsequent evaluation stage.
    """
    fresh=make_view_plan(seed,(6,1,1))
    chosen=[fresh['cases'][i] for i in (0,4,5)]
    words={text for c in original['cases'] for text in (c['config']['expected_text'],c['config']['surface_text'])}
    for i,case in enumerate(chosen,3):
        if words.intersection((case['config']['expected_text'],case['config']['surface_text'])):
            raise ValueError('Follow-up identifiers overlap original plan')
        case.update(case_id=f'test_{i:03d}',part_id=f'followup_part_{i:03d}',split='test')
    extra={**fresh,'cases':chosen,'evaluation_stage':'followup_after_initial_all_negative_proxy_test',
           'model_refitting_allowed':False,'family_selection':'clear/front/side, predeclared before follow-up capture'}
    combined={**original,'cases':original['cases']+chosen,'evaluation_stage':'original_plus_explicit_followup',
              'model_refitting_allowed':False}
    return extra,combined


def evaluate(model_path: Path, datasets: list[Path]) -> dict:
    """Evaluate every held-out capture; report trivial-baseline comparison."""
    model=ViewModel.load(model_path)
    fitting=set(model.data['training']['groups']['train']+model.data['training']['groups']['validation'])
    rows=[]
    for dataset in datasets:
        data,_=read_samples(dataset)
        rows.extend(r for r in data if r['split']=='test')
    if fitting.intersection(r['part_id'] for r in rows):
        raise ValueError('Evaluation groups overlap train/validation')
    if len({(r['part_id'],r['viewpoint']) for r in rows})!=len(rows):
        raise ValueError('Duplicate evaluation captures')
    labels=[r['label'] for r in rows]
    predictions=[model.evaluate(r['features']) for r in rows]
    return {'scope':'original test plus explicitly declared follow-up; model unchanged; small synthetic scene groups',
        'model_sha256':file_sha256(model_path),'metrics':binary_metrics(labels,[p['readability_score_uncalibrated'] for p in predictions]),
        'scene_groups':len({r['part_id'] for r in rows}),'within_training_support':sum(p['within_training_support'] for p in predictions),
        'always_unreadable_baseline_correct':sum(not label for label in labels),
        'always_readable_baseline_correct':sum(labels),'model_refitted':False,
        'datasets':[{'plan_sha256':file_sha256(d/'plan.json'),'samples_sha256':file_sha256(d/'samples.jsonl')} for d in datasets]}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    plan=sub.add_parser('plan-followup')
    plan.add_argument('--base-plan',type=Path,required=True)
    plan.add_argument('--seed',type=int,default=20261211)
    plan.add_argument('--output',type=Path,required=True)
    plan.add_argument('--combined-output',type=Path,required=True)
    test=sub.add_parser('evaluate')
    test.add_argument('--model',type=Path,required=True)
    test.add_argument('--datasets',type=Path,nargs='+',required=True)
    test.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='plan-followup':
        extra,combined=followup(load_plan(args.base_plan),args.seed)
        write_json(args.output,extra)
        write_json(args.combined_output,combined)
    else:
        report=evaluate(args.model,args.datasets)
        write_json(args.output,report)
        print(json.dumps(report,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
