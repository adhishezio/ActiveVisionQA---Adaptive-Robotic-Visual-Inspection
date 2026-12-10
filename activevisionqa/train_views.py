"""Fit and freeze a small CPU PyTorch view-readability model on grouped data."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .dataset import file_sha256, write_json
from .learned_views import FEATURE_NAMES, FEATURE_VERSION, ViewModel, feature_vector
from .view_data import read_samples


def binary_metrics(labels, scores) -> dict:
    """Keep the sample/class denominators; scores have no calibration claim."""
    y,p=np.asarray(labels,int),np.asarray(scores,float)
    if not len(y) or p.shape!=y.shape or not np.isfinite(p).all():
        raise ValueError('Need finite predictions for every evaluation sample')
    pred=p>=.5
    probability=np.clip(p,1e-7,1-1e-7)
    return {'samples':len(y),'readable_proxy_positives':int(y.sum()),
        'correct':int((pred==y).sum()),'accuracy':float((pred==y).mean()),
        'false_positive_count':int(((y==0)&pred).sum()),
        'false_negative_count':int(((y==1)&~pred).sum()),
        'binary_cross_entropy':float(-(y*np.log(probability)+(1-y)*np.log(1-probability)).mean()),
        'brier_score':float(((p-y)**2).mean()),'threshold':.5,'score_calibrated':False}


def merge_training_rows(primary: list[dict], bootstrap: list[dict]) -> list[dict]:
    """Reuse historical train/validation only, reserving the new test groups."""
    if {r['part_id'] for r in primary}.intersection(r['part_id'] for r in bootstrap):
        raise ValueError('Historical and new scene groups overlap')
    return primary+[r for r in bootstrap if r['split'] in ('train','validation')]


def relabel_historical(rows: list[dict], dataset: Path, ocr_model: Path, inset: int) -> list[dict]:
    """Derive consistent targets from observed train/validation pixels only.

    Original manifests/events/images remain unchanged. Historical test images
    are not decoded or included in fitting.
    """
    import cv2
    from .ocr import LineRecognizer
    from .markings import inset_registered_roi
    recognizer=LineRecognizer.load(ocr_model)
    result=[]
    for row in rows:
        if row['split'] not in ('train','validation'):
            continue
        image=cv2.imread(str(dataset/row['capture_directory']/row['roi']))
        if image is None:
            raise ValueError('Historical crop missing')
        prediction=recognizer.recognize(inset_registered_roi(image,inset))
        result.append({**row,'observed_text':prediction.text,'label':int(prediction.text==row['surface_text'])})
    return result


def train(dataset: Path, output: Path, seed=20261210, epochs=600, bootstrap: Path | None=None,
          bootstrap_ocr_model: Path | None=None, bootstrap_inset: int=0) -> dict:
    """Fit on train only, select checkpoint on validation, evaluate test once."""
    import torch
    from torch import nn
    if bootstrap_ocr_model is not None and bootstrap is None:
        raise ValueError('Historical target derivation requires a bootstrap dataset')
    if type(bootstrap_inset) is not int or not 0<=bootstrap_inset<=12:
        raise ValueError('Bootstrap ROI inset must be in [0,12] pixels')
    rows,provenance=read_samples(dataset)
    bootstrap_provenance=None
    if bootstrap is not None:
        historical,bootstrap_provenance=read_samples(bootstrap)
        if bootstrap_ocr_model is not None:
            historical=relabel_historical(historical,bootstrap,bootstrap_ocr_model,bootstrap_inset)
            bootstrap_provenance={**bootstrap_provenance,'target_derivation':{
                'split_policy':'train/validation only; historical test excluded',
                'registered_roi_inset_px':bootstrap_inset,
                'ocr_metadata_sha256':file_sha256(bootstrap_ocr_model/'model.json'),
                'original_files_modified':False}}
        rows=merge_training_rows(rows,historical)
    groups={split:[r for r in rows if r['split']==split] for split in ('train','validation','test')}
    if any(len(part)<4 for part in groups.values()):
        raise ValueError('Each split needs at least four actual captures')
    x=np.stack([feature_vector(r['features']) for r in groups['train']])
    y=np.asarray([r['label'] for r in groups['train']],float)
    if set(y)!={0.,1.}:
        raise ValueError('Training needs both readable and unreadable OCR-proxy observations')
    if not 1<=epochs<=5000:
        raise ValueError('epochs must be in [1,5000]')
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    mean,scale=x.mean(0),np.maximum(x.std(0),.05)
    model=nn.Sequential(nn.Linear(6,16),nn.ReLU(),nn.Linear(16,8),nn.ReLU(),nn.Linear(8,1))
    tensors={name:(torch.tensor((np.stack([feature_vector(r['features']) for r in part])-mean)/scale,dtype=torch.float32),
        torch.tensor([r['label'] for r in part],dtype=torch.float32)) for name,part in groups.items()}
    optimizer=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.002)
    loss_fn=nn.BCEWithLogitsLoss()
    best_loss=float('inf')
    best=None
    best_epoch=0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss=loss_fn(model(tensors['train'][0]).squeeze(1),tensors['train'][1])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation=float(loss_fn(model(tensors['validation'][0]).squeeze(1),tensors['validation'][1]))
        if validation<best_loss:
            best_loss,best_epoch,best=validation,epoch+1,copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    model.eval()
    layers=[{'weight':layer.weight.detach().numpy().tolist(),'bias':layer.bias.detach().numpy().tolist()}
            for layer in model if isinstance(layer,nn.Linear)]
    data={'schema_version':1,'feature_version':FEATURE_VERSION,'feature_names':list(FEATURE_NAMES),
        'mean':mean.tolist(),'scale':scale.tolist(),'minimum':x.min(0).tolist(),'maximum':x.max(0).tolist(),
        'layers':layers,'training':{'framework':'PyTorch','version':torch.__version__,'device':'CPU',
        'seed':seed,'epochs':epochs,'selected_epoch':best_epoch,'checkpoint_selection':'minimum_validation_BCE',
        'architecture':'6-16-8-1 ReLU MLP','loss':'BCEWithLogitsLoss','optimizer':'Adam',
        'label_definition':'frozen_ocr_exact_surface_transcription','score_calibrated':False,
        'dataset_plan_sha256':provenance['plan_sha256'],'dataset_samples_sha256':provenance['samples_sha256'],
        'use_case':json.loads((dataset/'plan.json').read_text()).get('use_case','diagnostic'),
        'bootstrap_provenance':bootstrap_provenance,
        'source_sha256':{name:file_sha256(Path(__file__).parent/name) for name in ('train_views.py','learned_views.py','view_data.py')},
        'groups':{name:sorted({r['part_id'] for r in part}) for name,part in groups.items()}}}
    exported=ViewModel(data)
    # Freeze the selected model before any test predictions are inspected.
    write_json(output/'model.json',data)
    torch.save(model.state_dict(),output/'weights.pt')
    report={'scope':'small grouped synthetic scene holdout; OCR-readability proxy, not industrial or human readability',
            'model_sha256':file_sha256(output/'model.json'),'seed':seed,'selected_epoch':best_epoch,
            'training_seconds':time.monotonic()-started,'splits':{}}
    max_error=0.
    for name,part in groups.items():
        with torch.no_grad():
            torch_scores=torch.sigmoid(model(tensors[name][0]).squeeze(1)).numpy()
        predictions=[exported.evaluate(r['features']) for r in part]
        portable=np.array([p['readability_score_uncalibrated'] for p in predictions])
        max_error=max(max_error,float(np.max(abs(portable-torch_scores))))
        report['splits'][name]={**binary_metrics([r['label'] for r in part],portable),
            'scene_groups':len({r['part_id'] for r in part}),
            'within_training_support':sum(p['within_training_support'] for p in predictions)}
    if max_error>1e-5:
        raise ValueError('Exported NumPy inference does not match PyTorch')
    report['maximum_export_prediction_error']=max_error
    write_json(output/'training_report.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20261210)
    parser.add_argument('--epochs',type=int,default=600)
    parser.add_argument('--bootstrap-dataset',type=Path,
                        help='Reuse this historical dataset train/validation only; never its test rows')
    parser.add_argument('--bootstrap-ocr-model',type=Path,help='Recompute historical train/validation proxy targets')
    parser.add_argument('--bootstrap-inset',type=int,default=0)
    args=parser.parse_args(argv)
    print(json.dumps(train(args.dataset,args.output,args.seed,args.epochs,args.bootstrap_dataset,
                           args.bootstrap_ocr_model,args.bootstrap_inset),indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
