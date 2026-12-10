"""Tray geometry, reproducible difficulty and learning-split boundaries."""

from dataclasses import replace
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from activevisionqa.assets import generate_workcell, scene_boxes
from activevisionqa.config import Config
from activevisionqa.models import Pose, SceneBox, ViewContext
from activevisionqa.tray import tray_boxes, tray_profile
from activevisionqa.train_views import merge_training_rows, relabel_historical
from activevisionqa.markings import inset_registered_roi, text_bitmap
from activevisionqa.ocr import segment_characters
from activevisionqa.dashboard import Dashboard
from activevisionqa.research_benchmark import main as benchmark_main
import cv2
import numpy as np
from activevisionqa.view_data import make_tray_plan, load_plan
from activevisionqa.view_selection import SelectionParameters, visibility_features


@pytest.mark.parametrize('name,count',[('tray_easy',2),('tray_medium',4),('tray_hard',8),('tray_sealed',9)])
def test_tray_obstacles_match_physics_and_planning(tmp_path,name,count):
    config=tray_profile(Config.load('config/advanced_inspection.json'),name,42)
    obstacles=tray_boxes(name,config.target,42)
    assert len(obstacles)==count
    assert obstacles==tray_boxes(name,config.target,42)
    assert obstacles!=tray_boxes(name,config.target,43)
    path=generate_workcell(tmp_path/'world',name,config)
    world=ET.parse(path).find('world')
    for box in scene_boxes(name,config):
        model=world.find(f"model[@name='{box['name']}']")
        assert model is not None
        assert list(map(float,model.findtext('pose').split()[:3]))==box['position']
        assert list(map(float,model.findtext('link/collision/geometry/box/size').split()))==box['size']


def test_hard_tray_has_blocked_initial_view_and_geometric_alternatives():
    config=tray_profile(Config.load('config/advanced_inspection.json'),'tray_hard',42)
    boxes=tuple(SceneBox(b['name'],Pose(tuple(b['position']),(0.,0.,0.,1.)),tuple(b['size'])) for b in scene_boxes('tray_hard',config))
    context=ViewContext(config.viewpoints()[0].camera_pose,(692.,0.,400.,0.,692.,300.,0.,0.,1.),(800,600),boxes,'unit_registered_tray')
    features=[visibility_features(v,context,SelectionParameters.from_config(config)) for v in config.viewpoints()]
    assert not features[0]['eligible']
    assert sum(f['eligible'] for f in features)>=2
    sealed=tuple(SceneBox(b['name'],Pose(tuple(b['position']),(0.,0.,0.,1.)),tuple(b['size'])) for b in scene_boxes('tray_sealed',config))
    assert not any(visibility_features(v,replace(context,boxes=sealed),SelectionParameters.from_config(config))['eligible'] for v in config.viewpoints())


def test_tray_plan_preserves_disjoint_layout_groups_and_supervised_targets(tmp_path):
    plan=make_tray_plan(20261212)
    assert plan==make_tray_plan(20261212)
    assert len(plan['cases'])==9
    assert len({c['layout_seed'] for c in plan['cases']})==9
    assert {c['difficulty'] for c in plan['cases']}=={'tray_easy','tray_hard','tray_sealed'}
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    assert load_plan(path)==json.loads(json.dumps(plan))
    for case in plan['cases']:
        config=Config.from_dict(case['config'])
        assert len(config.extra_boxes) in (2,8,9)
        assert config.max_views==4 and config.min_confirmations==2


def test_historical_test_rows_cannot_enter_new_model_fit():
    new=[{'part_id':'new_test','split':'test'}]
    old=[{'part_id':'old_train','split':'train'},{'part_id':'old_test','split':'test'}]
    merged=merge_training_rows(new,old)
    assert [r['part_id'] for r in merged]==['new_test','old_train']
    with pytest.raises(ValueError):
        merge_training_rows(new,[{'part_id':'new_test','split':'train'}])


@pytest.mark.parametrize('seed',[-1,True,2**31,1.5])
def test_tray_seed_validation(seed):
    with pytest.raises(ValueError):
        tray_profile(Config.load('config/advanced_inspection.json'),'tray_hard',seed)


def test_registered_margin_inset_preserves_internal_occlusion():
    image=cv2.resize(text_bitmap('AVQ-0427'),(480,192))
    image[-3:,:]=0
    inset=inset_registered_roi(image,8)
    glyphs,_,error=segment_characters(inset)
    assert error is None and len(glyphs)==8
    blocked=np.zeros((192,480),np.uint8)
    _,_,error=segment_characters(inset_registered_roi(blocked,8))
    assert error=='insufficient_text_contrast'
    assert tray_profile(Config.load('config/advanced_inspection.json'),'tray_hard',42).roi_inset_px==8
    assert Config().roi_inset_px==0


def test_target_derivation_never_decodes_historical_test_images(monkeypatch,tmp_path):
    monkeypatch.setattr('activevisionqa.ocr.LineRecognizer.load',lambda path:object())
    monkeypatch.setattr('cv2.imread',lambda path:pytest.fail('Historical test image must not be decoded'))
    rows=[{'split':'test','capture_directory':'never_open','roi':'private.png','surface_text':'AVQ-1234'}]
    assert relabel_historical(rows,tmp_path,tmp_path/'model',8)==[]


def test_wrong_part_task_changes_surface_not_requested_identifier():
    base=Config.load('config/advanced_inspection.json')
    config=tray_profile(base,'tray_hard',42,True)
    assert config.expected_text==base.expected_text
    assert config.surface_text!=config.expected_text
    with pytest.raises(ValueError):
        tray_profile(Config(),'tray_hard',42,True)


def test_tray_ranker_cannot_be_applied_to_incompatible_dashboard_profile(tmp_path):
    ocr=tmp_path/'ocr';ocr.mkdir();(ocr/'model.json').write_text('{}')
    dashboard=Dashboard(Path('config/advanced_inspection.json'),ocr,Path('models/tray_view_selector_v1.json'),tmp_path/'runs')
    with pytest.raises(ValueError,match='tray model'):
        dashboard.start({'scenario':'clear','learned':True})
    for seed in (-1,True,'42'):
        with pytest.raises(ValueError):
            dashboard.start({'scenario':'tray_hard','learned':True,'scene_seed':seed})


def test_prior_comparison_model_must_also_preserve_held_out_groups(tmp_path):
    plan=make_tray_plan(20261212)
    plan_path=tmp_path/'plan.json';plan_path.write_text(json.dumps(plan))
    prior=json.loads(Path('models/view_selector_v1.json').read_text())
    prior['training']['groups']['train'].append(next(c['part_id'] for c in plan['cases'] if c['split']=='test'))
    prior_path=tmp_path/'prior.json';prior_path.write_text(json.dumps(prior))
    with pytest.raises(ValueError,match='overlap model training'):
        benchmark_main(['--plan',str(plan_path),'--ocr-model',str(tmp_path/'ocr'),
            '--view-model','models/tray_view_selector_v1.json','--prior-view-model',str(prior_path),
            '--policies','prior_model','--output',str(tmp_path/'should_not_start')])
    assert not (tmp_path/'should_not_start').exists()
