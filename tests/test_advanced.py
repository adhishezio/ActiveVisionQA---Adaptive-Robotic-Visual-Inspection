"""Generated-view and multi-observation decision contracts."""

from dataclasses import replace
import json

import numpy as np
import pytest

from activevisionqa.assets import generate_workcell, scene_boxes
from activevisionqa.config import Config
from activevisionqa.consensus import EvidenceConsensus
from activevisionqa.geometry import pose_matrix
from activevisionqa.models import Evidence, Outcome
from activevisionqa.policy import InspectionRunner
from activevisionqa.recording import RunRecorder
from test_view_selection import FeedbackBackend
from activevisionqa.learned_views import FEATURE_NAMES, FEATURE_VERSION, ViewModel
from activevisionqa.view_data import make_view_plan, load_plan
from activevisionqa.dashboard import Dashboard
from activevisionqa.research_benchmark import policy_config, summary, wilson
from activevisionqa.view_selection import SelectionParameters, select_view
from test_view_selection import context, preview_cost
import time
from types import SimpleNamespace
from activevisionqa.validate_simulation import stop_owned_process
from activevisionqa.view_evaluation import followup


def advanced(**kwargs):
    return replace(Config.load('config/active_inspection.json'), candidate_mode='hemisphere',
                   max_views=3, min_confirmations=2, **kwargs)


def test_generated_views_point_at_target_and_preserve_initial_camera():
    config = advanced()
    goals = config.viewpoints()
    assert 20 <= len(goals) <= 32
    assert goals[0] == Config.load('config/active_inspection.json').viewpoints()[0]
    assert goals == config.viewpoints()
    assert len(set(v.camera_pose.position for v in goals)) == len(goals)
    for goal in goals:
        delta = np.asarray(config.target)-goal.camera_pose.position
        np.testing.assert_allclose(pose_matrix(goal.camera_pose)[:3, 2], delta/np.linalg.norm(delta), atol=1e-6)


def test_consensus_requires_distinct_views_and_matching_observed_ids():
    config = advanced()
    a, b = [v.camera_pose for v in config.viewpoints()[:2]]
    gate = EvidenceConsensus(2, config.target, .025, .15)
    match = Evidence(Outcome.ACCEPT, 'readable', text='AVQ-0427')
    assert gate.observe(match, a, 1.).reason == 'confirmation_required'
    assert gate.observe(match, a, 2.).confirmations == 1
    result = gate.observe(match, b, 3.)
    assert result.outcome == Outcome.ACCEPT and result.confirmations == 2
    gate = EvidenceConsensus(2, config.target, .025, .15)
    gate.observe(match, a, 1.)
    conflict = gate.observe(Evidence(Outcome.REJECT, 'wrong_id', text='AVQ-9999'), b, 2.)
    assert conflict.outcome == Outcome.ESCALATE and conflict.reason == 'contradictory_visual_evidence'


def test_consensus_does_not_count_unknown_or_duplicate_time_evidence():
    config = advanced()
    pose = config.viewpoints()[0].camera_pose
    gate = EvidenceConsensus(2, config.target, .025, .15)
    assert gate.observe(Evidence(Outcome.REINSPECT, 'blocked'), pose, 1.).confirmations == 0
    assert gate.observe(Evidence(Outcome.ACCEPT, 'empty'), pose, 2.).outcome == Outcome.ESCALATE
    assert gate.observe(Evidence(Outcome.REINSPECT, 'blocked'), pose, 2.).reason == 'nonmonotonic_evidence_timestamp'


def test_conflicting_readings_stop_the_supervisor(tmp_path):
    config = replace(advanced(), selection_policy='sequence')
    backend = FeedbackBackend(config)
    class Inspector:
        count = 0
        def inspect(self, image):
            self.count += 1
            return Evidence(Outcome.ACCEPT if self.count == 1 else Outcome.REJECT,
                            'observed', text='AVQ-0427' if self.count == 1 else 'AVQ-0420')
    with RunRecorder(tmp_path/'run', {}) as recorder:
        result = InspectionRunner(config, backend, Inspector(), recorder).run()
    assert result.outcome == Outcome.ESCALATE and result.reason == 'contradictory_visual_evidence'
    assert len(backend.moves) == 2


def test_custom_obstacles_are_shared_with_generated_world(tmp_path):
    config = advanced(extra_boxes=((.5, 0., .45, .08, .08, .01),))
    box = scene_boxes('custom', config)[-1]
    assert box['name'] == 'occluder_custom_0' and box['size'] == [.08, .08, .01]
    world = generate_workcell(tmp_path/'world', 'custom', config).read_text()
    assert 'occluder_custom_0' in world and '0.5 0.0 0.45' in world
    assert Config.from_dict(json.loads(json.dumps(config.to_dict()))) == config


@pytest.mark.parametrize('changes', [dict(min_confirmations=4),dict(sequence_order=(0,0)),
    dict(extra_boxes=((.5,0,.4,-.1,.1,.1),)),dict(candidate_radius_m=float('nan'))])
def test_advanced_config_rejects_invalid_budgets_and_geometry(changes):
    with pytest.raises(ValueError):
        replace(advanced(), **changes)


def model_data():
    return {'feature_version':FEATURE_VERSION,'feature_names':list(FEATURE_NAMES),
            'mean':[0.]*6,'scale':[1.]*6,'minimum':[-1.]*6,'maximum':[2.]*6,
            'layers':[{'weight':np.zeros(shape).tolist(),'bias':np.zeros(shape[0]).tolist()}
                      for shape in [(16,6),(8,16),(1,8)]]}


def test_exported_model_shapes_finiteness_and_support_gate():
    data=model_data()
    model=ViewModel(data)
    features={'predicted_visible_fraction':1.,'projected_min_label_edge_px':100.,
              'incidence_cosine':.8,'camera_target_distance_m':.34,'target_direction_x':0.,'target_direction_y':.5}
    assert model.evaluate(features)['readability_score_uncalibrated']==.5
    assert model.evaluate(features)['within_training_support']
    assert not model.evaluate({**features,'projected_min_label_edge_px':10000.})['within_training_support']
    data['layers'][0]['weight'][0][0]=float('nan')
    with pytest.raises(ValueError):
        ViewModel(data)


def test_view_plan_is_reproducible_grouped_and_path_checked(tmp_path):
    plan=make_view_plan(123)
    assert plan==make_view_plan(123)
    assert plan!=make_view_plan(124)
    path=tmp_path/'plan.json'
    path.write_text(json.dumps(plan))
    loaded=load_plan(path)
    assert len(loaded['cases'])==12
    loaded['cases'][0]['case_id']='../outside'
    path.write_text(json.dumps(loaded))
    with pytest.raises(ValueError):
        load_plan(path)


def test_dashboard_rejects_invalid_control_and_media_paths(tmp_path):
    ocr=tmp_path/'ocr'
    ocr.mkdir()
    (ocr/'model.json').write_text('{}')
    dashboard=Dashboard(__import__('pathlib').Path('config/advanced_inspection.json'),ocr,None,tmp_path/'dashboard')
    assert dashboard.state()['status']=='idle'
    assert not dashboard.state()['learned_available']
    for options in ({'scenario':'../bad'},{'scenario':'clear','learned':'yes'},{'scenario':'clear','extra':'injected'}):
        with pytest.raises(ValueError):
            dashboard.start(options)
    with pytest.raises(ValueError):
        dashboard.media('../run.json')


def test_learned_ranking_changes_choice_but_cannot_bypass_motion_checks():
    config=replace(Config.load('config/active_inspection.json'), view_duration_weight=0.,view_path_weight=0.)
    class Model:
        def evaluate(self,row):
            return {'readability_score_uncalibrated':1. if row['viewpoint']=='view_4' else 0.,
                    'within_training_support':True,'model_status':'unit_learned'}
    goals=list(config.viewpoints()[2:4])
    selected=select_view(goals,context(config,'clear'),SelectionParameters.from_config(config),None,
                         lambda view:preview_cost(),time.monotonic()+10,Model())
    assert selected.viewpoint.name=='view_4'
    selected=select_view(goals,context(config,'clear'),SelectionParameters.from_config(config),None,
                         lambda view:preview_cost(ok=view.name!='view_4'),time.monotonic()+10,Model())
    assert selected.viewpoint.name=='view_3'


def test_research_comparison_keeps_budgets_and_error_denominators():
    config=advanced()
    for name in ('sequence_overhead','sequence_side','geometric','learned'):
        candidate=policy_config(config,name,2)
        assert candidate.max_views==3 and candidate.min_confirmations==2
        assert candidate.camera_positions==config.camera_positions
    assert wilson(0,0) is None
    assert wilson(0,5)[1]>0
    rows=[{'policy':policy,'case_id':'a','truth':'defective','outcome':outcome,'views':2,'elapsed_seconds':5.}
          for policy,outcome in [('geometric','ESCALATE'),('learned','ACCEPT')]]
    metrics=summary(rows)
    assert metrics['policies']['learned']['false_accept_rate']==1.
    assert metrics['policies']['geometric']['escalation_fraction']==1.


def test_cleanup_attempts_owned_group_even_after_leader_exits(monkeypatch):
    calls=[]
    def killpg(pid,sig):
        calls.append((pid,sig))
        raise ProcessLookupError
    monkeypatch.setattr('activevisionqa.validate_simulation.os.killpg',killpg)
    process=SimpleNamespace(pid=123,poll=lambda:0,wait=lambda **kw:0)
    stop_owned_process(process)
    assert calls and calls[0][0]==123


def test_followup_preserves_original_cases_and_forbids_refitting():
    original=make_view_plan(20261210)
    extra,combined=followup(original,20261211)
    assert combined['cases'][:len(original['cases'])]==original['cases']
    assert len(extra['cases'])==3 and all(c['split']=='test' for c in extra['cases'])
    assert not extra['model_refitting_allowed']
    assert not {c['part_id'] for c in original['cases']}.intersection(c['part_id'] for c in extra['cases'])


def test_included_trained_artifact_matches_runtime_feature_contract():
    model=ViewModel.load(__import__('pathlib').Path('models/view_selector_v1.json'))
    assert model.data['training']['framework']=='PyTorch'
    assert model.data['training']['groups']['train']
    features={'predicted_visible_fraction':1.,'projected_min_label_edge_px':100.,
              'incidence_cosine':.8,'camera_target_distance_m':.34,'target_direction_x':0.,'target_direction_y':.5}
    first=model.evaluate(features)
    assert 0.<=first['readability_score_uncalibrated']<=1.
    assert first==model.evaluate({**features,'expected_text':'IGNORED','future_ocr_label':0})
