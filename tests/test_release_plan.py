"""Final holdout balance, isolation and real geometric difficulty contracts."""

import json
from pathlib import Path

import pytest

from activevisionqa.config import Config
from activevisionqa.release_plan import make_release_plan
from activevisionqa.tray import TRAY_SCENARIOS
from activevisionqa.view_data import load_plan


def test_release_holdout_is_balanced_and_excludes_all_fitting_groups(tmp_path):
    plan = make_release_plan()
    assert plan == make_release_plan()
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    load_plan(path)
    cases = plan['cases']
    assert len(cases) == 8 and all(c['split'] == 'test' for c in cases)
    assert len({c['layout_seed'] for c in cases}) == 8
    assert {(c['difficulty'], c['truth']) for c in cases} == {
        (level, truth) for level in TRAY_SCENARIOS for truth in ('acceptable','defective')}
    for model_path in Path('models').glob('*selector_v1.json'):
        groups = json.loads(model_path.read_text())['training']['groups']
        fitting = set(groups['train'] + groups['validation'])
        assert not fitting.intersection(c['part_id'] for c in cases)
    for case in cases:
        config = Config.from_dict(case['config'])
        assert config.roi_inset_px == 8 and config.min_confirmations == 2
        assert (config.expected_text == config.surface_text) == (case['truth'] == 'acceptable')
        assert len(config.extra_boxes) == dict(zip(TRAY_SCENARIOS,(2,4,8,9)))[case['difficulty']]
        if case['difficulty'] == 'tray_sealed':
            assert case['requested_behavior'] == 'ESCALATE'


@pytest.mark.parametrize('seed', [-1, True, 2**31])
def test_release_plan_rejects_invalid_seed(seed):
    with pytest.raises(ValueError):
        make_release_plan(seed)
