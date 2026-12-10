"""Frozen, balanced simulation holdout for the final prototype evaluation."""

import argparse
from dataclasses import replace
from pathlib import Path

from .config import Config
from .dataset import write_json
from .tray import TRAY_SCENARIOS, tray_boxes, tray_profile
from .view_data import make_view_plan


def make_release_plan(seed: int = 20261213) -> dict:
    """Reserve eight fresh scenes; never select them using inspection outcomes.

    Each difficulty has one matching and one wrong identifier, with different
    layout seeds, identifiers, poses, yaw and illumination. All cases are test
    only. This extends coverage within the same registered fixture/font family.
    """
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('Release seed must be a nonnegative 31-bit integer')
    plan = make_view_plan(seed, (1, 1, 8))
    cases = [case for case in plan['cases'] if case['split'] == 'test']
    for index, case in enumerate(cases):
        difficulty = TRAY_SCENARIOS[index // 2]
        wrong_part = bool(index % 2)
        layout_seed = (seed + 1009 * (index + 1)) % (2**31)
        base = Config.from_dict(case['config'])
        config = tray_profile(base, difficulty, layout_seed, wrong_part)
        boxes = tray_boxes(difficulty, config.target, layout_seed)
        config = replace(config, extra_boxes=tuple(
            tuple(box['position'] + box['size']) for box in boxes))
        goals = config.viewpoints()
        capture = replace(config, candidate_mode='fixed', min_confirmations=1,
            max_views=8, camera_positions=tuple(
                goals[j].camera_pose.position for j in (0, 1, 2, 3, 4, 8, 10, 17)))
        case.update(part_id=f'release_{seed}_part_{index:04d}',
            difficulty=difficulty, layout_seed=layout_seed,
            config=config.to_dict(), capture_config=capture.to_dict(),
            truth='defective' if wrong_part else 'acceptable',
            requested_behavior='ESCALATE' if difficulty == 'tray_sealed'
                else ('REJECT' if wrong_part else 'ACCEPT'))
    return {**plan, 'cases':cases, 'use_case':'incoming_part_ID_in_transport_tray',
        'evaluation_stage':'final_frozen_model_holdout',
        'model_refitting_allowed':False,
        'scope':'eight predeclared test scenes; all tray difficulties and both ID classes; same registered font/fixture family',
        'outcome_policy':'retain all errors, abstentions and planning failures; no fitting or scene replacement after evaluation'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=20261213)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    write_json(args.output, make_release_plan(args.seed))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
