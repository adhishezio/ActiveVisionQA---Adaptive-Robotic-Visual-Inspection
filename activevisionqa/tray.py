"""Seeded incoming-part tray inspection with progressively obstructed views."""

from dataclasses import replace

import numpy as np

TRAY_SCENARIOS = ('tray_easy', 'tray_medium', 'tray_hard', 'tray_sealed')


def tray_boxes(scenario: str, target, seed: int) -> list[dict]:
    """Return registered opaque boxes in world meters, not discovered geometry.

    Tray walls stand on the table. The hard tray retains a left-side opening;
    that opening is a geometric opportunity, not a guarantee of robot IK or OCR.
    The sealed case deliberately removes all readable label views.
    """
    if scenario not in TRAY_SCENARIOS:
        raise ValueError('Unknown tray difficulty')
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('Tray seed must be a nonnegative 31-bit integer')
    rng = np.random.default_rng(seed)
    x,y,z = target
    floor = z-.042
    height = float(rng.uniform(.214,.224))
    gap = float(rng.uniform(.067,.074))
    boxes = []

    def standing(name, px, py, sx, sy, h):
        boxes.append({'name':name, 'position':[px,py,floor+h/2], 'size':[sx,sy,h]})

    standing('tray_front_wall',x,y-gap,.20,.012,height)
    standing('tray_back_wall',x,y+gap,.20,.012,height)
    if scenario != 'tray_easy':
        standing('tray_right_wall',x+.11,y,.012,.22,.28)
        boxes.append({'name':'tray_overhead_brace',
            'position':[x+float(rng.uniform(-.006,.006)),y,z+float(rng.uniform(.192,.204))],
            'size':[.11,.085,.012]})
    if scenario in ('tray_hard','tray_sealed'):
        standing('tray_low_left_lip',x-.11,y,.012,.22,.055)
        standing('tray_front_packing_post',x-.11,y-.092,.024,.028,.22)
        standing('tray_back_packing_post',x-.11,y+.092,.024,.028,.22)
        standing('tray_neighbour_part',x+.16,y+.045,.055,.07,.14)
    if scenario == 'tray_sealed':
        boxes.append({'name':'tray_label_cover','position':[x,y,z+.0275], 'size':[.21,.12,.035]})
    return boxes


def tray_profile(base, scenario: str, seed: int, wrong_part: bool = False):
    """Create a bounded task config; the actual robot still validates motion."""
    if base.marking_kind!='text':
        raise ValueError('Tray part-ID tasks require a text inspection config')
    tray_boxes(scenario,base.target,seed)
    if type(wrong_part) is not bool:
        raise ValueError('wrong_part must be boolean')
    text = base.expected_text
    if wrong_part:
        text = text[:-1]+('0' if text[-1]!='0' else '1')
    return replace(base,scene_seed=seed,surface_text=text,max_views=4,roi_inset_px=8,
                   min_confirmations=2,max_candidate_previews=8,max_episode_seconds=140.)
