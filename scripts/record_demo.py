"""Record an actual local dashboard walkthrough, with audited robot outcomes.

Uses the optional pinned Playwright environment and its video encoder. The
dashboard must already be running. No generated frames or mock robot results.
"""

import argparse
import json
from pathlib import Path
import time

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8088')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    errors, episodes = [], []
    started = time.monotonic()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=['--disable-dev-shm-usage'])
        context = browser.new_context(viewport={'width':1440, 'height':1100},
            record_video_dir=str(args.output/'video'),
            record_video_size={'width':1440, 'height':1100})
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url)
        expect(page.locator('#connection')).to_have_text('Connected')
        for scenario, wrong, expected in (
                ('tray_hard',False,'ACCEPT'),
                ('tray_hard',True,'REJECT'),
                ('tray_sealed',False,'ESCALATE')):
            page.select_option('#scenario', scenario)
            page.fill('#scene-seed','42')
            page.locator('#wrong-part').set_checked(wrong)
            page.locator('#learned').check()
            page.locator('#start').scroll_into_view_if_needed()
            page.wait_for_timeout(1500)
            previous_run = page.request.get(args.url+'/api/state').json().get('run_id')
            page.click('#start')
            observed_stamps = []
            deadline = time.monotonic()+240
            while time.monotonic()<deadline:
                state = page.request.get(args.url+'/api/state').json()
                if state.get('run_id') == previous_run:
                    page.wait_for_timeout(250)
                    continue
                stamp = state.get('live_stamp')
                if isinstance(stamp,(int,float)):
                    observed_stamps.append(stamp)
                if state['status'] in ('complete','failed','stopped'):
                    # The start call is synchronous; its worker was created
                    # before the HTTP response, so this is the current task.
                    break
                page.wait_for_timeout(500)
            else:
                raise AssertionError('Demo inspection exceeded its bounded wait')
            assert state['status']=='complete',state.get('error')
            assert state['result']['outcome']==expected,state['result']
            assert len(set(observed_stamps))>=2,'No advancing live camera evidence'
            assert any(e['stage']=='VIEW_MODEL' for e in state['events'])
            if expected in ('ACCEPT','REJECT'):
                assert any(e['stage']=='EVIDENCE_CONSENSUS' and
                    e['consensus']['confirmations']>=2 for e in state['events'])
            expect(page.locator('#status')).to_have_text('complete',timeout=10000)
            expect(page.locator('#outcome')).to_have_text(expected)
            assert page.request.get(args.url+state['report']).status==200
            page.screenshot(path=str(args.output/f'{expected.lower()}.png'),full_page=True)
            episodes.append({'scenario':scenario,'wrong_part':wrong,
                'expected':expected,'result':state['result'],'run_id':state['run_id'],
                'barriers':state['barriers'],'camera_stream_advanced':True,
                'report_available':True})
            page.locator('#observations').scroll_into_view_if_needed()
            page.wait_for_timeout(2500)
            page.locator('#layout-map').scroll_into_view_if_needed()
            page.wait_for_timeout(2500)
            page.evaluate('window.scrollTo(0,0)')
        assert not errors,errors
        video = page.video
        context.close()
        video.save_as(str(args.output/'demo.webm'))
        browser.close()
    report={'scope':'actual local Gazebo/MoveIt dashboard recording, no hardware',
        'complete':True,'episodes':episodes,'browser_errors':errors,
        'recording_seconds':time.monotonic()-started,'video':'demo.webm'}
    (args.output/'demo_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
