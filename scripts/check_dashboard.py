"""Browser integration check against a running, simulation-only dashboard.

Run with the optional Playwright environment. This starts/stops actual owned
simulation tasks through the UI; it is separate from the unit suite.
"""

import argparse
import json
from pathlib import Path
import time
import re

from playwright.sync_api import sync_playwright, expect


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8088')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--learned',action='store_true')
    parser.add_argument('--scenario',default='clear')
    parser.add_argument('--expected',choices=('ACCEPT','REJECT','ESCALATE'),default='ACCEPT')
    parser.add_argument('--scene-seed',type=int,default=42)
    parser.add_argument('--wrong-part',action='store_true')
    parser.add_argument('--skip-stop',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--disable-dev-shm-usage'])
        page=browser.new_page(viewport={'width':1440,'height':1150},device_scale_factor=1)
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(args.url)
        expect(page.locator("#connection")).to_have_text("Connected")
        page.screenshot(path=str(args.output/'idle.png'),full_page=True)
        state=page.request.get(args.url+'/api/state').json()
        assert page.request.post(args.url+'/api/start',data={'scenario':'clear'}).status==400
        assert page.request.post(args.url+'/api/start',headers={'X-AVQA-Token':state['token'],'Origin':'http://untrusted.invalid'},data={'scenario':'clear'}).status==400
        assert page.request.get(args.url+'/media/%2e%2e/run.json').status in (400,404)
        page.select_option('#scenario',args.scenario)
        if args.learned:
            page.locator('#learned').check()
        else:
            page.locator('#learned').uncheck()
        if args.scenario.startswith('tray_'):
            page.fill('#scene-seed',str(args.scene_seed))
            if args.wrong_part:
                page.locator('#wrong-part').check()
        page.click('#start')
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            current=page.request.get(args.url+'/api/state').json()
            if current.get('status')=='failed':
                (args.output/'failed_state.json').write_text(json.dumps(current,indent=2))
                raise AssertionError(current.get('error'))
            if isinstance(current.get('live_stamp'),(int,float)):
                break
            page.wait_for_timeout(500)
        else:
            raise AssertionError('No timestamped live camera stream')
        page.locator("#camera-image").wait_for(state="visible",timeout=180000)
        before=page.request.get(args.url+'/api/state').json()['live_stamp']
        expect(page.locator("#camera-frame")).not_to_have_text("",timeout=30000)
        deadline=time.monotonic()+30
        while time.monotonic()<deadline:
            after=page.request.get(args.url+'/api/state').json()['live_stamp']
            if isinstance(after,(int,float)) and after>before:
                break
            page.wait_for_timeout(500)
        else:
            raise AssertionError('Camera stream did not advance')
        page.screenshot(path=str(args.output/'live.png'),full_page=True)
        expect(page.locator("#status")).to_have_text(re.compile("^(complete|failed|stopped)$"),timeout=180000)
        state=page.request.get(args.url+'/api/state').json()
        assert state['status']=='complete',state
        assert state['result']['outcome']==args.expected,state['result']
        if args.expected in ('ACCEPT','REJECT'):
            assert len(state['images'])>=2
            assert any(e['stage']=='EVIDENCE_CONSENSUS' and e['consensus']['confirmations']>=2 for e in state['events'])
        if args.learned:
            assert any(e['stage']=='VIEW_MODEL' for e in state['events'])
            if args.expected in ('ACCEPT','REJECT'):
                assert any('readability_score_uncalibrated' in row for row in state['candidates'])
        assert page.request.get(args.url+state['report']).status==200
        assert page.request.get(args.url+'/media/events.jsonl').status==200
        page.screenshot(path=str(args.output/'complete.png'),full_page=True)
        report={'scenario':args.scenario,'scene_seed':args.scene_seed,'wrong_part':args.wrong_part,
                'barriers':state['barriers'],'learned':args.learned,'outcome':state['result'],
                'camera_stream_advanced':after>before,'recording':state['run_id'],
                'request_guards_passed':True,'browser_errors':errors,'stopping_checked':False}
        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path=str(args.output/'mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1')
        if not args.skip_stop:
            if args.wrong_part:
                page.locator('#wrong-part').uncheck()
            page.select_option('#scenario','covered')
            page.click('#start')
            expect(page.locator("#status")).to_have_text(re.compile("^(starting|running)$"))
            page.click('#stop')
            expect(page.locator("#status")).to_have_text("stopped",timeout=90000)
            report['stopping_checked']=True
        assert not errors,errors
        (args.output/'browser_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
        browser.close()


if __name__=='__main__':
    main()
