"""Loopback-only inspection dashboard and owned simulation lifecycle."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .assets import WORLD_SCENARIOS, scene_boxes
from .cli import run_name
from .config import Config
from .dataset import write_json
from .validate_simulation import stop_owned_process
from .tray import TRAY_SCENARIOS, tray_profile

WEB = Path(__file__).parent/'web'


class Dashboard:
    """One active job, fixed argument lists, no access to unrelated workcells."""

    def __init__(self, config: Path, ocr_model: Path, view_model: Path | None, output: Path):
        self.config,self.ocr_model,self.view_model = config.resolve(),ocr_model.resolve(),view_model.resolve() if view_model else None
        self.task_config=Config.load(self.config)
        self.active_config=self.task_config
        if not (self.ocr_model/'model.json').is_file():
            raise ValueError('OCR model bundle missing')
        self.output=output.resolve()
        self.output.mkdir(parents=True,exist_ok=True)
        self.token=secrets.token_urlsafe(24)
        self.lock=threading.RLock()
        self.cancel=threading.Event()
        self.directory=None
        self.status='idle'
        self.error=None
        self.thread=None
        self.scenario=None
        self.domain_base=int(os.environ.get('AVQA_DASHBOARD_DOMAIN','93'))
        if not 83<=self.domain_base<=130:
            raise ValueError('Dashboard base ROS domain must be in [83,130]')
        self.job_number=0

    def start(self, options: dict) -> str:
        """Validate all user choices before starting a simulation worker."""
        if set(options)-{'scenario','learned','gui','scene_seed','wrong_part'}:
            raise ValueError('Unknown inspection option')
        scenario=options.get('scenario','top_occluded')
        if scenario not in WORLD_SCENARIOS or scenario=='custom':
            raise ValueError('Unsupported dashboard scenario')
        learned,gui=options.get('learned',True),options.get('gui',False)
        if type(learned) is not bool or type(gui) is not bool:
            raise ValueError('learned and gui must be booleans')
        seed=options.get('scene_seed',42)
        wrong=options.get('wrong_part',False)
        if type(seed) is not int or not 0<=seed<2**31 or type(wrong) is not bool:
            raise ValueError('Provide a nonnegative integer scene seed and boolean wrong_part')
        config=tray_profile(self.task_config,scenario,seed,wrong) if scenario in TRAY_SCENARIOS else self.task_config
        if wrong and scenario not in TRAY_SCENARIOS:
            raise ValueError('Wrong-part option applies to tray inspection only')
        if learned and (self.view_model is None or not self.view_model.is_file()):
            raise ValueError('Train/provide a view model, or select the geometric policy')
        if learned and self._learned_domain()=='incoming_part_ID_in_transport_tray' and scenario not in TRAY_SCENARIOS:
            raise ValueError('The tray model requires a tray task; use geometry for original diagnostics')
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError('An inspection is already running')
            self.directory=self.output/('inspection_'+run_name())
            self.directory.mkdir(exist_ok=False)
            self.scenario,self.status,self.error=scenario,'starting',None
            self.active_config=config
            write_json(self.directory/'config.json',config.to_dict())
            write_json(self.directory/'task.json',{'scenario':scenario,'scene_seed':seed,
                'wrong_part':wrong,'use_case':'incoming_part_ID_in_transport_tray' if scenario in TRAY_SCENARIOS else 'baseline'})
            self.cancel.clear()
            domain=self.domain_base+(self.job_number % 100)
            self.job_number+=1
            self.thread=threading.Thread(target=self._run,args=(self.directory,scenario,learned,gui,domain),daemon=True)
            self.thread.start()
            return self.directory.name

    def stop(self):
        """Request shutdown of this dashboard's inspection and simulator only."""
        self.cancel.set()

    def _learned_domain(self):
        if self.view_model and self.view_model.is_file():
            return json.loads(self.view_model.read_text()).get('training',{}).get('use_case','diagnostic')
        return 'diagnostic'

    def _run(self, directory: Path, scenario: str, learned: bool, gui: bool, domain: int):
        project=Path(__file__).resolve().parent.parent
        env=os.environ.copy()
        env['AVQA_ROS_DOMAIN_ID']=str(domain)
        env['AVQA_GZ_PARTITION']='avqa_dashboard_'+directory.name
        simulator=inspector=None
        terminal_status='failed'
        try:
            with (directory/'simulation.log').open('x') as simulation_log, (directory/'inspection.log').open('x') as inspection_log:
                simulator=subprocess.Popen(['bash',str(project/'scripts/run_simulation.sh'),f'gui:={str(gui).lower()}',
                    'scenario:='+scenario,'config:='+str(directory/'config.json'),'output_root:='+str(directory/'worlds')],
                    env=env,cwd=project,stdout=simulation_log,stderr=subprocess.STDOUT,start_new_session=True)
                command=['bash',str(project/'scripts/inspect_robot.sh'),'--config',str(directory/'config.json'),
                    '--scenario',scenario,'--ocr-model',str(self.ocr_model),'--live-preview','--output',str(directory/'run')]
                if learned:
                    command.extend(['--view-model',str(self.view_model)])
                inspector=subprocess.Popen(command,env=env,cwd=project,stdout=inspection_log,
                    stderr=subprocess.STDOUT,start_new_session=True)
                self.status='running'
                deadline=time.monotonic()+360
                while inspector.poll() is None:
                    if self.cancel.wait(.2) or time.monotonic()>deadline:
                        self.status='stopping'
                        break
                if inspector.poll() is None:
                    stop_owned_process(inspector)
                    terminal_status='stopped' if self.cancel.is_set() else 'failed'
                else:
                    terminal_status='complete' if inspector.returncode in (0,3) else 'failed'
                if terminal_status=='failed':
                    self.error=(directory/'inspection.log').read_text()[-2500:]
        except Exception as exc:
            terminal_status,self.error='failed',f'{type(exc).__name__}: {exc}'
        finally:
            self.status='finishing'
            if inspector is not None:
                stop_owned_process(inspector)
            if simulator is not None:
                stop_owned_process(simulator)
            self.status=terminal_status

    def state(self) -> dict:
        """Read append-only events, tolerating one partially written last line."""
        with self.lock:
            directory=self.directory
            result={'status':self.status,'error':self.error,'scenario':self.scenario,'token':self.token,
                'learned_available':bool(self.view_model and self.view_model.is_file()),
                'events':[],'result':None,'images':[],'candidates':[],'live_image':None,'live_stamp':None}
            result['limits']={'max_views':self.active_config.max_views,
                'min_confirmations':self.active_config.min_confirmations,'candidate_count':len(self.active_config.viewpoints())}
            result['scene_seed']=self.active_config.scene_seed
            result['barriers']=len(scene_boxes(self.scenario or 'clear',self.active_config))-2
            result['expected_identifier']=self.active_config.expected_text
            result['learned_domain']=self._learned_domain()
            result['layout']={'frame_id':self.active_config.world_frame,'target':self.active_config.target,
                'boxes':scene_boxes(self.scenario or 'clear',self.active_config),
                'goals':[{'name':v.name,'position':v.camera_pose.position} for v in self.active_config.viewpoints()]}
            if directory is None:
                return result
            result['run_id']=directory.name
            run=directory/'run'
            events_path=run/'events.jsonl'
            if events_path.is_file():
                for line in events_path.read_text().splitlines():
                    try:
                        result['events'].append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            for name,key in [('result.json','result'),('live_camera.json','camera')]:
                if (run/name).is_file():
                    try:
                        result[key]=json.loads((run/name).read_text())
                    except json.JSONDecodeError:
                        pass
            if (run/'live_camera.jpg').is_file():
                result['live_image']='/media/live_camera.jpg'
                result['live_stamp']=result.get('camera',{}).get('timestamp')
            for event in result['events']:
                if event['stage']=='VIEW_SELECTION':
                    result['candidates']=event['candidates']
                    result['selected']=event['selected']
                if event['stage']=='ASSESS':
                    result['images'].append({'path':'/media/'+event['image'],'evidence':event['evidence'],
                        'viewpoint':event['viewpoint'],'roi':'/media/'+event['roi_image'] if event.get('roi_image') else None})
            result['report']='/media/report.html' if (run/'report.html').is_file() else None
            result['events']=result['events'][-120:]
            return result

    def media(self, name: str) -> Path:
        """Serve a narrow filename allowlist inside the current run only."""
        if not re.fullmatch(r'(?:view_\d{2}(?:_roi)?\.png|live_camera\.jpg|report\.html|run\.json|result\.json|events\.jsonl)',name):
            raise ValueError('Invalid media path')
        if self.directory is None:
            raise ValueError('No active recording')
        path=self.directory/'run'/name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Media not available')
        return path


def handler_for(dashboard: Dashboard):
    """Use same-origin requests plus a per-process token for control actions."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def send(self, data: bytes, kind='application/json', status=200, report=False):
            self.send_response(status)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',
                "default-src 'self'; script-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'" if report
                else "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)
        def allowed_host(self):
            return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        def do_GET(self):
            try:
                if not self.allowed_host():
                    raise ValueError('Unexpected Host')
                path=urlparse(self.path).path
                if path=='/api/state':
                    self.send(json.dumps(dashboard.state(),allow_nan=False).encode())
                elif path in ('/','/dashboard.js','/dashboard.css'):
                    name='index.html' if path=='/' else path[1:]
                    kind={'index.html':'text/html; charset=utf-8','dashboard.js':'text/javascript','dashboard.css':'text/css'}[name]
                    self.send((WEB/name).read_bytes(),kind)
                elif path.startswith('/media/'):
                    item=dashboard.media(path.removeprefix('/media/'))
                    self.send(item.read_bytes(),{'.png':'image/png','.jpg':'image/jpeg','.html':'text/html; charset=utf-8',
                        '.json':'application/json','.jsonl':'application/x-ndjson'}[item.suffix],report=item.name=='report.html')
                else:
                    self.send(b'{"error":"Not found"}',status=404)
            except (ValueError,OSError) as exc:
                self.send(json.dumps({'error':str(exc)}).encode(),status=400)
        def do_POST(self):
            try:
                if not self.allowed_host() or self.headers.get('X-AVQA-Token')!=dashboard.token:
                    raise ValueError('Invalid dashboard control token/host')
                origin=self.headers.get('Origin')
                if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
                    raise ValueError('Cross-origin control rejected')
                length=int(self.headers.get('Content-Length','0'))
                if not 0<=length<=4096:
                    raise ValueError('Request too large')
                options=json.loads(self.rfile.read(length) or b'{}')
                if not isinstance(options,dict):
                    raise ValueError('Expected JSON object')
                if self.path=='/api/start':
                    result={'run_id':dashboard.start(options)}
                elif self.path=='/api/stop':
                    dashboard.stop()
                    result={'status':'stopping'}
                else:
                    raise ValueError('Unknown control route')
                self.send(json.dumps(result).encode())
            except (ValueError,OSError) as exc:
                self.send(json.dumps({'error':str(exc)}).encode(),status=400)
    return Handler


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('config/advanced_inspection.json'))
    parser.add_argument('--ocr-model',type=Path,required=True)
    parser.add_argument('--view-model',type=Path)
    parser.add_argument('--output',type=Path,default=Path('outputs/dashboard'))
    parser.add_argument('--port',type=int,default=8088)
    args=parser.parse_args(argv)
    dashboard=Dashboard(args.config,args.ocr_model,args.view_model,args.output)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_for(dashboard))
    print(f'ActiveVisionQA dashboard: http://127.0.0.1:{server.server_port}',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        dashboard.stop()
        if dashboard.thread:
            dashboard.thread.join(timeout=45)
        server.server_close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
