"""Evidence corruption and decision failures must block a release audit."""

import hashlib
import json

import pytest

from activevisionqa.release_audit import verify_release
from activevisionqa.release_plan import make_release_plan


@pytest.fixture
def evidence(tmp_path):
    plan = make_release_plan()
    policies = ['sequence_overhead','geometric','learned']
    records = [{'case_id':c['case_id'],'policy':policy,'truth':c['truth'],
        'outcome':c['requested_behavior'],'views':1 if c['difficulty']=='tray_sealed' else 3,
        'audit':{'passed':True},'decision_audit':{'passed':True}}
        for c in plan['cases'] for policy in policies]
    documents = {'plan':plan,'model':{'training':{'groups':{'train':[],'validation':[]}}},
        'video_probe':{'duration_seconds':96.88,'frame_decode_checked':True},
        'comparison':{'complete':True,'matching_initial_states':True,'records':records},
        'demo':{'complete':True,'browser_errors':[],'episodes':[
            {'result':{'outcome':outcome},'camera_stream_advanced':True,'report_available':True}
            for outcome in ('ACCEPT','REJECT','ESCALATE')]}}
    manifest = {'schema_version':1,'version':'0.3.0','files_sha256':{},'video':'fixture.webm'}
    for key, value in documents.items():
        manifest[key] = key+'.json'
        (tmp_path/manifest[key]).write_text(json.dumps(value))
    protocol = {'plan_sha256':hashlib.sha256((tmp_path/'plan.json').read_bytes()).hexdigest(),
        'model_sha256':hashlib.sha256((tmp_path/'model.json').read_bytes()).hexdigest(),
        'model_refitting_allowed':False,'policies':policies,'max_views':3,'min_confirmations':2}
    documents['comparison']['protocol'] = protocol
    (tmp_path/'comparison.json').write_text(json.dumps(documents['comparison']))
    manifest['protocol'] = 'protocol.json'
    (tmp_path/'protocol.json').write_text(json.dumps(protocol))
    (tmp_path/'fixture.webm').write_bytes(b'unit-test-video-placeholder')
    (tmp_path/'package.xml').write_text('<package><version>0.3.0</version></package>')
    for path in tmp_path.iterdir():
        manifest['files_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    target = tmp_path/'manifest.json'

    def save():
        target.write_text(json.dumps(manifest))

    save()
    return tmp_path, manifest, save


def test_complete_evidence_can_be_checked(evidence):
    root, _, _ = evidence
    assert verify_release(root,root/'manifest.json')['robot_episodes']==24


def test_file_changes_cannot_silently_change_a_release(evidence):
    root, _, _ = evidence
    (root/'model.json').write_text('{}')
    with pytest.raises(ValueError,match='Changed release artifact'):
        verify_release(root,root/'manifest.json')


@pytest.mark.parametrize('fault,message',[
    ('incomplete','Incomplete or unmatched'),('wrong_decision','Incorrect or failed'),
    ('failed_audit','Failed motion/image'),('wrong_budget','class/budget mismatch')])
def test_trial_failures_are_detected_even_with_updated_file_hash(evidence,fault,message):
    root,manifest,save = evidence
    path = root/'comparison.json'
    comparison = json.loads(path.read_text())
    if fault=='incomplete':
        comparison['records'].pop()
    elif fault=='wrong_decision':
        comparison['records'][0]['outcome']='REJECT'
    elif fault=='failed_audit':
        comparison['records'][0]['audit']['passed']=False
    else:
        comparison['records'][0]['views']=4
    path.write_text(json.dumps(comparison))
    manifest['files_sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    save()
    with pytest.raises(ValueError,match=message):
        verify_release(root,root/'manifest.json')


def test_manifest_cannot_reference_files_outside_project(evidence):
    root,manifest,save = evidence
    manifest['files_sha256']['../not-project.txt']='0'*64
    save()
    with pytest.raises(ValueError,match='Invalid release path'):
        verify_release(root,root/'manifest.json')


def test_python_package_version_must_match_the_release(evidence):
    root,manifest,save = evidence
    manifest['version']='0.2.0'
    path=root/'package.xml'
    path.write_text('<package><version>0.2.0</version></package>')
    manifest['files_sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    save()
    with pytest.raises(ValueError,match='Package/release version mismatch'):
        verify_release(root,root/'manifest.json')
