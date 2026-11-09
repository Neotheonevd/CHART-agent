"""Offline checks for formal-source experiment admission and gold-free feedback."""
import hashlib,json
import pytest
import argus_formal32_bridge as bridge

def test_invalid_study_cannot_escape_experiment_root():
    for value in ['../gold','edit_0123456789abcdef','formal32_../x','formal32_'+('a'*17)]:
        with pytest.raises(ValueError):bridge.root(value)

def test_reject_incomplete_or_stale_module_hashes_before_prepare():
    with pytest.raises(ValueError,match='four exact'):
        bridge.register({'hypothesis':'test','formal_source':{'reader_relation.py':'0'*64}})
    with pytest.raises(ValueError,match='changed since'):
        bridge.register({'hypothesis':'test','formal_source':{n:'0'*64 for n in bridge.NAMES}})

def test_completed_feedback_preserves_freezes_but_hides_per_case_gold_ids(tmp_path,monkeypatch):
    monkeypatch.setattr(bridge,'root',lambda study:tmp_path)
    for arm in ('fixed','candidate','evolving'):
        data=b'[]';(tmp_path/(arm.upper()+'_PREDICTIONS.json')).write_bytes(data)
        (tmp_path/(arm.upper()+'_FROZEN.json')).write_text(json.dumps({'sha256':hashlib.sha256(data).hexdigest()}))
    (tmp_path/'PAIRED_RESULTS.json').write_text(json.dumps({'n':32,'arms':{},'architecture_vs_reference':{'wins':['private-case-gold-hit'],'losses':[],'net':1},'evolution_vs_fixed_architecture':{'wins':['private-case-2'],'losses':[],'net':1}}))
    d=bridge.status('formal32_'+'a'*16)
    assert d['status']=='complete'
    assert d['evolution_vs_fixed_architecture']=={'wins':1,'losses':0,'net':1}
    assert 'private-case' not in json.dumps(d)
    (tmp_path/'EVOLVING_PREDICTIONS.json').write_text('[{}]')
    with pytest.raises(AssertionError):bridge.status('formal32_'+'a'*16)

def test_failed_preflight_cannot_dispatch_or_retry(tmp_path,monkeypatch):
    monkeypatch.setattr(bridge,'root',lambda study:tmp_path)
    (tmp_path/'PREFLIGHT_FAILED.json').write_text(json.dumps({'paid_requests':0,'stage':'preflight'}))
    assert bridge.launch('formal32_'+'b'*16)['status']=='failed'
    assert not (tmp_path/'BATCH_STARTED.json').exists()


def test_actual_json_chat_payload_exposes_executed_policy():
    from run_argus_prediction_rsi32 import request_exposes_policy
    from v28_rsi.core import digest
    policy={"test_selection":"competing_predictions"};state={"active_policy":policy,"active_hash":digest(policy)}
    request={"messages":[{"role":"system","content":"Return JSON"},{"role":"user","content":json.dumps({"active_policy":policy,"active_skill_hash":digest(policy)})}]}
    assert request_exposes_policy(request,state)
    assert not request_exposes_policy(request,{"active_policy":{"different":True},"active_hash":digest({"different":True})})
    assert not request_exposes_policy({"messages":[{"role":"user","content":"the policy was used"}]},state)
