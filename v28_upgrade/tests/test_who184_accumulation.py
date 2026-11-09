"""Offline checks of the full-run data boundary and actual successor use."""
import copy
import json

import run_who184_accumulation as m


def rows():
    return m.read(m.HERE/'data/original_requests.json')['requests']


def test_all184_original_requests_are_unchanged_and_complete_predictions_valid():
    entries = rows()
    assert len(entries) == len({r['case'] for r in entries}) == 184
    policy = m.CorrectablePolicy.seed()
    for row in entries:
        assert m.comparison_request(row, policy) == row['request']
        raw = m.read(m.OLD/'cases'/row['case']/'response.json')
        decision = json.loads(raw['choices'][0]['message']['content'])
        m.V28Checkpoint(row['case'], row['request']).validate_decision(decision, require_quote=False)


def test_feedback_is_whole_source_and_contains_no_attribution_labels():
    group = rows()[:16]
    results = []
    for row in group:
        pred = m.read(m.OLD/'cases'/row['case']/'prediction.json')
        results.append({'fixed':{'decision':pred}})
    packet = m.feedback(group, results, 'fixed')
    m.V28Checkpoint(group[0]['case'], group[0]['request'])
    from v28_rsi.capability_agent import clean_learning_input
    clean_learning_input(packet)
    assert packet['events']
    # Card IDs can recur across cases, so test against complete card objects.
    originals = [c for row in group for c in json.loads(row['request']['messages'][1]['content'])['event_cards']]
    for event in packet['events']:
        item = event['observed_event']
        assert event['record_hash'] == m.digest(item)
        assert item['complete_source_cards']
        assert all(c in originals for c in item['complete_source_cards'])


class StubGate:
    def __init__(self, target, refs):
        self.requests = []
        self.target, self.refs = target, refs

    def generate(self, folder, request, output):
        self.requests.append(copy.deepcopy(request))
        return {'target':self.target, 'updates':{'append_guidance':{
            'content':'Check whether a claim has its own observed witness before generalizing.',
            'applicability':'When a prior explanation lacks a direct witness.',
            'limitations':'Does not identify an answer without task evidence.'}},
            'defect':'Observed unsupported inference.', 'evidence_refs':self.refs,
            'expected_effect':'Next update checks its supporting observation.',
            'experience':{'failure_pattern':'Unsupported generalization', 'method_change':'Witness check',
                'applicability':'Missing direct support', 'limitations':'Unvalidated empirical value'}}


def test_successor_is_used_and_fixed_function_remains_fixed(tmp_path):
    seed = m.CorrectablePolicy.seed()
    event = {'stage':'actual_method_update_attempt', 'raw':{'updates':{}}, 'changed':False, 'error':None}
    packet = {'events':[{'record_hash':m.digest(event),'observed_event':event}]}
    meta = StubGate('updater',[m.digest(event)])
    successor = m.update(seed, packet, tmp_path/'meta', meta, meta=True)
    assert successor.policy_hash != seed.policy_hash
    child = StubGate('judger',[m.digest(event)])
    learned = m.update(successor, packet, tmp_path/'child', child)
    actual = m.read(tmp_path/'child'/'UPDATE.json')
    assert actual['executed_function_hash'] == m.ImprovementProgram(successor.compile().modifier).function_hash('improve')
    assert actual['executed_function_hash'] != m.ImprovementProgram(seed.compile().modifier).function_hash('improve')
    assert 'Check whether a claim' in child.requests[0]['messages'][0]['content']
    fixed = m.update(seed, packet, tmp_path/'fixed', child)
    assert m.ImprovementProgram(fixed.compile().modifier).function_hash('improve') == m.ImprovementProgram(seed.compile().modifier).function_hash('improve')
    req = m.comparison_request(rows()[0],learned)
    assert req['messages'][0]['content'].endswith(rows()[0]['request']['messages'][0]['content'])
    assert req['messages'][1:] == rows()[0]['request']['messages'][1:]


def test_invalid_update_retains_parent_and_records_the_real_attempt(tmp_path):
    seed = m.CorrectablePolicy.seed()
    gate = StubGate('judger',['invented-event'])
    kept = m.update(seed, {'events':[]}, tmp_path/'bad', gate)
    assert kept.policy_hash == seed.policy_hash
    actual = m.attempt(tmp_path/'bad')
    assert not actual['changed'] and actual['error']['type'] == 'ValueError'


def test_echoed_format_metadata_does_not_discard_an_otherwise_valid_update(tmp_path):
    seed = m.CorrectablePolicy.seed()
    event = {'stage':'source observation'}
    packet = {'events':[{'record_hash':m.digest(event),'observed_event':event}]}
    class TypedGate(StubGate):
        def generate(self, *args, **kwargs):
            return {'type':'json_object', **super().generate(*args,**kwargs)}
    gate = TypedGate('updater',[m.digest(event)])
    child = m.update(seed,packet,tmp_path/'typed',gate,meta=True)
    record = m.read(tmp_path/'typed'/'UPDATE.json')
    assert child.policy_hash != seed.policy_hash
    assert record['model_raw']['type']=='json_object' and 'type' not in record['raw']
    payload = json.loads(gate.requests[0]['messages'][1]['content'])
    assert set(payload['editable_schema'])=={'updater'}


def test_unknown_request_is_not_resent_and_other_requests_keep_reserved_cost(tmp_path,monkeypatch):
    import pytest
    monkeypatch.setattr(m,'unknowns',lambda:set())
    clients=[]
    class Fake:
        def __init__(self,*args,**kwargs):
            self.receipts=[];self.blocked_unknown=False;self.used_tokens=0
            clients.append(self)
        def prepare(self,request):
            return request,10
        def generate(self,request):
            if request['messages'][0]['content']=='first':
                self.receipts=[{'status':'UNKNOWN'}];self.blocked_unknown=True
                raise RuntimeError('mock unresolved connection')
            self.receipts=[{'status':'COMPLETE'}];self.used_tokens=3
            return {'ok':True}
    monkeypatch.setattr(m,'provider',Fake)
    gate=m.Gate(tmp_path)
    first={'messages':[{'role':'user','content':'first'}]}
    with pytest.raises(RuntimeError,match='mock unresolved'):
        gate.generate(tmp_path/'a',first)
    assert not gate.stop and gate.reserved==10 and gate.calls==1
    with pytest.raises(RuntimeError,match='Historical UNKNOWN'):
        gate.generate(tmp_path/'b',first)
    assert gate.calls==1
    result=gate.generate(tmp_path/'c',{'messages':[{'role':'user','content':'second'}]})
    assert result=={'ok':True} and gate.calls==2 and gate.tokens==3 and gate.reserved==10
