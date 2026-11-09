"""Native repair feedback/overlay contracts; no model requests."""
import copy
import json

import pytest

from run_attribution import HERE
from v28_rsi.core import digest
from v28_rsi.experience_feedback import WitnessStore
from v28_rsi.external_prompt_policy import ExternalPromptPolicy
from v28_rsi.repair_prompt_trial import RepairPromptPolicy,TaskPromptProvider,feedback


def raw(ref,target):
    return {'target':target,'updates':{'append_guidance':{'content':'Use a public postcondition to test a claimed action effect before discarding the component.',
        'applicability':'A complete plan fails while an action may have changed a relevant state.',
        'limitations':'Local state change does not establish whole-task success.'}},
        'defect':'A claimed component failure lacked a discriminating observation.', 'evidence_refs':[ref],
        'expected_effect':'The next test separates a component effect from whole-plan success.',
        'experience':{'failure_pattern':'Unsupported causal credit','method_change':'Public postcondition check',
            'applicability':'Partially effective plans','limitations':'No benchmark score gain established'}}


def test_repair_scope_inherited_by_real_successor_without_changing_attribution_scope():
    store=WitnessStore();ref=store.put({'actual_observation':'A real source event'});receipt=store.read([ref])
    with pytest.raises(ValueError,match='phase target'):
        ExternalPromptPolicy().propose(raw(ref,'repairer'),phase='task',read_receipts=[receipt])
    child=RepairPromptPolicy().propose(raw(ref,'repairer'),phase='task',read_receipts=[receipt])
    assert isinstance(child,RepairPromptPolicy)
    request=child.learning_request(phase='task',feedback={'events':[]})
    assert set(json.loads(request['messages'][1]['content'])['editable_schema'])=={'reader','repairer'}


def test_all_native_records_and_ten_actions_remain_complete_and_identity_is_not_exposed():
    records=[{'stage':'actual_evaluation','task_id':'encoded-fault-secret','receipt':{
        'proposal':{'changes':[{'name':'action'+str(i)} for i in range(10)]},
        'outcome':{'success':False,'absolute_error':1,'tool_results':[{'index':i} for i in range(10)]}}}]
    incumbent={'proposal':{'changes':[]},'outcome':{'success':False,'absolute_error':1}}
    packet,store=feedback(records,{'goal':'Complete a public request'},incumbent,{},identities=['encoded-fault-secret'])
    item=packet['events'][0]['observed_event']
    source=store.read([item['source_index_ref']])['witnesses'][0]['value']['complete_source_index'][0]
    original=store.read([source['witness_ref']])['witnesses'][0]['value']
    assert len(original['receipt']['proposal']['changes'])==len(original['receipt']['outcome']['tool_results'])==10
    assert 'task_id' not in original and 'encoded-fault-secret' not in json.dumps(packet)


def test_empty_overlay_is_exact_and_selected_rule_changes_only_its_real_prompt_slot(tmp_path):
    class Gate:stop=False
    request={'messages':[{'role':'system','content':'Act as the Repairer. Original JSON contract.'},
        {'role':'user','content':'{"observed":true}'}]}
    base=RepairPromptPolicy();adapter=TaskPromptProvider(Gate(),tmp_path,base,{},token_cap=1000)
    transformed,info=adapter.transformed(request);assert transformed==request
    store=WitnessStore();ref=store.put({'event':'actual'});child=base.propose(raw(ref,'repairer'),phase='task',read_receipts=[store.read([ref])])
    identity=child.export()['lessons']['repairer'][0]['id']
    active=TaskPromptProvider(Gate(),tmp_path,child,{'repairer':[identity]},token_cap=1000)
    actual,info=active.transformed(request)
    assert actual['messages'][0]['content'].startswith(request['messages'][0]['content'])
    assert 'public postcondition' in actual['messages'][0]['content'] and info['active_ids']==[identity]
    assert actual['messages'][1:]==request['messages'][1:]
    reader=copy.deepcopy(request);reader['messages'][0]['content']='Act as the repair Reader. Original JSON contract.'
    assert active.transformed(reader)[0]==reader


def test_real283_record_history_is_indexed_without_source_prefix_truncation():
    data=json.loads((HERE/'studies/complete_feedback_recovery_54_agent_preflight/COMMON_PREFIX.json').read_text(encoding='utf-8'))
    packet,store=feedback(data['merged_records'],data['native_context']['task_input']['public_requirements'],
        data['native_context']['incumbent'],{},identities=tuple(data['host_row'][k] for k in ('task_id','case_id')))
    assert packet['events'][0]['observed_event']['source_count']==len(data['merged_records'])==283
    assert all(data['host_row'][k] not in json.dumps(packet,ensure_ascii=False) for k in ('task_id','case_id'))
    index=store.read([packet['events'][0]['observed_event']['source_index_ref']],max_bytes=1000000)['witnesses'][0]['value']['complete_source_index']
    assert [r['step'] for r in index]==list(range(283))


def test_learning_starts_from_best_already_observed_receipt_not_empty_initial_plan():
    from run_repair_prompt_trial import state_from_prefix
    data=json.loads((HERE/'studies/complete_feedback_recovery_54_agent_preflight/COMMON_PREFIX.json').read_text(encoding='utf-8'))
    state=state_from_prefix(data)
    assert state['incumbent']['outcome']['absolute_error']==1
    assert not state['incumbent']['outcome']['success']
    assert state['records']==data['merged_records']
