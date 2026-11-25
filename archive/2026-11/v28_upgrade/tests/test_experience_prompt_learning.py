"""No API tests: complete coverage, real retrieval, prompt scope and old capacity fault."""
import copy
import json

import pytest

from run_attribution import HERE
from v28_rsi.core import digest
from v28_rsi.correctable_policy import CorrectablePolicy
from v28_rsi.experience_feedback import build_feedback,WitnessStore,size
from v28_rsi.external_prompt_policy import ExternalPromptPolicy


SOURCE=HERE/'studies/who184_accumulation_57'


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def proposal(ref,target='judger',content='Check an observation against its original witness before generalizing.'):
    return {'target':target,'updates':{'append_guidance':{'content':content,
        'applicability':'When a proposed claim relies on an observed event.',
        'limitations':'A provenance match does not establish causal correctness.'}},
        'defect':'An observed premise lacked a verified witness.','evidence_refs':[ref],
        'expected_effect':'The next reasoning step consults the complete source.',
        'experience':{'failure_pattern':'Unsupported premise','method_change':'Source check',
            'applicability':'Source-dependent claims','limitations':'No empirical gain yet'}}


def test_every184_trajectory_is_present_and_every_original_card_can_be_read():
    rows=load(SOURCE/'COHORT.json');covered=[]
    for start in range(0,len(rows),16):
        group=rows[start:start+16]
        results=[{'recursive':load(SOURCE/'cases'/r['case']/'recursive'/'PREDICTION.json')} for r in group]
        packet,store=build_feedback(group,results,'recursive')
        assert len(packet['events'])==len(group) and size(packet)<=65000
        assert packet['coverage']['omitted_trajectories']==0
        for row,event in zip(group,packet['events']):
            item=event['observed_event'];covered.append(item['trajectory_ref'])
            assert digest(item)==event['record_hash']
            original=json.loads(row['request']['messages'][1]['content'])
            assert item['trajectory_ref']==digest(original)
            index=store.read([item['source_index_ref']])['witnesses'][0]['value']['complete_source_index']
            assert len(index)==len(original['event_cards'])
            for metadata,card in zip(index,original['event_cards']):
                value=store.read([metadata['witness_ref']],max_bytes=1000000)['witnesses'][0]
                assert value['value']==card
                for ref,window in zip(metadata['window_refs'],card['source_windows']):
                    assert store.read([ref],max_bytes=1000000)['witnesses'][0]['value']==window
    assert len(covered)==len(set(covered))==184


def test_tiny_budget_fails_explicitly_instead_of_dropping_cases():
    row=load(SOURCE/'COHORT.json')[0]
    with pytest.raises(ValueError,match='do not drop cases'):
        build_feedback([row],[{'recursive':{'decision':None}}],'recursive',max_bytes=50)


def test_unread_or_modified_witness_cannot_support_a_rule_and_new_rule_is_inactive():
    store=WitnessStore();ref=store.put({'event':'An actual source observation'})
    parent=ExternalPromptPolicy();raw=proposal(ref)
    with pytest.raises(ValueError,match='unread witness'):parent.propose(raw,phase='task',read_receipts=[])
    receipt=store.read([ref]);changed=copy.deepcopy(receipt);changed['witnesses'][0]['value']['event']='changed'
    with pytest.raises(ValueError,match='hash mismatch'):parent.propose(raw,phase='task',read_receipts=[changed])
    child=parent.propose(raw,phase='task',read_receipts=[receipt])
    assert parent.export()['lessons']['judger']==[]
    assert child.render('judger')['text']==''
    identity=child.export()['lessons']['judger'][0]['id']
    assert 'Check an observation' in child.render('judger',[identity])['text']


def test_task_and_meta_schemas_are_separate_and_successor_guidance_is_really_in_later_request():
    store=WitnessStore();ref=store.put({'event':'Actual learning attempt'})
    parent=ExternalPromptPolicy();raw=proposal(ref,target='updater',content='Test whether the cited original supports the proposed generalization.')
    with pytest.raises(ValueError,match='phase target'):parent.propose(raw,phase='task',read_receipts=[store.read([ref])])
    child=parent.propose(raw,phase='meta',read_receipts=[store.read([ref])])
    identity=child.export()['lessons']['updater'][0]['id']
    request=child.learning_request(phase='task',feedback={'events':[]},updater_ids=[identity])
    assert 'Test whether the cited original' in request['messages'][0]['content']
    payload=json.loads(request['messages'][1]['content'])
    assert set(payload['editable_schema'])==set(payload['target_archives'])=={'judger','relations'}
    assert 'Allowed target: judger,relations' in request['messages'][0]['content']
    meta=child.learning_request(phase='meta',feedback={'events':[]},updater_ids=[identity])
    assert set(json.loads(meta['messages'][1]['content'])['editable_schema'])=={'updater'}


def test_real_legacy_capacity_failure_can_be_archived_without_compiling_prompt_into_source():
    failures=[p for p in SOURCE.glob('blocks/*/learning/fixed*/UPDATE.json')
        if 'Bounded program source required' in str(load(p).get('error'))]
    assert len(failures)==4
    for file in failures:
        r=load(file);store=WitnessStore()
        for event in r['actual_input']['observed_process']['events']:
            assert store.put(event['observed_event'])==event['record_hash']
        receipt=store.read(r['raw']['evidence_refs'],max_bytes=1000000)
        parent=ExternalPromptPolicy(r['parent'])
        child=parent.propose(r['raw'],phase='task',read_receipts=[receipt])
        assert child and child.policy_hash!=parent.policy_hash
        assert child.export()['lessons']['judger'][:len(parent.export()['lessons']['judger'])]==parent.export()['lessons']['judger']
        assert child.render('judger')['text']==''
        # The old executable-source bound remains intact, and still rejects the same change.
        with pytest.raises(ValueError,match='Bounded program source required'):
            CorrectablePolicy.from_dict(r['parent']).apply(r['raw'])


def test_original_v28_request_is_exact_until_hypotheses_are_explicitly_selected():
    original=load(SOURCE/'COHORT.json')[0]['request']
    store=WitnessStore();ref=store.put({'event':'Source observation'})
    child=ExternalPromptPolicy().propose(proposal(ref),phase='task',read_receipts=[store.read([ref])])
    assert child.comparison_request(original)[0]==original
    identity=child.export()['lessons']['judger'][0]['id']
    request,rendered=child.comparison_request(original,selection={'judger':[identity]})
    assert request['messages'][0]['content'].startswith(original['messages'][0]['content'])
    assert request['messages'][1:]==original['messages'][1:]
    assert {k:v for k,v in request.items() if k!='messages'}=={k:v for k,v in original.items() if k!='messages'}
    assert rendered['judger']['included_ids']==[identity]
