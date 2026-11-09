"""CPU-only admission, inactive-rule isolation and full pipeline boundary checks."""
import copy
import json
from pathlib import Path
import uuid

import pytest

import run_who184_guarded as m
from v28_rsi.rule_admission import assess
from v28_rsi.experience_feedback import WitnessStore,build_feedback
from v28_rsi.external_prompt_policy import ExternalPromptPolicy


def test_admission_requires_real_gain_without_regression_and_preserves_failed_rows():
    labels={str(i):{'agent':'A','step':1} for i in range(3)}
    correct={'agent':'A','step':1};wrong={'agent':'B','step':2}
    before={'0':correct,'1':wrong,'2':wrong}
    def check(after):return assess(before,after,labels,frozen_gate_ids=list(labels),
        prediction_seal=m.digest({'parent':before,'candidate':after}))
    assert check({'0':correct,'1':correct,'2':wrong})['promoted']
    assert not check(before)['promoted']
    assert not check({'0':wrong,'1':correct,'2':correct})['promoted']
    assert not check({'0':correct,'1':correct,'2':None})['promoted']
    with pytest.raises(ValueError,match='denominator'):check({'0':correct})
    with pytest.raises(ValueError,match='development gate'):
        assess(before,before,labels,frozen_gate_ids=['0'],prediction_seal='bad')


def raw(ref,**updates):
    return {'target':'judger','updates':updates,'defect':'An observed unsupported premise',
        'evidence_refs':[ref],'expected_effect':'Check actual support before generalizing',
        'experience':{'failure_pattern':'Unsupported premise','method_change':'Witness check',
            'applicability':'Source-dependent claims','limitations':'Unvalidated elsewhere'}}


def test_archived_rejected_correction_does_not_activate_through_its_parent():
    store=WitnessStore();ref=store.put({'event':'A complete source'})
    receipt=store.read([ref]);rule={'content':'Check the original witness.',
        'applicability':'A source-dependent claim','limitations':'Not proof of accuracy'}
    parent=ExternalPromptPolicy().propose(raw(ref,append_guidance=rule),phase='task',read_receipts=[receipt])
    identity=parent.export()['lessons']['judger'][0]['id']
    correction={**rule,'corrects':identity,'content':'Also consider a specific exception.'}
    child=parent.propose(raw(ref,append_correction=correction),phase='task',read_receipts=[receipt])
    assert child.render('judger',[identity])['text']==parent.render('judger',[identity])['text']
    correction_id=child.export()['corrections']['judger'][0]['id']
    active=child.render('judger',[correction_id])
    assert set(active['included_ids'])=={identity,correction_id}


def test_real_witness_selection_is_consumed_by_proposal(tmp_path):
    row=m.read(m.study('who184_accumulation_57')/'COHORT.json')[0]
    packet,store=build_feedback([row],[{'fixed':{'decision':row['baseline']}}],'fixed')
    class Fake:
        def __init__(self):self.requests=[];self.ref=None
        def generate(self,folder,request):
            self.requests.append(request)
            data=json.loads(request['messages'][1]['content'])
            if 'available_witnesses' in data:
                self.ref=next(k for k,v in data['available_witnesses'].items() if v['kind']=='original_event_card')
                return {'witness_refs':[self.ref]}
            assert data['observed_process']['retrieved_originals']['witnesses'][0]['witness_ref']==self.ref
            return raw(self.ref,append_guidance={'content':'Verify the claimed origin against its own source.',
                'applicability':'When the explanation relies on an original event',
                'limitations':'Original witnesses may leave causality unresolved'})
    fake=Fake();parent=ExternalPromptPolicy()
    child,attempt=m.stage(parent,'task',packet,store,[],[],tmp_path,fake)
    assert len(fake.requests)==2 and attempt['changed'] and child.policy_hash!=parent.policy_hash
    assert child.comparison_request(row['request'])[0]==row['request']


def test_full184_pipeline_never_reads_evaluation_labels_before_final_freeze(monkeypatch):
    name='t59_'+uuid.uuid4().hex[:6]
    m.prepare(name);out=m.study(name)
    m.save(out/'OFFLINE_ONLY.json',{'actual_api_calls':0,'warning':'Mock transport and historical outputs; not new empirical results'})
    rows=m.read(out/'COHORT.json');split=m.read(out/'SPLIT.json')
    output_by_payload={r['request']['messages'][1]['content']:r['baseline'] for r in rows}
    label_paths={Path(r['public_path']).resolve():r['case'] for r in rows}
    original_read=m.read;label_reads=[]
    def guarded_read(path):
        resolved=Path(path).resolve()
        if resolved in label_paths:
            case=label_paths[resolved];label_reads.append(case)
            if case not in split['admission']:
                assert (out/'PREDICTIONS_FROZEN.json').exists()
        return original_read(path)
    class FakeGate:
        def __init__(self,out):self.calls=0;self.tokens=0;self.stop=False;self.bank={}
        def generate(self,folder,request):
            key=m.digest(request)
            if key in self.bank:return copy.deepcopy(self.bank[key])
            self.calls+=1
            if 'ONLY evidence selection' in request['messages'][0]['content']:
                result={'witness_refs':[]}
            else:result=copy.deepcopy(output_by_payload[request['messages'][1]['content']])
            self.bank[key]=result;return result
    monkeypatch.setattr(m,'read',guarded_read)
    monkeypatch.setattr(m,'load_config',lambda:None)
    monkeypatch.setattr(m,'GuardedGate',FakeGate)
    from v28_rsi import pooled_http
    monkeypatch.setattr(pooled_http,'install',lambda:None)
    m.execute(name)
    scores=original_read(out/'SCORES.json')
    assert scores['all_inference_completed']
    assert set(scores['counts'])=={'full184','development32','evaluation152'}
    for arm in ('fixed','recursive'):
        assert scores['counts']['full184'][arm]==scores['counts']['full184']['fresh_v28']
    assert len(original_read(out/'PRIMARY_PREDICTIONS.json')['recursive'])==184
    assert set(label_reads)=={r['case'] for r in rows}


def test_actual_schema_wrapped_proposals_are_losslessly_accepted_without_field_invention():
    source=m.study('who184_guarded_59');matched=0
    for file in source.glob('rounds/*/*/*/ATTEMPT.json'):
        r=m.read(file);raw_output=r['raw'];value=raw_output.get('updates',{}).get('append_guidance')
        if not isinstance(value,dict) or set(value)!={'one_lesson'}:continue
        parent=ExternalPromptPolicy(r['parent'])
        child=parent.propose(raw_output,phase=r['phase'],read_receipts=r['read_receipts'])
        assert child
        target=raw_output['target'];proposed=value['one_lesson']
        new=child.export()['lessons'][target][-1]
        assert new['content']==proposed['content'].strip()
        assert new['applicability']==proposed['applicability'].strip()
        assert new['limitations']==proposed['limitations'].strip()
        bad=copy.deepcopy(raw_output);bad['updates']['append_guidance']['unknown']=True
        with pytest.raises(ValueError):parent.propose(bad,phase=r['phase'],read_receipts=r['read_receipts'])
        matched+=1
    assert matched>=3
