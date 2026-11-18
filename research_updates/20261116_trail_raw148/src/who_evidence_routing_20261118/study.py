"""Evaluate a label-free proposal router using exact archived DeepSeek responses.

The policy sees only original-window coverage and prior chosen-route feedback.
The original solver regenerates every model input. Missing receipts fail closed.
Only the separate score phase opens the official attribution labels.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
import socket
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import policy as P

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'who_proposal_context_20261117'))
import execution as E
import context as windows

ROOT=E.ROOT
SOURCE=ROOT/'runs/who_proposer_context184_20261117_01'
OUT=ROOT/'runs/who_evidence_routing184_20261118_01'
load,save,sha=E.load,E.save,E.sha
PHASES=('calibration','evaluation')
STAGES=('before','judge','after')


def code_pins():
    return {x.relative_to(ROOT).as_posix():sha(x) for x in HERE.glob('*.py')}


def source_data():
    pp=load(SOURCE/'PROTOCOL.json')
    audit=load(SOURCE/'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['n']==184 and audit['exact_executable_case_arm_replays']==366
    assert audit['protocol_sha256']==sha(SOURCE/'PROTOCOL.json') and audit['predictions_sha256']==sha(SOURCE/'PREDICTIONS.json')
    for rel,pin in pp['code'].items():
        assert sha(ROOT/rel)==pin,rel
    for name,pin in pp['frozen_files'].items():
        assert sha(SOURCE/name)==pin
    return load(SOURCE/'COHORT.json'),audit,load(SOURCE/'SEED_MANIFEST.json')


def prepare(out):
    rows,_,_=source_data()
    assert len(rows)==len({r['case'] for r in rows})==184
    train,held=P.split(rows)
    assert (len(train),len(held))==(48,136)
    assert out.is_relative_to(ROOT/'runs')
    out.mkdir(parents=True,exist_ok=False)
    # The inference manifest projects away the official annotation paths.
    manifest=[{**{key:row[key] for key in ('case','public_sha256','seed_sha256','invalid_frozen_seed')},'phase':phase}
              for phase,group in zip(PHASES,(train,held),strict=True) for row in group]
    save(out/'PUBLIC_COHORT.json',manifest)
    data=dict(n=184, calibration_n=48,evaluation_n=136, arms=list(P.ARMS),code=code_pins(),
        source_protocol=sha(SOURCE/'PROTOCOL.json'),source_audit=sha(SOURCE/'OFFLINE_AUDIT.json'),
        source_cohort=sha(SOURCE/'COHORT.json'),public_cohort=sha(out/'PUBLIC_COHORT.json'),
        order='Hash order fixed in code. Select 24 cases per source group for calibration. Remaining136 are untouched by this training path. All184 are previously exposed public development tasks.',
        feature='Does at least one nonempty catalog step lack all original excerpt or terminal-window coverage in the frozen base proposer? Computed before current case responses.',
        feedback='After selected path only: one point for a verified directed producer-consumer receipt, one for a source-bound handoff. No correctness labels, rewards, unchosen results or test-time updates.',
        policy='Balance exploration by route within each coverage category on48 calibration tasks. Freeze the smoothed per-category evidence rates. For later cases choose the larger rate if both have at least two observations; ties/default use the compact proposer.',
        removal='learning_removed uses the identical48 choices and observations. On136 evaluation tasks it ignores the estimated rates and always uses compact. The compact, expanded and missing_step_only static controls show absolute and compute effects.',
        cache='Use only exact requests to the original frozen solver and completed, hash-verified native DeepSeek responses. An absent response or mismatched request fails the study. Invalid complete outputs retain their miss.',
        model='deepseek-flash',thinking='disabled',temperature=0,max_output_tokens=2048,post_seed_calls=3,max_post_seed_logical_tokens=200000,
        primary='Paired Joint on136 evaluation tasks versus learning_removed, then versus compact. Also report individual Who and When, all184, calibration, paired wins/losses, logical calls/tokens including seeds. A tie is no observed accuracy gain.',
        no_selection='The separate scorer opens truth after all predictions, route choices and trained state are sealed. No tuning or alternate split based on the reported score.',
        independent_sampling=False,new_api_calls=0,actual_cost_cny=None)
    save(out/'PROTOCOL.json',data)
    save(out/'PROTOCOL_FROZEN.json',dict(sha256=sha(out/'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True,calibration=48,evaluation=136,arms=len(P.ARMS),new_calls=0)))


def verify(out):
    p=load(out/'PROTOCOL.json')
    assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256'] and p['code']==code_pins()
    for name,key in [('PROTOCOL.json','source_protocol'),('OFFLINE_AUDIT.json','source_audit'),('COHORT.json','source_cohort')]:
        assert sha(SOURCE/name)==p[key]
    assert sha(out/'PUBLIC_COHORT.json')==p['public_cohort']
    rows,audit,seeds=source_data()
    expected=[(r['case'],ph) for ph,group in zip(PHASES,P.split(rows),strict=True) for r in group]
    manifest=load(out/'PUBLIC_COHORT.json')
    assert [(r['case'],r['phase']) for r in manifest]==expected
    return p,manifest,audit,seeds


def coverage_feature(case,public,seed):
    _,history,packet,_=E.bootstrap(case,public,seed)
    texts={item['step']:[] for item in packet['step_catalog']}
    for event in packet['original_events']:
        texts[event['step']].extend(x['text'] for x in event['excerpts'])
    for source in E.flow.terminal_events(history).values():
        if source['step'] in texts:
            texts[source['step']].append(source['text'])
    for step,quotes in texts.items():
        original=history[step]['content']
        if original and not windows.intervals(original,quotes)[0]:
            return 'missing_original_step'
    return 'all_represented'


class CompletedInvalid(Exception):
    pass


class Recorded:
    def __init__(self, case, route, audit, provider):
        self.case,self.route,self.audit,self.provider=case,route,audit,provider
        self.calls=[]
        self.used=0

    def generate(self, folder, request, output=2048):
        assert len(self.calls)<3 and folder.name==STAGES[len(self.calls)] and output==2048
        stage=folder.name
        archived=SOURCE/'cases'/self.case/self.route/stage
        body,reserve=self.provider.prepare(request)
        assert self.used+reserve<=200000
        assert request==load(archived/'REQUEST.json')
        record=self.audit['requests']['/'.join((self.case,self.route,stage))]
        key=E.digest(body)
        assert key==record['request_hash']
        origin=Path(record['origin']).resolve()
        assert origin.is_relative_to(ROOT/'runs') and not (origin/'CACHE.json').exists()
        actual_body,actual_reserve=self.provider.prepare(load(origin/'REQUEST.json'))
        assert actual_body==body and actual_reserve==reserve
        ledger=load(origin/'api.json')
        receipt,=ledger['receipts']
        assert ledger['calls']==1 and not ledger['unknown_reserved_tokens'] and not receipt.get('budget_overrun')
        assert receipt['status']=='COMPLETE' and receipt['request_hash']==key and receipt['reserved_tokens']==reserve
        wire_file=origin/receipt['wire_response_file']
        assert sha(wire_file)==receipt['response_sha256']
        wire=load(wire_file)
        assert wire['model']=='deepseek-flash' and wire['usage']==receipt['usage']
        tokens=wire['usage']['total_tokens']
        assert tokens==record['tokens']==ledger['used_tokens'] and tokens<=reserve
        assert body['thinking']=={'type':'disabled'} and body['temperature']==0 and body['max_tokens']==2048
        self.calls.append(dict(stage=stage,request=key,response=receipt['response_sha256'],tokens=tokens))
        self.used+=tokens
        try:
            raw=json.loads(wire['choices'][0]['message']['content'])
        except json.JSONDecodeError as exc:
            assert receipt.get('output_valid') is False and not (archived/'RESULT.json').exists()
            raise CompletedInvalid() from exc
        assert E.digest(raw)==receipt['parsed_response_hash'] and raw==load(archived/'RESULT.json')
        return raw


def run_path(root,row,public,seed,route,audit,provider):
    gate=Recorded(row['case'],route,audit,provider)
    if row['invalid_frozen_seed']:
        value=dict(decision=None,status='frozen_invalid_seed',state_flow={})
    else:
        try:
            value=E.solve_context(root/row['case']/route,{'case':row['case']},public,seed,gate,route==P.EXPANDED)
        except CompletedInvalid:
            value=dict(decision=None,status='completed_invalid',state_flow={})
    slot_prefix=row['case']+'/'+route+'/'
    expected_stages=[s for s in STAGES if slot_prefix+s in audit['requests']]
    assert [c['stage'] for c in gate.calls]==expected_stages
    receipt=value['state_flow'].get('independent_checks',{}).get('deployed',{})
    relation=receipt.get('status')=='verified' and bool(receipt.get('receipt'))
    handoff=bool(relation and receipt['receipt'].get('handoff'))
    d=value['decision']
    return dict(decision={'agent':d['agent'],'step':d['step']} if d else None,status=value['status'],
                verified_relation=relation,verified_handoff=handoff,requests=gate.calls,post_seed_tokens=gate.used)


def run(out):
    _,rows,audit,seeds=verify(out)
    assert not (out/'STARTED.json').exists()
    save(out/'STARTED.json',dict(protocol=sha(out/'PROTOCOL.json'),new_api_calls=0))
    provider=E.build().HTTPDiagnosisProvider(E.HTTPConfig(max_output_tokens=2048))
    state=P.initial(); trained=None; results=[]
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        for name in ('connect','connect_ex'):
            stack.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Offline research study')))
        for row in rows:
            case=row['case']; folder=SOURCE/'cases'/case
            assert sha(folder/'PUBLIC.json')==row['public_sha256'] and sha(folder/'SEED.json')==row['seed_sha256']
            public,seed=load(folder/'PUBLIC.json'),load(folder/'SEED.json')
            seed_entry=seeds[case]
            journal_path=Path(seed_entry['journal'])
            assert sha(journal_path)==seed_entry['journal_sha256']
            journal=load(journal_path)
            seed_receipt,=journal['receipts']
            assert journal['calls']==1 and not journal['unknown_reserved_tokens'] and seed_receipt['status']=='COMPLETE'
            wire_path=journal_path.parent/seed_receipt['wire_response_file']
            assert sha(wire_path)==seed_entry['wire_sha256']==seed_receipt['response_sha256']
            assert load(wire_path)['usage']['total_tokens']==seed_entry['logical_tokens']
            training=row['phase']=='calibration'
            if not training and trained is None:
                trained=deepcopy(state)
                save(out/'TRAINED_POLICY.json',dict(state=trained,phase_n=len(results),parent=P.initial(),code=code_pins()))
            if trained is not None:
                assert state==trained
            feature=coverage_feature(case,public,seed) if not row['invalid_frozen_seed'] else 'invalid_seed'
            decisions={arm:(P.choose_route(arm,feature,state,training) if feature!='invalid_seed' else
                            (P.EXPANDED if arm=='expanded' else P.COMPACT)) for arm in P.ARMS}
            before=E.digest(state)
            pre=dict(case=case,phase=row['phase'],feature=feature,choices=decisions,before=before)
            save(out/'choices'/case/'BEFORE.json',pre)
            chosen=decisions['learned']
            selected=run_path(Path(tmp),row,public,seed,chosen,audit,provider)
            if training and feature!='invalid_seed':
                assert decisions['learning_removed']==chosen
                P.observe(state,feature,chosen,selected['verified_relation'],selected['verified_handoff'])
            routes={chosen:selected}
            for route in (P.COMPACT,P.EXPANDED):
                if route not in routes:
                    routes[route]=run_path(Path(tmp),row,public,seed,route,audit,provider)
            results.append(dict(**pre,before_file_sha256=sha(out/'choices'/case/'BEFORE.json'),
                after=E.digest(state),routes=routes,seed_tokens=seed_entry['logical_tokens']))
    assert trained is not None and state==trained and len(results)==184
    save(out/'PREDICTIONS.json',results)
    save(out/'PREDICTIONS_FROZEN.json',{n:sha(out/n) for n in ('PROTOCOL.json','PUBLIC_COHORT.json','PREDICTIONS.json','TRAINED_POLICY.json')})
    print(json.dumps(dict(sealed=True,n=len(results),replayed_requests=sum(len(v['requests']) for r in results for v in r['routes'].values()),new_api_calls=0)))


def score(out):
    from scoring import score_sealed
    return score_sealed(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','run','score'))
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    {'prepare':prepare,'run':run,'score':score}[args.phase](args.out.resolve())
