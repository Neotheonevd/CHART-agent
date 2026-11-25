"""Fresh v28 / fixed learning / recursive learning, external dev-only admission.

24 discovery +8 admission +152 evaluation, fixed before dispatch. Historical
development data, not a previously unseen benchmark. No task labels enter model
requests; the host uses only8 admission labels until final prediction freeze.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path

import run_who184_accumulation as transport
from run_attribution import HERE,save,load_config
from v28_rsi.capability_agent import clean_learning_input
from v28_rsi.core import digest,V28Checkpoint
from v28_rsi.experience_feedback import build_feedback,size
from v28_rsi.external_prompt_policy import ExternalPromptPolicy
from v28_rsi.rule_admission import assess,extend_selection


read,sha,study=transport.read,transport.sha,transport.study
MAX_CALLS,MAX_TOKENS=600,10000000
transport.MAX_CALLS,transport.MAX_TOKENS=MAX_CALLS,MAX_TOKENS
ARMS=('fixed','recursive')


def case_dir(row):
    return digest({'case':row['case']})[:12]


def prepare(name,continuation=None):
    out=study(name);out.mkdir(exist_ok=False)
    source=study('who184_accumulation_57')
    rows=read(source/'COHORT.json')
    rows=[{k:r[k] for k in ('case','public_path','input_sha256','request','baseline')} for r in rows]
    rows.sort(key=lambda r:digest({'case':r['case'],'split':'who184-guarded-v1'}))
    assert len(rows)==len({r['case'] for r in rows})==184
    assert len({case_dir(r) for r in rows})==184
    split={role:[r['case'] for r in group] for role,group in (
        ('discovery',rows[:24]),('admission',rows[24:32]),('evaluation',rows[32:]))}
    save(out/'COHORT.json',rows);save(out/'SPLIT.json',split)
    if continuation:
        source_run=study(continuation)
        assert read(source_run/'SPLIT.json')==split
        ledger=read(source_run/'GLOBAL_LEDGER.json');prior=ledger.get('recovery_prefix_cost',{})
        save(out/'CONTINUATION.json',{'source':continuation,
            'physical_calls':ledger['physical_calls']+prior.get('physical_calls',0),
            'known_tokens':ledger['known_tokens']+prior.get('known_tokens',0),
            'reserved_tokens':ledger['reserved_or_inflight_tokens']+prior.get('reserved_tokens',0),
            'source_seal_sha256':sha(source_run/'PREDICTIONS_FROZEN.json'),
            'cache_pins':{p.relative_to(source_run).as_posix():sha(p)
                for pattern in ('**/api.json','**/PREDICTION.json','**/REQUEST.json','**/ATTEMPT.json',
                    '**/SELECT_REQUEST.json','**/PROPOSAL_REQUEST.json') for p in source_run.glob(pattern)},
            'reason':'Lossless schema-wrapper compatibility and explicit active-vs-draft rule context, driven by actual interface errors. Reuse same fresh original184; no source score files loaded into inference.'})
    files=[Path(__file__),HERE/'run_who184_accumulation.py',HERE/'run_attribution.py',
        *list((HERE/'v28_rsi').rglob('*.py')),
        HERE.parent/'upgrade_v2/runtime/http_provider.py',HERE.parent/'upgrade_v2/runtime/corex_runtime.py']
    pins={}
    for file in files:
        rel=file.relative_to(HERE.parent).as_posix();dest=out/'code_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(file.read_bytes());pins[rel]=sha(file)
    save(out/'PROTOCOL.json',{'n':184,'split_sizes':{k:len(v) for k,v in split.items()},'code':pins,
        'max_new_physical_calls':MAX_CALLS,'max_new_known_plus_reserved_tokens':MAX_TOKENS,
        'fresh_baseline':'Fresh original v28 comparison for all184 in this experiment series. When continuing, reuse that same baseline and exact complete responses by prepared-body hash; never use the October historical baseline. Full logical charges retained.',
        'scope':'Historical184 development benchmark, not unseen test. Primary comparison152 held out from this run learning/admission; full184 includes32development rows.',
        'task_scope':'Judger and relationship comparison prompts only; original source/event pool/SYSTEM retained. No native repair or new source acquisition.',
        'learning':'Three chronological8-case discovery rounds. First common warmup: two ordinary retrieval/proposal stages. Later fixed uses two ordinary stages; recursive uses one meta then one actual successor task stage. Each stage at most2modelcalls, full-witness retrieval has65000byte cap; all8experiences indexed.',
        'budget_matching':'Per arm: at most4learning calls +8candidate gate comparisons +8parent gate lookups per round,3rounds;184primary predictions. At most244logical call/lookup slots each. Original baseline184separately. Parent/cached outputs are not resent. All selection/admission/learning costs reported; actual tokens may differ.',
        'admission':'Only frozen8-case development labels, host-only, after parent/candidate predictions sealed. Require all valid, strict joint gain, no previously correct joint case lost, agent/step nondecreasing. No guarantee on152evaluation.',
        'meta_admission':'Updater and its actual successor task rule are promoted jointly only if that child passes the same gate. Rejected proposals retained as inactive hypotheses. A legal update/decline or more calls is not gain.',
        'model_feedback':'Full indexed visible experiences, retrieved originals, actual attempt errors and binary development-admission outcome. No individual correctness, labels or per-case dev scores sent to models.',
        'evaluation':'Freeze final policies before152evaluation requests. Freeze every184prediction per arm before final labels/scoring. Report full184 and152 separately with all failures.',
        'no_auto_retry':True,'unknown':'Never resend historical/new UNKNOWN body; retain reservation. Stop at3consecutive unresolved requests/auth error; isolated failures remain failures.',
        'workers':2})
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    print('GUARDED184_FROZEN',name,flush=True)


class GuardedGate(transport.Gate):
    def __init__(self,out):
        super().__init__(out)
        self.invalid_bank={}
        if not (out/'CONTINUATION.json').exists():return
        cfg=read(out/'CONTINUATION.json');source=study(cfg['source'])
        assert sha(source/'PREDICTIONS_FROZEN.json')==cfg['source_seal_sha256']
        for rel,value in cfg['cache_pins'].items():assert sha(source/rel)==value
        self.prefix={k:cfg[k] for k in ('physical_calls','known_tokens','reserved_tokens')}
        self.prefix['source']=cfg['source']
        dry=transport.HTTPDiagnosisProvider(transport.HTTPConfig(
            model=transport.os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=4096))
        def register(folder,request,raw):
            journal=folder/'api.json'
            if not journal.exists():return
            receipts=read(journal).get('receipts',[])
            if len(receipts)!=1 or receipts[0].get('status')!='COMPLETE':return
            receipt=receipts[0];key=receipt['request_hash']
            assert digest(dry.prepare(request)[0])==key
            origin=cfg['source']+'/'+folder.relative_to(source).as_posix()
            tokens=receipt['usage']['total_tokens']
            if raw and digest(raw)==receipt.get('parsed_response_hash'):
                self.bank[key]=(raw,tokens,origin)
            elif receipt.get('output_valid') is False:
                self.invalid_bank[key]=(tokens,origin)
        for p in source.rglob('PREDICTION.json'):
            record=read(p);register(p.parent,record['request'],record.get('raw'))
        for p in source.glob('rounds/*/*/*/ATTEMPT.json'):
            r=read(p)
            for leaf,request_file,key in (('select','SELECT_REQUEST.json','selection'),('propose','PROPOSAL_REQUEST.json','raw')):
                if (p.parent/request_file).exists():
                    register(p.parent/leaf,read(p.parent/request_file),r.get(key))

    def generate(self,folder,request,output=4096):
        dry=transport.HTTPDiagnosisProvider(transport.HTTPConfig(
            model=transport.os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=output))
        key=digest(dry.prepare(request)[0])
        if key in self.invalid_bank:
            tokens,origin=self.invalid_bank[key]
            transport.provider(folder,1,300000,max_output_tokens=output)
            save(folder/'CACHE.json',{'logical_tokens':tokens,'reused_from':origin,
                'request_hash':key,'known_invalid_complete_output':True})
            raise ValueError('Recorded COMPLETE invalid JSON result; request not resent')
        try:return super().generate(folder,request,output)
        except Exception:
            if (folder/'api.json').exists():
                for receipt in read(folder/'api.json').get('receipts',[]):
                    if receipt.get('status')=='COMPLETE' and receipt.get('output_valid') is False:
                        self.invalid_bank[key]=(receipt['usage']['total_tokens'],str(folder.relative_to(self.out)))
            raise


def infer(row,policy,active,folder,gate):
    request,rendered=policy.comparison_request(row['request'],selection=active)
    record={'case':row['case'],'request':request,'request_hash':digest(request),
        'archive_hash':policy.policy_hash,'active_rules':copy.deepcopy(active),
        'executed_comparison_hash':digest(request['messages'][0]['content']),'rendered':rendered}
    save(folder/'REQUEST.json',request)
    try:
        raw=gate.generate(folder,request)
        record['raw']=raw
        record['decision']=V28Checkpoint(row['case'],row['request']).validate_decision(raw,require_quote=False)
    except Exception as exc:
        record.update(decision=None,error_type=type(exc).__name__,error=str(exc)[:600])
    if (folder/'api.json').exists():record['accounting']=gate.accounting(folder)
    save(folder/'PREDICTION.json',record)
    return record


def collect(rows,policy,active,folder,gate):
    # Windows sandbox directory creation is prepared serially before workers.
    folder.mkdir(parents=True,exist_ok=True)
    for row in rows:(folder/case_dir(row)).mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values=list(pool.map(lambda r:infer(r,policy,active,folder/case_dir(r),gate),rows))
    return {r['case']:v for r,v in zip(rows,values)}


def lookup_predictions(rows,records,arm):
    return [{arm:records[r['case']]} for r in rows]


def stage(policy,phase,packet,store,history,updater_ids,folder,gate):
    """One bounded retrieve/propose stage. A draft is never activated here."""
    available={}
    def add(ref,kind,**extra):
        receipt=store.read([ref],max_bytes=1000000)
        available[ref]={'kind':kind,'bytes':size(receipt['witnesses'][0]),**extra}
    for event in packet['events']:
        item=event['observed_event'];episode=item['trajectory_ref']
        add(item['task_ref'],'task',episode=episode)
        add(item['prediction_ref'],'fallible_prediction',episode=episode)
        index=store.read([item['source_index_ref']])['witnesses'][0]['value']['complete_source_index']
        for source in index:
            extra={'episode':episode,'step':source['step'],'agent':source['agent']}
            add(source['witness_ref'],'original_event_card',**extra)
            for ref in source['window_refs']:add(ref,'original_source_window',**extra)
        candidates=store.read([item['candidate_index_ref']])['witnesses'][0]['value']['complete_candidate_index']
        for ref in candidates:add(ref,'fallible_candidate_explanation',episode=episode)
    for attempt in history:
        ref=store.put({'actual_method_attempt':attempt});add(ref,'actual_method_attempt')
    selection_request=policy.learning_request(phase=phase,feedback=packet,attempts=history,updater_ids=updater_ids)
    selection_request['messages'][0]['content']+=(
        '\nThis is ONLY evidence selection, not a rule update. Return JSON {witness_refs:[string],reason:string}. '
        'Choose at most6 distinct available complete witnesses, total bytes<=64000. A source window '
        'and its competing explanation can test a premise; predictions/previews are not truth. '
        'For meta, inspect actual method attempts and relevant originals. Use [] for a supported decline.')
    selection_payload=json.loads(selection_request['messages'][1]['content'])
    selection_payload['available_witnesses']=available
    selection_request['messages'][1]['content']=json.dumps(selection_payload,ensure_ascii=False)
    record={'phase':phase,'parent':policy.export(),'updater_ids_used':list(updater_ids),
        'executed_method_hash':digest(selection_request['messages'][0]['content']),
        'model_requests':[selection_request],'raw':{},'read_receipts':[],'changed':False,'error':None}
    candidate=policy
    try:
        save(folder/'SELECT_REQUEST.json',selection_request)
        selection=gate.generate(folder/'select',selection_request)
        record['selection']=selection
        refs=selection.get('witness_refs')
        if not isinstance(refs,list) or len(refs)>6 or len(set(refs))!=len(refs) or not set(refs)<=set(available):
            raise ValueError('Invalid explicit witness selection')
        if refs:
            receipt=store.read(refs,max_bytes=65000);record['read_receipts']=[receipt]
            context=copy.deepcopy(packet);context['retrieved_originals']=receipt
            request=policy.learning_request(phase=phase,feedback=context,attempts=history,updater_ids=updater_ids)
            request['messages'][0]['content']+=(
                '\nPropose at most one short reusable lesson/correction from a concrete process defect '
                'demonstrated by these complete witnesses. Prefer content<=350characters. Preserve '
                'the original evidence and tool contracts. Cite witness_ref values just retrieved. '
                'Decline if existing rules cover the observation or if applicability is unsupported.')
            record['model_requests'].append(request)
            save(folder/'PROPOSAL_REQUEST.json',request)
            raw=gate.generate(folder/'propose',request);record['raw']=raw
            proposed=policy.propose(raw,phase=phase,read_receipts=[receipt])
            if proposed:
                candidate=proposed;record['changed']=True
        else:record['raw']={'updates':{},'reason':'No witnesses selected; no speculative rule added'}
    except Exception as exc:
        record['error']={'type':type(exc).__name__,'message':str(exc)[:600]}
    record['candidate']=candidate.export()
    save(folder/'ATTEMPT.json',record)
    summary={'phase':phase,'raw':record['raw'],'changed':record['changed'],'error':record['error'],
        'executed_method_hash':record['executed_method_hash'],
        'updater_prompt_hash':policy.render('updater',updater_ids)['render_hash']}
    return candidate,summary


def admit(parent,candidate,active,trial_active,gate_rows,labels,folder,gate):
    old=collect(gate_rows,parent,active,folder/'parent',gate)
    new=collect(gate_rows,candidate,trial_active,folder/'candidate',gate)
    before={k:v['decision'] for k,v in old.items()};after={k:v['decision'] for k,v in new.items()}
    seal=digest({'parent':before,'candidate':after})
    save(folder/'CANDIDATE_PREDICTIONS_FROZEN.json',{'seal':seal,
        'files':{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('PREDICTION.json')}})
    report=assess(before,after,labels,frozen_gate_ids=[r['case'] for r in gate_rows],prediction_seal=seal)
    save(folder/'DEV_ADMISSION.json',report)
    return report


def execute(name):
    out=study(name)
    for rel,value in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==value
    for rel,value in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE.parent/rel)==value
    if (out/'STARTED.json').exists():raise ValueError('Never automatically restart a paid queue')
    rows=read(out/'COHORT.json');split=read(out/'SPLIT.json');by_id={r['case']:r for r in rows}
    for row in rows:assert sha(row['public_path'])==row['input_sha256']
    save(out/'STARTED.json',{'at':datetime.now().astimezone().isoformat()})
    load_config()
    from v28_rsi.pooled_http import install
    install();gate=GuardedGate(out)
    seed=ExternalPromptPolicy()
    # No old prediction cache: establish a contemporaneous baseline first.
    baseline=collect(rows,seed,{},out/'fresh_v28',gate)
    save(out/'BASELINE_FROZEN.json',{p.relative_to(out).as_posix():sha(p) for p in (out/'fresh_v28').rglob('PREDICTION.json')})
    print('GUARDED184_BASELINE_DONE',gate.calls,gate.tokens,flush=True)
    if gate.stop:
        save(out/'INTERRUPTED.json',{'phase':'fresh_baseline','new_calls':gate.calls,'tokens':gate.tokens})
        return
    # Only these8 frozen development labels can be loaded during learning.
    gate_rows=[by_id[k] for k in split['admission']]
    labels={r['case']:{'agent':read(r['public_path'])['mistake_agent'],
        'step':read(r['public_path'])['mistake_step']} for r in gate_rows}
    policies={a:ExternalPromptPolicy() for a in ARMS}
    active={a:{'judger':[],'relations':[]} for a in ARMS};updaters={a:[] for a in ARMS};histories={a:[] for a in ARMS}
    primary={a:{} for a in ARMS};rounds=[]
    discovery=[by_id[k] for k in split['discovery']]
    for turn in range(3):
        group=discovery[8*turn:8*(turn+1)]
        for arm in ARMS:
            parent=policies[arm];parent_active=copy.deepcopy(active[arm]);old_updater=list(updaters[arm])
            folder=out/'rounds'/str(turn)/arm
            current=collect(group,parent,parent_active,folder/'discovery',gate)
            primary[arm].update(current)
            packet,store=build_feedback(group,lookup_predictions(group,current,arm),arm)
            packet['active_task_rule_ids']=copy.deepcopy(parent_active)
            packet['archive_status_contract']='Only these explicit IDs govern task execution. Other archived rules are inactive hypotheses, including rejected drafts; their presence is not proof that the active method already covers a defect.'
            save(folder/'EXPERIENCE_INDEX.json',packet)
            history=histories[arm]
            phase='meta' if arm=='recursive' and turn>0 else 'task'
            first,attempt1=stage(parent,phase,packet,store,history,old_updater,folder/'first',gate)
            trial_updater=extend_selection(parent,first,{'updater':old_updater},['updater'])['updater'] if phase=='meta' else old_updater
            try:first.render('updater',trial_updater)
            except ValueError as exc:
                attempt1['activation_error']=str(exc)
                trial_updater=old_updater
            candidate,attempt2=stage(first,'task',packet,store,[*history,attempt1],trial_updater,folder/'second',gate)
            save(folder/'ORIGINAL_WITNESSES.json',store.export())
            trial_active=extend_selection(parent,candidate,parent_active,['judger','relations'])
            # Capacity failure is a recorded rejection, never a crashed paid queue.
            capacity_error=None
            try:
                changed=(candidate.comparison_request(group[0]['request'],selection=trial_active)[0]['messages'][0]['content']
                    !=parent.comparison_request(group[0]['request'],selection=parent_active)[0]['messages'][0]['content'])
            except ValueError as exc:
                capacity_error=str(exc);changed=False
            if changed and not gate.stop:
                report=admit(parent,candidate,parent_active,trial_active,gate_rows,labels,folder/'admission',gate)
            else:
                report={'promoted':False,'reason':capacity_error or ('No executable task-rule change' if not changed else 'Batch stopped')}
                save(folder/'DEV_ADMISSION.json',report)
            # Keep every legal proposal archived; only gate-approved behavior is activated.
            policies[arm]=candidate
            if report['promoted']:
                active[arm]=trial_active
                if phase=='meta':updaters[arm]=trial_updater
            method_used=attempt2['updater_prompt_hash']
            old_method=parent.render('updater',old_updater)['render_hash']
            successor_used=phase=='meta' and method_used!=old_method
            histories[arm]=[attempt1,attempt2,{'development_admission':bool(report['promoted']),
                'feedback_scope':'Aggregate dev-only admission status, no per-case correctness or labels'}]
            status={'turn':turn,'arm':arm,'proposal_changed_task_rules':changed,'promoted':report['promoted'],
                'meta_proposed':phase=='meta' and first.policy_hash!=parent.policy_hash,
                'actual_successor_used':successor_used,'successor_task_rule_promoted':successor_used and report['promoted'],
                'parent_method_hash':old_method,'actual_child_method_hash':method_used,
                'active_task_rules':active[arm],'active_updater_rules':updaters[arm]}
            rounds.append(status);save(folder/'STATUS.json',status)
        save(out/'PROGRESS.json',{'phase':'development','rounds_completed':turn+1,'new_calls':gate.calls,
            'known_tokens':gate.tokens,'stopped':gate.stop})
        print('GUARDED184_DEV_ROUND',turn+1,'calls',gate.calls,'tokens',gate.tokens,
            'promotions',[(r['arm'],r['promoted']) for r in rounds if r['turn']==turn],flush=True)
        if gate.stop:
            save(out/'INTERRUPTED.json',{'phase':'development','round':turn,'new_calls':gate.calls,'tokens':gate.tokens})
            return
    final={a:{'archive':policies[a].export(),'active_task_rules':active[a],'active_updater_rules':updaters[a]} for a in ARMS}
    save(out/'FINAL_POLICIES_FROZEN.json',final)
    save(out/'LEARNING_LINEAGE.json',rounds)
    # Final development-gate predictions are diagnostic; these8 are not test cases.
    for arm in ARMS:
        primary[arm].update(collect(gate_rows,policies[arm],active[arm],out/'final_dev'/arm,gate))
    evaluation=[by_id[k] for k in split['evaluation']]
    for start in range(0,len(evaluation),16):
        group=evaluation[start:start+16]
        for arm in ARMS:
            for row in group:(out/'evaluation'/arm/case_dir(row)).mkdir(parents=True,exist_ok=True)
        # Run a case's two arms sequentially to couple identical requests exactly.
        def pair(row):
            return {a:infer(row,policies[a],active[a],out/'evaluation'/a/case_dir(row),gate) for a in ARMS}
        with ThreadPoolExecutor(max_workers=2) as pool:batch=list(pool.map(pair,group))
        for row,values in zip(group,batch):
            for arm in ARMS:primary[arm][row['case']]=values[arm]
        done=start+len(group)
        save(out/'PROGRESS.json',{'phase':'evaluation','completed':done,'total':152,'new_calls':gate.calls,
            'known_tokens':gate.tokens,'stopped':gate.stop})
        print('GUARDED184_EVALUATION',done,'of152','calls',gate.calls,'tokens',gate.tokens,flush=True)
    save(out/'PRIMARY_PREDICTIONS.json',{'fresh_v28':baseline,**primary})
    save(out/'PREDICTIONS_FROZEN.json',{'primary_sha256':sha(out/'PRIMARY_PREDICTIONS.json'),
        'policy_sha256':sha(out/'FINAL_POLICIES_FROZEN.json'),
        'all_prediction_files':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('PREDICTION.json')}})
    # First evaluation-label access is after final policy and prediction freeze.
    predictions={'fresh_v28':baseline,**primary}
    counts={scope:{a:{m:0 for m in ('agent','step','joint','failed')} for a in predictions}
        for scope in ('full184','development32','evaluation152')}
    details=[]
    for row in rows:
        truth=read(row['public_path'])
        scope='evaluation152' if row['case'] in split['evaluation'] else 'development32'
        for arm,values in predictions.items():
            pred=values[row['case']].get('decision')
            agent=bool(pred and pred['agent']==truth['mistake_agent'])
            step=bool(pred and str(pred['step'])==str(truth['mistake_step']))
            result={'agent':agent,'step':step,'joint':agent and step,'failed':pred is None}
            for group in ('full184',scope):
                for metric,value in result.items():counts[group][arm][metric]+=value
            details.append({'case':row['case'],'scope':scope,'arm':arm,**result})
    save(out/'SCORES.json',{'n':184,'counts':counts,'details':details,'new_calls':gate.calls,
        'known_tokens':gate.tokens,'all_inference_completed':not gate.stop,'lineage':rounds,
        'scope':read(out/'PROTOCOL.json')['scope']})
    print('GUARDED184_COMPLETE',json.dumps(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--execute',action='store_true')
    p.add_argument('--continue-from')
    args=p.parse_args();execute(args.run) if args.execute else prepare(args.run,args.continue_from)
