"""Prospective rerun: actual v28 base / v28+experience / v28+experience+RSI.

prepare is offline. execute is the explicit paid entry point; no API is called
on import or preparation. Old independent-stream results are never relabelled.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from run_attribution import HERE,load_config
from run_capability_pilot import read,sha,study
from run_repair import environment,TAU
from v28_rsi.core import V28Checkpoint,digest,EXPECTED_CORE_SHA256
from v28_rsi.frontend import Frontend
from v28_rsi.evolution import V28EvolutionSession
from v28_rsi.repair import RepairSession
from v28_rsi.additive_memory import ExperienceLedger,SkillLedger
from v28_rsi.additive_repair import AdditiveRepairSession,DiagnosisAttachment,NativeBudget,INITIAL_SNAPSHOT,family
from v28_rsi.additive_learning import training_packet,learn_shared_experience,diagnose_and_patch,test_successor,propose_new_evidence_skill,test_new_skill
from v28_rsi.additive_io import durable_save as save,install_io_safety

ARMS=('v28_base','v28_experience','v28_rsi')
CASE_CALLS=49
CASE_TOKENS=2000000
NATIVE_QUERIES=32
NATIVE_REPLAYS=32


def cohort_subset(source,n):
    if n<6 or n%2:raise ValueError('Use an even pilot size>=6, or180for the full development rerun')
    if n==len(source):return copy.deepcopy(source)
    rows=[]
    for split in ('train','test'):
        groups={f:sorted([r for r in source if r['stream_split']==split and r['family']==f],
            key=lambda r:digest({'public_input':r['public_signature'],'seed':'v28-additive-v1'})) for f in ('mms','data','service')}
        selected=[]
        while len(selected)<n//2:
            before=len(selected)
            for f in groups:
                if groups[f] and len(selected)<n//2:selected.append(groups[f].pop(0))
            if len(selected)==before:raise ValueError('Requested cohort larger than available public inputs')
        rows.extend(selected)
    for i,r in enumerate(rows):r['source_ordinal']=r['ordinal'];r['ordinal']=i
    return rows


def learning_family(uncovered,sessions):
    """Compile witnessed complete procedures before tackling unsupported ones."""
    options={family(s.env.public_instructions) for s in uncovered}
    def rank(focus):
        group=[s for s in sessions if family(s.env.public_instructions)==focus]
        successes=[s for s in group if s.best['outcome']['success']]
        shortest=min((len(s.best.get('changes') or []) for s in successes),default=1000)
        return (-len(successes),-sum(not s.best['outcome']['success'] for s in group),shortest,focus)
    return min(options,key=rank)


def prepare(name,*,n=12,max_tokens=12000000,reuse_complete=None):
    out=study(name);out.mkdir(exist_ok=False)
    source=study('skill_stream_81');rows=cohort_subset(read(source/'COHORT.json'),n)
    save(out/'COHORT.json',rows)
    anchors=read(source/'VERIFIED_SEED.json')['skills']
    save(out/'ANCHORS.json',anchors)
    notes=[]
    for item in read(source/'FROZEN_TRANSFER_MEMORY.json')['notes']['experience_memory']:
        notes.append({'phase':'repair',**item})
    memory=ExperienceLedger(notes);save(out/'INITIAL_EXPERIENCE.json',memory.snapshot())
    files=[Path(__file__),HERE/'run_attribution.py',HERE/'run_capability_pilot.py',HERE/'run_repair.py',
        HERE/'run_three_capability_trial.py',HERE/'run_executable_skill_trial.py',HERE/'run_skill_stream.py',
        HERE/'run_who184_guarded.py',HERE/'run_who184_accumulation.py',*list((HERE/'v28_rsi').rglob('*.py')),
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py',HERE.parent/'upgrade_v2/runtime/http_provider.py']
    code={}
    for p in files:
        rel=p.relative_to(HERE.parent).as_posix();dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes());code[rel]=sha(p)
    save(out/'PROTOCOL.json',{'version':'v28-additive-v1','n':n,'arms':ARMS,'core_sha256':EXPECTED_CORE_SHA256,
        'case_total_call_ceiling_including_shared_prefix_and_learning':CASE_CALLS,
        'case_total_token_ceiling_including_shared_prefix_and_learning':CASE_TOKENS,
        'case_native_limits_including_prefix_and_validation':{'queries':NATIVE_QUERIES,'replays':NATIVE_REPLAYS,'actions':10},
        'global_new_calls':n*(25+3*CASE_CALLS),'global_known_plus_reserved_tokens':max_tokens,'code':code,
        'baseline':'Actual Frontend original preparation -> V28EvolutionSession(mode=legacy) -> existing RepairSession(mode=fixed_u). The original SYSTEM, candidate builder and repair prompts/SEED are preserved.',
        'shared_prefix':'One real initial fixed repair attempt (<=4calls), real original frontend (<=20calls), originalv28comparison (1call). All common costs charged in EACH arm logical budget. If common repair already succeeds, report shared-prefix success, not an RSI gain. A failed diagnosis never silently falls back to a v28-less executor.',
        'experience':'Additive procedural notes around the same v28 diagnosis and original fixed repair class. Shared memory ledger sourced from base-v28 development observations.',
        'rsi':'Exactly the same experience ledger/hash as experience arm, plus inherited closed skills and bounded predicate deltas. Original anchor fallback and readonly verification protected. No successful-compilation-only activation.',
        'learning':'Every6development tasks, shared note update with at most one charged validation correction, identical COMPLETE response logically charged to both enhanced arms; skill compiler permits one charged schema correction. Prioritize a known executed skill with witnessed failure over expanding an uncovered goal family. For new families prefer witnessed complete reusable procedures plus failures in the same public goal family. All calls stay inside the same per-case49total; no HTTP retry. Paired zero-model native skill tests also charged to the original task native pool.',
        'readiness':'Default12case integration pilot. --n180 prepares the full repeated development cohort. Do not compare old74/77/73to this new baseline. Shared v28 frontend cost may exhaust a global cap before full coverage; report incomplete coverage separately.',
        'seed_knowledge':'Historical training-only36notes and the same model-generated anchor with2/3historical native reconstruction. No hand-fixed roaming rule. This prior knowledge/cost is additional historical preparation, not free learning or unseen-test evidence.',
        'freeze':'Freeze memory and skills before test; reject any test-time promotion. Seal predictions before aggregate evaluation. All failures/UNKNOWN remain denominator; retain reservation; no automatic network retry.',
        'priority':'Primary comparison is each enhanced arm versus originalv28base. Experience-vs-skill and stronger fixed methods are secondary ablations, not the first success criterion.',
        'scope':'Controlled tau2 state recovery with actualv28diagnosis, not official full-dialogue scores or SOTA. Reused historical180development corpus; not genuinely unseen.'})
    paths=[source/'COHORT.json',source/'VERIFIED_SEED.json',source/'FROZEN_TRANSFER_MEMORY.json',
        *list((TAU/'src/tau2').rglob('*.py')),*list((TAU/'data/tau2/domains/telecom').rglob('*.json'))]
    save(out/'SOURCE_PINS.json',{str(p):sha(p) for p in paths})
    if reuse_complete:
        prior=study(reuse_complete)
        assert read(prior/'STATUS.json')['stage']=='complete'
        save(out/'REUSE_COMPLETE.json',{'source':reuse_complete,
            'prediction_seal':sha(prior/'PREDICTIONS_FROZEN.json'),'ledger':read(prior/'GLOBAL_LEDGER.json'),
            'files':{p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*.json')
                     if p.name in {'api.json','CACHE.json','REQUEST.json','RESULT.json'} and 'code_snapshot' not in p.parts},
            'contract':'Only exact prepared-body COMPLETE responses; full logical charges. Prior total physical cost retained, no UNKNOWN replay. Never carry scores or learned policies into inference.'})
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    save(out/'STATUS.json',{'stage':'prepared','n':len(rows),'paid_queue_running':False})
    print('V28_ADDITIVE_PREPARED',name,len(rows),'NO_API_CALLS',flush=True)


def verify(out):
    for rel,pin in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==pin
    for rel,pin in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE.parent/rel)==pin
    for p,pin in read(out/'SOURCE_PINS.json').items():assert sha(Path(p))==pin
    assert sha(HERE/'v28_rsi/_vendor/candidate_v28.py')==EXPECTED_CORE_SHA256


class _CallSlice:
    def __init__(self,provider,limit):self.provider=provider;self.limit=limit;self.calls=0
    def generate(self,request):
        if self.calls>=self.limit:raise RuntimeError('Shared stage model allowance exhausted')
        self.calls+=1;return self.provider.generate(request)


class _SolveNative:
    def __init__(self,shared,reserve_q=0,reserve_r=0):
        self.shared=shared;self.query_cap=max(0,shared.query_cap-shared.queries-reserve_q)
        self.replay_cap=max(0,shared.replay_cap-shared.replays-reserve_r);self.queries=self.replays=0
    def __getattr__(self,key):return getattr(self.shared,key)
    def execute(self,changes=INITIAL_SNAPSHOT):
        if changes is INITIAL_SNAPSHOT:return self.shared.execute()
        if self.replays>=self.replay_cap:raise RuntimeError('Solve-stage replay budget exhausted; validation reserve protected')
        self.replays+=1;return self.shared.execute(changes)
    def diagnose(self,*args):
        if self.queries>=self.query_cap:raise RuntimeError('Solve-stage query budget exhausted; validation reserve protected')
        self.queries+=1;return self.shared.diagnose(*args)
    def diagnose_after(self,*args):
        if self.queries>=self.query_cap or self.replays>=self.replay_cap:raise RuntimeError('Solve-stage probe budget exhausted')
        self.queries+=1;self.replays+=1;return self.shared.diagnose_after(*args)


def witnessed_history(first,env):
    history=[{'name':'User','content':json.dumps(env.public_instructions,ensure_ascii=False)},
        {'name':'Tool','content':json.dumps({'initial_public_diagnostics':env.execute()['public_diagnostics']},ensure_ascii=False)}]
    observations=list(env.events);used=set();trials=[r['trial'] for r in first['feedback'] if r.get('trial')];finished=set()
    for record in first['records']:
        raw=record.get('response')
        if raw is None:continue
        history.append({'name':'RepairAgent','content':json.dumps({'stage':record['stage'],'actual_response':raw},ensure_ascii=False)})
        for requested in raw.get('queries',[])[:6]:
            query={'name':requested['name'],'arguments':requested.get('arguments',{}),'requestor':requested.get('requestor','user')}
            index=next((i for i,e in enumerate(observations) if i not in used and e['query']==query),None)
            if index is not None:
                used.add(index);history.append({'name':'Tool','content':json.dumps(observations[index],ensure_ascii=False)})
        if isinstance(raw.get('changes'),list):
            index=next((i for i,t in enumerate(trials) if i not in finished and t.get('changes')==raw['changes']),None)
            if index is not None:
                finished.add(index);history.append({'name':'Tool','content':json.dumps(trials[index]['outcome'],ensure_ascii=False)})
    # Output/plan contract failures also belong to the actual process, rather
    # than being manufactured as an initial environmental attribution.
    for i,t in enumerate(trials):
        if i not in finished:history.append({'name':'Tool','content':json.dumps(t['outcome'],ensure_ascii=False)})
    return history


def shared_prefix(row,provider,env):
    initial=RepairSession(_CallSlice(provider,4),env,mode='fixed_u',max_calls=4,rounds=1)
    first=initial.run()
    context={'initial':first['best'],'initial_feedback':first['feedback'],'initial_records':first['records'],
        'native_queries':env.queries,'native_replays':env.replays,'native_observations':copy.deepcopy(env.events)}
    if first['best']['outcome']['success']:
        return {**context,'solved_in_shared_prefix':True,'diagnosis':None,'v28_executed':False}
    history=witnessed_history(first,env)
    public={'question':'Attribute the witnessed RepairAgent process failure to meet the public requirements. Initial environmental faults alone are not an agent error. Use only the actual model/tool process.',
        'history':history}
    checkpoint,frontend=Frontend(_CallSlice(provider,20),row['case_id'],public).run()
    original=V28EvolutionSession(checkpoint,_CallSlice(provider,1),mode='legacy',max_calls=1).run()
    proof=DiagnosisAttachment.from_result(checkpoint,original)
    return {**context,'solved_in_shared_prefix':False,'diagnosis':proof,'v28_executed':True,
        'checkpoint_request':checkpoint.legacy_request(),'original_v28_result':original,'frontend':frontend}


def run_arm(row,arm,provider,env,context,memory,skills):
    if context.get('solved_in_shared_prefix'):
        return None,{'success':True,'shared_prefix_success':True,'v28_executed':False,'logical_suffix_calls':0,
            'best':copy.deepcopy(context['initial'])}
    if not isinstance(context.get('diagnosis'),DiagnosisAttachment):raise ValueError('Missing actual original-v28 diagnosis')
    reserve=0 if arm=='v28_base' else (1 if arm=='v28_experience' else 3)
    reserve=reserve if row['stream_split']=='train' else 0
    solve_env=_SolveNative(env,8 if arm=='v28_rsi' and row['stream_split']=='train' else 0,
        4 if arm=='v28_rsi' and row['stream_split']=='train' else 0)
    calls=max(0,provider.max_calls-reserve)
    kwargs={'max_calls':calls,'rounds':8,'initial':context['initial'],'initial_feedback':context['initial_feedback']}
    if arm=='v28_base':
        session=RepairSession(provider,solve_env,mode='fixed_u',diagnosis=context['diagnosis'].decision,**kwargs)
    else:
        session=AdditiveRepairSession(provider,solve_env,attachment=context['diagnosis'],experience=memory,
            skills=skills if arm=='v28_rsi' else None,**kwargs)
    try:result=session.run()
    except Exception as exc:
        result=session.result();result['error']={'type':type(exc).__name__,'message':str(exc)[:1200]}
    session.env=env  # All reserved validation resources remain in this SAME pool.
    return session,dict(result,success=bool(session.best['outcome']['success']),v28_executed=True,
        shared_prefix_success=False,experience_hash=memory.snapshot()['hash'] if arm!='v28_base' else None)


class _MirroredNotes:
    def __init__(self,left,right):self.left=left;self.right=right
    def generate(self,request):
        output=self.left.generate(request)
        # Identical body -> one physical COMPLETE response, full logical charge
        # to BOTH enhanced cases. UNKNOWN is never resent by this path.
        mirror=self.right.generate(request)
        if output!=mirror:raise AssertionError('Shared experience update did not couple identical COMPLETE requests')
        return output


def register_prior(out,gate,base):
    if not (out/'REUSE_COMPLETE.json').exists():return
    cfg=read(out/'REUSE_COMPLETE.json');prior=study(cfg['source'])
    assert sha(prior/'PREDICTIONS_FROZEN.json')==cfg['prediction_seal']
    for rel,pin in cfg['files'].items():assert sha(prior/rel)==pin
    cost=cfg['ledger'];earlier=cost.get('recovery_prefix_cost',{})
    gate.prefix={'physical_calls':cost['physical_calls']+earlier.get('physical_calls',0),
        'known_tokens':cost['known_tokens']+earlier.get('known_tokens',0),
        'reserved_tokens':cost['reserved_or_inflight_tokens']+earlier.get('reserved_tokens',0),'source':cfg['source']}
    dry=base.HTTPDiagnosisProvider(base.HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=4096))
    for rel in cfg['files']:
        if not rel.endswith('/api.json'):continue
        path=prior/rel;request_path=path.parent/'REQUEST.json';raw_path=path.parent/'RESULT.json'
        if request_path.relative_to(prior).as_posix() not in cfg['files']:continue
        key=digest(dry.prepare(read(request_path))[0])
        receipts=read(path).get('receipts',[])
        if len(receipts)!=1 or receipts[0].get('status')!='COMPLETE':continue
        receipt=receipts[0];assert key==receipt['request_hash']
        if raw_path.relative_to(prior).as_posix() in cfg['files'] and digest(read(raw_path))==receipt.get('parsed_response_hash'):
            gate.bank.setdefault(key,(read(raw_path),receipt['usage']['total_tokens'],cfg['source']+'/'+str(path.parent.relative_to(prior))))
        elif receipt.get('output_valid') is False:
            gate.invalid_bank.setdefault(key,(receipt['usage']['total_tokens'],cfg['source']+'/'+str(path.parent.relative_to(prior))))
    base.register_cached_completions(prior,cfg['files'],gate)


def execute(name):
    out=study(name);verify(out);protocol=read(out/'PROTOCOL.json')
    with (out/'EXECUTE_STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'started':time.time(),'no_restart':True},f)
    load_config()
    if os.environ.get('DEEPSEEK_API_BASE','https://api.deepseek.com').rstrip('/')!='https://api.deepseek.com':raise ValueError('Official authorized endpoint required')
    from v28_rsi.pooled_http import install
    import run_three_capability_trial as base
    install();Guard=install_io_safety()
    base.transport.transport.MAX_CALLS=protocol['global_new_calls'];base.transport.transport.MAX_TOKENS=protocol['global_known_plus_reserved_tokens']
    gate=Guard(out);register_prior(out,gate,base);memory=ExperienceLedger()
    for n in read(out/'INITIAL_EXPERIENCE.json')['notes']:memory.append({k:v for k,v in n.items() if k!='id'},split='train')
    skills=SkillLedger(read(out/'ANCHORS.json'));predictions=[];updates=[];frozen=False
    rows=read(out/'COHORT.json')
    for split in ('train','test'):
        phase=[r for r in rows if r['stream_split']==split]
        if split=='test':
            save(out/'FROZEN_MEMORY.json',{'experience':memory.freeze(),'skills':skills.freeze()});frozen=True
        for start in range(0,len(phase),6):
            group=phase[start:start+6];contexts=[];sessions={a:[] for a in ARMS};models={a:[] for a in ARMS};block=[]
            for row in group:
                item={'ordinal':row['ordinal'],'split':split,'family':row['family']}
                prefix=base.Model(gate,out/'cases'/str(row['ordinal'])/'shared_v28',calls=25,token_cap=CASE_TOKENS)
                try:
                    if gate.stop:raise RuntimeError('Frozen global budget or transport boundary reached')
                    env=NativeBudget(environment(row['task_id']),queries=NATIVE_QUERIES,replays=NATIVE_REPLAYS)
                    context=shared_prefix(row,prefix,env)
                    serialized={k:v for k,v in context.items() if k!='diagnosis'}
                    serialized['diagnosis_receipt']=vars(context['diagnosis']) if context['diagnosis'] else None
                    save(out/'cases'/str(row['ordinal'])/'SHARED_V28_CONTEXT.json',serialized)
                    contexts.append(context)
                    for arm in ARMS:
                        model=base.Model(gate,out/'cases'/str(row['ordinal'])/arm/'model',calls=max(0,CASE_CALLS-prefix.calls),
                            token_cap=max(0,CASE_TOKENS-prefix.used_tokens-prefix.unknown_reserved_tokens))
                        pool=NativeBudget(environment(row['task_id']),queries=NATIVE_QUERIES,replays=NATIVE_REPLAYS)
                        pool.queries=context['native_queries'];pool.replays=context['native_replays']
                        pool.events=copy.deepcopy(context['native_observations'])
                        session,result=run_arm(row,arm,model,pool,context,memory,skills)
                        result.update(shared_prefix_calls=prefix.calls,shared_prefix_tokens=prefix.used_tokens,
                            shared_prefix_unknown_reserved_tokens=prefix.unknown_reserved_tokens,
                            logical_suffix_calls=model.calls,logical_suffix_tokens=model.used_tokens,
                            logical_suffix_unknown_reserved_tokens=model.unknown_reserved_tokens,
                            total_logical_calls=prefix.calls+model.calls,total_logical_tokens=prefix.used_tokens+model.used_tokens,
                            total_known_plus_reserved_tokens=prefix.used_tokens+prefix.unknown_reserved_tokens+model.used_tokens+model.unknown_reserved_tokens)
                        item[arm]=result
                        if session is not None:sessions[arm].append(session);models[arm].append(model)
                except Exception as exc:
                    item.update({a:{'success':False,'error_type':type(exc).__name__,'error':str(exc)[:1400],
                        'v28_baseline_unavailable':True,'shared_prefix_calls':prefix.calls,'shared_prefix_tokens':prefix.used_tokens,
                        'shared_prefix_unknown_reserved_tokens':prefix.unknown_reserved_tokens} for a in ARMS if a not in item})
                block.append(item)
                save(out/'STATUS.json',{'stage':'running','completed':row['ordinal']+1,'n':len(rows),'split':split,'paid_queue_running':True})
                print('V28_ADDITIVE_CASE',row['ordinal'],{a:item[a]['success'] for a in ARMS},flush=True)
            if split=='train' and not gate.stop:
                left=next((m for m in reversed(models['v28_experience']) if m.calls<m.max_calls),None)
                right=next((m for m in reversed(models['v28_rsi']) if m.calls<m.max_calls),None)
                if left and right and sessions['v28_base']:
                    try:
                        note=learn_shared_experience(_MirroredNotes(left,right),training_packet(sessions['v28_base']),memory)
                        updates.append({'stage':'shared_experience','notes':note,'same_memory_for_both_enhanced_arms':True})
                    except Exception as exc:updates.append({'stage':'shared_experience','error':str(exc)[:1000]})
                learner=next((m for m in reversed(models['v28_rsi']) if m.max_calls-m.calls>=2),None)
                rsi_sessions=sessions['v28_rsi'];known=skills.anchors+[r['skill'] for r in skills.active]
                failed={f['skill_hash'] for s in rsi_sessions for f in s.skill_feedback if any(v['success'] is False for v in f['actual_evaluations'])}
                parent=next((s for s in reversed(known) if digest(s) in failed),None)
                uncovered=[s for s in rsi_sessions if not s.best['outcome']['success'] and not any(
                    skills.matches(k,s.env.public_instructions.get('reason_for_call','')) for k in known)]
                if learner and uncovered and parent is None:
                    try:
                        focus=learning_family(uncovered,rsi_sessions)
                        selected=[s for s in rsi_sessions if family(s.env.public_instructions)==focus]
                        examples=training_packet(selected);spec=selected[0].env.replay_specification()
                        prefix=[]
                        for node in skills.anchors[0]['steps'] if skills.anchors else []:
                            if node['op'] not in ('query','resolve'):break
                            prefix.append(copy.deepcopy(node))
                        child,proposal=propose_new_evidence_skill(learner,examples,spec,prefix,
                            experience=memory.selected(phase='repair',family=focus))
                        pairs=test_new_skill(selected,child)
                        decision=skills.record(child,pairs,split='train',spec=spec,refs=[e['evidence_ref'] for e in examples])
                        updates.append({'stage':'new_evidence_skill','proposal':proposal,'decision':decision,'pairs':pairs,
                            'utility_scope':'New native skill under remaining original task allowance; not a free repair trial'})
                    except Exception as exc:updates.append({'stage':'new_evidence_skill','error':str(exc)[:1400]})
                elif learner and parent is not None:
                    try:
                        examples=training_packet(rsi_sessions);spec=rsi_sessions[0].env.replay_specification()
                        advice=list({n['id']:n for f in ('mms','data','service','*') for n in memory.selected(phase='repair',family=f)}.values())
                        child,proposal=diagnose_and_patch(learner,parent,examples,spec,experience=advice)
                        if child is not None:
                            pairs=test_successor(rsi_sessions,parent,child)
                            refs=set(parent['evidence_refs'])|{e['evidence_ref'] for e in examples}
                            decision=skills.record(child,pairs,split='train',spec=spec,refs=refs,parent=parent)
                            updates.append({'stage':'skill_successor','proposal':proposal,'decision':decision,'pairs':pairs,
                                'utility_scope':'Matched zero-model native parent/child skill utility, not yet end-to-end benchmark superiority'})
                    except Exception as exc:updates.append({'stage':'skill_successor','error':str(exc)[:1400]})
            # Refresh all original task totals AFTER charged learning/validation.
            for arm in ARMS:
                by_identity={id(s.provider):(s,m) for s,m in zip(sessions[arm],models[arm])}
                for item in block:
                    row=next(r for r in group if r['ordinal']==item['ordinal'])
                    folder=out/'cases'/str(row['ordinal'])/arm/'model'
                    pair=next(((s,m) for s,m in by_identity.values() if m.folder==folder),None)
                    if pair:
                        s,m=pair;r=item[arm];r.update(s.result(),success=bool(s.best['outcome']['success']),logical_suffix_calls=m.calls,
                            logical_suffix_tokens=m.used_tokens,total_logical_calls=r['shared_prefix_calls']+m.calls,
                            logical_suffix_unknown_reserved_tokens=m.unknown_reserved_tokens,
                            total_logical_tokens=r['shared_prefix_tokens']+m.used_tokens,
                            total_known_plus_reserved_tokens=r['shared_prefix_tokens']+r.get('shared_prefix_unknown_reserved_tokens',0)+m.used_tokens+m.unknown_reserved_tokens,
                            native_queries=s.env.queries,native_replays=s.env.replays)
                        assert r['total_logical_calls']<=CASE_CALLS and r['total_known_plus_reserved_tokens']<=CASE_TOKENS
                        assert s.env.queries<=NATIVE_QUERIES and s.env.replays<=NATIVE_REPLAYS
                    save(out/'cases'/str(row['ordinal'])/arm/'RESULT.json',item[arm])
            predictions.extend(block)
            save(out/'CHECKPOINTS'/str(len(predictions))/'STATE.json',{'experience':memory.snapshot(),'skills':skills.snapshot(),'updates':updates})
            save(out/'PREDICTIONS_PARTIAL.json',predictions)
    save(out/'PREDICTIONS.json',predictions);save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'PREDICTIONS.json')})
    scores={g:{a:{'n':0,'success':0} for a in ARMS} for g in ('all','train','test')}
    for row in predictions:
        for group in ('all',row['split']):
            for a in ARMS:scores[group][a]['n']+=1;scores[group][a]['success']+=bool(row[a].get('success'))
    coverage={a:{'processed':sum(not r[a].get('v28_baseline_unavailable') for r in predictions),
        'actual_v28_diagnoses':sum(bool(r[a].get('v28_executed')) for r in predictions),
        'shared_prefix_successes':sum(bool(r[a].get('shared_prefix_success')) for r in predictions)} for a in ARMS}
    save(out/'RESULTS.json',{'scores':scores,'coverage':coverage,'updates':updates,'ledger':read(out/'GLOBAL_LEDGER.json'),'scope':protocol['scope']})
    save(out/'STATUS.json',{'stage':'complete','paid_queue_running':False,'n':len(predictions)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',choices=['prepare','execute','audit'],required=True)
    p.add_argument('--n',type=int,default=12);p.add_argument('--max-tokens',type=int,default=12000000)
    p.add_argument('--reuse-complete');args=p.parse_args()
    if args.stage=='prepare':prepare(args.run,n=args.n,max_tokens=args.max_tokens,reuse_complete=args.reuse_complete)
    elif args.stage=='audit':verify(study(args.run));print('V28_ADDITIVE_FROZEN_INPUTS_OK')
    else:
        try:execute(args.run)
        except BaseException as exc:
            out=study(args.run);marker=out/'EXECUTE_STARTED.json'
            if marker.exists() and read(marker).get('pid')==os.getpid():
                save(out/'STATUS.json',{'stage':'worker_failed','paid_queue_running':False,'error_type':type(exc).__name__,'error':str(exc)[:1400]})
            raise
