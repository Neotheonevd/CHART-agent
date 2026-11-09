"""Compile real repair experience, then test cross-task skill accumulation.

All arms receive the same historical facts and seed library. Bootstrap learning
and positive-case validation are shared preparation, explicitly accounted for.
No held-out feedback changes a library, and no copied entity values are legal.
"""
import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import traceback

from run_attribution import HERE,save,load_config,HTTPConfig,HTTPDiagnosisProvider
from run_capability_pilot import read,study,sha
import run_three_capability_trial as base
from run_repair import environment
from v28_rsi.core import digest
from v28_rsi.program_agent import ProgramAgent,InvocationAPI
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.capability_agent import SkillAPI
from v28_rsi.repair_prompt_trial import public
from v28_rsi.executable_repair_skills import SkillRuntime,SkillError,validate_library,public_inputs,parse_tool_text,merge_skill_delta
from v28_rsi.query_bindings import unbound_query_fields
from v28_rsi.skill_training_data import fact_table,intern_text,SKILL_CONTRACT

ARMS=('advice_memory','fixed_skills','reset_skills','continual_skills')
CAP={'calls':8,'tokens':400000,'queries':16,'replays':16}


class PersistentGate(base.transport.GuardedGate):
    def __init__(self,out):
        super().__init__(out)
        source=out/'COMPLETE_CACHE_SOURCE.json'
        if source.exists():
            manifest=read(source);root=study(manifest['source'])
            for rel,pin in manifest['files'].items():assert sha(root/rel)==pin
            for rel in manifest['files']:
                if not rel.endswith('/api.json'):continue
                path=root/rel;journal=read(path)
                for receipt in journal['receipts']:
                    result=path.parent/'RESULT.json'
                    if receipt['status']!='COMPLETE':continue
                    if not result.exists():
                        self.invalid_bank[receipt['request_hash']]=(receipt['usage']['total_tokens'],manifest['source']+'/'+str(path.parent.relative_to(root)))
                        continue
                    raw=read(result)
                    if digest(raw)!=receipt.get('parsed_response_hash'):continue
                    req=read(path.parent/'REQUEST.json')
                    dry=HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=req.get('_output_limit',2048)))
                    assert digest(dry.prepare(req)[0])==receipt['request_hash']
                    self.bank[receipt['request_hash']]=(raw,receipt['usage']['total_tokens'],manifest['source']+'/'+str(path.parent.relative_to(root)))
        for p in out.rglob('api.json'):
            if 'code_snapshot' in p.parts:continue
            j=read(p);self.calls+=j['calls'];self.tokens+=j['used_tokens']
            for receipt in j['receipts']:
                if receipt['status'] in ('UNKNOWN','IN_FLIGHT'):
                    self.reserved+=receipt['reserved_tokens']
                    if receipt['status']=='IN_FLIGHT':self.stop=True
                if receipt['status']=='COMPLETE':
                    raw_path=p.parent/'RESULT.json'
                    if raw_path.exists() and digest(read(raw_path))==receipt.get('parsed_response_hash'):
                        self.bank[receipt['request_hash']]=(read(raw_path),receipt['usage']['total_tokens'],str(p.parent.relative_to(out)))
                    elif receipt.get('output_valid') is False:
                        self.invalid_bank[receipt['request_hash']]=(receipt['usage']['total_tokens'],str(p.parent.relative_to(out)))
        ledger=out/'GLOBAL_LEDGER.json'
        if ledger.exists() and read(ledger).get('stopped'):self.stop=True
        save(ledger,{'physical_calls':self.calls,'known_tokens':self.tokens,
            'reserved_or_inflight_tokens':self.reserved,'new_unknowns':self.new_unknowns,
            'recovery_prefix_cost':self.prefix,'stopped':self.stop})


class OutputGate:
    def __init__(self,root):self.root=root
    def __getattr__(self,key):return getattr(self.root,key)
    def generate(self,folder,request,output=4096):
        return self.root.generate(folder,request,output=request.get('_output_limit',2048))


class Model(base.Model):
    def __init__(self,gate,folder,calls=8,tokens=400000):
        super().__init__(OutputGate(gate),folder,calls=calls,token_cap=tokens)
    def prepare(self,request):
        limit=request.get('_output_limit',2048)
        if limit not in (2048,6000):raise ValueError('Unknown output allowance')
        self.config=replace(self.config,max_output_tokens=limit)
        self.dry=HTTPDiagnosisProvider(self.config)
        return self.dry.prepare(request)


def request(system,payload,output=2048):
    return {'messages':[{'role':'system','content':system+'\nReturn one valid JSON object without Markdown.'},
                        {'role':'user','content':json.dumps(payload,ensure_ascii=False)}], '_output_limit':output}


def prepare(name):
    out=study(name);out.mkdir(exist_ok=False)
    source=study('repair_archive_69');rows=read(source/'COHORT.json')['repair']
    save(out/'COHORT.json',rows)
    spec=read(source/'native_contexts/0.json')['task_input']['tools']
    save(out/'TOOLS.json',spec)
    examples=[];positive_cases=[];pins={}
    memory=HERE/'REPAIR_SUCCESS_MEMORY_CANDIDATES';manifest=read(memory/'MANIFEST.json')
    old_source=study(manifest['source']);old_rows=read(old_source/'cohort.json')['rows']
    excluded={r['task_id'] for r in rows}
    for index,item in enumerate(manifest['records']):
        path=memory/(item['episode_hash']+'.json');episode=read(path)
        if digest(episode)!=item['episode_hash']:raise ValueError('Historical experience changed')
        case=item['source'].replace('\\','/').split('/')[1]
        host=next(r for r in old_rows if r['case_id']==case)
        if host['task_id'] in excluded:raise ValueError('Positive training/test task overlap')
        ref='success_'+str(index+1)
        examples.append({'experience_ref':ref,'source_status':'native_revalidated_historical_success',
            'facts':fact_table(episode['public_requirements'],episode['initial_diagnostics'],episode['observed_events'])})
        positive_cases.append({'ref':ref,'task_id':host['task_id'],'case_id':host['case_id']})
        pins[str(path)]=sha(path)
    for index in range(2):
        root=study('repair_archive_68');row=rows[index]
        path=root/'repair'/str(index)/'fixed_capabilities/RESULT.json'
        result=read(path);task=read(root/'native_contexts'/(str(index)+'.json'))['task_input']
        examples.append({'experience_ref':'failure_'+str(index+1),'source_status':'observed_development_failure',
            'facts':fact_table(task['public_requirements'],task['initial_diagnostics'],result['records'],(row['task_id'],row['case_id']))})
        pins[str(path)]=sha(path)
    data=intern_text(examples);data['experience_refs']=[e['experience_ref'] for e in examples]
    save(out/'EXPERIENCE.json',data);save(out/'POSITIVE_TRAIN_CASES.json',positive_cases)
    prior=study('executable_skills_73')/'bootstrap/raw_3.json'
    if prior.exists():
        valid=[];rejections=[]
        for skill in read(prior)['skills']:
            try:valid.extend(validate_library({'skills':[skill]},spec,data['experience_refs'])['skills'])
            except Exception as exc:rejections.append({'skill':skill.get('name'),'error':str(exc)})
        if valid:save(out/'PRECOMPILED.json',{'skills':valid})
        save(out/'PRIOR_COMPILATION.json',{'source':str(prior),'rejected':rejections,
            'historical_preparation_costs':{n:read(study(n)/'GLOBAL_LEDGER.json') for n in ('executable_skills_72','executable_skills_73')}})
        pins[str(prior)]=sha(prior)
    save(out/'EXPERIENCE_SOURCE_PINS.json',pins)
    cache=study('executable_skills_75')
    if (cache/'PREDICTIONS_FROZEN.json').exists():
        cache_files={}
        for journal in cache.rglob('api.json'):
            if 'code_snapshot' in journal.parts:continue
            for p in (journal,journal.parent/'REQUEST.json',journal.parent/'RESULT.json'):
                if p.exists():cache_files[p.relative_to(cache).as_posix()]=sha(p)
        save(out/'COMPLETE_CACHE_SOURCE.json',{'source':cache.name,'files':cache_files,
            'prior_physical_cost':read(cache/'GLOBAL_LEDGER.json'),
            'contract':'Exact COMPLETE prepared-body reuse only; full logical charges in every arm. No prior score or task result enters inference. UNKNOWN never reused or resent.'})
    files=[Path(__file__),HERE/'run_three_capability_trial.py',HERE/'run_attribution.py',HERE/'run_capability_pilot.py',
        HERE/'run_repair.py',HERE/'run_who184_guarded.py',HERE/'run_who184_accumulation.py',
        *list((HERE/'v28_rsi').rglob('*.py')),HERE.parent/'upgrade_v2/runtime/http_provider.py',
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py']
    code={}
    for path in files:
        rel=path.relative_to(HERE.parent).as_posix();dest=out/'code_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes());code[rel]=sha(path)
    save(out/'PROTOCOL.json',{'arms':ARMS,'task_limits':CAP,'max_new_calls':150,'max_new_known_plus_reserved_tokens':2000000,
        'code':code,'split':'Same fixed4historical development tasks, first2learning, last2frozen transfer. Positive source tasks and public input signatures disjoint. Not official unseen benchmark.',
        'shared_preparation':'All3historical successes and2historical development failures distilled to one seed skill library. Native positive reconstruction checked before task comparisons. Shared preparation cost attributed equally to all arms, plus historical source costs referenced, never called free.',
        'advice_control':'Same experience facts and seed graphs visible to model, but no graph interpreter; normal tool-query/repair loop.',
        'runtime_memory':'All arms see identical compiled seed knowledge and provenance references during solving. Full same historical facts used for common bootstrap and for learning updates, not duplicated inside every repair planning call.',
        'fixed_control':'Seed executable library never changes.',
        'reset_control':'After each development task, generate a new skill from seed plus its own accumulated observed training history. Existing seed skills retained.',
        'continual':'After each development task, generate a new skill from the actually used current library and its own observed training history. Append, execute and validate the new graph inside task budget; preserve older skills.',
        'heldout':'Freeze all libraries before task2; no test output used for updates. Provisional neutral candidates labelled unverified, not best-method promotion.',
        'budget':'8total model calls per arm/task includes learning/correction/planning; equal400k token/16query/16replay ceilings. Learned arms reserve2calls for development updates; controls may use all8for solving. No extra allowance for candidate validation.',
        'safety':'No arbitrary code or entity literals. Real reference binding; phone-matched entity selection; consent-bound spending. Protected native evaluation, original v28 untouched.',
        'transport':'No retry. UNKNOWN body never resent, all failures remain in denominator; persistent physical ledger across bootstrap/execute.',
        'bootstrap_readiness':'At least one of3historical positive tasks must be repaired by the executable library on native replay, not merely parse/compile, before task experiment.',
        'scope':'Small controlled tau2 skill-learning experiment, not SOTA; fixed updater, task-skill evolution.'})
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    print('SKILL_TRIAL_FROZEN',name,'experience_bytes',len(json.dumps(data,ensure_ascii=False).encode()),flush=True)


def gate_for(out):
    load_config()
    from v28_rsi.pooled_http import install
    install()
    base.transport.transport.MAX_CALLS=150;base.transport.transport.MAX_TOKENS=2000000
    return PersistentGate(out)


def verify(out):
    for rel,pin in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==pin
    for rel,pin in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE.parent/rel)==pin
    for path,pin in read(out/'EXPERIENCE_SOURCE_PINS.json').items():assert sha(Path(path))==pin


def new_engine(gate,folder,row,calls=8,tokens=400000):
    model=Model(gate,folder/'model',calls=calls,tokens=tokens)
    native=base.BoundedEnvironment(environment(row['task_id']),replay_cap=16,query_cap=16)
    return ProgramAgent(model,phase='repair',env=native,max_calls=calls,max_replays=16,max_queries=16,
        evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)


def model_plan(engine,library,data,instruction,values=None,prefix=None,output=2048):
    observations=engine.context()['observations']
    fields=[{'query':o['query'],'parsed_observed_fields':parse_tool_text(o.get('observation',{}).get('text',o.get('observation',{})))} for o in observations]
    payload={'public_task':engine.task_input(),'actual_observations':engine.context()['observations'],
        'parsed_actual_tool_returns':fields,
        'actual_execution_feedback':[r for r in engine.records if r.get('stage') in
            {'skill_fallback_feedback','skill_fallback_error','query_argument_rejection','skill_execution'}],
        'actual_trials':engine.context()['trials'],'compiled_skill_library':library,
        'shared_training_refs':data['experience_refs'],
        'bound_skill_values':values or {},'ordered_prefix':prefix or [],'procedure':instruction}
    return engine.model(request('Generate the next concrete repair experiment from actual facts and documented tools. '
        'Task-specific identifiers must be observed in user requirements or successful actual tool returns; schema examples are not facts. '
        'Every replay starts at original snapshot. Return JSON {queries:[{requestor,name,arguments}],changes:null,reason:string} '
        'OR {queries:[],changes:[{requestor,name,arguments}],reason:string}. Respect public consent and max_changes. '
        'No hidden assertions, no invented results. If facts are missing, choose discovery before dependent calls. '
        'The observed fields are actual tool returns, not guesses. Use identifiers already returned by a successful query; do not request the same initial-snapshot query again. '
        'A get_customer_by_phone return containing line_ids enables lookup of those lines; distinguish them using observed public anchors. '
        'Use the execution feedback to change your next experiment rather than repeat a rejected or already-completed operation.',payload,output),
        'skill_task_planner',digest(library))


def run_library(engine,library,data,folder,force=False):
    reports=[]
    for index,skill in enumerate(library['skills']):
        if (engine.incumbent['outcome'].get('success') and not force) or engine.replays>=engine.max_replays:break
        runtime=SkillRuntime(engine,planner=lambda text,values,prefix:model_plan(engine,library,data,text,values,prefix))
        try:report=runtime.run(skill)
        except Exception as exc:
            report={'status':'failed','error_type':type(exc).__name__,'error':str(exc)[:1200]}
            engine.records.append({'stage':'skill_transport_interruption',**report})
        reports.append(report)
        save(folder/('skill_%02d.json'%index),report)
        if engine.provider.blocked_unknown:break
    return reports


def fallback(engine,library,data,folder,call_ceiling):
    program=ImprovementProgram('def improve(ctx, api):\n    return {"phase":ctx.get("phase")}\n\ndef revise(ctx, api):\n    return {"source":None}\n')
    for turn in range(8):
        if engine.calls>=call_ceiling or engine.replays>=engine.max_replays or engine.incumbent['outcome'].get('success') or engine.provider.blocked_unknown:break
        start=len(engine.records)
        try:
            raw=model_plan(engine,library,data,'Use compiled skills and actual receipts; target the remaining unmet goal rather than repeating unchanged failure.')
            api=InvocationAPI(engine,program,'skill_fallback',context=engine.context(),observations=engine.context()['observations'],function='improve')
            queries=raw.get('queries',[])
            engine.records.append({'stage':'skill_fallback_feedback','turn':turn,'chosen_queries':queries,
                'chosen_changes':raw.get('changes'),'reason':raw.get('reason')})
            if isinstance(queries,list) and queries:
                for q in queries[:3]:
                    if api.budget()['diagnostic_queries']<=0:break
                    if any(o.get('stage')=='read_only_tool_observation' and o.get('query')==q for o in engine.records):
                        raise SkillError('Query already completed at original snapshot; use its actual returned fields and choose a NEW dependent query or repair')
                    SkillAPI(api,'reader').diagnose(q)
            elif isinstance(raw.get('changes'),list):
                if any(unbound_query_fields(engine,a) for a in raw['changes']):
                    raise SkillError('Fallback mutation uses unobserved identifiers')
                check_consent(raw['changes'],engine.env.public_instructions)
                receipt=api.evaluate({'changes':raw['changes']});engine.commit(receipt)
            else:raise SkillError('Expected query or repair changes')
        except Exception as exc:
            engine.records.append({'stage':'skill_fallback_error','error_type':type(exc).__name__,'error':str(exc)[:1000]})
            if engine.provider.blocked_unknown:break
        finally:engine.preserve_tested_results(start)
        save(folder/('fallback_%02d.json'%turn),{'calls':engine.calls,'best':engine.incumbent,'records':engine.records[start:]})


def check_consent(changes,requirements):
    amount=sum(float(a.get('arguments',{}).get('gb_amount',0)) for a in changes if a.get('name')=='refuel_data')
    allowed=public_inputs(requirements)['allowed_gb']
    if amount and (amount<0 or allowed is None or amount>allowed):
        raise SkillError('Plan exceeds explicit data-refuel consent')


def bootstrap(name):
    out=study(name);verify(out)
    with (out/'BOOTSTRAP_STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'no_restart':True},f)
    gate=gate_for(out);data=read(out/'EXPERIENCE.json');spec=read(out/'TOOLS.json');refs=data['experience_refs']
    compiler=Model(gate,out/'bootstrap/compiler',calls=4,tokens=600000)
    feedback=[];candidate=None
    for attempt in range(4):
        if compiler.blocked_unknown:break
        payload={'shared_experience':data,'public_tools':spec,'previous_compiler_or_native_feedback':intern_text(feedback),
                 'objective':'Compile a small reusable library (1..3 skills) using ALL3successes and the failure experiences. Native training reconstruction follows; do not copy case-specific plans or IDs.'}
        try:
            if attempt==0 and (out/'PRECOMPILED.json').exists():raw=read(out/'PRECOMPILED.json')
            else:raw=compiler.generate(request('You compile observed repair experience into executable skill graphs. '+SKILL_CONTRACT+
                '\nIf a step needs a value not expressible as a bound reference or documented enum/default, use the metered plan operation with procedural instructions instead of inventing an illegal argument literal.',payload,6000))
            save(out/('bootstrap/raw_%d.json'%attempt),raw)
            candidate=validate_library(raw,spec,refs)
            if not set(refs[:3])<=set(x for s in candidate['skills'] for x in s['evidence_refs']):raise SkillError('Seed library must cite all3verified successes')
        except Exception as exc:
            feedback.append({'attempt':attempt,'compiler_error':str(exc)[:1500],
                'previous_compiler_output':locals().get('raw')});save(out/'bootstrap/FEEDBACK.json',feedback)
            if compiler.blocked_unknown:break
            continue
        validations=[]
        for i,row in enumerate(read(out/'POSITIVE_TRAIN_CASES.json')):
            folder=out/'bootstrap'/('validation_%d_%d'%(attempt,i));engine=new_engine(gate,folder,row,calls=4,tokens=400000)
            try:steps=run_library(engine,candidate,data,folder)
            except Exception as exc:steps=[{'error':str(exc)}]
            value={'experience_ref':row['ref'],'success':bool(engine.incumbent['outcome'].get('success')),
                   'records':engine.records,'skill_reports':steps,'model_calls':engine.calls,'tokens':engine.logical_tokens,
                   'queries':engine.diagnostic_queries,'replays':engine.replays,'transport_available':not engine.provider.blocked_unknown}
            save(folder/'VALIDATION.json',value);validations.append(value)
            if engine.provider.blocked_unknown:break
        if any(v['success'] for v in validations) and len(validations)==3 and all(v['transport_available'] for v in validations) and not gate.stop:
            save(out/'SEED_LIBRARY.json',candidate)
            prep={'compiler_calls':compiler.calls,'compiler_tokens':compiler.used_tokens,
                  'positive_reconstruction':[{'ref':v['experience_ref'],'success':v['success']} for v in validations],
                  'shared_cost':'See all bootstrap/model journals; counted equally as common preparation, not free learning.',
                  'physical_calls_all_preparation':gate.calls,'physical_tokens_all_preparation':gate.tokens,
                  'unknown_reserved_tokens_all_preparation':gate.reserved}
            save(out/'SEED_READY.json',prep);save(out/'SEED_FROZEN.json',{'sha256':sha(out/'SEED_LIBRARY.json')})
            print('SEED_NATIVE_READY',prep,flush=True);return
        feedback.append({'attempt':attempt,'native_reconstruction':[
            {'experience_ref':v['experience_ref'],'success':v['success'],'skill_reports':v['skill_reports'],
             'actual_facts':fact_table({}, {}, v['records'])} for v in validations]})
        save(out/'bootstrap/FEEDBACK.json',feedback)
        if gate.stop or any(not v['transport_available'] for v in validations):break
    save(out/'BOOTSTRAP_FAILED.json',{'feedback':feedback,'seed_ready':False,'task_queue_not_started':True})
    print('SEED_NOT_READY_NO_TASK_EXPERIMENT',flush=True)


def result_of(engine,extra=None):
    return dict({'success':bool(engine.incumbent['outcome'].get('success')),'calls':engine.calls,
        'tokens':engine.logical_tokens,'queries':engine.diagnostic_queries,'replays':engine.replays,
        'unknown_reserved_tokens':engine.provider.unknown_reserved_tokens,
        'best':engine.incumbent,'records':engine.records},**(extra or {}))


def solve(out,gate,row,arm,library,data,seed,history):
    folder=out/'tasks'/str(row['ordinal'])/arm;engine=new_engine(gate,folder,row)
    library_start=digest(library);is_learning=row['stream_split']=='train' and arm in ('reset_skills','continual_skills')
    # Learning/validation reserve is inside the same8call total, not additional.
    solve_ceiling=6 if is_learning else 8
    engine.local_call_ceiling=solve_ceiling
    if arm!='advice_memory':run_library(engine,library,data,folder/'execution')
    fallback(engine,library,data,folder,solve_ceiling)
    engine.local_call_ceiling=None
    solved_before_update=bool(engine.incumbent['outcome'].get('success'))
    current_fact=fact_table(engine.env.public_instructions,engine.initial_public_diagnostics,engine.records,(row['task_id'],row['case_id']))
    evidence_ref='online_'+digest(current_fact)[:16]
    history.append({'experience_ref':evidence_ref,'facts':current_fact}) if row['stream_split']=='train' else None
    next_library=library;update=None
    if is_learning and not engine.provider.blocked_unknown and engine.calls<8:
        parent=seed if arm=='reset_skills' else library
        payload={'same_shared_experience':data,'current_library':parent,'own_prior_training_facts':intern_text(history),
            'allowed_evidence_refs':data['experience_refs']+[e['experience_ref'] for e in history],
            'update_contract':'Return {new_skills:[0..2 COMPLETE NEW skill objects]}. Existing skills are retained. Improve a repeated executable defect or compile a newly observed successful repair into reusable guarded skills. No task IDs/phone/entity literals, no copied answer. If current methods suffice return new_skills:[]. New versions execute on this development task within remaining original budget; held-out output cannot update anything.'}
        for attempt in range(2):
            if engine.calls>=8:break
            try:
                raw=engine.model(request('Update a reusable executable repair skill library between tasks. '+SKILL_CONTRACT+
                    '\nFor this update only, return {"new_skills":[...]}, not a replacement library. Preserve old methods. '
                    'Use actual tool errors and goal outcomes, distinguish wrong entity binding, redundant probes and remaining fault. '
                    'Do not claim improvement from source changes or new state observations alone.',payload,6000),'cross_task_skill_update',digest(parent))
                save(folder/('UPDATE_RAW_%d.json'%attempt),raw)
                if set(raw)!={'new_skills'} or not isinstance(raw['new_skills'],list) or len(raw['new_skills'])>2:raise SkillError('Expected bounded new_skills delta')
                if not raw['new_skills']:
                    update={'declined':True,'parent':digest(parent)};break
                combined,added=merge_skill_delta(parent,raw['new_skills'])
                if not added:
                    update={'declined':True,'parent':digest(parent),'reason':'No executable change after metadata-only deduplication'};break
                candidate=validate_library(combined,read(out/'TOOLS.json'),payload['allowed_evidence_refs'])
                start=len(engine.records)
                # Validate only genuinely new graphs, using the same native
                # snapshot and remaining budget. Keep old output protected.
                run_library(engine,{'skills':added},data,folder/'candidate_validation',force=True)
                receipts=[r['receipt'] for r in engine.records[start:] if r.get('stage')=='actual_evaluation']
                steps=[r for r in engine.records[start:] if r.get('stage')=='skill_execution']
                native_success=any(s.get('steps') and any(t.get('goal') is True for t in s['steps']) for s in steps)
                clean=bool(steps) and all(s.get('status')=='complete' for s in steps)
                evaluated=any(any(t.get('op') in ('evaluate','plan') and t.get('proposal_id') for t in s['steps']) for s in steps)
                retained=clean and evaluated and (native_success or not solved_before_update)
                update={'parent':digest(parent),'candidate':digest(candidate),'new_skill_names':[s['name'] for s in added],
                    'actual_validation_executed':bool(steps),'validation_native_success':native_success,
                    'retained_as_provisional':retained,'promoted_best':False,
                    'reason':'Executed nonregressing candidate; transfer unverified' if retained else 'Invalid execution, no evaluation, or regression on previously solved development task'}
                if retained:next_library=candidate
                break
            except Exception as exc:
                update={'error_type':type(exc).__name__,'error':str(exc)[:1500],'retained_as_provisional':False}
                payload['actual_update_rejection']=update
                if engine.provider.blocked_unknown:break
        save(folder/'UPDATE_RESULT.json',update)
    result=result_of(engine,{'library_start':library_start,'library_next':digest(next_library),
        'solved_before_update':solved_before_update,'update':update,'split':row['stream_split']})
    save(folder/'RESULT.json',result)
    return result,next_library


def execute(name):
    out=study(name);verify(out)
    if not (out/'SEED_READY.json').exists():raise ValueError('No native-validated seed library')
    assert sha(out/'SEED_LIBRARY.json')==read(out/'SEED_FROZEN.json')['sha256']
    with (out/'EXECUTE_STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'no_restart':True},f)
    gate=gate_for(out);seed=read(out/'SEED_LIBRARY.json');data=read(out/'EXPERIENCE.json')
    libraries={a:copy.deepcopy(seed) for a in ARMS};histories={a:[] for a in ARMS};predictions=[];frozen=False
    for row in read(out/'COHORT.json'):
        if row['stream_split']=='test' and not frozen:
            save(out/'LIBRARIES_BEFORE_TRANSFER.json',{a:{'hash':digest(l),'library':l} for a,l in libraries.items()});frozen=True
        print('SKILL_TASK',row['ordinal'],row['stream_split'],flush=True)
        item={'ordinal':row['ordinal'],'split':row['stream_split']}
        for arm in ARMS:
            initial=seed if arm in ('advice_memory','fixed_skills') or (arm=='reset_skills' and row['stream_split']=='train') else libraries[arm]
            if gate.stop:
                result={'success':False,'calls':0,'tokens':0,'error':'Batch transport/budget unavailable'}
            else:
                try:
                    result,new=solve(out,gate,row,arm,initial,data,seed,histories[arm])
                    if row['stream_split']=='train' and arm in ('reset_skills','continual_skills'):libraries[arm]=new
                except Exception as exc:
                    result={'success':False,'error_type':type(exc).__name__,'error':str(exc), 'traceback':traceback.format_exc()}
                    save(out/'tasks'/str(row['ordinal'])/arm/'INTERRUPTED.json',result)
            item[arm]=result
            print('SKILL_ARM_DONE',row['ordinal'],arm,result.get('success'),result.get('calls'),flush=True)
        predictions.append(item);save(out/'PREDICTIONS_PARTIAL.json',predictions)
    save(out/'PREDICTIONS.json',predictions);save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'PREDICTIONS.json')})
    scores={s:{a:{'n':0,'success':0,'calls':0,'tokens':0} for a in ARMS} for s in ('all','train','test')}
    for row in predictions:
        for group in ('all',row['split']):
            for arm in ARMS:
                value=scores[group][arm];r=row[arm];value['n']+=1;value['success']+=bool(r.get('success'))
                value['calls']+=r.get('calls',0);value['tokens']+=r.get('tokens',0)
    save(out/'RESULTS.json',{'scores':scores,'shared_preparation':read(out/'SEED_READY.json'),
        'ledger':read(out/'GLOBAL_LEDGER.json'),'scope':read(out/'PROTOCOL.json')['scope'],
        'interpretation':'Native success only. Failures including interruptions retained; tiny historical development transfer, not SOTA. Shared bootstrap cost additional equally for every arm.'})
    print('EXECUTABLE_SKILL_COMPLETE',json.dumps(scores),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',choices=['prepare','bootstrap','execute'],required=True)
    args=p.parse_args();{'prepare':prepare,'bootstrap':bootstrap,'execute':execute}[args.stage](args.run)
