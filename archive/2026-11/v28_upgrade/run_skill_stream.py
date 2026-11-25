"""Long, stratified repair stream; verified executable memory versus controls.

Only public goals/diagnostics select the cohort. Learning feedback is confined
to the first half. All later predictions use frozen memory and immutable native
evaluators. No code, evaluator or hidden task initialization enters the model.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import threading

import run_executable_skill_trial as previous
from run_repair import TAU,environment
from run_capability_pilot import study,read,sha
from run_attribution import HERE,save,load_config,HTTPDiagnosisProvider,HTTPConfig
from v28_rsi.core import digest
from v28_rsi.executable_repair_skills import SkillRuntime,SkillError,validate_library,merge_skill_delta,parse_tool_text
from v28_rsi.skill_training_data import fact_table,intern_text,SKILL_CONTRACT
from v28_rsi.program_agent import ProgramAgent,InvocationAPI
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.capability_agent import SkillAPI
from v28_rsi.query_bindings import unbound_query_fields

ARMS=('fixed_skills','experience_memory','evolving_skills')
LIMITS={'model_calls':4,'tokens':400000,'queries':16,'replays':16}
MAX_CALLS=2400
MAX_TOKENS=12000000
BLOCK=8
PROGRAM=ImprovementProgram('def improve(ctx, api):\n    return {}\n\ndef revise(ctx, api):\n    return {"source":None}\n')
CLOSED_CONTRACT='''Return JSON {"skills":[1..3 complete skills]}. Each skill has exactly name (lower_snake_case <=48chars), goal_terms (public goal substrings), evidence_refs (supplied refs), steps (1..28).
ONLY these step operations are legal; plan/model/code operations are FORBIDDEN:
{op:"query",actor:"user|assistant",tool:documented read-only tool,args:{key:literal_or_ref},as:fresh_name,scope:"initial|after_last",when:optional_condition}
{op:"resolve",items:{ref:"customer.line_ids"},actor:"assistant",tool:single-ID read-only lookup,argument:required_argument,match_field:"phone_number",match_ref:{ref:"input.phone"},normalize:"digits",as:fresh_name,max_items:4}
{op:"emit",actor:"user|assistant",tool:documented tool,args:{key:literal_or_ref},when:optional_condition}
{op:"evaluate",as:optional_fresh_name,when:optional_condition}
References are {ref:"input.phone"}, input.allowed_gb (explicit consent or null), input.abroad, input.goal_text, initial.<diagnostic tool name>, earlier variable.<observed field>, last.proposal_id, last.outcome.success. No numeric indexing, forward refs, arithmetic or arbitrary code.
Conditions: {contains:[ref,"text"]}, {eq:[ref,value]}, ne/lt/lte/gt/gte, {exists:ref}, {all:[conditions]}, {any:[conditions]}, {not:condition}. Missing fields propagate unknown, not permission. Tool results are parsed from actual Python/Pydantic text into scalar/list fields plus text.
query executes real readonly discovery. resolve selects an actually observed ID by matching the current public phone, never by list position. emit adds an ordered action. evaluate replays ALL accumulated actions from the original snapshot; at most3evaluates per skill. The plan must fit10actions.
All entity IDs/phone numbers MUST bind observed refs; training literals are illegal. Other literals must be documented enums/defaults/booleans or short lowercase symbolic tool options; app names additionally require current observation grounding. Spending gb_amount MUST bind input.allowed_gb. Do not copy case-specific amounts or identifiers.
Preserve all necessary witnessed prerequisites from complete successes. Native goal failure does not erase observed partial state improvements. An executable skill MUST emit actions and evaluate; cannot defer work to an LLM. Emit the COMPLETE skill JSON, not a patch or the old library.'''
RULE_CONTRACT='''Return JSON {skills:[{name:lower_snake_case,goal_terms:[public goal substrings],evidence_refs:[provided refs],rules:[ordered action rules]}]}.
Each rule has exactly actor:"user|assistant", tool:documented tool name, args:{argument:value_or_ref}, and optional when:condition. No op, steps, plan, Python or model delegation.
The PROVEN READ-ONLY binding prefix already discovers customer, matches the target line by public phone, and queries usage. These variables are guaranteed before your rules:
{ref:"customer.customer_id"}, {ref:"line.line_id"}, {ref:"line.roaming_enabled"}, {ref:"usage.data_used_gb"}, {ref:"usage.data_limit_gb"}.
Public inputs: {ref:"input.phone"}, {ref:"input.abroad"}, {ref:"input.allowed_gb"}, {ref:"input.goal_text"}.
Initial diagnostics: {ref:"initial.check_status_bar"}, initial.check_network_status, initial.check_network_mode_preference, initial.check_sim_status, initial.check_data_restriction_status, initial.check_apn_settings. These are TEXT returned by the indicated tools. initial.get_customer_by_phone and initial.get_data_usage DO NOT EXIST; use customer/line/usage as above.
Conditions: {contains:[{ref:"initial.check_network_status"},"actual observed text"]}, {eq:[ref,value]}, ne/lt/lte/gt/gte, {exists:ref}, {all:[...]}, {any:[...]}, {not:condition}. Missing data is unknown.
Args bind identifiers/phones from refs, never copied training literals. gb_amount MUST be {ref:"input.allowed_gb"} with an explicit consent condition. Other values are documented enum/default/bool or short symbolic tool options. Empty args:{} for tools with no arguments.
Supply a COMPLETE reusable ordered repair procedure as <=10guarded actions, not a suffix. Preserve necessary prerequisites shown in the verified success. Compiler executes the prefix, emits applicable actions and runs the immutable native evaluator. No more tools/calls are available to the skill. One skill should cover all3successes, including their different initial states. Source identifiers are examples of binding, not constants to memorize.'''


def family(requirements):
    goal=requirements.get('reason_for_call','').lower()
    if 'mms' in goal:return 'mms'
    if 'mobile data' in goal:return 'data'
    if 'no service' in goal:return 'service'
    return 'other'


def signature(requirements,diagnostics):return digest({'requirements':requirements,'diagnostics':diagnostics})


def coverage_obligations(teaching):
    """Observed action differences are questions to resolve, not causal gold."""
    latest={}
    for attempt in teaching['actual_reconstruction_attempts']:
        if attempt.get('actual_attempts'):latest[attempt['experience_ref']]=attempt
    output=[]
    for positive in teaching['positive_traces']:
        ref=positive['experience_ref'];actual=latest.get(ref)
        if not actual:continue
        good=positive['complete_native_verified_success']['proposal']['changes']
        failed=actual['actual_attempts'][-1]['proposal']['changes']
        observed={digest(a) for a in failed}
        output.append({'experience_ref':ref,'actual_reconstruction_success':actual['success'],
            'initial_public_diagnostics':positive['initial_diagnostics'],
            'known_info':positive['public_requirements']['known_info'],
            'verified_successful_actions':good,'actual_reconstruction_actions':failed,
            'omitted_witnessed_actions':[a for a in good if digest(a) not in observed],
            'actual_final_public_diagnostics':actual['actual_attempts'][-1]['outcome']['public_diagnostics'],
            'interpretation':'A missing source action is NOT proven necessary. Explain its omission using observed facts, or restore it with an evidence-grounded condition. Do not confuse similar settings exposed by different actors/tools.'})
    return output


def compact_schema(value):
    """Remove presentation metadata only; preserve all constraints/defaults."""
    if isinstance(value,dict):return {k:compact_schema(v) for k,v in value.items() if k!='title'}
    if isinstance(value,list):return [compact_schema(v) for v in value]
    return value


def prepare(name):
    out=study(name)
    if (out/'INPUTS_FROZEN.json').exists():raise ValueError('Already frozen; do not overwrite a study')
    out.mkdir(exist_ok=True)
    source=study('executable_skills_76')
    for rel in ('EXPERIENCE.json','TOOLS.json','POSITIVE_TRAIN_CASES.json','SEED_LIBRARY.json'):
        save(out/rel,read(source/rel))
    positives=read(out/'POSITIVE_TRAIN_CASES.json')
    excluded={r['task_id'] for r in positives}|{r['task_id'] for r in read(source/'COHORT.json')}
    known_signatures=set()
    for p in (HERE/'REPAIR_SUCCESS_MEMORY_CANDIDATES').glob('*.json'):
        e=read(p)
        if 'public_requirements' in e:known_signatures.add(signature(e['public_requirements'],e['initial_diagnostics']))
    tasks=read(TAU/'data/tau2/domains/telecom/tasks.json')
    # Strip private task fields immediately; task ID is a host-only lookup key.
    candidates=[{'task_id':r['id'],'requirements':{k:v for k,v in r.get('user_scenario',{}).get('instructions',{}).items()
        if k in ('reason_for_call','known_info','task_instructions')}} for r in tasks if r['id'] not in excluded]
    targets={'mms':96,'data':72,'service':12};groups={f:[] for f in targets};seen=set(known_signatures)
    for f,n in targets.items():
        pool=sorted([r for r in candidates if family(r['requirements'])==f],key=lambda r:digest({'key':r['task_id'],'seed':'corex-skill-stream-public-v1'}))
        for row in pool:
            native=environment(row['task_id']);initial=native.execute();sig=signature(native.public_instructions,initial['public_diagnostics'])
            if sig in seen:continue
            seen.add(sig);entry={'task_id':row['task_id'],'case_id':'stream-'+digest(row['task_id'])[:16],
                'family':f,'public_signature':sig,'public_requirements':native.public_instructions,
                'initial_diagnostics':initial['public_diagnostics']}
            groups[f].append(entry)
            save(out/('COHORT_POOL_'+f+'.json'),groups[f])
            if len(groups[f])%20==0:print('STREAM_COHORT_PROGRESS',f,len(groups[f]),flush=True)
            if len(groups[f])==n:break
        save(out/('COHORT_POOL_'+f+'.json'),groups[f])
        if len(groups[f])<n:raise ValueError('Insufficient distinct public inputs for '+f+': '+str(len(groups[f])))
        print('STREAM_COHORT_FAMILY',f,len(groups[f]),flush=True)
    rows=[]
    for split in ('train','test'):
        halves={f:g[:len(g)//2] if split=='train' else g[len(g)//2:] for f,g in groups.items()}
        # Public deduplication leaves12distinct No-Service inputs in the source.
        # Every15task stratum contains8MMS/6data/1service; six per split.
        pattern=['mms','data','mms','data','mms','data','mms','mms',
                 'data','mms','service','data','mms','data','mms'];indices={f:0 for f in targets}
        for _ in range(6):
            for f in pattern:
                entry=copy.deepcopy(halves[f][indices[f]]);indices[f]+=1
                entry.update(ordinal=len(rows),stream_split=split);rows.append(entry)
    save(out/'COHORT.json',rows)
    save(out/'SOURCE_PINS.json',{'task_file':{'path':str(TAU/'data/tau2/domains/telecom/tasks.json'),'sha256':sha(TAU/'data/tau2/domains/telecom/tasks.json')},
        'historical_training':{str(source/p):sha(source/p) for p in ('EXPERIENCE.json','TOOLS.json','POSITIVE_TRAIN_CASES.json','SEED_LIBRARY.json')}})
    files=[Path(__file__),HERE/'run_executable_skill_trial.py',HERE/'run_three_capability_trial.py',
        HERE/'run_attribution.py',HERE/'run_capability_pilot.py',HERE/'run_repair.py',
        HERE/'run_who184_guarded.py',HERE/'run_who184_accumulation.py',*list((HERE/'v28_rsi').rglob('*.py')),
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py',HERE.parent/'upgrade_v2/runtime/http_provider.py']
    code={}
    for p in files:
        rel=p.relative_to(HERE.parent).as_posix();dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes());code[rel]=sha(p)
    save(out/'PROTOCOL.json',{'n':180,'split':{'learning':90,'frozen_transfer':90},'families':targets,
        'arms':ARMS,'limits_per_arm_task_including_learning':LIMITS,'block_size':BLOCK,
        'max_new_physical_calls':MAX_CALLS,'max_new_known_plus_reserved_tokens':MAX_TOKENS,'code':code,
        'scope':'Stratified180/2285 local tau2 telecom controlled recovery, not official full-dialogue evaluation or a dataset-wide SOTA score. Historical development corpus; not claimed genuinely unseen.',
        'selection':'Hash order within PUBLIC reason_for_call families; distinct public requirements+initial diagnostics across all180 and original3positive examples. No filtering by native outcome, fault IDs or hidden assertions.',
        'bootstrap':'Repair historical distilled seed using actual counterexamples; must reconstruct all3historical successes with closed executable graphs and0task model calls before queue dispatch.',
        'controls':'Same verified seed, tools, model, task order and budgets. Fixed: no memory changes. Experience: accumulate factual procedural notes. Evolving: accumulate native-validated executable skills. Fixed updater in both learning arms; no strict meta-RSI claim.',
        'solving':'Controls/learners run same protected executor and planner. Fixed may use4calls for solving; learners reserve1of4for block updates. At most2goal-matched executable skills; notes retrieval at most4goal-matched cards. All archives preserved.',
        'learning':'Every8learning tasks, one witnessed note/skill delta (one semantic correction allowed), calls charged to unused per-task model slots. Candidate skills are closed graphs, no plan/model nodes. Validate from original states using remaining SAME task query/replay budgets.',
        'admission':'At least2applicable development native successes, complete execution, and zero regressions against already-solved applicable cases. At least one gain admits as repair_gain; otherwise successful procedure capture is labelled successful_compilation, never accuracy gain. Failure-to-failure candidates are quarantined, not inherited.',
        'freeze':'All methods/notes frozen before task90. No held-out update, retrieval reranking or source promotion. Freeze predictions before final aggregate scores; all failures stay denominator.',
        'metrics':'Overall native success, initial-failure recovery, families,8/32task learning curves, frozen90paired discordances. Count native skill executions/utility admissions and full learning/validation/bootstrap costs.',
        'transport':'No automatic retry; UNKNOWN body hashes globally prohibited; reserve cost retained. Shared exact COMPLETE requests coupled with full logical charges. No duplicate queue launch; exclusive stage marker. No automatic interrupted-block restart.',
        'attribution':'Originalv28 attribution model is unchanged. This measures controlled repair only, not a new native v28 repair score.'})
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    save(out/'STATUS.json',{'stage':'prepared','n':len(rows),'paid_queue_running':False})
    print('STREAM_FROZEN',len(rows),flush=True)


def verify(out):
    for rel,pin in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==pin
    for rel,pin in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE.parent/rel)==pin
    pins=read(out/'SOURCE_PINS.json');assert sha(Path(pins['task_file']['path']))==pins['task_file']['sha256']
    for p,pin in pins['historical_training'].items():assert sha(Path(p))==pin
    for p,pin in pins.get('training_counterexamples',{}).items():assert sha(Path(p))==pin
    for p,pin in pins.get('teaching_sources',{}).items():assert sha(Path(p))==pin


def clone(name,source):
    """Preserve the exact cohort after a failed bootstrap, without resampling."""
    origin=study(source);out=study(name);out.mkdir(exist_ok=False)
    for rel,pin in read(origin/'INPUTS_FROZEN.json').items():
        assert sha(origin/rel)==pin
        save(out/rel,read(origin/rel))
    pins=read(out/'SOURCE_PINS.json');teaching=[];pins['teaching_sources']={}
    manifest=read(HERE/'REPAIR_SUCCESS_MEMORY_CANDIDATES/MANIFEST.json')
    for i,item in enumerate(manifest['records']):
        p=HERE/'REPAIR_SUCCESS_MEMORY_CANDIDATES'/(item['episode_hash']+'.json');e=read(p)
        assert digest(e)==item['episode_hash'];pins['teaching_sources'][str(p)]=sha(p)
        queries=[r for r in e['observed_events'] if r.get('stage') in ('read_only_tool_observation','post_intervention_observation')]
        teaching.append({'experience_ref':'success_'+str(i+1),'public_requirements':e['public_requirements'],
            'initial_diagnostics':e['initial_diagnostics'],'actual_discovery_queries':queries,
            'complete_native_verified_success':e['recorded_successful_receipt'],'native_revalidation':e['native_revalidation']})
    failed=[]
    for p in study('executable_skills_76').glob('bootstrap/**/VALIDATION.json'):
        v=read(p);receipts=[r['receipt'] for r in v['records'] if r.get('stage')=='actual_evaluation']
        failed.append({'experience_ref':v['experience_ref'],'success':v['success'],'actual_attempts':receipts})
    for p in origin.glob('bootstrap/VALIDATION_*.json'):
        v=read(p);receipts=[r['receipt'] for r in v['records'] if r.get('stage')=='actual_evaluation']
        failed.append({'experience_ref':v['ref'],'success':v['success'],'actual_attempts':receipts,
            'execution_errors':[{k:v for k,v in q.items() if k in ('error','error_type','status')} for q in v['reports']]})
        pins['teaching_sources'][str(p)]=sha(p)
    teaching_packet={'positive_traces':teaching,'actual_reconstruction_attempts':failed}
    save(out/'BOOTSTRAP_TEACHING.json',teaching_packet)
    save(out/'BOOTSTRAP_COVERAGE_OBLIGATIONS.json',coverage_obligations(teaching_packet))
    old=read(study('executable_skills_76')/'SEED_LIBRARY.json')['skills'][0]
    prefix=copy.deepcopy(old['steps'][:3])
    assert [s['op'] for s in prefix]==['query','resolve','query']
    save(out/'RULE_COMPILER.json',{'proven_readonly_prefix':prefix,'source':'executable_skills_76/SEED_LIBRARY.json',
        'contract':'Shared immutable identity/usage binding from the previously model-generated, native-executed skill. All evolving repair rules are model-generated; no handwritten repairs.'})
    save(out/'SOURCE_PINS.json',pins)
    protocol=read(out/'PROTOCOL.json')
    for rel in protocol['code']:
        p=HERE.parent/rel;dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes());protocol['code'][rel]=sha(p)
    protocol['cohort_continuation']={'source':source,'sha256':sha(origin/'COHORT.json'),
        'prior_bootstrap_cost':read(origin/'GLOBAL_LEDGER.json'),
        'reason':'Direct complete-success/native-counterexample teaching and strict closed DSL; no task queue was dispatched in source. Same180rows, no outcome-based resampling.'}
    if (origin/'bootstrap/COMPILED_2.json').exists():
        validation=[read(p) for p in origin.glob('bootstrap/VALIDATION_2_*.json')]
        if len(validation)==3 and sum(bool(v['success']) for v in validation)>=2:
            candidate_path=origin/'bootstrap/COMPILED_2.json'
            save(out/'PREFROZEN_SEED_CANDIDATE.json',read(candidate_path))
            pins['teaching_sources'][str(candidate_path)]=sha(candidate_path);save(out/'SOURCE_PINS.json',pins)
            protocol['bootstrap']='Reuse same model-generated closed seed for ALL3arms. Native-reverify all3historical examples; >=2successes suffices to start the requested long stream. Record unresolved failure explicitly, do not claim3/3conformance or treat warmup as new score.'
            protocol['minimum_seed_reconstructions']=2
    save(out/'PROTOCOL.json',protocol)
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json') if p.name!='INPUTS_FROZEN.json'})
    save(out/'STATUS.json',{'stage':'prepared','paid_queue_running':False,'n':len(read(out/'COHORT.json'))})
    print('STREAM_COHORT_CLONED',name,flush=True)


def gate_for(out):
    load_config()
    if os.environ.get('DEEPSEEK_API_BASE','https://api.deepseek.com').rstrip('/')!='https://api.deepseek.com':
        raise ValueError('This study is authorized only for the configured official DeepSeek endpoint')
    from v28_rsi.pooled_http import install
    install();previous.base.transport.transport.MAX_CALLS=MAX_CALLS;previous.base.transport.transport.MAX_TOKENS=MAX_TOKENS
    return StreamGate(out)


class StreamGate(previous.PersistentGate):
    """Couple concurrent identical requests; never double-dispatch IN_FLIGHT."""
    def __init__(self,out):
        super().__init__(out);self.body_locks={};self.registry_lock=threading.Lock()
    def generate(self,folder,request,output=4096):
        dry=HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=output))
        key=digest(dry.prepare(request)[0])
        with self.registry_lock:lock=self.body_locks.setdefault(key,threading.Lock())
        with lock:return super().generate(folder,request,output)


def engine_for(gate,folder,row,calls=4):
    model=previous.Model(gate,folder/'model',calls=calls,tokens=LIMITS['tokens'])
    env=previous.base.BoundedEnvironment(environment(row['task_id']),replay_cap=16,query_cap=16)
    return ProgramAgent(model,phase='repair',env=env,max_calls=calls,max_replays=16,max_queries=16,
        evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)


def closed(raw,spec,refs):
    value=validate_library(raw,spec,refs)
    if any(n['op']=='plan' for s in value['skills'] for n in s['steps']):raise SkillError('Closed skill cannot call a model; use grounded query/emit/evaluate steps')
    return value


def compile_rules(raw,spec,refs,prefix):
    if not isinstance(raw,dict) or set(raw)!={'skills'} or not isinstance(raw['skills'],list):raise SkillError('Expected skills with ordered rules')
    skills=[]
    for s in raw['skills']:
        if set(s)!={'name','goal_terms','evidence_refs','rules'} or not isinstance(s['rules'],list) or not 1<=len(s['rules'])<=10:
            raise SkillError('Expected name/goal_terms/evidence_refs/rules, 1..10ordered action rules')
        steps=copy.deepcopy(prefix)
        for rule in s['rules']:
            if not isinstance(rule,dict) or set(rule)-{'actor','tool','args','when'} or not {'actor','tool','args'}<=set(rule):raise SkillError('Rule fields are actor/tool/args/optional when')
            steps.append({'op':'emit',**copy.deepcopy(rule)})
        steps.append({'op':'evaluate'})
        skill={k:copy.deepcopy(s[k]) for k in ('name','goal_terms','evidence_refs')};skill['steps']=steps
        if isinstance(skill['name'],str) and len(skill['name'])>48:skill['name']=skill['name'][:39]+'_'+digest(skill)[:8]
        skills.append(skill)
    return closed({'skills':skills},spec,refs)


def bootstrap(out,gate):
    data=read(out/'EXPERIENCE.json');spec=read(out/'TOOLS.json');seed=read(out/'SEED_LIBRARY.json')
    feedback=[]
    for p in study('executable_skills_76').glob('bootstrap/**/VALIDATION.json'):
        x=read(p);feedback.append({'ref':x['experience_ref'],'success':x['success'],
            'actual_facts':fact_table({}, {}, x['records']),'execution':x['skill_reports']})
    compiler=previous.Model(gate,out/'bootstrap/compiler',calls=3,tokens=1000000)
    for attempt in range(3):
        payload={'original_success_and_failure_experience':data,'current_distillation':seed,
            'actual_training_reconstruction_counterexamples':intern_text(feedback),'public_tools':spec,
            'goal':'Produce1..3CLOSED executable skills that reconstruct ALL3recorded successes. Retain every necessary source prerequisite unless native evidence justifies removal. Diagnose missing conditions/steps using observed returns and actual failed reconstruction. No plan op, copied entity identifiers or hidden task IDs.'}
        if (out/'BOOTSTRAP_TEACHING.json').exists():
            payload={'source_action_coverage_obligations':read(out/'BOOTSTRAP_COVERAGE_OBLIGATIONS.json') if (out/'BOOTSTRAP_COVERAGE_OBLIGATIONS.json').exists() else [],
                'witnessed_teaching':intern_text(read(out/'BOOTSTRAP_TEACHING.json')),
                'allowed_evidence_refs':data['experience_refs'],'public_tools':compact_schema(spec),
                'actual_rejections_and_latest_validation':intern_text(feedback[3:]),
                'goal':'Reconstruct ALL3complete successful executions with one reusable CLOSED skill. Compare actual initial-state differences and necessary ordered actions. No plan nodes. Do not repeat a failed old distillation. Return full skill graph.'}
        try:
            use_rules=(out/'RULE_COMPILER.json').exists()
            if use_rules:
                payload['available_binding_prefix']=read(out/'RULE_COMPILER.json')
                payload['goal']='Return one reusable skill with ordered conditional RULES, reconstructing ALL3complete verified successes; no steps, queries or model calls. Binding prefix and final evaluator are supplied by the shared compiler.'
            if attempt==0 and (out/'PREFROZEN_SEED_CANDIDATE.json').exists():
                candidate=closed(read(out/'PREFROZEN_SEED_CANDIDATE.json'),spec,data['experience_refs'])
            else:
                raw=compiler.generate(previous.request('Compile reusable repair skills from witnessed success and failure. '+(RULE_CONTRACT if use_rules else CLOSED_CONTRACT),payload,6000))
                save(out/'bootstrap'/('RAW_%d.json'%attempt),raw)
                candidate=compile_rules(raw,spec,data['experience_refs'],read(out/'RULE_COMPILER.json')['proven_readonly_prefix']) if use_rules else closed(raw,spec,data['experience_refs'])
            save(out/'bootstrap'/('COMPILED_%d.json'%attempt),candidate)
            validations=[];proven=set()
            for index,row in enumerate(read(out/'POSITIVE_TRAIN_CASES.json')):
                e=engine_for(gate,out/'bootstrap'/('case_%d_%d'%(attempt,index)),row,calls=0);reports=[]
                for skill in candidate['skills']:
                    report=SkillRuntime(e).run(skill);reports.append(report)
                    if any(s.get('goal') is True for s in report.get('steps',[])):proven.add(digest(skill))
                v={'ref':row['ref'],'success':bool(e.incumbent['outcome'].get('success')),'records':e.records,'reports':reports}
                validations.append(v);save(out/'bootstrap'/('VALIDATION_%d_%d.json'%(attempt,index)),v)
            successes=sum(bool(v['success']) for v in validations)
            if len(validations)==3 and successes>=read(out/'PROTOCOL.json').get('minimum_seed_reconstructions',3):
                book={'skills':[s for s in candidate['skills'] if digest(s) in proven]}
                save(out/'VERIFIED_SEED.json',book);save(out/'SEED_SEAL.json',{'sha256':sha(out/'VERIFIED_SEED.json')})
                save(out/'BOOTSTRAP_RESULT.json',{'success':True,'reconstruction':str(successes)+'/3historical training successes;0task model calls; not new benchmark wins',
                    'unresolved_training_refs':[v['ref'] for v in validations if not v['success']],
                    'compiler_calls':compiler.calls,'ledger':read(out/'GLOBAL_LEDGER.json')})
                print('STREAM_SEED_NATIVE_VERIFIED',successes,'OF3',flush=True);return book
            seed=candidate
            feedback.extend({'ref':v['ref'],'success':v['success'],'actual_facts':fact_table({}, {},v['records']),'execution':v['reports']} for v in validations)
        except Exception as exc:
            feedback.append({'compiler_rejection':str(exc)[:1800],'attempt':attempt})
        save(out/'bootstrap/FEEDBACK.json',feedback)
        if compiler.blocked_unknown:break
    save(out/'BOOTSTRAP_RESULT.json',{'success':False,'reason':'No3/3closed reconstruction; large queue not dispatched','ledger':read(out/'GLOBAL_LEDGER.json')})
    return None


def applicable(skill,goal):return not skill['goal_terms'] or any(t.casefold() in goal.casefold() for t in skill['goal_terms'])


def admission(pairs,archive_size):
    """Failure-to-failure is never evidence for inheriting a new procedure."""
    wins=sum(p['candidate_success'] for p in pairs)
    gains=sum(p['candidate_success'] and not p['parent_success'] for p in pairs)
    regressions=sum(p['parent_success'] and not p['candidate_success'] for p in pairs)
    accepted=bool(pairs) and wins>=2 and regressions==0 and all(p['execution_complete'] for p in pairs) and archive_size<48
    return {'accepted':accepted,'native_successes':wins,'repair_gains':gains,'regressions':regressions,
        'kind':'repair_gain' if gains else 'successful_compilation'}


def retrieve(book,requirements,k=2):
    goal=requirements.get('reason_for_call','')
    selected=[s for s in reversed(book['skills']) if applicable(s,goal)]
    return {'skills':copy.deepcopy(selected[:k])}


def planner(e,book,notes):
    observations=[{'query':o['query'],'scope':o['stage'],'proposal_id':o.get('proposal_id'),
        'actual_return':parse_tool_text(o.get('observation',{}).get('text',o.get('observation',{})))} for o in e.context()['observations']]
    task=copy.deepcopy(e.task_input());task['tools']=compact_schema(task['tools'])
    feedback=fact_table(e.env.public_instructions,e.initial_public_diagnostics,e.records)
    errors=[r for r in e.records if r.get('stage')=='stream_executor_feedback']
    payload={'public_task':task,'observed_tool_returns':observations,'actual_replay_facts':intern_text(feedback),
        'verified_executable_skills':retrieve(book,e.env.public_instructions),'retrieved_experience_notes':notes,
        'actual_executor_feedback':errors,
        'actual_guarded_skill_executions':[r for r in e.records if r.get('stage')=='skill_execution'],
        'remaining':{'model_calls':e.max_calls-e.calls,'queries':e.max_queries-e.diagnostic_queries,'replays':e.max_replays-e.replays}}
    return e.model(previous.request('Plan the next discriminating telecom repair experiment from actual evidence. '
        'Return JSON {queries:[{requestor,name,arguments,scope:"initial|after",proposal_id:only for after}],changes:null,reason:string} '
        'OR {queries:[],changes:[{requestor,name,arguments}],reason:string}. Max3queries or10ordered changes. '
        'Every changes list is the COMPLETE plan replayed from ORIGINAL snapshot, not an incremental suffix. '
        'A normal query observes ORIGINAL state; to inspect a completed repair use scope after and its actual proposal_id. '
        'Use only observed IDs/app names; no schema examples as facts, no repeated unchanged queries. '
        'Retain witnessed prerequisites when testing an additional action. Distinguish actual state progress from whole-goal failure. '
        'Respect explicit spending consent. Need facts before dependent operations; use real tool returns, not guesses. '
        'No hidden assertions or task IDs are available. Output compact JSON.',payload),'stream_task_planner',digest(book))


def solve(gate,out,row,arm,book,notes):
    folder=out/'tasks'/str(row['ordinal'])/arm;e=engine_for(gate,folder,row)
    initial_satisfied=bool(e.incumbent['outcome'].get('success'))
    chosen=retrieve(book,e.env.public_instructions)
    selected_notes=[n for n in reversed(notes) if n['family']==row['family']][:4]
    for skill in chosen['skills']:
        if e.incumbent['outcome'].get('success'):break
        try:SkillRuntime(e).run(skill)
        except Exception as exc:
            e.records.append({'stage':'stream_executor_feedback','error_type':type(exc).__name__,'error':str(exc)[:1000]})
            if e.provider.blocked_unknown:break
    ceiling=3 if row['stream_split']=='train' and arm!='fixed_skills' else 4
    e.local_call_ceiling=ceiling
    while e.calls<ceiling and not e.incumbent['outcome'].get('success') and not e.provider.blocked_unknown:
        if e.replays>=e.max_replays:break
        start=e.calls
        try:
            raw=planner(e,book,selected_notes)
            api=InvocationAPI(e,PROGRAM,'stream_task',observations=e.context()['observations'],function='improve')
            if raw.get('queries'):
                for supplied in raw['queries'][:3]:
                    q={k:v for k,v in supplied.items() if k in ('requestor','name','arguments')}
                    after=supplied.get('scope','initial')=='after';pid=supplied.get('proposal_id')
                    if any(o.get('query')==q and (o.get('stage')=='post_intervention_observation' and after and o.get('proposal_id')==pid or o.get('stage')=='read_only_tool_observation' and not after) for o in e.records):
                        raise SkillError('Already observed this exact query at this state; use its result')
                    observed=SkillAPI(api,'reader').diagnose_after(q,pid) if after else SkillAPI(api,'reader').diagnose(q)
                    if observed.get('query_error'):raise SkillError(str(observed['query_error']))
            elif isinstance(raw.get('changes'),list):
                changes=raw['changes']
                if any(unbound_query_fields(e,a) for a in changes):raise SkillError('Unobserved entity in repair arguments')
                previous.check_consent(changes,e.env.public_instructions)
                receipt=api.evaluate({'changes':changes});e.commit(receipt)
            else:raise SkillError('Expected query or complete changes list')
        except Exception as exc:
            e.records.append({'stage':'stream_executor_feedback','error_type':type(exc).__name__,'error':str(exc)[:1000]})
        if e.calls==start:break
    e.local_call_ceiling=None
    result=previous.result_of(e,{'initial_satisfied':initial_satisfied,'family':row['family'],'split':row['stream_split'],
        'library_hash':digest(book),'retrieved_skill_hashes':[digest(s) for s in chosen['skills']],
        'notes_hash':digest(notes),'update_cost_included':True})
    save(folder/'RESULT.json',result)
    return e,result


def update_call(engines,system,payload,stage,book):
    for e in reversed(engines):
        if not e.provider.blocked_unknown and e.calls<4:
            return e.model(previous.request(system,payload,6000),stage,digest(book))
    raise SkillError('No remaining original task model allowance for learning')


def learn(out,block,arm,rows,engines,results,book,notes):
    folder=out/'learning'/str(block)/arm
    facts=[{'experience_ref':'stream_'+str(r['ordinal']),
        'facts':fact_table(e.env.public_instructions,e.initial_public_diagnostics,e.records,(r['task_id'],r['case_id'])),
        'actual_guarded_skill_executions':[r for r in e.records if r.get('stage')=='skill_execution']}
        for r,e in zip(rows,engines)]
    payload={'current_library':book,'current_notes':notes,'observed_block':intern_text(facts),
        'allowed_evidence_refs':read(out/'EXPERIENCE.json')['experience_refs']+[f['experience_ref'] for f in facts],
        'public_tools':compact_schema(read(out/'TOOLS.json'))}
    outcome={'accepted':False,'arm':arm,'block':block}
    if arm=='experience_memory':
        raw=update_call(engines,'Extract concise evidence-backed procedural experience, not executable code. Return JSON {notes:[{family:"mms|data|service",text:string,evidence_refs:[provided refs]}]}, at most3notes, each<=1000characters. Preserve uncertainty and actual prerequisites; do not copy task-specific IDs.',payload,'stream_note_learning',book)
        if set(raw)!={'notes'} or not isinstance(raw['notes'],list) or len(raw['notes'])>3:raise SkillError('Invalid note delta')
        for n in raw['notes']:
            if set(n)!={'family','text','evidence_refs'} or n['family'] not in ('mms','data','service') or not isinstance(n['text'],str) or len(n['text'])>1000 or not set(n['evidence_refs'])<=set(payload['allowed_evidence_refs']):raise SkillError('Invalid grounded note')
            if any(identity in n['text'] for r in rows for identity in (r['task_id'],r['case_id'])):raise SkillError('Task identity in note')
        notes=notes+raw['notes'];outcome.update(accepted=True,kind='fallible_procedural_notes',count=len(raw['notes']))
    else:
        payload['update_contract']='Return {skills:[ONE complete NEW closed skill]}, or {decline:string}. Address a witnessed defect or compile a successful plan into grounded conditions and steps. Every source-specific ID/phone must become a reference. No plan operation. Current old skills remain preserved. Candidate is tested on applicable original tasks before admission.'
        candidate=None
        for attempt in range(2):
            try:
                use_rules=(out/'RULE_COMPILER.json').exists()
                if use_rules:payload['available_binding_prefix']=read(out/'RULE_COMPILER.json')
                raw=update_call(engines,'Learn an executable repair skill from the observed block. '+(RULE_CONTRACT if use_rules else CLOSED_CONTRACT)+' For this update return EXACTLY ONE new skill or {decline:string}; preserve all old skills.',payload,'stream_skill_learning',book)
                save(folder/('RAW_%d.json'%attempt),raw)
                if set(raw)=={'decline'}:outcome['declined']=raw['decline'];break
                delta=compile_rules(raw,read(out/'TOOLS.json'),payload['allowed_evidence_refs'],read(out/'RULE_COMPILER.json')['proven_readonly_prefix']) if use_rules else closed(raw,read(out/'TOOLS.json'),payload['allowed_evidence_refs'])
                if len(delta['skills'])!=1:raise SkillError('Exactly one new closed skill per block')
                merged,added=merge_skill_delta(book,delta['skills'])
                if not added:outcome['declined']='No executable change';break
                candidate=added[0];break
            except Exception as exc:
                payload['actual_compiler_rejection']=str(exc)[:1600];outcome['error']=str(exc)[:1600]
                if all(e.provider.blocked_unknown for e in engines):break
        if candidate is not None:
            pairs=[]
            for r,e,parent in zip(rows,engines,results):
                if not applicable(candidate,e.env.public_instructions.get('reason_for_call','')):continue
                if parent['initial_satisfied']:continue
                before=(e.replays,e.diagnostic_queries);report=SkillRuntime(e).run(candidate)
                actual_action=any(s.get('op')=='emit' and s.get('action') for s in report.get('steps',[]))
                success=bool(actual_action) and any(s.get('goal') is True for s in report.get('steps',[]))
                pairs.append({'ordinal':r['ordinal'],'parent_success':parent['success'],'candidate_success':success,
                    'execution_complete':report.get('status')=='complete','queries':e.diagnostic_queries-before[1],
                    'replays':e.replays-before[0],'report':report})
            decision=admission(pairs,len(book['skills']))
            outcome.update(**decision,candidate=candidate,pairs=pairs)
            if decision['accepted']:book={'skills':book['skills']+[candidate]}
    save(folder/'UPDATE.json',outcome)
    # Update/validation charges and any genuinely tested native success are part
    # of the same original development-task result, never extra free runs.
    for row,e,old in zip(rows,engines,results):
        result=previous.result_of(e,{k:v for k,v in old.items() if k not in ('success','calls','tokens','queries','replays','best','records','unknown_reserved_tokens')})
        old.clear();old.update(result);save(out/'tasks'/str(row['ordinal'])/arm/'RESULT.json',result)
    return book,notes,outcome


def aggregate(predictions):
    scores={g:{a:{'n':0,'success':0,'initial_satisfied':0,'recovered_initial_failures':0,'calls':0,'tokens':0} for a in ARMS} for g in ('all','train','test','mms','data','service')}
    for row in predictions:
        for group in ('all',row['split'],row['family']):
            for arm in ARMS:
                r=row[arm];s=scores[group][arm];s['n']+=1;s['success']+=bool(r.get('success'))
                s['initial_satisfied']+=bool(r.get('initial_satisfied'));s['recovered_initial_failures']+=bool(r.get('success') and not r.get('initial_satisfied'))
                s['calls']+=r.get('calls',0);s['tokens']+=r.get('tokens',0)
    return scores


def stream_blocks(rows):
    for split in ('train','test'):
        phase=[r for r in rows if r['stream_split']==split]
        for start in range(0,len(phase),BLOCK):yield phase[start:start+BLOCK]


def execute(name):
    out=study(name);verify(out)
    with (out/'EXECUTE_STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'started_unix':time.time(),'no_auto_restart':True},f)
    gate=gate_for(out);save(out/'STATUS.json',{'stage':'bootstrap','pid':os.getpid(),'paid_queue_running':True})
    seed=bootstrap(out,gate)
    if seed is None:
        save(out/'STATUS.json',{'stage':'bootstrap_failed','paid_queue_running':False});return
    books={a:copy.deepcopy(seed) for a in ARMS};notes={a:[] for a in ARMS};predictions=[];updates=[]
    rows=read(out/'COHORT.json');frozen=False
    with ThreadPoolExecutor(max_workers=3) as pool:
        for block_index,group in enumerate(stream_blocks(rows)):
            start=group[0]['ordinal'];split=group[0]['stream_split']
            if split=='test' and not frozen:
                save(out/'FROZEN_TRANSFER_MEMORY.json',{'books':books,'notes':notes,'hash':digest({'books':books,'notes':notes})});frozen=True
            local={a:[] for a in ARMS};block_rows=[]
            for row in group:
                item={'ordinal':row['ordinal'],'split':split,'family':row['family']}
                futures={a:pool.submit(solve,gate,out,row,a,books[a],notes[a]) for a in ARMS} if not gate.stop else {}
                for arm in ARMS:
                    if arm not in futures:
                        item[arm]={'success':False,'calls':0,'tokens':0,'error':'Batch unavailable; retained in denominator'};continue
                    try:
                        engine,result=futures[arm].result();local[arm].append((engine,result));item[arm]=result
                    except Exception as exc:
                        item[arm]={'success':False,'calls':0,'tokens':0,'error_type':type(exc).__name__,'error':str(exc)[:1000]}
                        save(out/'tasks'/str(row['ordinal'])/arm/'INTERRUPTED.json',item[arm])
                block_rows.append(item)
                save(out/'STATUS.json',{'stage':'running','completed_tasks':row['ordinal']+1,'n':len(rows),'split':split,
                    'physical_calls':gate.calls,'known_tokens':gate.tokens,'reserved':gate.reserved,'paid_queue_running':True})
                print('STREAM_TASK_DONE',row['ordinal']+1,split,{a:item[a]['success'] for a in ARMS},flush=True)
            if split=='train' and not gate.stop:
                for arm in ('experience_memory','evolving_skills'):
                    if len(local[arm])!=len(group):continue
                    try:
                        books[arm],notes[arm],update=learn(out,block_index,arm,group,[p[0] for p in local[arm]],
                            [p[1] for p in local[arm]],books[arm],notes[arm]);updates.append(update)
                    except Exception as exc:
                        update={'accepted':False,'block':block_index,'arm':arm,'error_type':type(exc).__name__,'error':str(exc)[:1600]}
                        updates.append(update);save(out/'learning'/str(block_index)/arm/'FAILED.json',update)
                        # Preserve charged engine records even if parsing/learning failed.
                        for row,(e,old) in zip(group,local[arm]):
                            current=previous.result_of(e,{k:v for k,v in old.items() if k not in ('success','calls','tokens','queries','replays','best','records','unknown_reserved_tokens')})
                            old.clear();old.update(current);save(out/'tasks'/str(row['ordinal'])/arm/'RESULT.json',current)
            predictions.extend(block_rows)
            save(out/'BLOCKS'/str(block_index)/'CHECKPOINT.json',{'books':books,'notes':notes,'updates':updates,'completed':start+len(group)})
            save(out/'PREDICTIONS_PARTIAL.json',predictions);save(out/'PROGRESS_SCORES.json',aggregate(predictions))
            print('STREAM_BLOCK_DONE',start+len(group),'physical_calls',gate.calls,'tokens',gate.tokens,flush=True)
    save(out/'PREDICTIONS.json',predictions);save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'PREDICTIONS.json')})
    save(out/'RESULTS.json',{'scores':aggregate(predictions),'updates':updates,'ledger':read(out/'GLOBAL_LEDGER.json'),
        'scope':read(out/'PROTOCOL.json')['scope'],'prediction_sha256':sha(out/'PREDICTIONS.json')})
    save(out/'STATUS.json',{'stage':'complete','completed_tasks':len(predictions),'paid_queue_running':False,'ledger':read(out/'GLOBAL_LEDGER.json')})
    print('STREAM_COMPLETE',json.dumps(aggregate(predictions)['all']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--stage',choices=['prepare','clone','execute'],required=True);parser.add_argument('--source')
    args=parser.parse_args()
    try:
        if args.stage=='clone':clone(args.run,args.source)
        else:{'prepare':prepare,'execute':execute}[args.stage](args.run)
    except BaseException as exc:
        out=study(args.run);marker=out/'EXECUTE_STARTED.json'
        if args.stage=='execute' and marker.exists() and read(marker).get('pid')==os.getpid():
            save(out/'STATUS.json',{'stage':'worker_failed','paid_queue_running':False,'error_type':type(exc).__name__,'error':str(exc)[:1600]})
        raise
