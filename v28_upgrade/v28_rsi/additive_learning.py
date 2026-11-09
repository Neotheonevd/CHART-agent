"""Witnessed process diagnosis -> small skill patch -> matched native tests.

Learning calls use the caller's reserved provider allowance. No task labels,
new repair answers, hidden evaluator fields or arbitrary code are editable.
"""
import copy
from .core import digest,reject_gold
from .additive_memory import predicate_successor,evidence_successor,verification_projection
from .additive_repair import NoSkillModel,INITIAL_SNAPSHOT
from .program_agent import ProgramAgent
from .executable_repair_skills import SkillRuntime,SkillError,tool_map
from .skill_delta import compile_evidence_rules
from .skill_training_data import intern_text
from .additive_skill_protocol import SKILL_LANGUAGE


def training_packet(sessions):
    examples=[]
    for session in sessions:
        attempts=[]
        for f in session.feedback:
            for key in ('trial','old','new'):
                trial=f.get(key)
                if not isinstance(trial,dict):continue
                o=trial.get('outcome',{})
                attempts.append({'changes':trial.get('changes'),'observed_outcome':{k:copy.deepcopy(o[k]) for k in
                    ('success','public_diagnostics','tool_results','errors','contract_error') if k in o}})
        facts={'public_requirements':session.env.public_instructions,
            'initial_diagnostics':session.env.execute()['public_diagnostics'],
            'fallible_original_v28_diagnosis':session.diagnosis,'actual_attempts':attempts,
            'actual_skipped_conditions':getattr(session,'skill_feedback',[]),'actual_readonly_observations':session.env.events}
        reject_gold(facts)
        examples.append({'evidence_ref':'episode_'+digest(facts)[:20],'facts':copy.deepcopy(facts)})
    return examples


def request(system,payload):
    payload=copy.deepcopy(payload)
    if isinstance(payload.get('actual_training_examples'),list):
        examples=payload['actual_training_examples']
        payload['allowed_evidence_refs']=list(dict.fromkeys(e['evidence_ref'] for e in examples))
        payload['actual_training_examples']=intern_text(examples)
    return {'messages':[{'role':'system','content':system+' Return one valid JSON object without Markdown.'},
        {'role':'user','content':__import__('json').dumps(payload,ensure_ascii=False)}]}


def learn_shared_experience(provider,examples,memory):
    refs=[x['evidence_ref'] for x in examples]
    system=('Extract at most3 reusable procedural corrections from actual observations. '
        'Return {notes:[{phase:"repair",family:"mms|data|service|*",text:string,evidence_refs:[provided refs],supersedes:optional old note IDs}]}. '
        'Keep independent actors/settings distinct. Preserve verification and useful prerequisites. Do not memorize entity/phone/fault IDs, '
        'invent observations or treat a full-plan failure as proof every action failed.')
    payload={'actual_training_examples':examples,'existing_experience':memory.snapshot()}
    raw=provider.generate(request(system,payload))
    def validate(raw):
        if not isinstance(raw,dict) or set(raw)!={'notes'} or not isinstance(raw['notes'],list) or len(raw['notes'])>3:
            raise SkillError('Return exactly {notes:[0..3 note objects]}; no extra top-level keys')
        candidate=copy.deepcopy(memory)
        for note in raw['notes']:candidate.append(note,split='train',evidence_refs=refs)
        return candidate
    try:candidate=validate(raw)
    except SkillError as exc:
        raw=provider.generate(request(system+' Correct the rejected proposal; return only the required JSON.',
            {**payload,'rejected_candidate':raw,'actual_validation_error':str(exc)}))
        candidate=validate(raw)
    memory.notes=candidate.notes
    return raw


def diagnose_and_patch(provider,parent,examples,spec,*,experience=()):
    refs=[x['evidence_ref'] for x in examples]
    critique=provider.generate(request('Diagnose ONE concrete defect in the CURRENT EXECUTED repair skill from actual guard values, '
        'omitted observed actions and native tool feedback. Distinguish account, device and other objects. '
        'Return {defect:string|null,evidence_refs:[provided refs],target_step:int|null,verification_obligation:string}. '
        'A legal program, repeated success, missing gold correctness or full-plan failure alone is not a defect. '
        'Do not write a repaired answer or change tools/evaluation.',{'parent_skill':parent,'actual_training_examples':examples,
            'persistent_procedural_experience':copy.deepcopy(list(experience))}))
    if set(critique)!={'defect','evidence_refs','target_step','verification_obligation'}:raise SkillError('Invalid process diagnosis')
    if not critique['defect']:return None,{'critique':critique,'declined':True}
    if not critique['evidence_refs'] or not set(critique['evidence_refs'])<=set(refs):raise SkillError('Unwitnessed process diagnosis')
    delta=provider.generate(request('Correct the diagnosed gating defect with the smallest predicate delta. '
        'Return {parent_hash:given_hash,edits:[{step_index:int,when:predicate}],evidence_refs:[provided refs]}. '
        'Use1..3edits. Keep all actions, arguments, original rules, evidence discovery and readonly verification intact. '
        'Only mutating-action conditions may change. If missing evidence is necessary, also return add_probes:[{actor,tool,args,as,when:optional}], '
        'at most2actual exposed readonly tools; their output variables may occur in the changed predicates. No old steps/actions may be removed. '
        'Conditions use eq/ne/contains/lt/lte/gt/gte, exists, all/any/not '
        'and {ref:"actual_variable.path"}. Source-specific identifiers cannot be literals. Missing evidence remains unknown. '+SKILL_LANGUAGE,
        {'parent_hash':digest(parent),'parent_skill':parent,'actual_process_diagnosis':critique,'actual_training_examples':examples,
            'persistent_procedural_experience':copy.deepcopy(list(experience))}))
    allowed=set(refs)|set(parent['evidence_refs'])
    child=evidence_successor(parent,delta,spec,allowed) if delta.get('add_probes') else predicate_successor(parent,{k:v for k,v in delta.items() if k!='add_probes'},spec,allowed)
    return child,{'critique':critique,'delta':delta,'parent_hash':digest(parent),'child_hash':digest(child)}


def compile_new_verified_skill(raw,spec,refs,prefix):
    """Allow learned probes while requiring explicit native-tool verification."""
    value=copy.deepcopy(raw);tools=tool_map(spec)
    if not isinstance(value,dict) or set(value)!={'skills'}:raise SkillError('Expected verified skill objects')
    for s in value['skills']:
        checks=s.pop('verification',None)
        if not isinstance(checks,list) or not 1<=len(checks)<=2:raise SkillError('New skills require1..2explicit verification tools')
        for check in checks:
            if set(check)!={'actor','tool','args'} or not tools.get((check['actor'],check['tool']),{}).get('readonly'):
                raise SkillError('Verification is an exposed readonly action, not an invented success assertion')
        s['rules']=s['rules']+checks
    return compile_evidence_rules(value,spec,refs,prefix)


def explicit_empty_arguments(raw,spec):
    """Lossless spelling adapter for declared parameterless tools only."""
    value=copy.deepcopy(raw);tools=tool_map(spec);edits=[]
    if not isinstance(value,dict) or not isinstance(value.get('skills'),list):return value,edits
    for i,skill in enumerate(value['skills']):
        if not isinstance(skill,dict):continue
        for field in ('probes','rules','verification'):
            for j,node in enumerate(skill.get(field,[]) if isinstance(skill.get(field,[]),list) else []):
                if not isinstance(node,dict) or 'args' in node:continue
                entry=tools.get((node.get('actor'),node.get('tool')))
                if entry and not entry['schema'].get('properties') and not entry['schema'].get('required'):
                    node['args']={};edits.append(f'skills[{i}].{field}[{j}].args={{}}')
    return value,edits


def propose_new_evidence_skill(provider,examples,spec,prefix,*,experience=()):
    refs=[e['evidence_ref'] for e in examples]
    system='Compile ONE new reusable repair skill for the witnessed unresolved public goal. '
    system+=(''
        'Return {skills:[{name:lower_snake_case,goal_terms:[public goal substrings],evidence_refs:[provided refs],'
        'probes:[{actor,tool,args,as,when:optional}],rules:[{actor,tool,args,when:optional}],verification:[{actor,tool,args}]}]}. '
        'Use at most2readonly probes, bounded guarded action alternatives and1..2actual readonly verification tools. '
        'The fixed observed binding prefix executes first. Args are {ref:"variable.field"} or documented enum/bool/default options. '
        'input.phone/input.abroad/input.allowed_gb and initial.<diagnostic tool> are public; prefix/probe output names bind actual returns. '
        'Never copy entity IDs or consent amounts. gb_amount binds input.allowed_gb. '
        'Conditions are eq/ne/contains/lt/lte/gt/gte, exists, all/any/not, with refs and scalar literals. '
        'No plan/model calls, code, hidden labels, invented observations or predetermined successful repair. '
        'Verification must inspect the user goal, not just signal appearance. Native tools and maximum10executed actions remain protected. '+SKILL_LANGUAGE)
    payload={'actual_training_examples':examples,'public_tools':spec,'observed_binding_prefix':prefix,
             'persistent_procedural_experience':copy.deepcopy(list(experience))}
    raw=provider.generate(request(system,payload));attempts=[]
    normalized,adaptations=explicit_empty_arguments(raw,spec)
    try:result=compile_new_verified_skill(normalized,spec,refs,prefix)
    except SkillError as exc:
        # One NEW corrective request, charged to the same provider allowance.
        # This never retries an HTTP failure or interprets an invalid graph as executable.
        attempts.append({'raw':copy.deepcopy(raw),'validation_error':str(exc)})
        roots=['input','initial','last']+[n['as'] for n in prefix if 'as' in n]
        raw=provider.generate(request(system+' Correct the rejected candidate using the actual validation error. '
            'Return one complete skill in the same schema. Do not change evidence, tools, evaluation or budget.',
            {**payload,'rejected_candidate':raw,'actual_validation_error':str(exc),
             'reference_binding_contract':{'available_prefix_roots':roots,
                'probe_binding':'A probe with as="net" creates net.text, NOT probe.net. Only declared aliases exist.'}}))
        normalized,adaptations=explicit_empty_arguments(raw,spec)
        result=compile_new_verified_skill(normalized,spec,refs,prefix)
    if len(result['skills'])!=1:raise SkillError('One new skill per witnessed learning round')
    return result['skills'][0],{'raw':raw,'validation_corrections':attempts,'equivalent_format_adaptations':adaptations}


def test_new_skill(sessions,child):
    pairs=[]
    for session in sessions:
        if session.env.execute()['success'] or not session.skills.matches(child,session.env.public_instructions.get('reason_for_call','')):continue
        parent_success=bool(session.best['outcome']['success'])
        q=session.env.query_cap-session.env.queries;r=session.env.replay_cap-session.env.replays
        if r<1:continue
        env=_BranchNative(session.env,q,r)
        engine=ProgramAgent(NoSkillModel(),phase='repair',env=env,max_calls=0,max_queries=q,max_replays=r,
            evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)
        engine.records.extend(copy.deepcopy(session.env.events));report=SkillRuntime(engine).run(child)
        success=bool(engine.incumbent['outcome']['success'])
        for event in engine.records:
            if event.get('stage')!='actual_evaluation':continue
            receipt=event['receipt'];trial={'changes':receipt['proposal']['changes'],'outcome':receipt['outcome'],
                'procedure':{'source':'charged new skill validation'},'observations':[],'u_hash':session.u.hash}
            session.feedback.append({'kind':'charged_new_skill_validation','trial':copy.deepcopy(trial)})
            if session.quality(trial)<session.quality(session.best):session.best=copy.deepcopy(trial)
        pairs.append({'parent_success':parent_success,'candidate_success':success,'execution_complete':report.get('status')=='complete',
            'scope':'Previously observed task result versus new skill under SAME remaining original budget','report':report,
            'actual_queries':env.queries,'actual_replays':env.replays})
    return pairs


class _BranchNative:
    def __init__(self,shared,queries,replays):self.shared=shared;self.q=queries;self.r=replays;self.queries=self.replays=0
    def __getattr__(self,key):return getattr(self.shared,key)
    def execute(self,changes=INITIAL_SNAPSHOT):
        if changes is INITIAL_SNAPSHOT:return self.shared.execute()
        if self.replays>=self.r:raise RuntimeError('Matched branch replay allowance exhausted')
        self.replays+=1;return self.shared.execute(changes)
    def diagnose(self,*args):
        if self.queries>=self.q:raise RuntimeError('Matched branch query allowance exhausted')
        self.queries+=1;return self.shared.diagnose(*args)
    def diagnose_after(self,*args):
        if self.queries>=self.q or self.replays>=self.r:raise RuntimeError('Matched branch probe allowance exhausted')
        self.queries+=1;self.replays+=1;return self.shared.diagnose_after(*args)


def test_successor(sessions,parent,child):
    pairs=[]
    for session in sessions:
        if session.env.execute()['success']:continue
        goal=session.env.public_instructions.get('reason_for_call','')
        if not session.skills.matches(child,goal):continue
        q=(session.env.query_cap-session.env.queries)//2;r=(session.env.replay_cap-session.env.replays)//2
        if r<1:continue
        # Both branches get exactly the same prefix facts and allowances.
        observations=copy.deepcopy(session.env.events);values={}
        for label,skill in (('parent',parent),('candidate',child)):
            env=_BranchNative(session.env,q,r)
            engine=ProgramAgent(NoSkillModel(),phase='repair',env=env,max_calls=0,max_queries=q,max_replays=r,
                evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)
            engine.records.extend(copy.deepcopy(observations));report=SkillRuntime(engine).run(skill)
            values[label]={'success':bool(engine.incumbent['outcome']['success']),'report':report,
                'queries':env.queries,'replays':env.replays}
            for event in engine.records:
                if event.get('stage')!='actual_evaluation':continue
                receipt=event['receipt'];trial={'changes':receipt['proposal']['changes'],'outcome':receipt['outcome'],
                    'procedure':{'source':'charged native successor test','branch':label},'observations':[],'u_hash':session.u.hash}
                session.feedback.append({'kind':'charged_skill_validation','trial':copy.deepcopy(trial)})
                if session.quality(trial)<session.quality(session.best):session.best=copy.deepcopy(trial)
        pairs.append({'parent_success':values['parent']['success'],'candidate_success':values['candidate']['success'],
            'execution_complete':values['candidate']['report'].get('status')=='complete',
            'same_query_allowance':q,'same_replay_allowance':r,'branches':values})
    return pairs
