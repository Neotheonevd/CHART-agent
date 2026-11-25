"""Program self-repair ON TOP OF original CoREx v28.

Programs own improve and revise; revise uses the SAME improve/self-diagnosis
path to inspect its own process trace. External budgets, facts and evaluators
are immutable. Model-based diagnosis feedback remains explicitly a proxy.
"""
import ast
import copy
import hashlib
import json

from .core import V28Checkpoint,digest,immutable_source,original
from .evolution import REVIEW_SYSTEM
from .program_runtime import ImprovementProgram,ProgramError
from .program_seed import seed_program,EDIT_CONTRACT,SCOPED_EDIT_CONTRACT
from .judger_lenses import LENSES,comparison_with_lens
from .terminal_sources import add_terminal_sources
from .repair_frontier import frontier_tests
from .repair_fragments import verified_fragment_tests
from .meta_utility import goal_deficit,repair_meta_gain
from .discriminating_feedback import (CONTRAST_SYSTEM, action_contrast, clean_plan, discovery_packet,
                                      known_action_contrasts, source_contrast_payload,
                                      source_contrast_receipt, source_signal)


class ResourceLimit(RuntimeError):pass


def json_copy(value):return copy.deepcopy(value)


def bounded_proposal_feedback(value):
    """Retain the shape of an already observed proposal within a trace bound."""
    remaining=24000;nodes=0;truncated=False
    def visit(item,depth):
        nonlocal remaining,nodes,truncated
        nodes+=1
        if nodes>1024 or depth>10:
            truncated=True
            return '<feedback truncated>'
        if isinstance(item,str):
            limit=max(0,min(2000,remaining));remaining-=min(len(item),limit)
            if len(item)>limit:truncated=True
            return item[:limit]
        if isinstance(item,list):
            if len(item)>8:truncated=True
            return [visit(child,depth+1) for child in item[:8]]
        if isinstance(item,dict):
            if len(item)>16:truncated=True
            return {key:visit(child,depth+1) for key,child in list(item.items())[:16]}
        return item
    return visit(value,0),truncated


class ProgramAgent:
    def __init__(self,provider,*,phase,arm='recursive',checkpoint=None,decision=None,env=None,
                 diagnosis=None,initial=None,initial_feedback=(),history=None,max_calls=12,max_replays=24,max_rounds=5,max_queries=80,
                 revision_on_entry=False,base_trajectory=(),max_neutral_parents=1,couple_probe_responses=True,
                 assay_after_success=True,contrastive_repair=False,frontier_repair=False,host_paired_revisions=False,
                 fragment_repair=False,evidence_feedback=False,allocation_control=False,self_process_feedback=False,
                 action_source_acquisition=False,verified_process_trigger=False):
        if phase not in {'diagnosis','repair'} or arm not in {'fixed_u','fixed_meta','recursive'}:raise ValueError('Program agent mode')
        self.provider,self.phase,self.arm=provider,phase,arm
        self.checkpoint=checkpoint.clone() if checkpoint else None
        self.decision=json_copy(decision);self.env=env;self.diagnosis=json_copy(diagnosis)
        self.history=json_copy(history or [])
        self.revision_on_entry=revision_on_entry;self.base_trajectory=json_copy(list(base_trajectory))
        self.max_calls,self.max_replays,self.max_rounds=max_calls,max_replays,max_rounds
        self.calls=0;self.replays=0;self.records=[];self.trials=[];self.updates=[];self.errors=[];self.programs={}
        self.diagnostic_queries=0;self.max_queries=max_queries;self.local_query_ceiling=None
        self.max_neutral_parents=max_neutral_parents
        self.assay_after_success=assay_after_success
        self.contrastive_repair=contrastive_repair
        self.frontier_repair=frontier_repair
        self.host_paired_revisions=host_paired_revisions
        self.fragment_repair=fragment_repair
        self.evidence_feedback=evidence_feedback
        self.allocation_control=allocation_control
        self.self_process_feedback=self_process_feedback
        self.action_source_acquisition=action_source_acquisition
        self.verified_process_trigger=verified_process_trigger
        self.investigated_process_events=set()
        self.logical_tokens=0;self.couple_probe_responses=couple_probe_responses;self.paired_responses=None
        self.local_call_ceiling=None;self.local_replay_ceiling=None;self.meta_probes=[]
        self.checkpoint_callback=None
        self.program_test_depth=0
        self.seed=self.u=seed_program();self.programs[self.u.hash]=self.u.source
        self.adopted=[];self.activated=[];self.explorations=[];self.receipt_states={};self.live_cache={}
        if phase=='repair':
            original_snapshot=env.execute()
            self.initial_public_diagnostics=json_copy(original_snapshot['public_diagnostics'])
            initial=json_copy(initial) if initial else {'changes':[],'outcome':original_snapshot}
            self.initial_error=original_snapshot['absolute_error']
            self.incumbent={'proposal':{'changes':initial.get('changes') or []},'outcome':initial['outcome'],
                            'proposal_id':digest(initial.get('changes') or []),'phase':'repair'}
            for row in initial_feedback:
                trial=row.get('trial')
                if trial:
                    self.trials.append({'proposal':{'changes':trial.get('changes')},'outcome':trial['outcome'],'origin':'common_prefix'})
                    for observed in trial.get('observations',[]):
                        if isinstance(observed,dict) and 'query' in observed and 'observation' in observed:
                            self.records.append({'stage':'read_only_tool_observation','query':json_copy(observed['query']),
                                'observation':json_copy(observed['observation']),'mode':'common_prefix','program_hash':None})
        else:
            self.initial_error=1
            self.incumbent={'proposal':{'patch':None},'outcome':{'decision':self.decision,'proxy_loss':1,'point_changed':False},
                            'proposal_id':digest({'decision':self.decision}),'phase':'diagnosis'}
        self.source_verification_steps=(discovery_packet(self.checkpoint,self.decision,set())['reserved_steps']
            if self.phase=='diagnosis' and self.evidence_feedback else [])

    def begin_response_pair(self):
        if self.couple_probe_responses:self.paired_responses={'responses':{},'phase':'old','positions':{}}

    def next_response_branch(self):
        if self.paired_responses is not None:self.paired_responses.update(phase='new',positions={})

    def end_response_pair(self):self.paired_responses=None

    def model(self,request,stage,program_hash):
        if self.calls>=min(self.max_calls,self.local_call_ceiling or self.max_calls):raise ResourceLimit('Model call ceiling reached')
        before=self.provider.calls if hasattr(self.provider,'calls') else None
        self.calls+=1
        row={'stage':stage,'program_hash':program_hash,'request':json_copy(request),'call':self.calls}
        self.records.append(row)
        actual_tokens_before=getattr(self.provider,'used_tokens',0)
        pair=self.paired_responses;key=digest(request);position=0;cached=None
        if pair is not None:
            position=pair['positions'].get(key,0);pair['positions'][key]=position+1
            if pair['phase']=='new' and position<len(pair['responses'].get(key,[])):
                cached=pair['responses'][key][position]
        try:
            config=getattr(self.provider,'config',None)
            token_limit=getattr(config,'max_total_tokens',None)
            if token_limit and hasattr(self.provider,'prepare'):
                _,reservation=self.provider.prepare(request)
                if self.logical_tokens+reservation>token_limit:raise ResourceLimit('Logical token reservation ceiling reached')
            if cached is not None:
                row.update(response_reused_within_pair=True,origin_call=cached['origin_call'],
                           logical_token_charge=cached['tokens'],actual_API_calls=0)
                self.logical_tokens+=cached['tokens']
                if 'error' in cached:raise ValueError(cached['error'])
                response=json_copy(cached['response']);row['response']=json_copy(response)
                return response
            response=self.provider.generate(request);row['response']=json_copy(response)
            if getattr(self.provider,'last_reuse',None):row['response_reused_across_arms']=json_copy(self.provider.last_reuse)
            used=getattr(self.provider,'used_tokens',0)-actual_tokens_before;self.logical_tokens+=used
            if pair is not None and pair['phase']=='old':
                pair['responses'].setdefault(key,[]).append({'response':json_copy(response),'tokens':used,'origin_call':self.calls})
            return response
        except Exception as exc:
            row['error_type']=type(exc).__name__
            if before is not None and self.provider.calls>before and getattr(self.provider,'last_reuse',None):row['response_reused_across_arms']=json_copy(self.provider.last_reuse)
            if cached is None:
                used=getattr(self.provider,'used_tokens',0)-actual_tokens_before;self.logical_tokens+=used
                if isinstance(exc,ValueError) and before is not None and self.provider.calls>before and pair is not None and pair['phase']=='old':
                    pair['responses'].setdefault(key,[]).append({'error':str(exc)[:300],'tokens':used,'origin_call':self.calls})
            if not row.get('response_reused_within_pair') and before is not None and self.provider.calls==before:self.calls-=1;row['not_dispatched']=True
            raise
        finally:
            if self.checkpoint_callback:self.checkpoint_callback(self.result())

    def task_input(self):
        if self.phase=='repair':
            return {'public_requirements':self.env.public_instructions,'initial_diagnostics':json_copy(self.initial_public_diagnostics),
                    'tools':self.env.replay_specification(),'v28_diagnosis':self.diagnosis,
                    'v28_diagnosis_status':'Fallible responsibility hypothesis; never treat it as an observed tool fact.',
                    'execution_mode':'Controlled local snapshot replay. Proposals are hypotheses to test, not claims of success; no real customer state is changed.'}
        view=self.checkpoint.evolution_view()
        cards=view['event_cards']+view.get('available_original_events',[])
        return {'v28_checkpoint':view,'current_decision':self.decision,
                'available_judger_lenses':json_copy(LENSES),
                'event_evidence_ids':{c['id']:[e['id'] for e in view.get('evidence',[]) if e.get('step')==c['step']] for c in cards},
                'correctness_of_current_decision':'unknown; absence of a new patch is not an attribution failure'}

    def context(self):
        trace=[]
        for t in self.trials[-8:]:
            if self.phase=='diagnosis':
                # Do not put task-level erroneous propositions into the meta
                # event as if the improver had executed/endorsed those actions.
                outcome=t.get('outcome') or {};proposal=t.get('proposal') or {}
                trace.append({'stage':'diagnostic_improvement_attempt','submitted_patch':bool(proposal.get('patch') or proposal.get('patches')),
                    'point_changed':outcome.get('point_changed'),'citation_or_execution_error':t.get('error'),
                    'gold_correctness':'unobserved','process_failure_established':bool(t.get('error')),
                    'program_hash':t.get('program_hash')})
            else:
                trace.append({'stage':'repair_improvement_attempt','proposal':t.get('proposal'),
                    'observed_outcome':t.get('outcome'),'error':t.get('error'),'program_hash':t.get('program_hash')})
        for u in self.updates[-3:]:
            if self.phase=='diagnosis':
                trace.append({'stage':'self_modification','admitted':u.get('admitted'),
                    'old_process_error':u.get('old',{}).get('error'),'new_process_error':u.get('new',{}).get('error'),
                    'old_calls':u.get('old_cost',{}).get('model_calls'),'new_calls':u.get('new_cost',{}).get('model_calls'),
                    'gold_correctness':'unobserved'})
            else:
                trace.append({'stage':'self_modification','admitted':u.get('admitted'),'old':u.get('old'),
                              'new':u.get('new'),'rejection':u.get('rejection')})
        for error in self.errors[-4:]:trace.append({'stage':'program_contract_failure',**json_copy(error)})
        for record in self.records[-12:]:
            if record.get('stage')=='program_execution' and record.get('error'):
                trace.append({'stage':'program_execution_failure','function':record['function'],'error':record['error']})
        observations=[json_copy(r) for r in self.records if r.get('stage') in
                      {'read_only_tool_observation','post_intervention_observation'}]
        method_checkpoints=[json_copy(r) for r in self.base_trajectory+self.records if r.get('stage')=='method_checkpoint']
        if self.phase=='repair':
            # Preserve actual temporal tool/model events. A final proposal alone
            # hides exhausted query turns and lost read-only observations.
            trace=json_copy(self.base_trajectory)
            for t in self.trials:
                if not self.base_trajectory and t.get('origin')=='common_prefix':trace.append({'stage':'common_prefix_attempt','proposal':t['proposal'],'observed_outcome':t['outcome']})
            for r in self.records[-50:]:
                stage=r.get('stage','')
                if stage in {'read_only_tool_observation','post_intervention_observation'}:trace.append(json_copy(r))
                elif stage=='actual_evaluation':
                    trace.append({'stage':'execution_observation','proposal':r['receipt'].get('proposal'),
                                  'observed_outcome':r['receipt'].get('outcome')})
                elif stage.endswith(':ask') and r.get('response') is not None:
                    payload=json.loads(r['request']['messages'][1]['content']);response=r['response']
                    if 'source' in response:
                        summary={'source_chars':len(response.get('source') or ''),'change_summary':response.get('change_summary')}
                    else:summary={k:response.get(k) for k in ('queries','changes','reason','output_error') if k in response}
                    trace.append({'stage':'model_proposal','mode':stage,'query_turns_remaining':payload.get('query_turns_remaining'),
                                  'model_output_not_observation':summary})
                elif stage=='program_completed' and r.get('error'):
                    trace.append({'stage':'program_execution_failure','function':r['function'],'error':r['error']})
                elif stage=='program_contract_failure':trace.append(json_copy(r))
                elif stage=='method_checkpoint':trace.append(json_copy(r))
        signatures=[digest(t.get('proposal')) for t in self.trials]
        process_summary={'evaluated_trials':len(self.trials),'distinct_proposals':len(set(signatures)),
            'repeated_proposals':len(signatures)-len(set(signatures)),
            'cache_hits':sum(r.get('stage')=='evaluation_cache_hit' for r in self.records),
            'fresh_evaluations':sum(r.get('stage')=='actual_evaluation' for r in self.records),
            'cache_semantics':'Repeated existing interventions are cached and cost zero new environment replays. Dedup alone does not establish useful method improvement.',
            'read_only_observations':len(observations),'program_errors':json_copy(self.errors[-4:]),
            'method_checkpoints':method_checkpoints[-8:],
            'attribution_gold_observed':False,'no_change_is_not_failure':True}
        if self.phase=='diagnosis':
            terminal_windows=[]
            for record in self.records:
                if record.get('stage')=='terminal_source_read':
                    for window in record['added_source_windows']:
                        if window not in terminal_windows:terminal_windows.append(json_copy(window))
            if terminal_windows:process_summary['terminal_source_windows']=terminal_windows
            process_summary['investigated_cards']=list(dict.fromkeys(
                p.get('card_id') for t in self.trials for p in
                ([t['proposal']['patch']] if (t.get('proposal') or {}).get('patch') else (t.get('proposal') or {}).get('patches',[]))))
            current_card=(self.decision or {}).get('selected_candidate_id')
            process_summary['grounded_alternative_cards']=list(dict.fromkeys(
                p['card_id'] for t in self.trials if not t.get('error') for p in
                ([t['proposal']['patch']] if (t.get('proposal') or {}).get('patch') else (t.get('proposal') or {}).get('patches',[]))
                if isinstance(p,dict) and p.get('card_id') and p['card_id']!=current_card))
        else:
            process_summary['verified_successes']=sum(bool(t.get('outcome',{}).get('success')) for t in self.trials)
            process_summary['whole_plan_failure_does_not_refute_components']=True
            process_summary['explicit_diagnostic_queries']=self.diagnostic_queries
            process_summary['query_budget_semantics']='Counts only explicit uncached agent queries; snapshot observations and evaluator post-replay checks do not consume this separate quota.'
            queried={r['query'].get('name') for r in observations}
            process_summary['diagnostic_tools_observed']=sorted(queried)
            process_summary['unqueried_diagnostic_tools']=[
                {'requestor':t['requestor'],'name':t['name'],'description':t.get('description','')}
                for t in self.env.replay_specification().get('read_only_tools',[]) if t['name'] not in queried]
            if self.contrastive_repair:
                process_summary['post_intervention_queries']=sum(
                    r['stage']=='post_intervention_observation' for r in observations)
                process_summary['repair_feedback']=[self.repair_feedback(t) for t in self.trials[-10:]]
        if self.host_paired_revisions:
            process_summary['revision_evidence']=self.revision_evidence(method_checkpoints)
        if self.evidence_feedback:
            if self.phase=='repair':
                process_summary['discriminating_feedback']={'action_effects':known_action_contrasts([self.incumbent,*self.trials]),
                    'action_tests':[{k:r[k] for k in ('plan','index','receipt')} for r in self.records
                        if r['stage']=='action_contrast'][-8:]}
            else:
                process_summary['discriminating_feedback']={'source_tests':[dict(json_copy(r['receipt']),test=json_copy(r['test'])) for r in self.records
                    if r['stage']=='source_contrast'][-6:]}
        if self.self_process_feedback and self.phase=='repair':
            source=ast.get_source_segment(self.u.source,self.u.functions['improve'])
            events=[{'stage':'current_task_method_source','source':source,
                     'program_hash':self.u.hash,'scope':'Currently selected executable method, not a proposed diagnosis. Prior invocation records identify the method actually used.'}]
            events[0]['protected_output_rank_contract']={
                'order':'lexicographic ascending; smaller is better',
                'fields':['failure_flag: 0=verified success, 1=not successful',
                          'absolute_error: smaller aggregate goal/tool error is better',
                          'action_count: shorter plan wins only after the first two fields tie'],
                'scope':'Protected output selection semantics. Equal goal score does not refute public state effects or prevent separate archive-based probing.'}
            selected=[]
            for kind in ('observed_method_invocation','output_selection'):
                selected.extend((i,r) for i,r in list(enumerate(self.records))
                                if r.get('stage')==kind)
            # Three recent invocations and three selections, in real order.
            kept=[]
            for kind in ('observed_method_invocation','output_selection'):
                kept.extend([(i,r) for i,r in selected if r['stage']==kind][-3:])
            historical_sources={}
            for _,record in kept:
                if record.get('stage')!='observed_method_invocation':continue
                archived=self.programs.get(record.get('program_hash'))
                if archived:
                    compiled=ImprovementProgram(archived)
                    identity=compiled.function_hash('improve')
                    if identity!=self.u.function_hash('improve'):
                        historical_sources[identity]=ast.get_source_segment(archived,compiled.functions['improve'])
            events[0]['improve_function_hash']=self.u.function_hash('improve')
            events[0]['historical_method_sources']=historical_sources
            events.extend(json_copy(r) for _,r in sorted(kept,key=lambda item:item[0]))
            events.append(dict(stage='current_public_probe_inputs',**self.probe_accessibility(),
                               eligible_process_investigations=json_copy(process_summary.get('revision_evidence',{}).get('eligible_process_defects',[]))))
            process_summary['self_process_events']=events
        context={'phase':self.phase,'task_input':self.task_input(),'trials':json_copy(self.trials[-10:]),
                'incumbent':json_copy(self.incumbent),'trajectory':trace,'source':self.u.source,
                'observations':observations,'process_summary':process_summary,
                'edit_contract':EDIT_CONTRACT,'scoped_edit_contract':SCOPED_EDIT_CONTRACT,
                'allowed_edit_scope':'task_only' if self.arm=='fixed_meta' else 'task_or_meta',
                'remaining_model_calls':self.max_calls-self.calls,
                'remaining_replays':self.max_replays-self.replays,'remaining_diagnostic_queries':self.max_queries-self.diagnostic_queries,'program_instruction_limit':60000}
        if self.phase=='diagnosis' and self.evidence_feedback:
            tested={step for r in self.records if r['stage']=='source_contrast' and r.get('source_exposed') and isinstance(r['test'],dict)
                    and isinstance(r['test'].get('steps'),list) for step in r['test']['steps'] if type(step) is int}
            tested.update(r['step'] for r in self.records if r.get('stage')=='source_action_acquisition')
            context['source_discovery']=discovery_packet(self.checkpoint,self.decision,tested,
                                                       reserved_steps=self.source_verification_steps)
        if self.action_source_acquisition:
            context['scoped_edit_contract']+='\napi.acquire_action(card_id) retrieves one original action event before any draft patch, test or evaluation; it permanently removes that step from this branch verification set. It may run once per invocation. The returned discovery packet contains the acquired source. Only remaining reserved steps can verify later frozen predictions. Acquisition is not source-test success or novel child evidence.'
        return context

    def probe_accessibility(self,context=None):
        """Describe real available receipts without declaring a process cause."""
        incumbent=(context or {}).get('incumbent',self.incumbent)
        trials=(context or {}).get('trials',self.trials[-10:])
        plans={}
        for receipt in trials:
            plan=clean_plan(receipt)
            if not plan:continue
            sensors=receipt['outcome'].get('public_diagnostics',{})
            changed={name:{'initial':json_copy(value),'observed':json_copy(sensors[name])}
                     for name,value in self.initial_public_diagnostics.items()
                     if name in sensors and value!=sensors[name]}
            plans[digest(plan)]={'proposal_id':receipt.get('proposal_id'),'actions':json_copy(plan),
                'goal_deficit':goal_deficit(receipt),'sensor_changes_from_initial':changed}
        values=list(plans.values())
        return {'incumbent_proposal_id':incumbent.get('proposal_id'),
                'incumbent_plan_length':len((incumbent.get('proposal') or {}).get('changes') or []),
                'incumbent_goal_deficit':goal_deficit(incumbent),
                'clean_nonempty_trial_count':len(values),
                'clean_state_changed_trial_count':sum(bool(v['sensor_changes_from_initial']) for v in values),
                'recent_clean_trial_examples':values[-3:],
                'scope':'Available executed plans and public state differences; neither effective components nor failure causes are assumed.'}

    def revision_evidence(self,checkpoints):
        failures=[{'function':r.get('function'),'type':r.get('error_type'),'message':r['error']}
                  for r in self.records if r.get('stage')=='program_execution' and r.get('error')
                  and r.get('error_type') not in {'ResourceLimit'}][-5:]
        evidence={'completed_checkpoints':len(checkpoints),'procedure_contract_failures':failures}
        invalid=[r for r in self.records if r.get('stage')=='proposal_validation_failure']
        evidence['recent_invalid_proposals']=[json_copy(r) for r in invalid[-4:]]
        if self.verified_process_trigger:
            from .process_trigger import eligible_process_defects
            executor=self.seed if self.arm=='fixed_meta' else self.u
            events=eligible_process_defects(self.records,self.u.function_hash('improve'),executor.function_hash('revise'))
            evidence['eligible_process_defects']=[event for event in events
                if (event['kind'],tuple(event['record_indices']),event['function_hash']) not in self.investigated_process_events]
        if self.evidence_feedback:
            evidence['previous_compact_edits']=[{k:json_copy(u.get(k)) for k in
                ('edit_scope','change_summary','admitted','rejection')} for u in self.updates[-3:]]
            evidence['meta_policy_tests']=[]
            for probe in self.meta_probes[-3:]:
                test={'anchor_program':probe['anchor_program'],
                      'verified_later_method_gain':probe['new_meta_measured_gain'],'branches':{}}
                for label,branch in probe['branches'].items():
                    receipts=branch.get('all_observations') or [branch.get('descendant')]
                    deficits=[goal_deficit(r) for r in receipts]
                    deficits=[d for d in deficits if d is not None]
                    test['branches'][label]={'task_function_changed':branch.get('descendant_task_changed',False),
                        'descendant_generated':branch['descendant_generated'],
                        'execution_mode':branch['descendant_execution_mode'],
                        'best_observed_goal_deficit':min(deficits) if deficits else None,
                        'task_outcome':json_copy((branch.get('descendant') or {}).get('outcome')),
                        'revision_claim':branch.get('revision',{}).get('change_summary') or branch.get('revision',{}).get('reason')}
                evidence['meta_policy_tests'].append(test)
        if self.phase=='repair':
            frontiers=[r for r in self.records if r['stage']=='public_action_frontier']
            # Keep the historical nonempty count for existing fixed gates.
            # An empty result still establishes that coverage was attempted.
            evidence['frontier_invocations']=sum(bool(r['hypotheses']) for r in frontiers)
            evidence['frontier_attempts']=len(frontiers)
            evidence['empty_frontier_attempts']=sum(not r['hypotheses'] for r in frontiers)
            evidence['recent_frontier_attempts']=[{'limit':r.get('limit'),
                'effective_limit':r.get('effective_limit'),'hypotheses_count':len(r['hypotheses'])}
                for r in frontiers[-4:]]
            evidence['recent_repair_receipts']=[self.repair_feedback(t) for t in self.trials[-6:]]
            if self.fragment_repair:
                scheduled={p['proposal_hash']:p['witness'] for r in self.records
                           if r['stage']=='verified_fragment_frontier' for p in r['hypotheses']}
                evidence['fragment_receipts']=[]
                for r in self.records:
                    if r['stage']!='actual_evaluation':
                        continue
                    receipt=r['receipt']
                    key=digest((receipt.get('proposal') or {}).get('changes'))
                    if key in scheduled:
                        evidence['fragment_receipts'].append({'witness':scheduled[key],
                            'outcome':self.repair_feedback(receipt),'verified_success':bool(receipt['outcome'].get('success'))})
                evidence['fragment_receipts']=evidence['fragment_receipts'][-6:]
            return evidence
        reads=[r['steps'] for r in self.records if r['stage']=='original_source_read']
        evidence['recent_source_reads']=reads[-4:]
        evidence['inspected_alternative_card_ids']=list(dict.fromkeys(card_id for r in self.records
            if r['stage']=='source_frontier_visit' for card_id in r['card_ids']))
        evidence['unread_steps']=[i for i in range(len(self.history)) if not any(i in read for read in reads)][:32]
        view=self.checkpoint.view()
        evidence['missing_terminal_cards']=[card['id'] for card in view['event_cards']
            if card['source_total_chars']>1800 and not any(
                window['offset']<=card['source_total_chars']-1800 and window['offset']+len(window['content'])==card['source_total_chars']
                for window in card['source_windows'])]
        return evidence

    def invoke(self,program,function,context,stage):
        context=json_copy(context)
        if self.phase=='diagnosis' and self.evidence_feedback:
            packet=context['source_discovery']
            task_trials=[{'proposal':t.get('proposal'),'outcome':{k:t.get('outcome',{}).get(k)
                           for k in ('proxy_loss','point_changed')}} for t in context['trials']]
            context.update(task_input=packet,trials=task_trials,trajectory=[],observations=[],
                           incumbent={'outcome':{'decision':packet['current_decision']}})
        if function=='improve':context['source']=program.source
        start_calls,start_replays=self.calls,self.replays
        invocation_records_start=len(self.records)
        observed_input=self.probe_accessibility(context) if self.self_process_feedback and self.phase=='repair' and function=='improve' else None
        if observed_input is not None:self.programs.setdefault(program.hash,program.source)
        start_queries=self.diagnostic_queries
        start_tokens=getattr(self.provider,'actual_used_tokens',getattr(self.provider,'used_tokens',0))
        start_logical_tokens=self.logical_tokens
        api=InvocationAPI(self,program,stage,observations=context.get('observations',[]),context=context,function=function)
        entry={'stage':'program_execution','function':function,'program_hash':program.hash,
               'function_hash':program.function_hash(function),'context_hash':digest(context),
               'task_context_hash':digest({k:v for k,v in context.items() if k not in {'source','edit_contract'}}),'mode':stage}
        if stage!='live_improvement':entry['context']=json_copy(context)
        self.records.append(entry)
        try:
            response=program.run(function,context,api,steps=60000)
            if not isinstance(response,dict):raise ProgramError('Program must return a JSON object')
            if function=='improve':
                result=api.evaluate(response) if 'proposal_id' not in response else api.lookup(response['proposal_id'])
                if result.get('proposal_id') in api.receipts:result=api.lookup(result['proposal_id'])
            else:result=response
            if function=='improve':result['program_hash']=program.hash
            entry['result']=json_copy(result)
        except Exception as exc:
            if getattr(self.provider,'blocked_unknown',False):raise
            entry['error_type']=type(exc).__name__;entry['error']=str(exc)[:800]
            result={'error':{'type':type(exc).__name__,'message':str(exc)[:800]},
                    'proposal':None,'outcome':{'success':False,'absolute_error':self.initial_error+1,'proxy_loss':2}}
        entry['model_calls']=self.calls-start_calls;entry['replays']=self.replays-start_replays
        self.records.append({'stage':'program_completed','function':function,'program_hash':program.hash,'mode':stage,
                             'model_calls':self.calls-start_calls,'error':entry.get('error')})
        if observed_input is not None:
            recent=self.records[invocation_records_start:]
            self.records.append({'stage':'observed_method_invocation','program_hash':program.hash,
                'improve_function_hash':program.function_hash('improve'),'mode':stage,
                'input':observed_input,'action_contrasts_executed':sum(r.get('stage')=='action_contrast' for r in recent),
                'post_plan_queries_executed':sum(r.get('stage')=='post_intervention_observation' for r in recent),
                'observed_outcome':json_copy(result.get('outcome')),'error':json_copy(result.get('error')),
                'model_calls':self.calls-start_calls,'replays':self.replays-start_replays,
                'scope':'Actual invocation inputs, executed probes and returned receipt. Zero probes does not itself establish why they were skipped.'})
        return result,{'model_calls':self.calls-start_calls,'replays':self.replays-start_replays,
                       'diagnostic_queries':self.diagnostic_queries-start_queries,
                       'tokens':self.logical_tokens-start_logical_tokens,
                       'actual_tokens':getattr(self.provider,'actual_used_tokens',getattr(self.provider,'used_tokens',0))-start_tokens},api

    def public_information_gain(self,context,program_hash,records_start):
        """Novel observed public values, not task correctness or inferred facts."""
        known=set()
        def add_diagnostics(values,target):
            if isinstance(values,dict):
                for name,value in values.items():target.add(digest({'public_sensor':name,'value':value}))
        def add_observation(record,target):
            value=record.get('observation')
            if isinstance(value,dict) and 'query_error' in value:return
            if self.contrastive_repair and isinstance(value,dict) and 'text' in value:
                value=value['text']
            target.add(digest({'query':record.get('query'),'observed':value}))
        add_diagnostics(context.get('task_input',{}).get('initial_diagnostics'),known)
        for t in self.trials:add_diagnostics(t.get('outcome',{}).get('public_diagnostics'),known)
        for r in context.get('observations',[]):
            if r.get('stage') in {'read_only_tool_observation','post_intervention_observation'}:add_observation(r,known)
        for window in context.get('process_summary',{}).get('terminal_source_windows',[]):
            known.add(digest({'public_window':window}))
        observed=set()
        for r in self.records[records_start:]:
            if r.get('program_hash')!=program_hash:continue
            if r.get('stage') in {'read_only_tool_observation','post_intervention_observation'}:add_observation(r,observed)
            if r.get('stage')=='actual_evaluation':add_diagnostics(r['receipt'].get('outcome',{}).get('public_diagnostics'),observed)
            if r.get('stage')=='terminal_source_read':
                for window in r['added_source_windows']:observed.add(digest({'public_window':window}))
        return len(observed-known)

    def repair_feedback(self,trial):
        outcome=trial.get('outcome',{})
        if 'errors' not in outcome or 'absolute_error' not in outcome:
            return {'execution_unverified':True}
        tool_errors=len(outcome['errors'])
        return {'goal_deficit':outcome['absolute_error']-tool_errors,'tool_errors':tool_errors,
                'changed_public_sensors':sorted(name for name,value in outcome.get('public_diagnostics',{}).items()
                    if self.initial_public_diagnostics.get(name)!=value)}

    def source_coverage_gain(self,context,program_hash,records_start):
        if self.phase!='diagnosis' or not self.host_paired_revisions:
            return 0
        unread=set(context['process_summary']['revision_evidence']['unread_steps'])
        reached={step for r in self.records[records_start:] if r.get('stage')=='original_source_read'
                 and r.get('program_hash')==program_hash for step in r['steps']}
        return len(unread & reached)

    def differential_contrasts(self,branch,end):
        def signals(records):
            result=set()
            for r in records:
                receipt=r.get('receipt',{})
                if r['stage']=='action_contrast' and receipt.get('goal_deficit_reduction',0):
                    result.add(digest(receipt))
                if r['stage']=='source_contrast' and receipt.get('status')=='source_supported_contrast':
                    result.add(digest(source_signal(receipt)))
            return result
        return len(signals(self.records[branch:end])-signals(self.records[:branch]))

    def probe_meta_continuation(self,parent,adopted,*,meta_only=False,frozen_trigger_events=None):
        """Fixed-anchor improvement@1: same task program and public evidence.

        Both meta programs get the SAME fresh model-call allowance. Each must
        generate and execute a descendant within it. This is an evaluation,
        not a forced successful adoption or an uncounted extra conversation.
        """
        discovery_start=len(self.records)
        if self.phase=='repair' and self.incumbent['outcome'].get('success') and not self.assay_after_success:return None
        remaining=self.max_calls-self.calls
        minimum=5 if self.phase=='diagnosis' else 3
        if self.self_process_feedback and self.phase=='repair':
            remaining-=2  # keep one live Reader/Repairer continuation
            minimum=4     # self-diagnosis + edit + Reader + Repairer
        if self.action_source_acquisition and self.phase=='diagnosis':
            remaining-=4  # retain a later selector/draft/comparison/review
            minimum=6     # one editor + a full staged source procedure
        if len(self.meta_probes)>=(2 if meta_only else 1) or remaining<2*minimum:return None
        allowance=min(6,remaining//2)
        replay_allowance=min(8,(self.max_replays-self.replays)//2)
        if self.evidence_feedback and self.phase=='repair':
            replay_allowance=min(6,max(0,(self.max_replays-self.replays-6)//2))
            if replay_allowance<2:return None
        query_allowance=min(12,(self.max_queries-self.diagnostic_queries)//2)
        context=self.context();context['source']=adopted.source
        if self.verified_process_trigger and frozen_trigger_events:
            # A paid generator investigation consumes an online trigger. The
            # same real specimen may still be reused in BOTH validation arms;
            # it is not a fresh online event or a held-out checkpoint.
            context['process_summary']['revision_evidence']['eligible_process_defects']=json_copy(frozen_trigger_events)
            for event in context['process_summary'].get('self_process_events',[]):
                if event.get('stage')=='current_public_probe_inputs':
                    event['eligible_process_investigations']=json_copy(frozen_trigger_events)
                    event['trigger_scope']='Previously observed specimen reused only for the matched validation assay; not a new online fault.'
        results={}
        self.begin_response_pair()
        for label,meta in [('old',parent),('new',parent if self.allocation_control else adopted)]:
            if label=='new':self.next_response_branch()
            start=self.calls;start_tokens=getattr(self.provider,'actual_used_tokens',getattr(self.provider,'used_tokens',0));start_replays=self.replays
            start_logical_tokens=self.logical_tokens
            branch_record_start=len(self.records)
            self.local_call_ceiling=min(self.max_calls,self.calls+allowance)
            self.local_replay_ceiling=min(self.max_replays,self.replays+replay_allowance)
            self.local_query_ceiling=self.diagnostic_queries+query_allowance
            branch_context=json_copy(context);branch_context['remaining_model_calls']=allowance
            branch_context['remaining_diagnostic_queries']=query_allowance
            if self.host_paired_revisions:branch_context['revision_assay']=True
            if self.evidence_feedback:branch_context['allowed_edit_scope']='task_only'
            raw,_,_=self.invoke(meta,'revise',branch_context,'continuation_'+label+'_meta')
            task_record_start=len(self.records)
            revision_receipts=[r['receipt'] for r in self.records[branch_record_start:task_record_start]
                               if r.get('stage')=='actual_evaluation']
            revision_best=min([context['incumbent'],*revision_receipts],key=self.quality)
            descendant=None;child_hash=None;execution_mode=None;generated=False
            task_changed=False
            try:
                if raw.get('source') is not None:
                    child=ImprovementProgram(raw['source'],adopted.hash)
                    if not child.task_depends_on_input():raise ProgramError('A fixed task answer is not an improvement program')
                    if self.evidence_feedback:
                        if child.function_hash('improve')==adopted.function_hash('improve'):
                            raise ProgramError('Task-only continuation did not change the task method')
                        child=child.freeze_revision(parent if self.allocation_control else adopted)
                    self.programs[child.hash]=child.source
                    child_hash=child.hash
                    generated=any(child.function_hash(f)!=adopted.function_hash(f) for f in ('improve','revise'))
                    task_changed=child.function_hash('improve')!=adopted.function_hash('improve')
                    tested=[r for r in self.records[branch_record_start:]
                        if r.get('stage')=='program_self_test_outcome' and r.get('tested_program_hash')==child.hash]
                    if tested:
                        descendant=json_copy(tested[-1]['receipt']);execution_mode='meta_internal_self_test'
                    else:
                        descendant,_,_=self.invoke(child,'improve',branch_context,'continuation_'+label+'_descendant')
                        execution_mode='explicit_continuation'
                elif raw.get('deferred') is True or meta_only or not self.assay_after_success:
                    child_hash=adopted.hash
                    descendant,_,_=self.invoke(adopted,'improve',branch_context,'continuation_'+label+'_deferred_task')
                    execution_mode='deferred_to_current_method'
            except (ValueError,KeyError,TypeError) as exc:descendant={'error':str(exc),'outcome':{'absolute_error':self.initial_error+1,'proxy_loss':2}}
            if child_hash is None and descendant and descendant.get('error') and (meta_only or not self.assay_after_success):
                child_hash=adopted.hash
                descendant,_,_=self.invoke(adopted,'improve',branch_context,'continuation_'+label+'_deferred_task')
                execution_mode='rejected_edit_fallback'
            results[label]={'meta_hash':meta.hash,'child_hash':child_hash,'descendant':descendant,'revision':raw,
                'descendant_execution_mode':execution_mode,
                'descendant_generated':generated,
                'descendant_task_changed':task_changed,
                'model_calls':self.calls-start,'tokens':self.logical_tokens-start_logical_tokens,
                'actual_tokens':getattr(self.provider,'actual_used_tokens',getattr(self.provider,'used_tokens',0))-start_tokens,'replays':self.replays-start_replays}
            if self.evidence_feedback:
                behavior=[]
                for record in self.records[task_record_start:]:
                    stage=record.get('stage','')
                    if 'request' in record:
                        behavior.append({'request':record['request']})
                    if stage=='actual_evaluation':behavior.append({'proposal':record['receipt'].get('proposal')})
                    if stage=='read_only_tool_observation':behavior.append({'query':record['query'],'observation':record['observation']})
                if descendant:behavior.append({'returned_proposal':descendant.get('proposal')})
                results[label]['behavior_hash']=digest(behavior)
                task_receipts=[r['receipt'] for r in self.records[task_record_start:]
                               if r.get('stage')=='actual_evaluation']
                task_candidates=[r for r in [*task_receipts,descendant] if isinstance(r,dict)]
                results[label]['task_best']=min(task_candidates,key=self.quality) if task_candidates else None
                results[label]['revision_best']=json_copy(revision_best)
                results[label]['branch_best']=min([revision_best,*task_candidates],key=self.quality)
                results[label]['revision_observations']=json_copy(revision_receipts)
                results[label]['all_observations']=json_copy([*revision_receipts,*task_candidates])
            self.local_call_ceiling=None
            self.local_replay_ceiling=None
            self.local_query_ceiling=None
        self.end_response_pair()
        old,new=results['old'],results['new']
        old_q=self.quality(old['descendant']) if old['descendant'] else (2,self.initial_error+1,100000)
        new_q=self.quality(new['descendant']) if new['descendant'] else (2,self.initial_error+1,100000)
        new_positive=bool(new['descendant'] and not new['descendant'].get('error') and (
            new['descendant']['outcome'].get('success') or new['descendant']['outcome'].get('proxy_loss')==0))
        if self.evidence_feedback and self.phase=='repair' and new['descendant'] and not new['descendant'].get('error'):
            new_positive=new_positive or new['descendant']['outcome'].get('absolute_error',self.initial_error+1)<context['incumbent']['outcome']['absolute_error']
        equal_answer=self.phase=='repair' or (old['descendant'] and new['descendant'] and
            old['descendant']['outcome'].get('decision')==new['descendant']['outcome'].get('decision'))
        gain=new_positive and (new_q<old_q or (equal_answer and new_q==old_q and (new['model_calls'],new['tokens'])<(old['model_calls'],old['tokens'])))
        measured=gain and new['descendant_generated']
        if self.evidence_feedback:
            measured=measured and new['descendant_task_changed'] and new['behavior_hash']!=old['behavior_hash']
            if self.phase=='repair':
                measured=repair_meta_gain(old['branch_best'],new['task_best'],new['revision_best'],
                    context['incumbent'],task_changed=new['descendant_task_changed'],
                    behavior_changed=new['behavior_hash']!=old['behavior_hash'],
                    old_observations=old['all_observations'],revision_observations=new['revision_observations'])
            # The objective is a better subsequent method. Allocation-only
            # savings remain visible as a secondary receipt, never admission.
            allocation_gain=gain
            gain=measured
        if self.allocation_control:gain=measured=False
        probe={'anchor_program':adopted.hash,'equal_call_allowance':allowance,'branches':results,
               'new_meta_policy_gain':gain,'new_meta_measured_gain':measured,
               'scope':'Within-case paired future-method effect. Deferral can improve allocation but is not new descendant generation.'}
        if self.evidence_feedback:probe['allocation_or_task_gain_before_strict_check']=allocation_gain
        if self.allocation_control:probe['allocation_control_discarded_meta']=adopted.hash
        if self.verified_process_trigger:probe['frozen_trigger_events_reused']=json_copy(frozen_trigger_events or [])
        self.meta_probes.append(probe)
        for label in ('old','new'):
            trial=results[label]['descendant']
            if trial and not trial.get('error'):
                self.add_trial(trial,results[label]['meta_hash'],'meta_continuation_'+label);self.commit(trial)
        if gain and new.get('child_hash'):
            if adopted.hash not in self.activated:self.activated.append(adopted.hash)
            self.u=ImprovementProgram(self.programs[new['child_hash']],adopted.hash) if new['descendant_generated'] else adopted
            self.adopted.append(self.u.hash);self.activated.append(self.u.hash)
            if new_q<=self.quality(self.incumbent):
                self.incumbent=json_copy(new['descendant'])
                if self.phase=='diagnosis':
                    self.checkpoint=self.receipt_states[self.incumbent['proposal_id']].clone()
                    self.decision=json_copy(self.incumbent['outcome']['decision'])
        self.preserve_tested_results(discovery_start)
        return probe

    def quality(self,receipt):
        if receipt.get('error'):return (2,self.initial_error+1,100000)
        outcome=receipt['outcome']
        if self.phase=='repair':
            return (not outcome.get('success'),outcome.get('absolute_error',self.initial_error+1),len((receipt.get('proposal') or {}).get('changes') or []))
        return (outcome.get('proxy_loss',2),0,0)

    def commit(self,receipt):
        if receipt.get('error'):return False
        if self.phase=='diagnosis':
            if receipt['outcome'].get('proxy_loss')!=0:return False
            decision=receipt['outcome']['decision']
            if (decision['agent'],decision['step'])==(self.decision['agent'],self.decision['step']):return False
            self.incumbent=json_copy(receipt);self.checkpoint=self.receipt_states[receipt['proposal_id']].clone()
            self.decision=json_copy(decision);return True
        better=self.quality(receipt)<self.quality(self.incumbent)
        if self.self_process_feedback:
            self.records.append({'stage':'output_selection','candidate_proposal_id':receipt.get('proposal_id'),
                'old_quality':list(self.quality(self.incumbent)),'candidate_quality':list(self.quality(receipt)),
                'old_rank_named':dict(zip(('failure_flag','aggregate_error','action_count'),self.quality(self.incumbent))),
                'candidate_rank_named':dict(zip(('failure_flag','aggregate_error','action_count'),self.quality(receipt))),
                'rank_order':'lexicographic ascending; smaller is better',
                'rank_fields':['failure_flag (1=failure,0=success)','absolute_error','action_count'],
                'candidate_plan_length':len((receipt.get('proposal') or {}).get('changes') or []),
                'old_incumbent_plan_length':len((self.incumbent.get('proposal') or {}).get('changes') or []),
                'retained_candidate':better,
                'resulting_incumbent_plan_length':len(((receipt if better else self.incumbent).get('proposal') or {}).get('changes') or []),
                'scope':'Protected output ranking, distinct from possible diagnostic experiment targets.'})
        if better:
            self.incumbent=json_copy(receipt)
            return True
        return False

    def add_trial(self,receipt,program_hash,origin):
        self.trials.append(dict(json_copy(receipt),program_hash=program_hash,origin=origin))

    def preserve_tested_results(self,records_start):
        """Retain real task discoveries even if an edited program later fails.

        Call only AFTER paired probes finish, so discoveries cannot leak from
        the old branch into the new branch's prior experience.
        """
        seen={t.get('proposal_id') for t in self.trials}
        for record in list(self.records[records_start:]):
            if record.get('stage')!='actual_evaluation':continue
            receipt=record['receipt']
            if receipt.get('error') or not receipt.get('proposal_id'):continue
            if receipt['proposal_id'] not in seen:
                self.add_trial(receipt,record['program_hash'],'validated_search_discovery')
                seen.add(receipt['proposal_id'])
            self.commit(receipt)

    def edit_candidate(self,raw,parent):
        source=raw.get('source')
        if source is None:return None
        candidate=ImprovementProgram(source,parent.hash)
        if not candidate.task_depends_on_input():raise ProgramError('A fixed task answer is not an improvement program')
        task_changed=candidate.function_hash('improve')!=parent.function_hash('improve')
        meta_changed=candidate.function_hash('revise')!=parent.function_hash('revise')
        if not (task_changed or meta_changed):raise ProgramError('No functional code edit')
        if self.arm=='fixed_meta':
            if not task_changed:return None
            candidate=candidate.freeze_revision(self.seed)
        if candidate.hash==parent.hash:raise ProgramError('No-op program edit')
        self.programs[candidate.hash]=candidate.source
        return candidate

    def run(self):
        # Every arm has identical primitives and limits. The only editable
        # difference is the improvement program and, for recursive, its meta code.
        for round_index in range(self.max_rounds):
            if self.phase=='repair' and self.incumbent['outcome'].get('success'):break
            if self.calls>=self.max_calls or (self.phase=='repair' and self.replays>=self.max_replays):break
            context=self.context()
            if self.arm!='fixed_u' and self.trials and (round_index>0 or self.revision_on_entry) and self.max_calls-self.calls>=5:
                discovery_start=len(self.records)
                meta_executor=self.seed if self.arm=='fixed_meta' else self.u
                frozen_trigger_events=json_copy(context['process_summary'].get('revision_evidence',{}).get('eligible_process_defects',[])) if self.verified_process_trigger else None
                raw,edit_cost,_=self.invoke(meta_executor,'revise',context,'live_self_revision')
                if self.verified_process_trigger and edit_cost['model_calls']>0:
                    events=context['process_summary'].get('revision_evidence',{}).get('eligible_process_defects',[])
                    for event in events:self.investigated_process_events.add((event['kind'],tuple(event['record_indices']),event['function_hash']))
                    if events:self.records.append({'stage':'process_defect_investigation','events':json_copy(events),
                        'scope':'These observed events were investigated once; no cause or improvement is asserted.'})
                if self.verified_process_trigger:
                    # Generator self-tests are common-prefix discoveries, not
                    # later-child gains. Retain them before any paired assay.
                    self.preserve_tested_results(discovery_start)
                    if self.phase=='repair' and self.incumbent['outcome'].get('success'):break
                    context=self.context()
                try:candidate=None if raw.get('error') else self.edit_candidate(raw,self.u)
                except (ValueError,KeyError,TypeError) as exc:
                    self.errors.append({'stage':'self_edit_validation','error':str(exc)[:800],
                                        'rejected_source':str(raw.get('source'))[:24000]});candidate=None
                    self.records.append({'stage':'program_contract_failure','function':'revise',
                        'function_hash':meta_executor.function_hash('revise'),'program_hash':meta_executor.hash,
                        'error_type':type(exc).__name__,'error':str(exc)[:800]})
                if candidate is not None and candidate.function_hash('improve')==self.u.function_hash('improve'):
                    parent=self.u
                    probe=self.probe_meta_continuation(parent,candidate,meta_only=True,frozen_trigger_events=frozen_trigger_events)
                    branches=probe['branches'] if probe else {}
                    self.updates.append({'round':round_index,'parent_hash':parent.hash,'candidate_hash':candidate.hash,
                        'edit_scope':'meta_only','meta_changed':True,'old':(branches.get('old') or {}).get('descendant') or {},
                        'new':(branches.get('new') or {}).get('descendant') or {},'edit_cost':edit_cost,
                        'admitted':bool(probe and probe['new_meta_policy_gain']),
                        'change_summary':raw.get('change_summary'),
                        'rejection':None if probe and probe['new_meta_policy_gain'] else 'No verified later-method gain or insufficient paired budget'})
                    if self.allocation_control:self.updates[-1]['allocation_control_discarded_edit']=candidate.hash
                    candidate=None
                if candidate is not None:
                    proposed_candidate_hash=candidate.hash
                    if self.allocation_control:candidate=self.u
                    # SAME context, immutable checkpoint and private caches.
                    remaining=self.max_calls-self.calls
                    meta_reserve=16 if self.action_source_acquisition else (10 if self.phase=='diagnosis' or self.self_process_feedback else 6)
                    reserve=meta_reserve if self.arm=='recursive' and candidate.function_hash('revise')!=self.u.function_hash('revise') and not self.meta_probes and remaining>=meta_reserve+(10 if self.action_source_acquisition else 8) else 0
                    allowance=min(5 if self.action_source_acquisition else 4,(remaining-reserve)//2)
                    replay_reserve=12 if reserve and self.phase=='repair' and self.max_replays-self.replays>=14 else 0
                    replay_allowance=min(12,(self.max_replays-self.replays-replay_reserve)//2)
                    if self.evidence_feedback and self.phase=='repair':
                        # Preserve independent live search after paying for both probes.
                        available=self.max_replays-self.replays-replay_reserve
                        replay_allowance=min(6,max(0,(available-6)//2))
                    query_allowance=min(12,(self.max_queries-self.diagnostic_queries)//2)
                    context['remaining_model_calls']=allowance;context['remaining_replays']=replay_allowance
                    context['remaining_diagnostic_queries']=query_allowance
                    self.local_call_ceiling=self.calls+allowance;self.local_replay_ceiling=self.replays+replay_allowance
                    self.local_query_ceiling=self.diagnostic_queries+query_allowance
                    self.begin_response_pair()
                    old,old_cost,old_api=self.invoke(self.u,'improve',context,'old_U_probe')
                    child_start=len(self.records)
                    self.local_call_ceiling=self.calls+allowance;self.local_replay_ceiling=self.replays+replay_allowance
                    self.local_query_ceiling=self.diagnostic_queries+query_allowance
                    self.next_response_branch()
                    new,new_cost,new_api=self.invoke(candidate,'improve',context,'new_U_probe')
                    self.end_response_pair()
                    discriminating_gain=self.differential_contrasts(child_start,len(self.records)) if self.evidence_feedback else 0
                    information_gain=self.public_information_gain(context,candidate.hash,discovery_start)
                    coverage_gain=self.source_coverage_gain(context,candidate.hash,discovery_start)
                    self.local_call_ceiling=None;self.local_replay_ceiling=None
                    self.local_query_ceiling=None
                    changed=old.get('proposal')!=new.get('proposal')
                    new_error_count=new.get('outcome',{}).get('absolute_error',self.initial_error+1)
                    known_best_error=self.incumbent['outcome'].get('absolute_error',self.initial_error)
                    positive=(self.phase=='diagnosis' and new.get('outcome',{}).get('proxy_loss')==0) or (
                        self.phase=='repair' and (new.get('outcome',{}).get('success') or new_error_count<min(
                            known_best_error,old.get('outcome',{}).get('absolute_error',self.initial_error+1))))
                    equal_answer=self.phase=='repair' or new.get('outcome',{}).get('decision')==old.get('outcome',{}).get('decision')
                    certified_equal=self.phase=='diagnosis' or (new.get('outcome',{}).get('success') and old.get('outcome',{}).get('success'))
                    lower_cost=certified_equal and equal_answer and self.quality(new)==self.quality(old) and new_cost['model_calls']<old_cost['model_calls']
                    admitted=not new.get('error') and positive and (
                        (changed and self.quality(new)<self.quality(old)) or lower_cost)
                    if self.allocation_control:admitted=False
                    update={'round':round_index,'parent_hash':self.u.hash,'candidate_hash':candidate.hash,
                        'meta_changed':candidate.function_hash('revise')!=self.u.function_hash('revise'),
                        'old':old,'new':new,'old_cost':old_cost,'new_cost':new_cost,'edit_cost':edit_cost,
                        'admitted':admitted,'change_summary':raw.get('change_summary')}
                    update['edit_scope']='joint' if update['meta_changed'] else 'task_only'
                    if self.allocation_control:update['allocation_control_discarded_edit']=proposed_candidate_hash
                    update['new_public_observations']=information_gain
                    if self.evidence_feedback:update['child_only_discriminating_receipts']=discriminating_gain
                    if self.host_paired_revisions:update['new_original_steps_read']=coverage_gain
                    self.updates.append(update);self.add_trial(old,self.u.hash,'old_probe');self.add_trial(new,candidate.hash,'new_probe')
                    # Task improvement is usable even if the program edit fails
                    # its stronger old/new criterion; keep its provenance clear.
                    self.commit(old);self.commit(new)
                    self.preserve_tested_results(discovery_start)
                    if admitted:
                        parent=self.u;self.u=candidate;self.adopted.append(candidate.hash);self.activated.append(candidate.hash)
                        if update['meta_changed'] and self.arm=='recursive':self.probe_meta_continuation(parent,candidate)
                    elif len(self.explorations)<self.max_neutral_parents:
                        # Sparse success signals need stepping stones. A neutral
                        # SEARCH parent is never reported as a task improvement.
                        new_error=(new.get('error') or {}).get('type') if isinstance(new.get('error'),dict) else None
                        # A compiled but failing candidate can be a DEBUG search
                        # parent. It cannot replace a verified task result or be
                        # reported as an improvement. This permits self-repair of
                        # a new program instead of only revising the seed forever.
                        valid_execution=not new.get('error') or new_error in {'ProposalUnavailable','ProgramError','ValueError','KeyError','TypeError','IndexError'}
                        old_loss=old.get('outcome',{}).get('absolute_error',self.initial_error+1) if self.phase=='repair' else old.get('outcome',{}).get('proxy_loss',2)
                        new_loss=new.get('outcome',{}).get('absolute_error',self.initial_error+1) if self.phase=='repair' else new.get('outcome',{}).get('proxy_loss',2)
                        logic_changed=candidate.logic_hash('improve')!=self.u.logic_hash('improve') or candidate.logic_hash('revise')!=self.u.logic_hash('revise')
                        debug_parent=bool(new.get('error'))
                        informative=self.max_neutral_parents==1 or information_gain>0 or coverage_gain>0 or (debug_parent and not self.explorations)
                        if self.evidence_feedback:
                            informative=discriminating_gain>0
                            logic_changed=logic_changed or informative
                        if valid_execution and logic_changed and informative and (new_loss<=old_loss or debug_parent):
                            parent=self.u;self.u=candidate;self.activated.append(candidate.hash)
                            self.explorations.append({'parent_hash':parent.hash,'search_parent_hash':candidate.hash,
                                'verified_task_gain':False,'debug_parent':debug_parent,'new_public_observations':information_gain,
                                'reason':'Bounded informative code exploration/self-debug; verified incumbent output retained.'})
                            if self.host_paired_revisions:self.explorations[-1]['new_original_steps_read']=coverage_gain
                            if self.arm=='recursive' and update['meta_changed']:self.probe_meta_continuation(parent,candidate)
                    continue
                self.preserve_tested_results(discovery_start)
                if self.phase=='repair' and self.incumbent['outcome'].get('success'):break
                context=self.context()
            discovery_start=len(self.records)
            best_before=self.incumbent['outcome'].get('absolute_error',self.incumbent['outcome'].get('proxy_loss',2))
            trial,cost,api=self.invoke(self.u,'improve',context,'live_improvement')
            information_gained=self.public_information_gain(context,self.u.hash,discovery_start)
            self.add_trial(trial,self.u.hash,'live');self.commit(trial)
            self.preserve_tested_results(discovery_start)
            self.records.append({'stage':'method_checkpoint','program_hash':self.u.hash,
                'best_error_before':best_before,
                'best_error_after':self.incumbent['outcome'].get('absolute_error',self.incumbent['outcome'].get('proxy_loss',2)),
                'actual_success':bool(self.incumbent['outcome'].get('success')),
                'model_calls':cost['model_calls'],'replays':cost['replays'],
                'new_public_observations':information_gained})
            if self.verified_process_trigger:
                recent=self.records[discovery_start:]
                self.records[-1].update(mode='live_improvement',improve_function_hash=self.u.function_hash('improve'),
                    fresh_task_evaluations=sum(r.get('stage')=='actual_evaluation' for r in recent),
                    new_diagnostic_queries=sum(r.get('stage') in {'read_only_tool_observation','post_intervention_observation'} for r in recent),
                    budget_exhausted=(self.calls>=self.max_calls or self.replays>=self.max_replays or self.diagnostic_queries>=self.max_queries))
        return self.result()

    def result(self):
        if self.checkpoint:self.checkpoint.verify_invariants()
        seed_meta=self.seed.function_hash('revise')
        return {'phase':self.phase,'arm':self.arm,'calls':self.calls,'replays':self.replays,
            'explicit_diagnostic_queries':self.diagnostic_queries,'max_explicit_diagnostic_queries':self.max_queries,
            'max_neutral_search_parents':self.max_neutral_parents,
            'logical_model_tokens':self.logical_tokens,
            'paired_model_response_reuses':sum(bool(r.get('response_reused_within_pair')) for r in self.records),
            'cross_arm_response_reuses':sum(bool(r.get('response_reused_across_arms')) for r in self.records),
            'probe_response_control':'Identical request sequences share the exact old-branch responses; logical call/token costs are charged to both branches.' if self.couple_probe_responses else 'Independent response draws; can confound code effects with model variation.',
            'decision':self.decision,'best':self.incumbent,'u_hash':self.u.hash,'adopted':self.adopted,
            'programs':self.programs,'updates':self.updates,'trials':self.trials,'records':self.records,'errors':self.errors,'meta_continuation_probes':self.meta_probes,
            'activated_search_parents':self.activated,'neutral_explorations':self.explorations,
            'adopted_program_used_for_later_improvement':any(r.get('stage')=='program_execution' and r.get('function')=='improve' and r.get('mode')=='live_improvement' and r.get('program_hash') in self.adopted for r in self.records),
            'adopted_meta_used_for_later_self_revision':any(r.get('stage')=='program_execution' and r.get('function')=='revise' and r.get('function_hash')!=seed_meta and r.get('program_hash') in self.adopted for r in self.records),
            'activated_meta_used_for_later_self_revision':any(r.get('stage')=='program_execution' and r.get('function')=='revise' and r.get('function_hash')!=seed_meta and r.get('program_hash') in self.activated for r in self.records),
            'environment_stats':json_copy(self.env.stats) if self.env else None,
            'scope':'Self-editing improvement program attached to unchanged v28; empirical effectiveness requires paired scoring.',
            'diagnosis_feedback':'source-grounded model proxy, not gold correctness' if self.phase=='diagnosis' else None}


class InvocationAPI:
    public_methods={'ask','diagnose','diagnose_after','evaluate','frontier','fragment_frontier','source_frontier','self_diagnose','read','budget','test_program','edit_scope','test_action','test_source','acquire_action'}
    def __init__(self,agent,program,stage,observations=(),context=None,function=None):
        self.agent,self.program,self.stage=agent,program,stage
        self.cache={};self.receipts={};self.evaluations=0;self.model_calls=0
        self.diagnostic_queries=0
        self.record_start=len(agent.records)
        self.contrast_tested=False
        self.action_acquired=False;self.proposal_drafted=False
        self.observation_cache=json_copy(list(observations))
        self.context=json_copy(context) if context else None
        self.function=function
        if agent.phase=='repair':
            for t in agent.trials:
                if t.get('proposal') and t.get('outcome') and not t.get('error'):
                    self.cache[digest({'changes':t['proposal'].get('changes')})]=json_copy(t)

    def budget(self):return {'model_calls':min(self.agent.max_calls,self.agent.local_call_ceiling or self.agent.max_calls)-self.agent.calls,
                            'replays':min(self.agent.max_replays,self.agent.local_replay_ceiling if self.agent.local_replay_ceiling is not None else self.agent.max_replays)-self.agent.replays,
                            'diagnostic_queries':min(self.agent.max_queries,self.agent.local_query_ceiling if self.agent.local_query_ceiling is not None else self.agent.max_queries)-self.agent.diagnostic_queries}

    def frontier(self,limit):
        if self.agent.phase!='repair' or not self.agent.frontier_repair:
            raise ProgramError('Public action frontier unavailable')
        if type(limit) is not int or not 1<=limit<=6:
            raise ProgramError('Public action frontier accepts one to six hypotheses')
        effective_limit=min(limit,self.budget()['replays'])
        hypotheses=frontier_tests(self.context['incumbent'],self.agent.trials,
            self.agent.env.replay_specification(),effective_limit) if effective_limit>0 else []
        self.agent.records.append({'stage':'public_action_frontier','mode':self.stage,'program_hash':self.program.hash,
            'limit':limit,'effective_limit':effective_limit,
            'hypotheses':[{'new_tool':h['new_tool'],'proposal_hash':digest(h['changes'])} for h in hypotheses]})
        return json_copy(hypotheses)

    def test_action(self,plan,index):
        if self.agent.phase!='repair' or not self.agent.evidence_feedback or self.contrast_tested:
            raise ProgramError('One verified repair contrast is available per invocation')
        if not isinstance(plan,list) or type(index) is not int or not 0<=index<len(plan):
            raise ProgramError('Expected a recorded plan and action index')
        receipt=self.cache.get(digest({'changes':plan}))
        if not receipt or clean_plan(receipt)!=plan:
            return {'status':'inconclusive','scope':'Action contrast requires a complete, clean recorded replay'}
        self.contrast_tested=True
        without=self.evaluate({'changes':plan[:index]+plan[index+1:]})
        contrast=action_contrast(without,receipt,index) or {'status':'inconclusive'}
        self.agent.records.append({'stage':'action_contrast','program_hash':self.program.hash,'mode':self.stage,
            'plan':json_copy(plan),'index':index,'receipt':json_copy(contrast)})
        return contrast

    def acquire_action(self,card_id):
        """Retrieve one action before drafting, with branch-local exposure."""
        if (self.agent.phase!='diagnosis' or not self.agent.action_source_acquisition
                or self.function!='improve' or self.action_acquired or self.contrast_tested
                or self.evaluations or self.proposal_drafted or not self.context):
            raise ProgramError('One action acquisition is available only before drafting/testing/evaluation')
        packet=self.context['source_discovery']
        if (not isinstance(card_id,str) or card_id==packet['current_decision']['selected_candidate_id']
                or not any(c['id']==card_id for c in packet['event_catalog'])):
            raise ProgramError('Choose an existing alternative original action card')
        view=self.agent.checkpoint.evolution_view()
        card=next(c for c in view['event_cards']+view.get('available_original_events',[]) if c['id']==card_id)
        self.action_acquired=True
        discovery=discovery_packet(self.agent.checkpoint,self.agent.decision,{card['step']},
                                   reserved_steps=packet['reserved_steps'])
        self.context['source_discovery']=json_copy(discovery)
        self.context['task_input']=json_copy(discovery)
        self.agent.records.append({'stage':'source_action_acquisition','mode':self.stage,'program_hash':self.program.hash,
            'card_id':card_id,'step':card['step'],'source_windows':json_copy(card['source_windows']),
            'remaining_reserved_steps':json_copy(discovery['reserved_steps']),
            'source_exposed':True,'scope':'Original action source acquired before proposal. This step is now read, never a later verification source or child-specific validation reward.'})
        return {'card_id':card_id,'step':card['step'],'source_windows':json_copy(card['source_windows']),
                'discovery':json_copy(discovery),'remaining_reserved_steps':json_copy(discovery['reserved_steps'])}

    def test_source(self,test,patch):
        if self.agent.phase!='diagnosis' or not self.agent.evidence_feedback or self.contrast_tested or self.evaluations:
            raise ProgramError('One source contrast is available per invocation')
        self.contrast_tested=True
        exposed=False
        try:
            payload=source_contrast_payload(self.agent.checkpoint,test)
            reserved=self.context['source_discovery']['reserved_steps']
            if not set(test['steps']) <= set(reserved):
                raise ValueError('Test must address the original source reserved for verification')
            if (not isinstance(patch,dict) or patch.get('card_id')!=test['cards'][1]
                    or test['cards'][0]!=(self.agent.decision or {}).get('selected_candidate_id')):
                raise ValueError('Predictions must belong to the current and proposed explanations')
            hypothetical=self.agent.checkpoint.clone()
            hypothetical.append_explanation(patch,operator_hash=self.program.function_hash('improve'),parent_u_hash=self.program.hash)
            if any(self.agent.checkpoint.citation_step(c) in reserved
                   for premise in patch['premises'] for c in premise['citations']):
                raise ValueError('Challenger premise cannot claim evidence reserved for verification')
            current=self.agent.decision
            payload['hypotheses']={'A':{k:current.get(k) for k in ('agent','step','reason','selected_event')},
                'B':{k:patch[k] for k in ('action','failure_influence','responsibility_boundary','premises')}}
        except ValueError as exc:
            receipt={'status':'invalid_test','scope':str(exc)}
        else:
            raw=self.ask(CONTRAST_SYSTEM,payload)
            exposed=True
            receipt=source_contrast_receipt(self.agent.checkpoint,test,raw,self.context['source_discovery'])
        self.agent.records.append({'stage':'source_contrast','program_hash':self.program.hash,'mode':self.stage,
            'test':json_copy(test),'receipt':json_copy(receipt),'source_exposed':exposed})
        return receipt

    def fragment_frontier(self,limit):
        if self.agent.phase!='repair' or not self.agent.fragment_repair:
            raise ProgramError('Verified repair fragments unavailable')
        if type(limit) is not int or not 1<=limit<=8:
            raise ProgramError('Fragment frontier accepts one to eight hypotheses')
        replays=self.budget()['replays']
        if replays<=0:
            return []
        max_actions=self.agent.env.replay_specification()['max_changes']
        hypotheses,witnesses=verified_fragment_tests(self.agent.trials,max_actions,min(limit,replays))
        self.agent.records.append({'stage':'verified_fragment_frontier','mode':self.stage,
            'program_hash':self.program.hash,'witness_count':len(witnesses),
            'hypotheses':[{'proposal_hash':digest(h['changes']),'witness':h['witness']} for h in hypotheses]})
        return json_copy(hypotheses)

    def ask(self,system,payload):
        if not isinstance(system,str) or not isinstance(payload,dict):raise ProgramError('Model API requires string and object')
        if self.function=='improve' and self.context and self.context.get('phase') in {'repair','diagnosis'}:
            # Version tags are audit metadata, not task evidence. Do not turn
            # a meta-only edit into a different task-model sample by changing
            # its program hash in otherwise identical world observations.
            payload=json_copy(payload)
            def without_provenance(row):
                return {k:v for k,v in row.items() if k not in {'program_hash','mode','origin'}} if isinstance(row,dict) else row
            for name in ('trials','observations'):
                if isinstance(payload.get(name),list):payload[name]=[without_provenance(r) for r in payload[name]]
            if isinstance(payload.get('incumbent'),dict):payload['incumbent']=without_provenance(payload['incumbent'])
            summary=payload.get('process_summary')
            if isinstance(summary,dict) and isinstance(summary.get('method_checkpoints'),list):
                summary['method_checkpoints']=[without_provenance(r) for r in summary['method_checkpoints']]
            if isinstance(summary,dict) and isinstance(summary.get('self_process_events'),list):
                def strip_nested_provenance(value):
                    if isinstance(value,list):return [strip_nested_provenance(v) for v in value]
                    if isinstance(value,dict):return {k:strip_nested_provenance(v) for k,v in value.items()
                        if k not in {'program_hash','mode','origin'}}
                    return value
                summary['self_process_events']=strip_nested_provenance(summary['self_process_events'])
        self.model_calls+=1
        if self.model_calls>3:raise ResourceLimit('Invocation LM limit')
        system+='\nOUTPUT PROTOCOL: Return exactly one valid JSON object matching the requested schema, without Markdown. Keep all required fields.'
        try:
            response=self.agent.model({'messages':[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]},
                                      self.stage+':ask',self.program.hash)
            if self.agent.phase=='diagnosis' and self.function=='improve' and isinstance(response,dict) and any(k in response for k in ('patch','patches')):
                self.proposal_drafted=True
            return response
        except ValueError as exc:
            # A known complete but malformed model output is an observation,
            # not a transport retry. The program can explicitly change its
            # request under the same remaining budget. UNKNOWN still raises.
            observation={'output_error':type(exc).__name__,'message':str(exc)[:300],
                         'advice':'Return a compact JSON object within the response limit; no network retry was made.'}
            self.agent.records.append({'stage':'program_execution_failure','error':observation,'mode':self.stage})
            if self.agent.verified_process_trigger:
                self.agent.records.append({'stage':'program_output_contract_failure','function':self.function,
                    'function_hash':self.program.function_hash(self.function),'program_hash':self.program.hash,
                    'mode':self.stage,'error_type':type(exc).__name__,'error':str(exc)[:800],
                    'scope':'A completed model response violated its output contract; no request was retried. This is an investigation fact, not its cause.'})
            return observation

    def diagnose(self,query):
        if self.agent.phase!='repair':raise ProgramError('Environment diagnostics unavailable for static traces')
        if not isinstance(query,dict) or not isinstance(query.get('name'),str):raise ProgramError('Diagnostic query requires a named tool')
        for old in self.observation_cache:
            if old.get('stage')=='read_only_tool_observation' and old.get('query')==query:
                return json_copy(old['observation'])
        if self.diagnostic_queries>=8 or self.budget()['diagnostic_queries']<=0:raise ResourceLimit('Explicit diagnostic query ceiling')
        self.diagnostic_queries+=1;self.agent.diagnostic_queries+=1
        try:observation=self.agent.env.diagnose(query['name'],query.get('arguments',{}),query.get('requestor','user'))
        except (ValueError,KeyError,TypeError) as exc:observation={'query_error':str(exc)[:400]}
        record={'stage':'read_only_tool_observation','query':json_copy(query),'observation':json_copy(observation),
                'program_hash':self.program.hash,'mode':self.stage}
        self.agent.records.append(record);self.observation_cache.append(json_copy(record))
        return observation

    def diagnose_after(self,query,proposal_id):
        """Query a public tool after a known, fully executed intervention."""
        if self.agent.phase!='repair' or not self.agent.contrastive_repair:
            raise ProgramError('Post-intervention diagnostics unavailable')
        if not isinstance(query,dict) or not isinstance(query.get('name'),str):
            raise ProgramError('Diagnostic query requires a named tool')
        if proposal_id in self.receipts:
            receipt=self.lookup(proposal_id)
        else:
            # A new Reader invocation may investigate an earlier real replay.
            # Resolve only protected evaluator records, never a model-supplied
            # receipt or arbitrary context object. lookup() remains strict for
            # returning this invocation's evaluated result elsewhere.
            receipt=next((json_copy(r['receipt']) for r in reversed(self.agent.records)
                if r.get('stage')=='actual_evaluation'
                and r.get('receipt',{}).get('proposal_id')==proposal_id
                and r['receipt'].get('phase')=='repair'
                and not r['receipt'].get('error')),None)
            if receipt is None:raise ProgramError('Post-repair query requires a genuine recorded evaluation')
        outcome=receipt['outcome']
        actions=receipt['proposal']['changes']
        if not actions or outcome.get('contract_error') or outcome.get('errors')!=[]:
            return {'query_error':'A known completed nonempty intervention is required'}
        for old in self.observation_cache:
            if old.get('stage')=='post_intervention_observation' and old.get('query')==query and old.get('proposal_id')==proposal_id:
                return json_copy(old['observation'])
        if self.diagnostic_queries>=8 or self.budget()['diagnostic_queries']<=0:
            raise ResourceLimit('Explicit diagnostic query ceiling')
        if self.budget()['replays']<=0:
            raise ResourceLimit('Replay ceiling reached')
        self.diagnostic_queries+=1;self.agent.diagnostic_queries+=1;self.agent.replays+=1
        try:
            observation=self.agent.env.diagnose_after(actions,query['name'],query.get('arguments',{}),query.get('requestor','user'))
        except (ValueError,KeyError,TypeError) as exc:
            observation={'query_error':str(exc)[:400]}
        record={'stage':'post_intervention_observation','query':json_copy(query),'proposal_id':proposal_id,
                'intervention':json_copy(actions),
                'observation':json_copy(observation),'program_hash':self.program.hash,'mode':self.stage}
        self.agent.records.append(record);self.observation_cache.append(json_copy(record))
        return observation

    def read(self,steps):
        if not isinstance(steps,list) or len(steps)>8:raise ProgramError('Bounded source reads')
        result=[]
        for step in steps:
            if isinstance(step,str) and self.agent.checkpoint:
                view=self.agent.checkpoint.evolution_view()
                card=next((c for c in view['event_cards']+view.get('available_original_events',[]) if c['id']==step),None)
                evidence=next((e for e in view.get('evidence',[]) if e.get('id')==step),None)
                if card:step=card['step']
                elif evidence:step=evidence['step']
                elif step.isdigit():step=int(step)
            if type(step)!=int or not 0<=step<len(self.agent.history):raise ProgramError('Unknown original source event')
            if (self.agent.evidence_feedback and self.agent.phase=='diagnosis'
                    and step in self.context['source_discovery']['reserved_steps']):
                raise ProgramError('Reserved verification source must be checked through test_source')
            result.append({'step':step,**json_copy(self.agent.history[step])})
        if self.agent.host_paired_revisions and result:
            self.agent.records.append({'stage':'original_source_read','program_hash':self.program.hash,'mode':self.stage,
                'steps':[event['step'] for event in result]})
        return result

    def source_frontier(self,limit):
        """Acquire a bounded, source-ordered packet for overlooked events."""
        if self.agent.phase!='diagnosis' or not self.agent.host_paired_revisions:
            raise ProgramError('Original source frontier unavailable')
        if self.agent.evidence_feedback:
            raise ProgramError('Use the discovery packet for evidence before the reserved test')
        if type(limit) is not int or not 1<=limit<=2:
            raise ProgramError('Source frontier accepts one or two original events')
        view=self.agent.checkpoint.evolution_view()
        evidence=self.context['process_summary']['revision_evidence']
        examined=set(evidence['inspected_alternative_card_ids'])
        for r in self.agent.records[self.record_start:]:
            if r['stage']=='source_frontier_visit' and r.get('mode')==self.stage:
                examined.update(r['card_ids'])
        step=(self.agent.decision or {}).get('step',0)
        known_steps={c['step'] for c in view['event_cards']}
        candidates=[c for c in view.get('available_original_events',[]) if c['id'] not in examined]
        candidates.sort(key=lambda c:(c['step'] in known_steps,abs(c['step']-step),c['step'],c['id']))
        selected=candidates[:limit]
        if selected:
            self.agent.records.append({'stage':'source_frontier_visit','mode':self.stage,'program_hash':self.program.hash,
                'card_ids':[c['id'] for c in selected]})
            self.agent.records.append({'stage':'original_source_read','mode':self.stage,'program_hash':self.program.hash,
                'steps':[c['step'] for c in selected]})
        return [{'card':json_copy(c),'evidence_ids':[e['id'] for e in view.get('evidence',[]) if e.get('step')==c['step']]}
                for c in selected]

    def lookup(self,proposal_id):
        if proposal_id not in self.receipts:raise ProgramError('Return only a proposal evaluated in this invocation')
        return json_copy(self.receipts[proposal_id])

    def public_receipt(self,receipt):
        if (self.agent.phase!='diagnosis' or not self.agent.evidence_feedback
                or not (self.context or {}).get('source_discovery',{}).get('reserved_steps')):
            return receipt
        visible=json_copy(receipt)
        outcome=visible.get('outcome',{})
        decision=outcome.get('decision')
        if isinstance(decision,dict):
            outcome['decision']={k:decision[k] for k in ('agent','step','selected_candidate_id') if k in decision}
        outcome.pop('review',None)
        return visible

    def edit_scope(self,source):
        candidate=ImprovementProgram(source)
        anchor=ImprovementProgram(self.context['source']) if self.context and self.context.get('source') else self.program
        return {'task_changed':candidate.function_hash('improve')!=anchor.function_hash('improve'),
                'meta_changed':candidate.function_hash('revise')!=anchor.function_hash('revise')}

    def test_program(self,source):
        """The mutable meta program can empirically test its own code edits.

        Only the child's improve function runs, under the SAME global resource
        ceilings and immutable checkpoint. No label access or evaluator editing.
        """
        if self.agent.host_paired_revisions:
            raise ProgramError('Candidate execution is already scheduled under the host matched old/new test')
        if self.agent.program_test_depth>=2:raise ResourceLimit('Program self-test depth ceiling')
        candidate=ImprovementProgram(source,self.program.hash)
        if not candidate.task_depends_on_input():raise ProgramError('A fixed task answer is not a reusable improvement program')
        self.agent.programs[candidate.hash]=candidate.source
        context=json_copy(self.context) if self.context else self.agent.context()
        context['phase']=self.agent.phase;context['source']=candidate.source
        context['remaining_model_calls']=self.budget()['model_calls'];context['remaining_replays']=self.budget()['replays']
        self.agent.program_test_depth+=1
        records_start=len(self.agent.records)
        try:receipt,cost,api=self.agent.invoke(candidate,'improve',context,self.stage+':program_self_test')
        finally:self.agent.program_test_depth-=1
        if receipt.get('proposal_id'):self.receipts[receipt['proposal_id']]=json_copy(receipt)
        self.agent.records.append({'stage':'program_self_test_outcome','meta_program_hash':self.program.hash,
            'tested_program_hash':candidate.hash,'cost':cost,'receipt':json_copy(receipt)})
        outcome=receipt.get('outcome',{})
        loss=outcome.get('absolute_error',self.agent.initial_error+1) if self.agent.phase=='repair' else outcome.get('proxy_loss',2)
        return {'program_hash':candidate.hash,'receipt':receipt,'cost':cost,'quality':loss,
            'rank':list(self.agent.quality(receipt)),'verified_success':bool(outcome.get('success')),
            'information_gain':self.agent.public_information_gain(context,candidate.hash,records_start),
            'feedback_scope':'Observed task error for repair; source-based proxy loss for diagnosis, never gold correctness.'}

    def evaluate(self,proposal):
        if self.agent.phase=='diagnosis':self.proposal_drafted=True
        if not isinstance(proposal,dict):raise ProgramError('Proposal object required')
        original_proposal=json_copy(proposal) if self.agent.phase=='diagnosis' else None
        if self.agent.phase=='diagnosis' and isinstance(proposal.get('patch'),list) and 'patches' not in proposal:
            proposal=dict(proposal);proposal['patches']=proposal.pop('patch')
        if proposal.get('abstain') is True:
            return self.public_receipt({'proposal':None,'outcome':json_copy(self.agent.incumbent['outcome']),
                    'error':{'type':'ProposalUnavailable','message':proposal.get('reason','No complete proposal')}})
        required={'card_id','action','failure_influence','responsibility_boundary','premises'}
        if self.agent.phase=='diagnosis' and 'patch' not in proposal and required<=set(proposal):
            proposal={'patch':{k:json_copy(proposal[k]) for k in required},'reason':proposal.get('reason','Bare patch normalized without changing its content'),
                      'judger_lens':proposal.get('judger_lens','v28')}
        if self.agent.phase=='diagnosis' and 'patch' not in proposal and 'patches' not in proposal:raise ProgramError('Diagnosis proposal requires patch or bounded patches')
        if self.agent.phase=='repair' and not isinstance(proposal.get('changes'),list):raise ProgramError('Repair proposal requires changes list or explicit abstention')
        # Metadata never changes the semantics/cache key of an intervention.
        key={'changes':proposal.get('changes')} if self.agent.phase=='repair' else ({'patches':json_copy(proposal['patches'])} if 'patches' in proposal else {'patch':proposal.get('patch')})
        if self.agent.phase=='diagnosis':
            lens=proposal.get('judger_lens','v28')
            if not isinstance(lens,str) or lens not in LENSES:raise ProgramError('Unknown bounded Judger lens')
            if lens!='v28':key['judger_lens']=lens
        proposal_id=digest({'snapshot':self.agent.checkpoint.hash if self.agent.checkpoint else 'original_environment','proposal':key})
        if digest(key) in self.cache:
            cached=json_copy(self.cache[digest(key)]);cached['proposal_id']=proposal_id
            self.agent.records.append({'stage':'evaluation_cache_hit','program_hash':self.program.hash,
                'mode':self.stage,'proposal_id':proposal_id,'new_model_calls':0,'new_replays':0})
            self.receipts[proposal_id]=cached;return self.public_receipt(cached)
        if proposal_id in self.receipts:return self.public_receipt(json_copy(self.receipts[proposal_id]))
        self.evaluations+=1
        if self.evaluations>12:raise ResourceLimit('Invocation local evaluation ceiling')
        if self.agent.phase=='repair':
            if self.agent.replays>=min(self.agent.max_replays,self.agent.local_replay_ceiling if self.agent.local_replay_ceiling is not None else self.agent.max_replays):raise ResourceLimit('Replay ceiling reached')
            self.agent.replays+=1
            try:outcome=self.agent.env.execute(proposal.get('changes'))
            except (ValueError,KeyError,TypeError) as exc:
                outcome={'success':False,'absolute_error':self.agent.initial_error+1,'contract_error':str(exc)[:500]}
            result={'phase':'repair','proposal':key,'outcome':outcome,'proposal_id':proposal_id}
        else:result=self.evaluate_diagnosis(key,proposal_id,original_proposal=original_proposal)
        self.receipts[proposal_id]=json_copy(result)
        self.agent.records.append({'stage':'actual_evaluation','program_hash':self.program.hash,'mode':self.stage,'receipt':json_copy(result)})
        return self.public_receipt(result)

    def record_invalid_proposal(self,proposal,patch,exc):
        # The task method may return only {patch:...}, dropping the test card
        # pair from its model response. Recover that response only when its
        # patch exactly matches this failed append, within this invocation.
        raw=proposal;origin='returned_by_program';model_record=None
        for i in range(len(self.agent.records)-1,self.record_start-1,-1):
            record=self.agent.records[i]
            response=record.get('response')
            if (record.get('stage')!=self.stage+':ask' or record.get('program_hash')!=self.program.hash
                    or not isinstance(response,dict)):
                continue
            candidates=response.get('patches',[])
            if not isinstance(candidates,list):candidates=[]
            if ('patch' in response and response['patch']==patch) or response==patch or patch in candidates:
                raw=response;origin='recorded_model_response';model_record=i
                break
        retained,truncated=bounded_proposal_feedback(raw)
        evaluated,evaluated_truncated=bounded_proposal_feedback(proposal)
        failed,failed_truncated=bounded_proposal_feedback(patch)
        self.agent.records.append({'stage':'proposal_validation_failure','program_hash':self.program.hash,
            'improve_function_hash':self.program.function_hash('improve'),
            'mode':self.stage,'failure_boundary':'append_explanation','error_type':type(exc).__name__,
            'error':str(exc)[:800],'proposal':retained,'evaluated_proposal':evaluated,'failed_patch':failed,
            'proposal_origin':origin,'model_record_index':model_record,
            'proposal_truncated':truncated,'evaluated_proposal_truncated':evaluated_truncated,
            'failed_patch_truncated':failed_truncated})

    def evaluate_diagnosis(self,proposal,proposal_id,*,original_proposal=None):
        state=self.agent.checkpoint.clone()
        patches=proposal['patches'] if 'patches' in proposal else ([] if proposal['patch'] is None else [proposal['patch']])
        if not isinstance(patches,list) or len(patches)>3:raise ProgramError('At most three diagnostic hypotheses per batch')
        lens=proposal.get('judger_lens','v28')
        if not patches and lens=='v28':
            return {'phase':'diagnosis','proposal':proposal,'proposal_id':proposal_id,
                    'outcome':{'decision':self.agent.decision,'proxy_loss':1,'point_changed':False}}
        for patch in patches:
            try:state.append_explanation(patch,operator_hash=self.program.function_hash('improve'),parent_u_hash=self.program.hash)
            except (ValueError,KeyError,TypeError,ProgramError) as exc:
                self.record_invalid_proposal(original_proposal if original_proposal is not None else proposal,patch,exc)
                raise
        request=comparison_with_lens(state.comparison_request(),lens)
        validator=state
        if lens=='terminal_sources':
            request,added=add_terminal_sources(request,self.agent.history)
            if added:
                validator=V28Checkpoint(state.case_id,request)
                validator.register_history(self.agent.history)
                self.agent.records.append({'stage':'terminal_source_read','mode':self.stage,
                    'program_hash':self.program.hash,'added_source_windows':added})
        raw=self.agent.model(request,self.stage+(':original_v28_comparison' if lens=='v28' else ':judger_lens_comparison'),self.program.hash)
        decision=validator.validate_decision(raw)
        changed=(decision['agent'],decision['step'])!=(self.agent.decision['agent'],self.agent.decision['step'])
        preferred=False;review=None
        if changed:
            mapping={'A':'new','B':'old'} if int(proposal_id[:2],16)%2 else {'A':'old','B':'new'}
            variants={'old':self.agent.decision,'new':decision}
            review=self.agent.model({'messages':[{'role':'system','content':REVIEW_SYSTEM},
                {'role':'user','content':json.dumps({'original_facts':immutable_source(validator.view()),
                 'additional_original_sources':state.evolution_view().get('available_original_events',[]),
                 'outputs':{key:variants[value] for key,value in mapping.items()}},ensure_ascii=False)}]},
                self.stage+':blind_source_review',self.program.hash)
            preferred=mapping.get(review.get('preferred'))=='new' and bool(review.get('citations')) and all(validator.check_citation(c) for c in review['citations'])
        self.agent.receipt_states[proposal_id]=state
        return {'phase':'diagnosis','proposal':proposal,'proposal_id':proposal_id,
            'outcome':{'decision':decision,'proxy_loss':0 if preferred else 1,'point_changed':changed,
                       'review':review,'proxy_notice':'A preference is not benchmark correctness'}}

    def self_diagnose(self,trajectory):
        if not isinstance(trajectory,list) or not trajectory:return {'unresolved':'No observed attempt to diagnose'}
        if self.agent.verified_process_trigger and not (self.context or {}).get('process_summary',{}).get('revision_evidence',{}).get('eligible_process_defects'):
            return {'cause_status':'unresolved','observed_process_fault':False,
                    'notice':'No new current-method contract error or verified zero-information repetition warrants process attribution. A failed task alone is not a procedure fault.'}
        has_failure=any(e.get('process_failure_established') or e.get('error') or
            e.get('stage') in {'program_contract_failure','program_execution_failure'} or
            e.get('observed_outcome',{}).get('success') is False for e in trajectory)
        if not has_failure:
            return {'cause_status':'unresolved','observed_process_fault':False,
                'notice':'No objective process failure is established. Unchanged attribution or null patch is not evidence that the incumbent is wrong. Investigate only a falsifiable information gap, improve efficiency or stop; never force an alternative.'}
        cards=[]
        for i,event in enumerate(trajectory[-8:]):
            content=json.dumps(event,ensure_ascii=False)
            explanations=[{'origin':'self_process_hypothesis','action':'Investigate the concrete improvement decision recorded at this event.',
                'failure_influence':'Test its connection to the observed lack of task progress; do not infer a defect from failure alone.',
                'responsibility_boundary':'Distinguish a process error from an unsuccessful but informative test.',
                'claims':[{'conclusion':'This event is a candidate process fault, not a pre-established cause.','warrant':'The recorded proposal and actual outcome must support the diagnosis.','status':'unknown','evidence_ids':[]}]}]
            if event.get('stage')=='model_proposal':
                explanations.append({'origin':'self_feedback_interpretation_hypothesis',
                    'action':'Potentially inferred that an individual repair component is invalid solely because an end-to-end intervention failed.',
                    'failure_influence':'Premature component rejection can trap the search in repeated parameter guesses or abstention when multiple unresolved conditions interact.',
                    'responsibility_boundary':'Check the actual stated inference: reporting that a full plan failed is valid; claiming this disproves a component requires a discriminating test.',
                    'claims':[{'conclusion':'A global unsuccessful result alone does not identify which component or missing interaction caused it.',
                        'warrant':'Compare the asserted certainty in this model output with the controlled executions in the process trace. Preserve unknown where no component-isolating contrast exists.',
                        'status':'unknown','evidence_ids':[]}]})
            cards.append({'id':'H'+digest({'i':i,'event':event})[:10],'agent':'Improver','recorded_speaker':'Improver',
                'speaker_conflict':False,'step':i,'source_total_chars':len(content),'source_windows':[{'offset':0,'content':content}],
                'explanations':explanations})
        payload={'task':'Diagnose an observed failure of the IMPROVEMENT PROCESS, not an error described inside a candidate explanation about the original task. The proposed task-level error is a hypothesis, not an action performed by the improver. Identify a concrete procedural error supported by actual execution outcomes or program/citation contract failures; distinguish an informative failed test from a repeated uninformative attempt. Unchanged attribution or patch:null never proves the incumbent is wrong. Preserve uncertainty when no process cause is established. Do not infer hidden task faults.',
                 'reference_task_answer':None,'indexing':'original zero based','event_cards':cards,'evidence':[],'source_observations':[]}
        state=V28Checkpoint('self-process-'+digest(trajectory)[:12],original.make_request('self_process',payload))
        raw=self.agent.model(state.comparison_request(),self.stage+':v28_self_diagnosis',self.program.hash)
        return state.validate_decision(raw,require_quote=False)
