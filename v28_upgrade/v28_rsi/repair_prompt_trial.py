"""Repair-specific prompt experiments over the unchanged strong task executor."""
import copy
import json
from types import SimpleNamespace

from .core import digest
from .experience_feedback import WitnessStore
from .external_prompt_policy import ExternalPromptPolicy
from .capability_agent import clean_learning_input


class RepairPromptPolicy(ExternalPromptPolicy):
    phase_targets={'task':('reader','repairer'),'meta':('updater',)}


def public(value,identities=()):
    if isinstance(value,dict):
        return {k:public(v,identities) for k,v in value.items()
            if k not in {'task_id','case_id','task_key','namespace','hidden_assertions','ground_truth'}}
    if isinstance(value,list):return [public(v,identities) for v in value]
    if isinstance(value,str):
        for identity in identities:
            if identity:value=value.replace(identity,'[host identity omitted]')
    return copy.deepcopy(value)


def feedback(records,goal,incumbent,active,*,identities=()):
    store=WitnessStore();sources=[];candidates=[]
    for index,raw in enumerate(records):
        item=public({k:v for k,v in raw.items() if k not in {'request','context'}},identities)
        if 'request' in raw:item['original_request_hash']=digest(raw['request'])
        clean_learning_input(item)
        ref=store.put(item)
        sources.append({'card_id':ref,'step':index,'agent':raw.get('stage','unknown'),
            'witness_ref':ref,'window_refs':[]})
        if raw.get('response') is not None:
            candidates.append(store.put({'actual_fallible_proposal':public(raw['response'],identities)}))
    goal=public(goal,identities);observed=public(incumbent,identities)
    item={'stage':'indexed_native_repair_process','trajectory_ref':digest(goal),
        'task_ref':store.put({'public_goal':goal}),'prediction_ref':store.put({'observed_incumbent':observed}),
        'source_index_ref':store.put({'complete_source_index':sources}),
        'candidate_index_ref':store.put({'complete_candidate_index':candidates}),
        'source_count':len(sources),'public_goal':goal,
        'current_observed_outcome':{k:observed['outcome'].get(k) for k in ('success','absolute_error')},
        'scope':'Complete indexed execution records. Ordered plans and tool receipts are never sliced. '
            'Each replay starts from the original state. Whole-plan failure is not evidence that every '
            'component failed; public effects and task success must remain separate.'}
    packet={'events':[{'record_hash':digest(item),'observed_event':item}],
        'coverage':{'input_trajectories':1,'indexed_trajectories':1,'omitted_trajectories':0},
        'active_task_rule_ids':copy.deepcopy(active),
        'archive_status_contract':'Unselected archived hypotheses are not active or verified; a prior decline '
            'is not evidence that the original procedure needs no improvement. Do not invent a defect.',
        'contract':'Use complete retrieved real outcomes to identify a falsifiable execution/learning defect. '
            'Propose how to select evidence, interpret partial effects or construct/test repairs. '
            'Never cache a case-specific successful plan, customer ID, encoded fault identity or assertion.'}
    clean_learning_input(packet)
    return packet,store


class TaskPromptProvider:
    """Prompt data applied after the complete original Reader/Repairer contract.

    Engine call/token counters see full logical cache charges. The outer Gate
    retains independent physical journals and never resends an UNKNOWN body.
    """
    def __init__(self,gate,folder,policy,active,*,token_cap):
        self.gate,self.folder,self.policy,self.active=gate,folder,policy,copy.deepcopy(active)
        self.config=SimpleNamespace(max_total_tokens=token_cap)
        self.calls=self.used_tokens=0;self.last_reuse=None;self.engine=None;self.unresolved=False
        self.executions=[]

    @property
    def blocked_unknown(self):return self.unresolved or self.gate.stop

    def transformed(self,request):
        value=copy.deepcopy(request);system=value['messages'][0]['content']
        if system.startswith('Act as the repair Reader.'):role='reader'
        elif system.startswith('Act as the Repairer.'):role='repairer'
        else:raise ValueError('Unexpected strong repair prompt slot; no silent generic overlay')
        rendered=self.policy.render(role,self.active.get(role,[]))
        if rendered['text']:
            value['messages'][0]['content']+='\n\nConditional repair experience:\n'+rendered['text']+(
                '\nThe original tool, output and budget contracts above take precedence. '
                'Evaluate applicability using actual observations. These are trial method hypotheses, '
                'not verified facts or a precomputed answer.')
        return value,{'role':role,'active_ids':rendered['included_ids'],
            'prompt_hash':digest(value['messages'][0]['content']),'request_hash':digest(value)}

    def prepare(self,request):
        from run_attribution import HTTPDiagnosisProvider,HTTPConfig
        import os
        actual,_=self.transformed(request)
        return HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),
            max_output_tokens=6000)).prepare(actual)

    def generate(self,request):
        from run_attribution import save
        actual,info=self.transformed(request);folder=self.folder/str(self.calls)
        self.calls+=1;self.last_reuse=None
        save(folder/'REQUEST.json',actual)
        self.executions.append(info)
        if self.engine is not None:self.engine.records.append({'stage':'prompt_policy_execution',**info})
        try:return self.gate.generate(folder,actual,output=6000)
        finally:
            if (folder/'api.json').exists():
                account=self.gate.accounting(folder)
                self.used_tokens+=account['logical_tokens']
                self.last_reuse=account if account.get('reused_from') else None
                ledger=json.loads((folder/'api.json').read_text(encoding='utf-8'))
                self.unresolved=any(r.get('status') in ('UNKNOWN','IN_FLIGHT') for r in ledger['receipts'])
            save(self.folder/'PROMPT_EXECUTIONS.json',self.executions)
