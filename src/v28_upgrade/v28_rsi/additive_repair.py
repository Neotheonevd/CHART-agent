"""Experience and skill extensions of the EXISTING v28 repair attachment.

The baseline is repair.RepairSession(fixed_u) after an actual original-v28
diagnosis. These classes do not substitute stream81's independent planner.
"""
import copy
from dataclasses import dataclass
from types import SimpleNamespace

from .core import digest,EXPECTED_CORE_SHA256,original
from .repair import RepairSession
from .program_agent import ProgramAgent
from .executable_repair_skills import SkillRuntime,SkillError,tool_map,public_inputs
from .query_bindings import unbound_query_fields
from .additive_memory import ExperienceLedger,SkillLedger
INITIAL_SNAPSHOT=object()


@dataclass(frozen=True)
class DiagnosisAttachment:
    checkpoint_hash:str
    decision:dict
    comparison_request_hash:str
    core_sha256:str=EXPECTED_CORE_SHA256

    @classmethod
    def from_result(cls,checkpoint,result):
        checkpoint.verify_invariants()
        if result.get('mode')!='legacy' or not result.get('original_v28_core_unmodified'):
            raise ValueError('Shared baseline diagnosis must be actual original-v28 legacy execution')
        if result.get('case_id')!=checkpoint.case_id or result.get('calls')!=1:
            raise ValueError('Diagnosis receipt must belong to this original-v28 checkpoint')
        decision=checkpoint.validate_decision(result['decision'],require_quote=False)
        records=[r for r in result['records'] if r.get('stage')=='original_v28_comparison'
                 and r.get('response')==decision and r.get('request')==checkpoint.comparison_request()]
        if len(records)!=1:raise ValueError('No unambiguous actual original-v28 comparison receipt')
        return cls(checkpoint.hash,copy.deepcopy(decision),digest(records[0]['request']))


class NoSkillModel:
    config=SimpleNamespace(max_total_tokens=0)
    blocked_unknown=False
    calls=used_tokens=unknown_reserved_tokens=0
    def generate(self,*args):raise AssertionError('Executable skills cannot allocate model calls')


class NativeBudget:
    """One original-task query/replay pool, including candidate tests."""
    def __init__(self,inner,*,queries=16,replays=16):
        self.inner=inner;self.query_cap=queries;self.replay_cap=replays;self.queries=self.replays=0
        self.events=[]
    def __getattr__(self,key):return getattr(self.inner,key)
    def execute(self,changes=INITIAL_SNAPSHOT):
        if changes is INITIAL_SNAPSHOT:return self.inner.execute()
        if self.replays>=self.replay_cap:raise RuntimeError('Original-task replay budget exhausted')
        self.replays+=1
        return self.inner.execute(changes)
    def diagnose(self,name,args,requestor='user'):
        if self.queries>=self.query_cap:raise RuntimeError('Original-task query budget exhausted')
        self.queries+=1
        try:value=self.inner.diagnose(name,args,requestor)
        except (ValueError,KeyError,TypeError) as exc:
            self.events.append({'stage':'read_only_tool_observation','query':{'name':name,'arguments':copy.deepcopy(args),'requestor':requestor},
                'observation':{'query_error':str(exc)},'scope':'query validation failure, not a successful world observation'})
            raise
        self.events.append({'stage':'read_only_tool_observation','query':{'name':name,'arguments':copy.deepcopy(args),'requestor':requestor},
            'observation':copy.deepcopy(value),'scope':'original snapshot'})
        return value
    def diagnose_after(self,changes,name,args,requestor='user'):
        if self.queries>=self.query_cap or self.replays>=self.replay_cap:raise RuntimeError('Original-task probe budget exhausted')
        self.queries+=1;self.replays+=1
        return self.inner.diagnose_after(changes,name,args,requestor)


def family(requirements):
    goal=requirements.get('reason_for_call','').casefold()
    if 'mms' in goal:return 'mms'
    if 'mobile data' in goal:return 'data'
    if 'no service' in goal:return 'service'
    return '*'


def compact_skill_feedback(skill,report):
    skipped=[]
    for step in report.get('steps',[]):
        node=skill['steps'][step['index']]
        if node['op']=='emit' and step.get('condition_result') is not True:
            skipped.append({'actor':node['actor'],'tool':node['tool'],'predicate':step.get('predicate'),
                'actual_reference_values':step.get('actual_reference_values',{}),'condition_result':step.get('condition_result')})
    return {'skill_hash':digest(skill),'status':report.get('status'),'error':report.get('error'),
        'skipped_actions_with_actual_conditions':skipped,
        'actual_evaluations':[{'proposal_id':s.get('proposal_id'),'success':s.get('goal')} for s in report.get('steps',[]) if s.get('proposal_id')]}


class AdditiveRepairSession(RepairSession):
    def __init__(self,provider,env,*,attachment,experience,skills=None,**kwargs):
        if not isinstance(attachment,DiagnosisAttachment) or attachment.core_sha256!=EXPECTED_CORE_SHA256:
            raise ValueError('A verified original-v28 diagnosis attachment is required')
        if not isinstance(experience,ExperienceLedger):raise TypeError('Experience memory is mandatory in both enhanced branches')
        super().__init__(provider,env,mode='fixed_u',diagnosis=attachment.decision,**kwargs)
        self.attachment=attachment;self.experience=experience;self.skills=skills
        self.experience_view=copy.deepcopy(experience)
        self.selected_skills=skills.selected(env.public_instructions.get('reason_for_call','')) if skills is not None else []
        self.skill_version_at_start=digest(skills.snapshot()) if skills is not None else None
        self.skill_feedback=[];self.required_checks=[];self._seen_skill_receipts=set()
        self.attachment_events=[]

    def ask(self,stage,prompt,payload,*args,**kwargs):
        notes=self.experience_view.selected(phase='repair',family=family(self.env.public_instructions))
        enabled=bool(notes or self.skill_feedback or self.required_checks)
        if enabled:
            payload=copy.deepcopy(payload)
            payload['persistent_procedural_experience']=notes
            payload['actual_skill_feedback']=copy.deepcopy(self.skill_feedback)
            payload['available_actual_readonly_observations']=copy.deepcopy(self.env.events)
            payload['protected_verification_actions']=copy.deepcopy(self.required_checks)
            payload['remaining_native_budget']={'queries':self.env.query_cap-self.env.queries,'replays':self.env.replay_cap-self.env.replays}
            prompt+='\nADDITIVE EXPERIENCE CONTRACT: Memory is fallible procedural guidance, not task evidence. '
            prompt+='Use current actual observations to distinguish different entities/settings. Preserve successful prerequisites and protected verification steps. '
            prompt+='A repeated query at the same snapshot is not new evidence; use its observed result. Never invent a task identifier or a tool result.'
            if stage=='repair_proposal' and payload.get('query_turns_remaining')==0:
                prompt+=' No query turns remain: return a complete bounded changes list or an explicit decline, not another query.'
        raw=super().ask(stage,prompt,payload,*args,**kwargs)
        if enabled and stage=='repair_proposal' and isinstance(raw.get('changes'),list):
            proposal=copy.deepcopy(raw);changes=proposal['changes']
            facts_records=copy.deepcopy(self.env.events)
            for f in self.feedback:
                for key in ('trial','old','new'):
                    if isinstance(f.get(key),dict):facts_records.append({'stage':'actual_evaluation','receipt':{'outcome':f[key]['outcome']}})
            facts=SimpleNamespace(env=self.env,initial_public_diagnostics=self.env.execute()['public_diagnostics'],records=facts_records)
            if any(unbound_query_fields(facts,a) for a in changes):raise SkillError('Unobserved identifiers in repair proposal')
            amount=sum(float(a.get('arguments',{}).get('gb_amount',0)) for a in changes if a.get('name')=='refuel_data')
            allowed=public_inputs(self.env.public_instructions)['allowed_gb']
            if amount and (amount<0 or allowed is None or amount>allowed):raise SkillError('Repair exceeds explicit spending consent')
            tools=tool_map(self.env.replay_specification())
            last_mutation=max((i for i,a in enumerate(changes) if not tools.get((a.get('requestor'),a.get('name')),{}).get('readonly',False)),default=-1)
            suffix=changes[last_mutation+1:];cursor=0;additions=[]
            for check in self.required_checks:
                found=next((i for i,a in enumerate(suffix[cursor:],cursor) if a==check),None)
                if found is None:
                    additions.append(check);suffix.append(check);cursor=len(suffix)
                else:cursor=found+1
            limit=self.env.replay_specification()['max_changes']
            if len(changes)+len(additions)>limit:raise SkillError('Plan must reserve native action slots for protected verification')
            changes.extend(copy.deepcopy(additions))
            if additions:self.attachment_events.append({'stage':'verification_restored','actual_added_actions':additions,
                'raw_proposal_hash':digest(raw),'executed_proposal_hash':digest(proposal),'extra_model_calls':0})
            return proposal
        return raw

    def run_skills(self):
        if self.skills is None or self.best['outcome']['success']:return
        selected=self.selected_skills
        if not selected:return
        remaining_q=self.env.query_cap-self.env.queries;remaining_r=self.env.replay_cap-self.env.replays
        if remaining_q<=0 or remaining_r<=0:return
        engine=ProgramAgent(NoSkillModel(),phase='repair',env=self.env,max_calls=0,max_queries=remaining_q,max_replays=remaining_r,
            diagnosis=self.diagnosis,evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True,
            initial={'changes':self.best.get('changes') or [],'outcome':self.best['outcome']})
        engine.records.extend(copy.deepcopy(self.env.events))
        specs=tool_map(self.env.replay_specification())
        for skill in selected:
            if engine.incumbent['outcome'].get('success'):break
            start=len(engine.records);report=SkillRuntime(engine).run(skill)
            summary=compact_skill_feedback(skill,report)
            if summary not in self.skill_feedback:self.skill_feedback.append(summary)
            for row in engine.records[start:]:
                if row.get('stage')!='actual_evaluation':continue
                receipt=row['receipt'];key=receipt['proposal_id']
                if key in self._seen_skill_receipts:continue
                self._seen_skill_receipts.add(key)
                changes=receipt['proposal']['changes'];outcome=receipt['outcome']
                trial={'changes':copy.deepcopy(changes),'outcome':copy.deepcopy(outcome),
                    'procedure':{'source':'executed inherited skill','skill_hash':digest(skill)},
                    'observations':[],'u_hash':self.u.hash}
                self.feedback.append({'kind':'actual_inherited_skill_trial','trial':trial})
                for action in changes:
                    key=(action['requestor'],action['name'])
                    if specs.get(key,{}).get('readonly') and action not in self.required_checks:self.required_checks.append(copy.deepcopy(action))
                if self.quality(trial)<self.quality(self.best):self.best=trial
            self.attachment_events.append({'stage':'actual_skill_execution','report':report,'model_calls':0})

    def run(self):
        self.run_skills()
        return super().run()

    def result(self):
        result=super().result()
        result.update(v28_attachment={'checkpoint_hash':self.attachment.checkpoint_hash,
            'comparison_request_hash':self.attachment.comparison_request_hash,'core_sha256':self.attachment.core_sha256},
            experience_hash=self.experience_view.snapshot()['hash'],skill_ledger_hash_at_start=self.skill_version_at_start,
            actual_skill_feedback=copy.deepcopy(self.skill_feedback),
            additive_attachment_events=copy.deepcopy(self.attachment_events),
            scope='Original-v28 diagnosis + original fixed RepairSession, with additive experience and optional verified skills; effectiveness unmeasured')
        return result
