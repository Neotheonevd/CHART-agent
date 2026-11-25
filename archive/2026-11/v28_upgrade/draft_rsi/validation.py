"""Accumulating train-only native bank, charged to the original episode pools."""
import copy
from v28_rsi.core import digest
from v28_rsi.additive_repair import NoSkillModel
from v28_rsi.additive_learning import _BranchNative,training_packet
from v28_rsi.executable_repair_skills import SkillError,SkillRuntime
from v28_rsi.program_agent import ProgramAgent


class ValidationBank:
    def __init__(self):self.entries={};self.cache={};self.frozen=False

    def add(self,episode_id,session,reference,*,split,round_index):
        if self.frozen or split!='train':raise SkillError('Only training episodes may enter the bank')
        public=copy.deepcopy(session.env.public_instructions)
        if episode_id in self.entries:
            if self.entries[episode_id]['public']!=public:raise SkillError('Episode identity collision')
            return
        self.entries[episode_id]={'id':episode_id,'public':public,'session':session,'round':round_index,
            'initial_already_satisfied':bool(session.env.execute()['success']),
            'online_success':bool(session.best['outcome']['success']),
            'fixed_online_success':bool(reference.best['outcome']['success']) if reference else None,
            'example':training_packet([session])[0],'native_feedback':[]}

    def select(self,skill,*,limit=6,protected=()):
        from v28_rsi.additive_memory import SkillLedger
        candidates=[e for e in self.entries.values() if not e['initial_already_satisfied'] and SkillLedger.matches(skill,e['public'].get('reason_for_call',''))]
        by_id={e['id']:e for e in candidates};chosen=[]
        for key in protected:
            if key in by_id and by_id[key] not in chosen:chosen.append(by_id[key])
        # Balance old/new and solved/unsolved; do not reset to the latest block.
        groups=[[e for e in candidates if e['online_success']==success] for success in (False,True)]
        for group in groups:group.sort(key=lambda e:(e['round'],e['id']))
        turns=[groups[0],groups[1],list(reversed(groups[0])),list(reversed(groups[1]))]
        while len(chosen)<limit:
            before=len(chosen)
            for group in turns:
                value=next((e for e in group if e not in chosen),None)
                if value is not None and len(chosen)<limit:chosen.append(value)
            if len(chosen)==before:break
        return chosen

    def examples(self,family=None,limit=8):
        from v28_rsi.additive_repair import family as goal_family
        output=[];groups={}
        for e in self.entries.values():
            tag=goal_family(e['public'])
            if family is not None and tag!=family:continue
            groups.setdefault(tag,[]).append(e)
        selected=[]
        choices=[g for group in groups.values() for g in (group,list(reversed(group)))]
        while len(selected)<limit:
            before=len(selected)
            for group in choices:
                e=next((v for v in group if v not in selected),None)
                if e is not None and len(selected)<limit:selected.append(e)
            if len(selected)==before:break
        for e in selected:
            value=copy.deepcopy(e['example'])
            value['facts']['later_native_validation_feedback']=copy.deepcopy(e['native_feedback'])
            output.append(value)
        return output

    def _run(self,entry,library,q,r,observations):
        session=entry['session'];key=digest({'episode':entry['id'],'library':library,
            'initial':session.env.execute()['public_diagnostics'],'spec':session.env.replay_specification(),
            'initial_evidence_hash':digest(observations)})
        if key in self.cache:
            return dict(copy.deepcopy(self.cache[key]),reused_native_receipt=True,actual_queries=0,actual_replays=0)
        if not library:
            return {'success':bool(session.env.execute()['success']),'execution_complete':True,
                'reports':[],'actual_queries':0,'actual_replays':0,'reused_native_receipt':False}
        if r<1:return {'success':False,'execution_complete':False,'reports':[],
            'actual_queries':0,'actual_replays':0,'unavailable':'Original episode validation allowance exhausted'}
        env=_BranchNative(session.env,q,r)
        engine=ProgramAgent(NoSkillModel(),phase='repair',env=env,max_calls=0,max_queries=q,max_replays=r,
            evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)
        engine.records.extend(copy.deepcopy(observations));reports=[]
        for skill in library:
            if engine.incumbent['outcome']['success']:break
            reports.append(SkillRuntime(engine).run(skill))
        result={'success':bool(engine.incumbent['outcome']['success']),
            'execution_complete':all(x.get('status') in ('complete','not_applicable') for x in reports),
            'reports':reports,'actual_queries':env.queries,'actual_replays':env.replays,'reused_native_receipt':False}
        # Preserve real task successes, but never rewrite the sealed online score.
        for record in engine.records:
            if record.get('stage')!='actual_evaluation':continue
            receipt=record['receipt']
            session.feedback.append({'kind':'charged_draft_validation','trial':{
                'changes':copy.deepcopy(receipt['proposal']['changes']),'outcome':copy.deepcopy(receipt['outcome']),
                'procedure':{'source':'development validation, separate from online score'}}})
            if receipt['outcome']['success']:
                session.validation_success=copy.deepcopy(receipt)
        if result['execution_complete']:self.cache[key]=copy.deepcopy(result)
        return result

    def compare(self,child,incumbent,*,protected=(),limit=6):
        if self.frozen:raise SkillError('Frozen bank cannot be used for candidate selection or promotion')
        pairs=[]
        for entry in self.select(child,limit=limit,protected=protected):
            session=entry['session'];pool=session.env
            q=max(0,(pool.query_cap-pool.queries)//2);r=max(0,(pool.replay_cap-pool.replays)//2)
            observations=copy.deepcopy(pool.events)
            old=incumbent.selected(entry['public'].get('reason_for_call',''))
            parent=self._run(entry,old,q,r,observations)
            candidate=self._run(entry,[child],q,r,observations)
            pair={'episode_id':entry['id'],'parent_success':parent['success'],'candidate_success':candidate['success'],
                'execution_complete':parent['execution_complete'] and candidate['execution_complete'],
                'same_query_allowance':q,'same_replay_allowance':r,'parent':parent,'candidate':candidate,
                'fixed_online_success':entry['fixed_online_success'],
                'scope':'Matched closed-skill capability test; not a full-pipeline superiority claim'}
            entry['native_feedback'].append(copy.deepcopy(pair));pairs.append(pair)
        return pairs

    def snapshot(self):
        return {'frozen':self.frozen,'episodes':[{'id':e['id'],'public':e['public'],'round':e['round'],
            'online_success':e['online_success'],'fixed_online_success':e['fixed_online_success'],
            'evidence_ref':e['example']['evidence_ref'],'native_feedback':copy.deepcopy(e['native_feedback']),
            'remaining_queries':e['session'].env.query_cap-e['session'].env.queries,
            'remaining_replays':e['session'].env.replay_cap-e['session'].env.replays} for e in self.entries.values()]}

    def freeze(self):self.frozen=True;return self.snapshot()
