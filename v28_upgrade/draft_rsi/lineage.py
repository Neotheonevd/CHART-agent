"""Draft search heads and deployable skill incumbents are different objects."""
import copy
from v28_rsi.core import digest,reject_gold
from v28_rsi.executable_repair_skills import SkillError
from v28_rsi.additive_memory import SkillLedger
from v28_rsi.skill_delta import strict_utility_admission


class DraftLedger:
    def __init__(self,anchors=()):
        self.anchors=copy.deepcopy(list(anchors));self.nodes=[];self.heads={};self.active=[];self.attempts=[];self.frozen=False

    def parent(self,family):
        key=self.heads.get(family)
        return copy.deepcopy(next((n for n in reversed(self.nodes) if n['id']==key),None))

    def decline(self,family,reason,round_index):
        if self.frozen:raise SkillError('No frozen draft updates')
        if not isinstance(reason,str) or not 1<=len(reason)<=1200:raise SkillError('Bounded witnessed decline required')
        reject_gold(reason)
        self.attempts.append({'family':family,'round':round_index,'declined':reason,'parent_id':self.heads.get(family)})

    def import_rejected(self,archive,*,source,initial_keys,spec):
        """Historical independent drafts remain independent roots, not fake children."""
        from .evidence import validate_evidence
        from v28_rsi.additive_repair import family as goal_family
        if self.nodes or self.active or self.frozen:raise SkillError('Import roots only into a fresh ledger')
        ranked={}
        for i,record in enumerate(archive):
            skill=copy.deepcopy(record['skill']);family=goal_family({'reason_for_call':' '.join(skill['goal_terms'])})
            error=None;compiled=None
            try:compiled=validate_evidence(skill,spec,skill['evidence_refs'],initial_keys)
            except SkillError as exc:error=str(exc)
            node={'family':family,'parent_id':None,'generation':0,'origin':{'source':source,'archive_index':i},
                'proposal':{'mode':'imported_rejected_root','raw':copy.deepcopy(skill)},'skill':compiled,
                'repair_base_skill':copy.deepcopy(skill),'feedback':copy.deepcopy(record['pairs']),
                'error':error,'round':-1}
            node['id']=digest(node);self.nodes.append(node)
            d=record['decision'];rank=(d['new_recoveries'],d['native_successes'],-d['regressions'],i)
            if family not in ranked or rank>ranked[family][0]:ranked[family]=(rank,node['id'])
        self.heads={family:value[1] for family,value in ranked.items()}

    @classmethod
    def restore(cls,state):
        obj=cls(state['anchors']);obj.nodes=copy.deepcopy(state['nodes']);obj.heads=copy.deepcopy(state['heads'])
        obj.active=copy.deepcopy(state['active']);obj.frozen=bool(state['frozen'])
        obj.attempts=copy.deepcopy(state.get('attempts',[]))
        known={n['id'] for n in obj.nodes}
        if any(n['parent_id'] is not None and n['parent_id'] not in known for n in obj.nodes):raise SkillError('Broken inherited parent chain')
        if not set(obj.heads.values())<=known:raise SkillError('Unknown draft head')
        if any(r['node_id'] not in known for r in obj.active):raise SkillError('Unknown deployed successor')
        return obj

    def record(self,*,family,proposal,skill,feedback,parent_id,split,round_index,error=None):
        if self.frozen or split!='train':raise SkillError('Draft updates require unfrozen training feedback')
        reject_gold(proposal);reject_gold(feedback)
        parent=self.parent(family)
        if (parent['id'] if parent else None)!=parent_id:raise SkillError('Successor must inherit the latest draft, including rejected parents')
        node={'family':family,'parent_id':parent_id,'generation':parent['generation']+1 if parent else 0,
            'proposal':copy.deepcopy(proposal),'skill':copy.deepcopy(skill),'feedback':copy.deepcopy(feedback),
            'error':str(error) if error else None,'round':round_index}
        node['id']=digest(node);self.nodes.append(node);self.heads[family]=node['id']
        return copy.deepcopy(node)

    def add_validation(self,node_id,pairs,round_index):
        if self.frozen:raise SkillError('Frozen drafts cannot receive validation or promotion')
        node=next(n for n in self.nodes if n['id']==node_id)
        if node['skill'] is None:raise SkillError('Invalid draft cannot be tested as a skill')
        if any('episode_id' not in p for p in pairs) or len({p['episode_id'] for p in pairs})!=len(pairs):
            raise SkillError('Admission requires distinct, explicitly identified development episodes')
        decision=strict_utility_admission(pairs)
        known=self.anchors+[r['skill'] for r in self.active]
        behavior=lambda s:digest({k:v for k,v in s.items() if k not in ('name','evidence_refs')})
        if any(behavior(s)==behavior(node['skill']) for s in known):decision.update(active=False,reason='No new executable method')
        node.setdefault('validations',[]).append({'round':round_index,'pairs':copy.deepcopy(pairs),'decision':decision})
        # Keep native failures and unknown conditions in the next editor context.
        node['feedback']=copy.deepcopy(pairs)
        if decision['active'] and not any(r['node_id']==node_id for r in self.active):
            self.active.append({'node_id':node_id,'skill':copy.deepcopy(node['skill']),'decision':copy.deepcopy(decision)})
        return copy.deepcopy(decision)

    def selected(self,goal):
        matches=lambda s:SkillLedger.matches(s,goal)
        novel=[r['skill'] for r in reversed(self.active) if matches(r['skill'])]
        anchors=[s for s in self.anchors if matches(s)]
        return copy.deepcopy(novel[:1]+anchors[:1] if anchors else novel[:2])

    def snapshot(self):
        return copy.deepcopy({'anchors':self.anchors,'nodes':self.nodes,'heads':self.heads,'active':self.active,'attempts':self.attempts,'frozen':self.frozen})

    def freeze(self):self.frozen=True;return self.snapshot()
