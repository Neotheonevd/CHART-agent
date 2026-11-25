"""Append-only experience and guarded skill deltas around original v28.

New runner only. Historical stream81 code/results are unchanged. A hypothesis
or a successful recompilation is archived; only an actual new recovery admits
an executable successor. Experience is shared by both enhanced variants.
"""
import copy
import re
from .core import digest,reject_gold
from .evolution import V28EvolutionSession
from .executable_repair_skills import SkillError,tool_map,validate_library
from .skill_delta import apply_predicate_delta,strict_utility_admission


class ExperienceLedger:
    def __init__(self,notes=()):
        self.notes=[];self.frozen=False
        for n in notes:self.append(n,split='train')

    def append(self,note,*,split,evidence_refs=None):
        if self.frozen or split!='train':raise SkillError('Experience updates require an unfrozen training stream')
        reject_gold(note)
        required={'phase','family','text','evidence_refs'}
        if not isinstance(note,dict) or set(note)-required-{'supersedes'} or not required<=set(note):raise SkillError('Invalid experience note')
        if note['phase'] not in ('diagnosis','repair') or not isinstance(note['family'],str) or len(note['family'])>60:
            raise SkillError('Explicit experience scope required')
        if not isinstance(note['text'],str) or not 1<=len(note['text'])<=1400:raise SkillError('Bounded procedural experience required')
        if re.search(r'\b[CLAB]\d{3,}\b|\b\d{3}-\d{3}-\d{4}\b|\[PERSONA:',note['text']):
            raise SkillError('Procedural memory cannot memorize task entities or fault identifiers')
        refs=note['evidence_refs']
        if not isinstance(refs,list) or not refs or any(not isinstance(x,str) for x in refs):raise SkillError('Actual evidence references required')
        if evidence_refs is not None and not set(refs)<=set(evidence_refs):raise SkillError('Unregistered experience evidence')
        supersedes=note.get('supersedes',[])
        if not isinstance(supersedes,list) or not set(supersedes)<={n['id'] for n in self.notes}:raise SkillError('Unknown corrected note')
        value=copy.deepcopy(note);value['id']=digest(note)
        if any(n['id']==value['id'] for n in self.notes):return value['id']
        self.notes.append(value);return value['id']

    def selected(self,*,phase,family,limit=4):
        scoped=[n for n in self.notes if n['phase']==phase and n['family'] in (family,'*')]
        corrected={key for n in scoped for key in n.get('supersedes',[])}
        selected=[];seen=set()
        for note in reversed(scoped):
            key=' '.join(note['text'].casefold().split())
            if note['id'] in corrected or key in seen:continue
            seen.add(key);selected.append(note)
            if len(selected)==limit:break
        return copy.deepcopy(selected)

    def freeze(self):self.frozen=True;return self.snapshot()
    def snapshot(self):return {'notes':copy.deepcopy(self.notes),'frozen':self.frozen,'hash':digest(self.notes)}


def verification_projection(skill,spec):
    tools=tool_map(spec)
    return [copy.deepcopy(n) for n in skill['steps'] if n['op']=='emit' and tools[(n['actor'],n['tool'])]['readonly']]


def preserve_verification(parent,child,spec):
    """A method cannot improve by deleting/guarding away its old observations."""
    required=verification_projection(parent,spec);actual=verification_projection(child,spec)
    def covered(nodes):
        cursor=0
        for node in nodes:
            if cursor<len(required) and node==required[cursor]:cursor+=1
        return cursor==len(required)
    if not covered(actual):raise SkillError('Existing verification actions/conditions must survive unchanged')
    prefix=[]
    for node in child['steps']:
        if node['op']=='emit':prefix.append(node)
        if node['op'] in ('evaluate','plan'):
            last_mutation=max((i for i,n in enumerate(prefix) if not tool_map(spec)[(n['actor'],n['tool'])]['readonly']),default=-1)
            if not covered(prefix[last_mutation+1:]):
                raise SkillError('Protected verification must execute after repairs and before native evaluation')


def predicate_successor(parent,delta,spec,refs):
    protected={i for i,n in enumerate(parent['steps']) if n in verification_projection(parent,spec)}
    if any(e.get('step_index') in protected for e in delta.get('edits',[])):
        raise SkillError('Verification steps are protected from predicate edits')
    child=apply_predicate_delta(parent,delta,spec,refs)
    preserve_verification(parent,child,spec);return child


def evidence_successor(parent,delta,spec,refs):
    """Add grounded readonly evidence and edit gates without rewriting actions."""
    if set(delta)!={'parent_hash','add_probes','edits','evidence_refs'} or delta['parent_hash']!=digest(parent):
        raise SkillError('Exact current parent and bounded evidence delta required')
    probes=delta['add_probes'];edits=delta['edits'];evidence=delta['evidence_refs']
    if not isinstance(probes,list) or not 1<=len(probes)<=2 or not isinstance(edits,list) or len(edits)>3:
        raise SkillError('At most2readonly probes and3predicate edits')
    if not isinstance(evidence,list) or not evidence or not set(evidence)<=set(refs):raise SkillError('Unregistered evidence delta')
    child=copy.deepcopy(parent);tools=tool_map(spec);indices=set()
    for edit in edits:
        if set(edit)!={'step_index','when'}:raise SkillError('Only predicates may change')
        index=edit['step_index']
        if type(index) is not int or not 0<=index<len(parent['steps']) or index in indices:raise SkillError('Invalid parent index')
        node=parent['steps'][index]
        if node['op']!='emit' or tools[(node['actor'],node['tool'])]['readonly']:raise SkillError('Existing observations and verification are protected')
        child['steps'][index]['when']=copy.deepcopy(edit['when']);indices.add(index)
    additions=[]
    for p in probes:
        if not isinstance(p,dict) or set(p)-{'actor','tool','args','as','when'} or not {'actor','tool','args','as'}<=set(p):
            raise SkillError('Invalid readonly probe')
        additions.append({'op':'query',**copy.deepcopy(p),'scope':'initial'})
    insert=next((i for i,n in enumerate(child['steps']) if n['op'] not in ('query','resolve')),len(child['steps']))
    child['steps'][insert:insert]=additions
    child['name']=parent['name'][:39]+'_'+digest(delta)[:8]
    child['evidence_refs']=list(dict.fromkeys(parent['evidence_refs']+evidence))
    child=validate_library({'skills':[child]},spec,refs)['skills'][0]
    preserve_verification(parent,child,spec);return child


class SkillLedger:
    def __init__(self,anchors=()):
        self.anchors=copy.deepcopy(list(anchors));self.active=[];self.archive=[];self.frozen=False

    @staticmethod
    def matches(skill,goal):return not skill['goal_terms'] or any(t.casefold() in goal.casefold() for t in skill['goal_terms'])

    def selected(self,goal):
        anchors=[s for s in self.anchors if self.matches(s,goal)]
        anchor_ids={digest(s) for s in anchors}
        novel=[r['skill'] for r in reversed(self.active) if self.matches(r['skill'],goal) and digest(r['skill']) not in anchor_ids]
        return copy.deepcopy(novel[:1]+anchors[:1] if anchors else novel[:2])

    def record(self,child,pairs,*,split,spec,refs,parent=None):
        if self.frozen or split!='train':raise SkillError('Skill promotion requires unfrozen training feedback')
        validated=validate_library({'skills':[child]},spec,refs)['skills'][0]
        if any(n['op']=='plan' for n in validated['steps']):raise SkillError('Learned skill must be closed, with no hidden model allowance')
        if parent is not None:preserve_verification(parent,validated,spec)
        else:
            if not verification_projection(validated,spec):raise SkillError('A new skill needs explicit readonly verification before activation')
            preserve_verification(validated,validated,spec)
        decision=strict_utility_admission(pairs)
        known=self.anchors+[r['skill'] for r in self.active]
        behavior=lambda s:digest({k:v for k,v in s.items() if k not in ('name','evidence_refs')})
        if any(behavior(s)==behavior(validated) for s in known):
            decision.update(active=False,reason='No new executable method')
        record={'skill':copy.deepcopy(validated),'parent':digest(parent) if parent else None,
            'pairs':copy.deepcopy(pairs),'decision':decision}
        self.archive.append(record)
        if decision['active']:self.active.append(record)
        return copy.deepcopy(decision)

    def freeze(self):self.frozen=True;return self.snapshot()
    def snapshot(self):return copy.deepcopy({'anchors':self.anchors,'active':self.active,'archive':self.archive,'frozen':self.frozen})


class MemoryV28Session(V28EvolutionSession):
    """Add experience to explanation work; original comparison stays byte-exact."""
    def __init__(self,*args,memory=(),**kwargs):
        self.experience=copy.deepcopy(list(memory));reject_gold(self.experience)
        super().__init__(*args,**kwargs)

    def ask(self,stage,system,payload,**kwargs):
        if self.experience:
            payload=copy.deepcopy(payload)
            payload['persistent_procedural_experience']=copy.deepcopy(self.experience)
            payload['experience_contract']='Fallible procedural guidance, not source evidence. Every new claim still needs current immutable v28 citations.'
        return super().ask(stage,system,payload,**kwargs)
