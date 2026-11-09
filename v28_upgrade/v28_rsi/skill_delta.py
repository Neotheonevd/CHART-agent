"""Next-round compiler: learn evidence probes and repair conditional defects.

This module was NOT used in skill_stream_81. It keeps native action/query/replay
limits intact, permits guarded alternatives, and promotes only new recoveries.
"""
import copy
from .core import digest
from .executable_repair_skills import SkillError,validate_library


def compile_evidence_rules(raw,spec,refs,prefix):
    if not isinstance(raw,dict) or set(raw)!={'skills'} or not isinstance(raw['skills'],list):
        raise SkillError('Expected skills')
    skills=[]
    for s in raw['skills']:
        if set(s)-{'name','goal_terms','evidence_refs','probes','rules'} or not {'name','goal_terms','evidence_refs','rules'}<=set(s):
            raise SkillError('Unexpected skill fields')
        probes=s.get('probes',[]);rules=s['rules']
        if not isinstance(probes,list) or len(probes)>2:raise SkillError('At most2read-only probes')
        if not isinstance(rules,list) or not 1<=len(rules)<=24:raise SkillError('Bounded guarded alternatives required')
        steps=copy.deepcopy(prefix)
        for q in probes:
            if not isinstance(q,dict) or set(q)-{'actor','tool','args','as','when'} or not {'actor','tool','args','as'}<=set(q):
                raise SkillError('Probe is a named readonly query, not an action or arbitrary program')
            steps.append({'op':'query',**copy.deepcopy(q),'scope':'initial'})
        for r in rules:
            if not isinstance(r,dict) or set(r)-{'actor','tool','args','when'} or not {'actor','tool','args'}<=set(r):
                raise SkillError('Invalid guarded action')
            steps.append({'op':'emit',**copy.deepcopy(r)})
        steps.append({'op':'evaluate'})
        if len(steps)>28:raise SkillError('Total graph ceiling remains28steps')
        skills.append({k:copy.deepcopy(s[k]) for k in ('name','goal_terms','evidence_refs')}|{'steps':steps})
    return validate_library({'skills':skills},spec,refs)


def apply_predicate_delta(parent,delta,spec,refs):
    """Edit only witnessed gating logic; keep the original method separately."""
    if not isinstance(delta,dict) or set(delta)!={'parent_hash','edits','evidence_refs'}:
        raise SkillError('Expected parent_hash, edits and evidence_refs')
    if delta['parent_hash']!=digest(parent):raise SkillError('Stale or wrong parent')
    edits=delta['edits']
    if not isinstance(edits,list) or not 1<=len(edits)<=3:raise SkillError('One to3bounded predicate edits')
    if not isinstance(delta['evidence_refs'],list) or not delta['evidence_refs'] or not set(delta['evidence_refs'])<=set(refs):
        raise SkillError('Delta must cite supplied actual evidence')
    child=copy.deepcopy(parent);seen=set()
    for edit in edits:
        if not isinstance(edit,dict) or set(edit)!={'step_index','when'}:raise SkillError('Predicate delta cannot rewrite actions or parameters')
        index=edit['step_index']
        if type(index) is not int or not 0<=index<len(parent['steps']) or index in seen:raise SkillError('Valid unique parent step required')
        if parent['steps'][index]['op']!='emit':raise SkillError('Only action gating is editable in this delta')
        child['steps'][index]['when']=copy.deepcopy(edit['when']);seen.add(index)
    if child['steps']==parent['steps']:raise SkillError('No executable change')
    child['name']=parent['name'][:39]+'_'+digest(delta)[:8]
    child['evidence_refs']=list(dict.fromkeys(parent['evidence_refs']+delta['evidence_refs']))
    return validate_library({'skills':[child]},spec,refs)['skills'][0]


def strict_utility_admission(pairs):
    """Successful compilation without a new recovery stays archive-only."""
    wins=sum(bool(p['candidate_success']) for p in pairs)
    new=sum(bool(p['candidate_success']) and not bool(p['parent_success']) for p in pairs)
    losses=sum(bool(p['parent_success']) and not bool(p['candidate_success']) for p in pairs)
    clean=bool(pairs) and all(p['execution_complete'] for p in pairs)
    return {'active':clean and wins>=2 and new>=1 and losses==0,
        'native_successes':wins,'new_recoveries':new,'regressions':losses,
        'archive_only':clean and wins>=2 and new==0 and losses==0}
