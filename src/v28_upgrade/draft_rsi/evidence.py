"""Validate data bindings before a new skill can reach native execution."""
import copy
from v28_rsi.core import reject_gold
from v28_rsi.executable_repair_skills import SkillError,validate_library,tool_map,_refs
from v28_rsi.additive_memory import preserve_verification,verification_projection

INPUT_KEYS={'phone','allowed_gb','abroad','goal_text'}


def initial_keys(examples):
    keys=[set(e['facts']['initial_diagnostics']) for e in examples]
    return set.intersection(*keys) if keys else set()


def validate_evidence(skill,spec,refs,keys):
    reject_gold(skill)
    child=validate_library({'skills':[skill]},spec,refs)['skills'][0]
    if any(n['op']=='plan' for n in child['steps']):raise SkillError('Closed native skills cannot call a planner')
    if child['steps'][-1]['op']!='evaluate' or sum(n['op']=='evaluate' for n in child['steps'])!=1:
        raise SkillError('Closed skill must end in exactly one native evaluation')
    if not verification_projection(child,spec):raise SkillError('Explicit native verification is required')
    preserve_verification(child,child,spec)
    evaluated=False
    for i,node in enumerate(child['steps']):
        if node['op'] in ('query','resolve') and 'as' not in node:raise SkillError(f'Step{i}: evidence query must declare its output alias')
        if node['op']=='query' and node.get('scope','initial')!='initial':raise SkillError('Closed one-evaluation skill queries the initial snapshot; later task feedback belongs to the outer repair loop')
        for ref in _refs(node):
            parts=ref.split('.')
            if parts[0]=='initial' and (len(parts)!=2 or parts[1] not in keys):
                raise SkillError(f'Step{i}: unbound initial diagnostic {ref}; available={sorted(keys)}. Query the actual readonly tool and bind its declared alias before use.')
            if parts[0]=='input' and (len(parts)!=2 or parts[1] not in INPUT_KEYS):
                raise SkillError(f'Step{i}: unknown public input {ref}')
            if parts[0]=='last' and not evaluated:raise SkillError(f'Step{i}: last has no preceding evaluation receipt')
        if node['op']=='evaluate':evaluated=True
    return child


def apply_delta(parent,delta,spec,refs,keys):
    """Inherit all old steps; bounded additions and witnessed mutation corrections."""
    from v28_rsi.core import digest
    expected={'parent_hash','edits','add_probes','add_actions','evidence_refs'}
    if not isinstance(delta,dict) or set(delta)!=expected or delta['parent_hash']!=digest(parent):
        raise SkillError('Delta must name the exact current draft parent and complete bounded patch fields')
    if not delta['evidence_refs'] or not set(delta['evidence_refs'])<=set(refs):raise SkillError('Patch needs registered current process evidence')
    if not isinstance(delta['edits'],list) or len(delta['edits'])>3:raise SkillError('At most3mutation corrections')
    if not isinstance(delta['add_probes'],list) or len(delta['add_probes'])>2:raise SkillError('At most2new readonly probes')
    if not isinstance(delta['add_actions'],list) or len(delta['add_actions'])>2:raise SkillError('At most2new repair actions')
    if not any(delta[k] for k in ('edits','add_probes','add_actions')):raise SkillError('No executable delta')
    tools=tool_map(spec);child=copy.deepcopy(parent);seen=set()
    for edit in delta['edits']:
        if not isinstance(edit,dict) or set(edit)-{'step_index','when','args'} or 'step_index' not in edit or len(edit)<2:
            raise SkillError('Only existing mutation conditions/arguments may be corrected')
        i=edit['step_index']
        if type(i) is not int or not 0<=i<len(parent['steps']) or i in seen:raise SkillError('Unique parent step index required')
        n=parent['steps'][i]
        if n['op']!='emit' or tools[(n['actor'],n['tool'])]['readonly']:raise SkillError('Existing evidence and verification cannot be weakened')
        for k in ('when','args'):
            if k in edit:child['steps'][i][k]=copy.deepcopy(edit[k])
        seen.add(i)
    probes=[]
    for n in delta['add_probes']:
        if n.get('op')!='query' or not tools.get((n.get('actor'),n.get('tool')),{}).get('readonly'):
            raise SkillError('Added evidence must use an exposed readonly query')
        probes.append(copy.deepcopy(n))
    insert=next((i for i,n in enumerate(child['steps']) if n['op'] not in ('query','resolve')),len(child['steps']))
    child['steps'][insert:insert]=probes
    # New actions go before the protected terminal verification suffix.
    end=next((i for i,n in enumerate(child['steps']) if n['op']=='evaluate'),len(child['steps']))
    while end and child['steps'][end-1]['op']=='emit' and tools[(child['steps'][end-1]['actor'],child['steps'][end-1]['tool'])]['readonly']:
        end-=1
    actions=[]
    for n in delta['add_actions']:
        if n.get('op')!='emit' or (n.get('actor'),n.get('tool')) not in tools or tools[(n['actor'],n['tool'])]['readonly']:
            raise SkillError('Added repair must be an exposed mutating action')
        actions.append(copy.deepcopy(n))
    child['steps'][end:end]=actions
    child['name']=parent['name'][:35]+'_'+digest(delta)[:10]
    child['evidence_refs']=list(dict.fromkeys(parent['evidence_refs']+delta['evidence_refs']))
    child=validate_evidence(child,spec,set(refs)|set(parent['evidence_refs']),keys)
    preserve_verification(parent,child,spec)
    if child['steps']==parent['steps']:raise SkillError('No executable change')
    return child
