"""Successors consume rejected parent code and actual native failures."""
import copy
from difflib import SequenceMatcher
from v28_rsi.core import digest
from v28_rsi.additive_learning import request
from v28_rsi.additive_memory import ExperienceLedger
from v28_rsi.additive_skill_protocol import SKILL_LANGUAGE
from v28_rsi.executable_repair_skills import SkillError,tool_map
from .evidence import validate_evidence,initial_keys,apply_delta


class DiverseMemory(ExperienceLedger):
    def selected(self,*,phase,family,limit=4):
        candidates=super().selected(phase=phase,family=family,limit=max(len(self.notes),limit))
        result=[]
        for n in candidates:
            text=' '.join(n['text'].casefold().split())
            if any(SequenceMatcher(None,text,' '.join(x['text'].casefold().split())).ratio()>=.9 for x in result):continue
            result.append(n)
            if len(result)==limit:break
        return copy.deepcopy(result)


def update_memory(provider,examples,memory):
    if memory.frozen:raise SkillError('No test-time experience updates')
    refs=[e['evidence_ref'] for e in examples]
    aliases={'n'+str(i):n for i,n in enumerate(memory.notes)}
    payload={'actual_training_examples':examples,'existing_notes':[
        {'alias':key,**{k:v for k,v in n.items() if k not in ('id','supersedes')}} for key,n in aliases.items()],
        'allowed_correction_aliases':list(aliases)}
    system=('Summarize at most3 evidenced procedural lessons. Return {notes:[{phase:"repair",family:string,text:string,evidence_refs:[provided refs],supersedes_aliases:[provided aliases]}]}. '
        'Use only supplied short aliases for scoped corrections; never invent or compute hash IDs. Keep useful rules and distinguish independent objects. No entity literals or hidden labels.')
    attempts=[]
    for turn in range(2):
        raw=provider.generate(request(system,payload));attempts.append(copy.deepcopy(raw))
        try:
            if not isinstance(raw,dict) or set(raw)!={'notes'} or not isinstance(raw['notes'],list) or len(raw['notes'])>3:raise SkillError('Expected notes array of at most3')
            candidate=copy.deepcopy(memory)
            for n in raw['notes']:
                if not isinstance(n,dict) or set(n)-{'phase','family','text','evidence_refs','supersedes_aliases'}:
                    raise SkillError('Use supersedes_aliases only, not raw note IDs or extra fields')
                value=copy.deepcopy(n);chosen=value.pop('supersedes_aliases',[])
                if not isinstance(chosen,list) or not set(chosen)<=set(aliases):raise SkillError('Correction alias not in allowed_correction_aliases')
                if any(aliases[k]['family']!=value.get('family') or aliases[k]['phase']!=value.get('phase') for k in chosen):
                    raise SkillError('A correction cannot overwrite a different phase or goal family')
                value['supersedes']=[aliases[k]['id'] for k in chosen]
                candidate.append(value,split='train',evidence_refs=refs)
            memory.notes=candidate.notes;return {'attempts':attempts,'memory_hash':memory.snapshot()['hash']}
        except SkillError as exc:
            if turn:raise
            payload.update(rejected_candidate=raw,actual_validation_error=str(exc))


def valid_ancestor(ledger,node):
    while node:
        if node['skill'] is not None:return node
        if node.get('repair_base_skill'):
            value=copy.deepcopy(node);value['skill']=value['repair_base_skill'];return value
        node=next((n for n in ledger.nodes if n['id']==node['parent_id']),None)
    return None


def learn_draft(provider,ledger,bank,*,family,spec,prefix,experience,round_index,witnesses=()):
    if ledger.frozen or bank.frozen:raise SkillError('No test-time draft generation or promotion')
    parent=ledger.parent(family);base=valid_ancestor(ledger,parent)
    examples=bank.examples(family);keys=initial_keys(examples)
    if not examples:raise SkillError('No observed training process for this family')
    examples=[*examples,*copy.deepcopy(list(witnesses))]
    refs=[e['evidence_ref'] for e in examples]
    payload={'actual_training_examples':examples,'initial_diagnostic_keys':sorted(keys),'public_tools':spec,
        'inherited_parent':copy.deepcopy(parent),'edit_base':copy.deepcopy(base),
        'persistent_procedural_experience':copy.deepcopy(experience),'immutable_binding_prefix':copy.deepcopy(prefix)}
    if base:
        system=('Repair the inherited draft using its actual failed native reports and skipped evidence conditions. '
            'Do not restart from a new skill. Return {parent_hash:given edit-base skill hash,edits:[{step_index:int,when:optional,args:optional}],'
            'add_probes:[complete query nodes],add_actions:[complete mutating emit nodes],evidence_refs:[provided refs]}. '
            'Use at most3mutation corrections,2new readonly probes,2new actions. Existing evidence, action order and verification survive. '
            'No deletion, arbitrary code, hidden labels, invented tool fields or model delegation. '+SKILL_LANGUAGE)
        payload['parent_hash']=digest(base['skill'])
        mode='revise_inherited_draft'
    else:
        system=('Repair the rejected inherited graph if present; bootstrap only when inherited_parent is null. '
            'Return {skills:[ONE {name,goal_terms,evidence_refs,steps:[complete nodes]}]}. '
            'Copy the immutable observed binding prefix unchanged. Query additional readonly evidence using actual aliases. '
            'Emit native actions, then at least1readonly goal verification, then evaluate. '
            'Use exactly one evaluate as the final node; every query declares as and scope="initial". '
            'Only listed initial_diagnostic_keys exist under initial; other diagnostics require a query. '
            'No plan node, external code, evaluator changes or entity literals. '+SKILL_LANGUAGE)
        mode='repair_invalid_draft' if parent else 'bootstrap'
    # Transport errors escape without pretending that a new program was generated.
    raw=provider.generate(request(system+' If no witnessed correction is justified, return {decline:string}; this is not a skill update.',payload));skill=None;error=None
    if isinstance(raw,dict) and set(raw)=={'decline'}:
        ledger.decline(family,raw['decline'],round_index)
        return {'mode':'declined','parent_id':parent['id'] if parent else None,'native_qualification':None,'reason':raw['decline']}
    try:
        if base:
            if not isinstance(raw,dict) or not set(raw.get('evidence_refs',[]))&set(refs):raise SkillError('Correction must cite current registered process evidence')
            skill=apply_delta(base['skill'],raw,spec,set(refs)|set(base['skill']['evidence_refs']),keys)
        else:
            if not isinstance(raw,dict) or set(raw)!={'skills'} or not isinstance(raw['skills'],list) or len(raw['skills'])!=1:raise SkillError('Expected one complete inherited skill graph')
            value=copy.deepcopy(raw['skills'][0]);tools=tool_map(spec)
            for node in value.get('steps',[]):
                entry=tools.get((node.get('actor'),node.get('tool')))
                if node.get('op') in ('query','emit') and 'args' not in node and entry and not entry['schema'].get('properties'):
                    node['args']={}
            if value['steps'][:len(prefix)]!=prefix:raise SkillError('Original binding prefix must be preserved')
            skill=validate_evidence(value,spec,refs,keys)
    except (SkillError,KeyError,TypeError) as exc:error=str(exc)
    node=ledger.record(family=family,proposal={'mode':mode,'raw':raw,'edit_base_id':base['id'] if base else None},
        skill=skill,feedback={'validation_error':error},parent_id=parent['id'] if parent else None,
        split='train',round_index=round_index,error=error)
    decision=None
    if skill is not None:
        protected=[]
        for active in ledger.active:
            active_node=next(n for n in ledger.nodes if n['id']==active['node_id'])
            if active_node['family']==family:
                protected.extend(p['episode_id'] for p in active_node['validations'][-1]['pairs'] if p['candidate_success'])
        pairs=bank.compare(skill,ledger,protected=list(dict.fromkeys(protected)))
        decision=ledger.add_validation(node['id'],pairs,round_index)
    return {'node_id':node['id'],'parent_id':node['parent_id'],'generation':node['generation'],
        'mode':mode,'validation_error':error,'native_qualification':decision,
        'utility_limit':'Qualification concerns a closed executor. Full-pipeline gain requires the frozen fixed-skills control.'}
