"""Data-only repair skill graphs with real tool execution and bound variables.

No eval/exec, assertion access, task-id routing or copied entity values. Native
queries, replays and model planning retain the original protected API ceilings.
"""
import ast
import copy
import json
import re

from .core import digest
from .capability_agent import SkillAPI
from .program_agent import InvocationAPI
from .program_runtime import ImprovementProgram
from .query_bindings import unbound_query_fields


class SkillError(ValueError):
    pass


MISSING = object()
OPS = {'query','resolve','emit','evaluate','plan'}
BASES = {'input','initial','last'}


def parse_tool_text(value):
    """Read JSON or scalar fields in native Python/Pydantic repr, never eval."""
    if isinstance(value, dict): return copy.deepcopy(value)
    text = str(value)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict): return dict(parsed, text=text)
    except (ValueError, TypeError): pass
    result = {'text': text}
    pattern = r'''["']?(\b[A-Za-z][A-Za-z0-9_]*\b)["']?\s*(?:=|:)\s*('[^'\n]*'|"[^"\n]*"|True\b|False\b|None\b|-?\d+(?:\.\d+)?)'''
    for match in re.finditer(pattern, text):
        try: result.setdefault(match[1], ast.literal_eval(match[2]))
        except (ValueError, SyntaxError): pass
    for match in re.finditer(r'''["']?(\b[A-Za-z][A-Za-z0-9_]*\b)["']?\s*(?:=|:)\s*(\[[^\[\]\n]{0,4000}\])''', text):
        try:
            items = ast.literal_eval(match[2])
            if isinstance(items, list) and len(items) <= 32 and all(type(x) in (str,int,float,bool) for x in items):
                result[match[1]] = items
        except (ValueError, SyntaxError): pass
    for match in re.finditer(r'''(\b[A-Za-z][A-Za-z0-9_]*\b)=<[^<>\n:]+:\s*'([^'\n]*)'>''',text):
        result.setdefault(match[1],match[2])
    return result


def public_inputs(requirements):
    known = str(requirements.get('known_info',''))
    instructions = str(requirements.get('task_instructions',''))
    match = re.search(r'\b\d{3}-\d{3}-\d{4}\b',known)
    amount = re.search(r'(?<!not )\bwilling to refuel\s+(\d+(?:\.\d+)?)\s*GB',instructions,re.I)
    # Negation is conservative: no inferred spending permission.
    if re.search(r'not\s+willing\s+to\s+refuel|unwilling\s+to\s+refuel',instructions,re.I): amount = None
    return {'phone': match[0] if match else None,
        'allowed_gb': float(amount[1]) if amount else None,
        'abroad': bool(re.search(r'\babroad\b',known,re.I)) and not bool(re.search(r'not\s+abroad',known,re.I)),
        'goal_text': str(requirements.get('reason_for_call',requirements.get('goal','')))}


def path_value(values, path):
    current = values
    for key in path.split('.'):
        if not isinstance(current,dict) or key not in current: return MISSING
        current = current[key]
    return current


def operand(value, values):
    if isinstance(value,dict) and set(value)=={'ref'}:
        return path_value(values,value['ref'])
    return value


def condition(expr, values):
    if expr is None: return True
    if not isinstance(expr,dict) or len(expr)!=1: raise SkillError('One condition operator required')
    op,args=next(iter(expr.items()))
    if op in ('all','any'):
        answers=[condition(x,values) for x in args]
        if op=='all': return False if False in answers else (None if None in answers else True)
        return True if True in answers else (None if None in answers else False)
    if op=='not':
        result=condition(args,values)
        return None if result is None else not result
    if op=='exists': return operand(args,values) not in (MISSING,None)
    if not isinstance(args,list) or len(args)!=2: raise SkillError('Two operands required')
    left,right=(operand(x,values) for x in args)
    if left is MISSING or right is MISSING or left is None or right is None: return None
    try:
        if op=='eq': return left==right
        if op=='ne': return left!=right
        if op=='contains': return str(right).casefold() in str(left).casefold()
        if op=='lt': return left<right
        if op=='lte': return left<=right
        if op=='gt': return left>right
        if op=='gte': return left>=right
    except TypeError: return None
    raise SkillError('Unknown predicate')


def _refs(value):
    if isinstance(value,dict):
        if set(value)=={'ref'}:
            if not isinstance(value['ref'],str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.]{0,119}',value['ref']):
                raise SkillError('Invalid data reference')
            yield value['ref']
        else:
            for child in value.values(): yield from _refs(child)
    elif isinstance(value,list):
        for child in value: yield from _refs(child)


def _check_predicate(expr,depth=0):
    if expr is None:return
    if depth>6 or not isinstance(expr,dict) or len(expr)!=1:raise SkillError('Bounded predicate required')
    op,args=next(iter(expr.items()))
    if op in ('all','any'):
        if not isinstance(args,list) or not 1<=len(args)<=8:raise SkillError('Bounded predicate list')
        for child in args:_check_predicate(child,depth+1)
    elif op=='not':_check_predicate(args,depth+1)
    elif op=='exists':
        if not isinstance(args,dict) or set(args)!={'ref'}:raise SkillError('exists takes one reference')
    elif op in ('eq','ne','contains','lt','lte','gt','gte'):
        if not isinstance(args,list) or len(args)!=2:raise SkillError('Predicate takes two operands')
        for value in args:
            if isinstance(value,dict) and set(value)!={'ref'}:raise SkillError('Predicate operands are literals or refs')
            if isinstance(value,list):raise SkillError('No expression evaluation in operands')
    else:raise SkillError('Unknown condition operator: '+op)


def _documented_literal(value,prop,schema):
    if '$ref' in prop:
        target=schema
        for part in prop['$ref'].removeprefix('#/').split('/'):
            target=target.get(part,{})
        return _documented_literal(value,target,schema)
    if type(value) is bool or value in prop.get('enum',[]):return True
    if 'default' in prop and type(value)==type(prop['default']) and value==prop['default']:return True
    if any(_documented_literal(value,p,schema) for p in prop.get('anyOf',[])):return True
    if isinstance(value,dict) and 'properties' in prop:
        return not set(value)-set(prop['properties']) and all(_documented_literal(v,prop['properties'][k],schema) for k,v in value.items())
    return False


def _check_call(node, tools, defined, *, readonly):
    key=(node.get('actor'),node.get('tool'))
    if key not in tools or (readonly is not None and tools[key]['readonly'] != readonly):
        raise SkillError('Tool unavailable in this operation: '+str(key))
    schema=tools[key]['schema'];args=node.get('args',{})
    if not isinstance(args,dict) or set(args)-set(schema.get('properties',{})):
        raise SkillError('Unknown tool argument for '+str(key)+': supplied '+str(args)+'; allowed '+str(list(schema.get('properties',{}))))
    if not set(schema.get('required',[]))<=set(args): raise SkillError('Missing required tool argument')
    for name,value in args.items():
        if isinstance(value,dict) and set(value)=={'ref'}:
            if value['ref'].split('.')[0] not in defined: raise SkillError('Forward/unbound argument reference')
        else:
            prop=schema.get('properties',{}).get(name,{})
            # Symbolic tool options (e.g. an app/permission name) may be learned
            # from experience. Entity-ID/phone literals remain prohibited; an
            # app name still requires grounding in CURRENT real observations at
            # execution, through the protected Reader/mutation argument guard.
            symbolic=(isinstance(value,str) and len(value)<=80 and re.fullmatch(r'[a-z][a-z0-9_ -]*',value)
                and name not in {'id','phone_number','customer_id','line_id'} and not name.endswith(('_id','_ids')))
            allowed=(_documented_literal(value,prop,schema) or symbolic or
                     (tools[key]['readonly'] and name in {'limit','offset','max_results'} and type(value) is int and 0<=value<=20))
            if not allowed: raise SkillError('Bind argument '+str(key)+'.'+name+' from observations, or use a documented enum/default: '+str(value))
        if not tools[key]['readonly'] and name=='gb_amount' and value!={'ref':'input.allowed_gb'}:
            raise SkillError('Spending amount must bind explicit public consent')


def tool_map(spec):
    result={}
    for kind,readonly in (('tools',False),('read_only_tools',True)):
        for tool in spec.get(kind,[]):
            result[(tool['requestor'],tool['name'])]={'readonly':readonly,'schema':tool['parameters']}
    return result


def validate_library(raw,spec,evidence_refs):
    if not isinstance(raw,dict) or set(raw)!={'skills'} or not isinstance(raw['skills'],list) or not 1<=len(raw['skills'])<=6:
        raise SkillError('Return {skills:[1..6 complete skill objects]}')
    tools=tool_map(spec);names=set()
    for skill in raw['skills']:
        if set(skill)!={'name','goal_terms','evidence_refs','steps'}: raise SkillError('Unknown skill field')
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,47}',str(skill['name'])) or skill['name'] in names:
            raise SkillError('Unique abstract skill name required')
        names.add(skill['name'])
        if not isinstance(skill['goal_terms'],list) or len(skill['goal_terms'])>10 or any(not isinstance(t,str) or len(t)>60 for t in skill['goal_terms']):
            raise SkillError('Bounded goal terms required')
        if not isinstance(skill['evidence_refs'],list) or not skill['evidence_refs'] or not set(skill['evidence_refs'])<=set(evidence_refs):
            raise SkillError('Cite real supplied experience refs')
        if not isinstance(skill['steps'],list) or not 1<=len(skill['steps'])<=28: raise SkillError('Bounded steps required')
        defined=set(BASES);evaluations=0;has_plan=False
        for step in skill['steps']:
            if not isinstance(step,dict) or step.get('op') not in OPS: raise SkillError('Unknown graph operation')
            op=step['op']
            allowed={'op','when'} | ({'actor','tool','args','as','scope'} if op=='query' else
                {'items','actor','tool','argument','match_field','match_ref','normalize','as','max_items'} if op=='resolve' else
                {'actor','tool','args'} if op=='emit' else {'as'} if op=='evaluate' else {'instruction','as'})
            if set(step)-allowed: raise SkillError('Unknown step field')
            _check_predicate(step.get('when'))
            refs=list(_refs(step))
            if any(ref.split('.')[0] not in defined for ref in refs): raise SkillError('Forward data reference')
            if op in ('query','emit'): _check_call(step,tools,defined,readonly=True if op=='query' else None)
            if op in ('query','resolve') and 'as' not in step:raise SkillError('Query/resolve requires an output variable')
            if op=='query' and step.get('scope','initial') not in ('initial','after_last'):raise SkillError('Unknown query scope')
            if op=='resolve':
                if any(not isinstance(step.get(k),dict) or set(step[k])!={'ref'} for k in ('items','match_ref')):raise SkillError('Resolver inputs must be references')
                key=(step.get('actor'),step.get('tool'))
                if key not in tools or not tools[key]['readonly']:raise SkillError('Resolve uses an exposed read-only lookup')
                schema=tools[key]['schema']
                if set(schema.get('required',[]))!={step.get('argument')}:raise SkillError('Resolver must supply the sole required lookup argument')
                if step.get('normalize','exact') not in ('exact','digits') or type(step.get('max_items',4)) is not int or not 1<=step.get('max_items',4)<=4:raise SkillError('Bounded resolver')
                if not isinstance(step.get('match_field'),str) or len(step['match_field'])>80:raise SkillError('Match field required')
            if op=='plan' and (not isinstance(step.get('instruction'),str) or len(step['instruction'])>1200):raise SkillError('Bounded planning instruction')
            if op in ('evaluate','plan'):evaluations+=1
            if op in ('emit','plan'):has_plan=True
            if evaluations>3:raise SkillError('At most3 native evaluations per skill')
            if 'as' in step:
                label=step['as']
                if not isinstance(label,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,23}',label) or label in defined:
                    raise SkillError('Unique variable name required')
                defined.add(label)
        if not has_plan or evaluations==0:raise SkillError('Repair skill must produce and evaluate a plan')
        text=json.dumps(skill,ensure_ascii=False)
        if re.search(r'\b[CLAB]\d{3,}\b|\b\d{3}-\d{3}-\d{4}\b',text):raise SkillError('Entity/phone literals forbidden in reusable skill')
    if len(json.dumps(raw,ensure_ascii=False))>40000:raise SkillError('Library too large')
    return copy.deepcopy(raw)


def merge_skill_delta(parent,new_skills):
    """Canonicalize metadata only; retain old methods and deduplicate behavior.

    A long label or a reused label must not reject otherwise executable steps.
    Renaming/citation-only changes do not count as a new method.
    """
    def behavior(s):return digest({k:v for k,v in s.items() if k not in {'name','evidence_refs'}})
    known={behavior(s) for s in parent['skills']};names={s['name'] for s in parent['skills']};added=[]
    for original in new_skills:
        item=copy.deepcopy(original);key=behavior(item)
        if key in known:continue
        name=item.get('name','')
        if not isinstance(name,str) or not re.fullmatch(r'[a-z][a-z0-9_]*',name):raise SkillError('Abstract lower_snake_case name required')
        if len(name)>48 or name in names:name=name[:39]+'_'+key[:8]
        item['name']=name;names.add(name);known.add(key);added.append(item)
    return {'skills':added+copy.deepcopy(parent['skills'])},added


def _args(raw, values):
    result={k:operand(v,values) for k,v in raw.items()}
    if any(v is MISSING or v is None for v in result.values()):raise SkillError('Missing bound tool argument')
    return result


class SkillRuntime:
    def __init__(self,engine,planner=None):
        self.engine,self.planner=engine,planner
        program=ImprovementProgram('def improve(ctx, api):\n    return {"skill":ctx.get("skill")}\n\ndef revise(ctx, api):\n    return {"source":None}\n')
        self.api=InvocationAPI(engine,program,'executable_repair_skill',context=engine.context(),observations=engine.context().get('observations',[]),function='improve')
        self.reader=SkillAPI(self.api,'reader')

    def run(self,skill):
        values={'input':public_inputs(self.engine.env.public_instructions),'initial':copy.deepcopy(self.engine.initial_public_diagnostics)}
        goal=values['input']['goal_text'].casefold()
        if skill['goal_terms'] and not any(t.casefold() in goal for t in skill['goal_terms']):return {'status':'not_applicable'}
        plan=[];start=len(self.engine.records);steps=[]
        entry={'stage':'skill_execution','skill_hash':digest(skill),'skill_name':skill['name'],'steps':steps}
        self.engine.records.append(entry)
        try:
            for index,node in enumerate(skill['steps']):
                decision=condition(node.get('when'),values)
                references={}
                for ref in _refs(node.get('when')):
                    value=path_value(values,ref)
                    references[ref]={'missing':True} if value is MISSING else copy.deepcopy(value)
                trace={'predicate':copy.deepcopy(node.get('when')),'actual_reference_values':references,'condition_result':decision}
                if decision is not True:
                    steps.append({'index':index,'op':node['op'],'status':'condition_false_or_unknown',**trace});continue
                op=node['op'];item={'index':index,'op':op,'status':'executed',**trace};steps.append(item)
                if op=='query':
                    call={'requestor':node['actor'],'name':node['tool'],'arguments':_args(node.get('args',{}),values)}
                    if node.get('scope','initial')=='after_last':
                        if 'last' not in values:raise SkillError('Post-repair query requires a preceding executed plan')
                        observed=self.reader.diagnose_after(call,values['last']['proposal_id'])
                    else:observed=self.reader.diagnose(call)
                    if observed.get('query_error'):raise SkillError('Diagnostic failed: '+str(observed['query_error']))
                    values[node['as']]=parse_tool_text(observed.get('text',observed));item['query']=call
                elif op=='resolve':
                    ids=operand(node['items'],values);wanted=operand(node['match_ref'],values)
                    if not isinstance(ids,list) or wanted in (MISSING,None):raise SkillError('Resolver input unavailable')
                    found=None
                    for identifier in ids[:node.get('max_items',4)]:
                        call={'requestor':node['actor'],'name':node['tool'],'arguments':{node['argument']:identifier}}
                        observed=self.reader.diagnose(call)
                        if observed.get('query_error'):continue
                        candidate=parse_tool_text(observed.get('text',observed));got=path_value(candidate,node['match_field'])
                        norm=lambda x: re.sub(r'\D','',str(x)) if node.get('normalize')=='digits' else str(x)
                        if got is not MISSING and norm(got)==norm(wanted):found=candidate;break
                    if found is None:raise SkillError('No entity matched the public anchor')
                    values[node['as']]=found
                elif op=='emit':
                    action={'requestor':node['actor'],'name':node['tool'],'arguments':_args(node.get('args',{}),values)}
                    if unbound_query_fields(self.engine,action):raise SkillError('Unobserved identifiers in repair action')
                    if action not in plan:plan.append(action)
                    if len(plan)>self.engine.env.replay_specification()['max_changes']:raise SkillError('Native plan ceiling')
                    item['action']=action
                elif op in ('evaluate','plan'):
                    if op=='plan':
                        if self.planner is None:raise SkillError('Planning callback unavailable')
                        proposed=self.planner(node['instruction'],values,plan)
                        if not isinstance(proposed.get('changes'),list):raise SkillError('Planner requires changes list')
                        plan=proposed['changes']
                        if any(unbound_query_fields(self.engine,a) for a in plan):raise SkillError('Planner used unobserved identifiers')
                    amount=sum(float(a.get('arguments',{}).get('gb_amount',0)) for a in plan if a.get('name')=='refuel_data')
                    allowed=values['input']['allowed_gb']
                    if amount and (allowed is None or amount>allowed):raise SkillError('Plan exceeds explicit data-refuel consent')
                    receipt=self.api.evaluate({'changes':copy.deepcopy(plan)})
                    self.engine.commit(receipt);values['last']=receipt
                    if 'as' in node:values[node['as']]=receipt
                    item['proposal_id']=receipt.get('proposal_id');item['goal']=copy.deepcopy(receipt.get('outcome',{}).get('success'))
                    if receipt.get('outcome',{}).get('success'):break
            entry['status']='complete'
        except Exception as exc:
            entry.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:1200])
            if getattr(self.engine.provider,'blocked_unknown',False):raise
        finally:self.engine.preserve_tested_results(start)
        return copy.deepcopy(entry)
