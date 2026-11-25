"""Compact complete native fact tables, with repeated text interned losslessly."""
import copy
import json
from .core import digest
from .repair_prompt_trial import public


def fact_table(goal,initial,records,identities=()):
    rows=[];seen=set()
    for event in records:
        if event.get('stage') in {'read_only_tool_observation','post_intervention_observation'}:
            row={'kind':'query','query':event['query'],'observation':event['observation'],
                 'scope':event['stage'],'proposal_id':event.get('proposal_id')}
        elif event.get('stage')=='actual_evaluation':
            r=event['receipt'];o=r.get('outcome',{})
            row={'kind':'replay','proposal_id':r.get('proposal_id'),'plan':(r.get('proposal') or {}).get('changes'),
                'goal':{k:o.get(k) for k in ('success','absolute_error')},
                'public_state_delta':{k:{'initial':initial.get(k),'after':v} for k,v in o.get('public_diagnostics',{}).items() if v!=initial.get(k)},
                'tool_results':o.get('tool_results',[]),'errors':o.get('errors',[]),'contract_error':o.get('contract_error')}
        elif event.get('stage')=='query_argument_rejection':
            row={'kind':'host_argument_rejection','query':event['query'],'result':event['result'],'world_observation':False}
        else:continue
        row=public(row,identities);key=digest(row)
        if key not in seen:rows.append(dict(event_ref=key,**row));seen.add(key)
    return {'public_goal':public(goal,identities),'initial_diagnostics':public(initial,identities),
        'events':rows,'interpretation':'All distinct native query/replay facts; exact duplicate events deduplicated. Public state deltas are plan-level, not individual causal credit.'}


def intern_text(value):
    """Losslessly intern repeated objects/text with compact readable references."""
    counts={}
    def key(v):
        if isinstance(v,(str,dict,list)):
            raw=json.dumps(v,ensure_ascii=False,sort_keys=True)
            if len(raw)>100:return digest(v)
        return None
    def count(v):
        k=key(v)
        if k:counts[k]=counts.get(k,0)+1
        if isinstance(v,dict):
            for child in v.values():count(child)
        elif isinstance(v,list):
            for child in v:count(child)
    count(value);witnesses={};labels={}
    def children(v):
        if isinstance(v,dict):return {k:replace(c) for k,c in v.items()}
        if isinstance(v,list):return [replace(c) for c in v]
        return copy.deepcopy(v)
    def replace(v):
        k=key(v)
        if k and counts.get(k,0)>1:
            if k not in labels:
                label='w%03d'%len(labels);labels[k]=label;witnesses[label]=children(v)
            return {'witness_ref':labels[k]}
        return children(v)
    packed=replace(value)
    return {'facts':packed,'witnesses':witnesses,
        'encoding':'witness_ref resolves recursively in witnesses. Repeated objects are interned; no unique native fact is truncated.'}


SKILL_CONTRACT = r'''
Return exactly JSON {"skills":[...]}, no extra top-level fields.
Each skill has exactly name (lower_snake_case), goal_terms:[case-insensitive substrings; [] means general], evidence_refs:[supplied experience refs], steps:[1..28].
Available references: input.phone (from public known_info), input.allowed_gb (ONLY explicit willing-to-refuel consent, otherwise null), input.abroad, input.goal_text; initial.<public diagnostic field>; earlier node output variables; last.proposal_id and last.outcome.* after evaluation.
Tool returns can be Python/Pydantic repr, not JSON. Runtime parses scalar fields/lists/enum values, exposes their observed keys plus text. No arbitrary Python or expression evaluation.
Step forms (only the listed fields):
  {op:"query",actor:"user|assistant",tool:exposed read-only name,args:{argument:{ref:"input.phone"}},as:"customer",scope:"initial|after_last",when:optional predicate}
  {op:"resolve",items:{ref:"customer.line_ids"},actor:"assistant",tool:exposed read-only single-ID lookup,argument:"id",match_field:"phone_number",match_ref:{ref:"input.phone"},normalize:"digits|exact",as:"line",max_items:1..4,when:optional predicate}
  {op:"emit",actor:"user|assistant",tool:exposed name,args:{argument:{ref:"line.line_id"}},when:optional predicate}
  {op:"evaluate",as:optional fresh variable,when:optional predicate}
  {op:"plan",instruction:"abstract procedural guidance <=1200chars",as:optional fresh variable,when:optional predicate}
query performs a real bounded query and binds its result. resolve queries candidate IDs and picks an OBSERVED match to the public anchor; never use the first line blindly. emit adds an ordered action to the current plan. evaluate replays the entire accumulated plan from the original snapshot and records native goal status. plan invokes a metered planner using current bound facts, then executes its returned plan. Native goal success is immutable.
Tool argument values MUST be {ref:"previous.variable.path"}, documented public enum literals, booleans, or readonly pagination integers. Entity IDs/phone numbers are forbidden literals. gb_amount MUST be {ref:"input.allowed_gb"}. Never copy training IDs or fixed spending amounts. References cannot point forward. Resolve is the only bounded list iteration; numeric indexing in references is unavailable.
Documented defaults and short lowercase symbolic tool options (e.g. app/permission names learned from actual experience) are also allowed. App names are checked AGAINST CURRENT public requirements or successful real tool returns at execution; a training-only app name does not establish current existence. Obtain installed-app evidence first when needed. This exception never permits copying customer/line/other entity IDs or phone numbers.
Predicates: {contains:[{ref:"initial.field"},"observed text"]}, {eq:[{ref:"line.roaming_enabled"},false]}, ne/lt/lte/gt/gte with two literal/ref operands; {exists:{ref:"input.allowed_gb"}}; {all:[predicate,...]}, {any:[...]}, {not:predicate}. Missing data propagates unknown and does NOT become true under not. No arithmetic expressions. Use query to obtain needed values. No "and", "or", "not_contains", "const" or arbitrary code syntax.
At most3 evaluate/plan nodes per skill. Each invocation allows at most8 new explicit queries and follows global replay/query/model budgets. Existing initial diagnostics are already observed; avoid redundant queries. A repair skill must emit/plan and evaluate a repair, not only offer advice. Use factual conditions to avoid toggling healthy state or treating every failed action as useless. Add a post-repair query only after a genuine preceding evaluate.
Extract reusable workflow, identity binding, ordered prerequisite repair and verification from SUCCESS and FAILURE facts. Do not blindly copy the final successful plan: some actions may be unnecessary. A failed whole plan does not erase observed state improvements. The runtime, tools, budgets and evaluator cannot be changed.
'''
