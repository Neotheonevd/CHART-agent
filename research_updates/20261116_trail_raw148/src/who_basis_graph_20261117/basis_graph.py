"""Source-bound decision-basis graph; no case names, labels or similarity rules."""
from copy import deepcopy

READER_ADDENDUM='''
For each non-null receipt also return basis_graph. Resolve two competing paths:
(A) the prior actor selected a faulty value, rule/procedure or binding constraint
and the later actor carried that basis into the observed use; (B) the later actor
made an independently supported choice that removed the prior basis from this use.
Executing, reimplementing or claiming to verify an earlier procedure is not alone
evidence for B. An earlier program or selected rule is not an open suggestion just
because somebody else later ran it. Conversely identical text does not prove A:
actual values, input dependence and observed choices matter. Report unclear when
the windows cannot distinguish the paths. A downstream error can coexist with a
retained upstream constraint. Do not infer a hypothetical run or counterfactual.

basis_graph has these fields (all quotes exact, 4-220 characters):
{"prior":{"kind":"binding_value|binding_rule|binding_constraint|open_options|unknown",
          "span":"ID at incumbent step","quote":"exact quote"},
 "choice":{"kind":"carry_forward|reexecute|new_selection|new_rule|override|unresolved",
           "span":"ID at alternative step","quote":"exact quote"},
 "use":{"span":"the receipt consumer ID","quote":"actual use quote"},
 "constraint_path":"retained|removed|not_binding|unclear",
 "difference":null or {"kind":"new_information|new_operation|new_selection|executed_override",
                       "span":"ID between prior and observed use","quote":"exact quote"},
 "finding":"one short sentence comparing A and B"}.

retained needs observed use of the prior binding basis, even if another action was
also taken. not_binding needs evidence the prior really offered open options,
plus the later selection and actual use. removed needs a specific changed basis
or executed override and its use. For removed/not_binding cite difference;
the mere existence of a later action, stdout or repeated code is insufficient.
Set difference null and constraint_path unclear when the change cannot be located.
Keep the original receipt and handoff fields; the host will derive the usable
handoff from source-bound graph nodes and compatible edge types, not the handoff
label alone. Do not return an attribution winner or use benchmark labels.
'''

FINAL_ADDENDUM='''
The Reader receipt may include basis_graph with exact source-bound nodes and a
derived handoff. Consider both the retained-constraint and independently-changed-
basis explanations. Merely executing an inherited bad procedure does not remove
its author's contribution. A new action does not necessarily remove an earlier
constraint. Conversely similar wording is not causal evidence. A graph marked
invalid or unresolved establishes neither retained nor displaced responsibility.
The graph validates source bindings and type consistency; semantic claims must
still be checked against the quoted windows. Apply the original two-proposition
judgment and uncertainty rules; do not choose a winner from graph labels alone.
'''

PRIOR={'binding_value','binding_rule','binding_constraint','open_options','unknown'}
CHOICE={'carry_forward','reexecute','new_selection','new_rule','override','unresolved'}
DIFFERENCE={'new_information','new_operation','new_selection','executed_override'}

def eligible(pair):
    return type(pair.get('incumbent')) is int and type(pair.get('alternative')) is int and pair['incumbent']<pair['alternative']

def bind(raw,sources,allowed,kinds=None):
    if not isinstance(raw,dict):return None
    if kinds is not None and (not isinstance(raw.get('kind'),str) or raw['kind'] not in kinds):return None
    quote=raw.get('quote')
    if not isinstance(quote,str) or not 4<=len(quote.strip())<=220:return None
    locator=raw.get('span');matches=[k for k in allowed if quote in sources[k]['text']]
    if locator not in matches:
        if not matches or len({sources[k]['step'] for k in matches})!=1:return None
        locator=sorted(matches)[0]
    source=sources[locator];start=source['text'].find(quote)
    result={'span':locator,'step':source['step'],'quote':quote,'start':start,'end':start+len(quote)}
    if kinds is not None:result['kind']=raw['kind']
    return result

def compile_graph(raw,pair,receipt,sources,directed):
    """Binding/type checks, not an independent proof of semantic entailment."""
    fail=lambda reason:{'status':'invalid','reason':reason,'handoff':None}
    if not isinstance(raw,dict):return fail('missing_graph')
    prior_ids={k for k,v in sources.items() if v['step']==pair['incumbent']}
    choice_ids={k for k,v in sources.items() if v['step']==pair['alternative']}
    prior=bind(raw.get('prior'),sources,prior_ids,PRIOR)
    choice=bind(raw.get('choice'),sources,choice_ids,CHOICE)
    use=bind(raw.get('use'),sources,{receipt['consumer']})
    if not all((prior,choice,use)):return fail('unbound_node')
    if not prior['step']<choice['step']<=use['step']:return fail('unordered_path')
    if not any(node['span'] in directed for node in (prior,choice,use)):return fail('no_directed_evidence')
    finding=raw.get('finding')
    if not isinstance(finding,str) or not 1<=len(finding.strip())<=600:return fail('missing_comparison')
    path=raw.get('constraint_path');difference=None;handoff=None
    if not isinstance(path,str) or path not in {'retained','removed','not_binding','unclear'}:return fail('invalid_path_type')
    if raw.get('difference') is not None:
        allowed={k for k,v in sources.items() if prior['step']<v['step']<=use['step']}
        difference=bind(raw['difference'],sources,allowed,DIFFERENCE)
        if difference is None:return fail('unbound_change')
    if path=='retained':
        if prior['kind'] not in {'binding_value','binding_rule','binding_constraint'}:return fail('retained_without_binding_prior')
        if choice['kind']=='unresolved':return fail('retained_without_observed_choice')
        handoff='preserved'
    elif path in {'removed','not_binding'}:
        if receipt['direction']!='alternative' or difference is None:return fail('change_not_witnessed')
        if choice['kind'] not in {'new_selection','new_rule','override'}:return fail('execution_is_not_displacement')
        if path=='not_binding':
            if prior['kind']!='open_options' or choice['kind']!='new_selection':return fail('neutrality_contradicts_node_roles')
            if difference['kind'] not in {'new_information','new_selection'}:return fail('no_independent_selection')
            handoff='neutral_proposal'
        elif choice['kind']=='override':
            if difference['kind']!='executed_override':return fail('override_not_executed')
            handoff='overwritten'
        else:
            if prior['kind']=='unknown':return fail('unknown_prior_cannot_be_displaced')
            compatible={'new_selection':{'new_information','new_selection'},'new_rule':{'new_operation'}}
            if difference['kind'] not in compatible[choice['kind']]:return fail('change_type_mismatch')
            handoff='reselected'
    nodes={'prior':prior,'choice':choice,'use':use}
    if difference:nodes['difference']=difference
    edges=[{'from':'prior','to':'choice','type':path},{'from':'choice','to':'use','type':'observed_use'}]
    if difference:edges.append({'from':'difference','to':'use','type':difference['kind']})
    return {'status':'bound' if handoff else 'unresolved','constraint_path':path,'nodes':nodes,'edges':edges,
            'finding':finding,'handoff':handoff,'validation':'Exact source/temporal/type consistency; semantic entailment remains a model judgment.'}

def enrich(receipt,raw,pair,common,directed):
    result=deepcopy(receipt)
    graph=compile_graph(raw.get('basis_graph') if isinstance(raw,dict) else None,pair,result,{**common,**directed},directed)
    graph['original_handoff_status']=result.get('handoff',{}).get('status')
    result.pop('handoff',None)
    result['basis_graph']=graph
    if graph['handoff']:
        nodes=graph['nodes'];roles={'prior':'prior','choice':'choice','basis':'use'}
        result['handoff']={'status':graph['handoff'],**{role+'_span':nodes[node]['span'] for role,node in roles.items()},
                           **{role+'_quote':nodes[node]['quote'] for role,node in roles.items()}}
    return result
