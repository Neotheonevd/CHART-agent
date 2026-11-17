"""A small deterministic, source-addressed entity/state view of native history.

Only agent-visible tool receipts are promoted to observations. Graph relations
are identity/reference/temporal joins, not causal certification or gold labels.
"""
import json
import re
from copy import deepcopy

FIELDS={
    'customer':('customer_id','phone_number','line_ids','account_status'),
    'line':('line_id','phone_number','plan_id','device_id','status','data_used_gb','data_refueling_gb','roaming_enabled'),
    'plan':('plan_id','data_limit_gb','data_refueling_price_per_gb'),
    'usage':('line_id','data_used_gb','data_limit_gb','data_refueling_gb','cycle_end_date'),
}


def phone(value):
    if not isinstance(value,str):return None
    digits=re.sub(r'\D','',value)
    return digits if len(digits)==10 else None


def build(messages):
    sources={};calls={};facts=[];queries=[];rejected=[]
    for index,message in enumerate(messages):
        m=message.model_dump(mode='json') if hasattr(message,'model_dump') else deepcopy(message)
        if m['role']=='tool' and m.get('requestor')!='assistant':continue
        if m['role']=='user' and m.get('tool_calls'):continue
        if m.get('content'):
            source='m'+str(index)
            sources[source]=dict(message_index=index,role=m['role'],kind='tool_observed' if m['role']=='tool' else 'user_reported' if m['role']=='user' else 'assistant_claim',text=m['content'])
        if m['role']=='assistant':
            for j,call in enumerate(m.get('tool_calls') or []):
                sid='m'+str(index)+'t'+str(j)
                sources[sid]=dict(message_index=index,role='assistant',kind='tool_request',text=json.dumps(dict(name=call['name'],arguments=call['arguments']),sort_keys=True,separators=(',',':')))
                if call['id'] in calls:raise ValueError('Duplicate native call ID')
                calls[call['id']]=(sid,call)
            continue
        if m['role']!='tool':continue
        pair=calls.get(m.get('id'))
        if pair is None or m.get('error'):
            rejected.append(dict(source='m'+str(index),reason='unmatched_or_error_receipt'));continue
        request,call=pair;args=call['arguments'];name=call['name'];text=m.get('content','');sid='m'+str(index)
        try:obj=json.loads(text)
        except (TypeError,json.JSONDecodeError):obj=None
        record=None
        if name=='get_customer_by_phone' and isinstance(obj,dict) and isinstance(obj.get('customer_id'),str):
            fields={k:obj[k] for k in FIELDS['customer'] if k in obj}
            record=dict(entity='customer:'+obj['customer_id'],fields=fields,kind='observation')
            queries.append(dict(phone=args.get('phone_number'),customer=record['entity'],source=sid,request=request))
        elif name=='get_details_by_id' and isinstance(obj,dict):
            for kind,key in (('line','line_id'),('plan','plan_id')):
                if key in obj and args.get('id')==obj[key]:
                    record=dict(entity=kind+':'+str(obj[key]),fields={k:obj[k] for k in FIELDS[kind] if k in obj},kind='observation');break
            if record is None and any(k in obj for k in ('line_id','plan_id')):rejected.append(dict(source=sid,reason='request_result_entity_mismatch'))
        elif name=='get_data_usage' and isinstance(obj,dict):
            if isinstance(obj.get('line_id'),str) and obj['line_id']==args.get('line_id'):
                record=dict(entity='line:'+obj['line_id'],fields={k:obj[k] for k in FIELDS['usage'] if k in obj},kind='observation')
            else:rejected.append(dict(source=sid,reason='usage_entity_mismatch'))
        elif name in ('enable_roaming','disable_roaming') and isinstance(args.get('line_id'),str):
            enabled=name=='enable_roaming';word='enabled' if enabled else 'disabled'
            if text in ('Roaming '+word+' successfully','Roaming was already '+word):
                record=dict(entity='line:'+args['line_id'],fields=dict(roaming_enabled=enabled),kind='executed_effect')
        elif name=='refuel_data' and isinstance(obj,dict) and isinstance(args.get('line_id'),str) and 'new_data_refueling_gb' in obj:
            # The native result field is the actual cumulative amount, not the
            # requested delta or an inferred remaining allowance.
            if isinstance(obj['new_data_refueling_gb'],(str,int,float)) and not isinstance(obj['new_data_refueling_gb'],bool):
                record=dict(entity='line:'+args['line_id'],fields=dict(data_refueling_gb=obj['new_data_refueling_gb']),kind='executed_effect')
        if record:
            facts.append(dict(id='f'+str(len(facts)),source=sid,request=request,message_index=index,tool=name,arguments=deepcopy(args),**record))
    states={};edges=[]
    def edge(start,end,kind,evidence,**kw):
        edges.append(dict(id='e'+str(len(edges)),source=start,target=end,kind=kind,evidence=evidence,**kw))
    for fact in facts:
        node=states.setdefault(fact['entity'],{})
        edge(fact['id'],fact['entity'],'observation_of',[fact['source'],fact['request']])
        for name,value in fact['fields'].items():
            old=node.get(name)
            if old:edge(old['fact'],fact['id'],'later_observation_for_same_entity_field',[fact['source']],field=name)
            node[name]=dict(value=deepcopy(value),fact=fact['id'],source=fact['source'],message_index=fact['message_index'])
    # Explicit joins and snapshots are supplied to BOTH arms. The graph only
    # adds adjacency derived from this same common representation.
    joins=[]
    for entity,state in states.items():
        if entity.startswith('customer:') and isinstance(state.get('line_ids',{}).get('value'),list):
            for line in state['line_ids']['value']:
                joins.append(dict(source=entity,target='line:'+str(line),kind='has_line',facts=[state['line_ids']['fact']]))
        if entity.startswith('line:') and 'plan_id' in state:
            joins.append(dict(source=entity,target='plan:'+str(state['plan_id']['value']),kind='uses_plan',facts=[state['plan_id']['fact']]))
    for q in queries:
        number=phone(q['phone']);matches=[]
        customer_lines=states.get(q['customer'],{}).get('line_ids',{}).get('value',[])
        for line in customer_lines if isinstance(customer_lines,list) else []:
            entity='line:'+str(line);observed=states.get(entity,{}).get('phone_number')
            if number and observed and phone(observed['value'])==number:matches.append(entity)
        joins.append(dict(source='lookup:'+q['request'],target=q['customer'],kind='lookup_customer_by_phone',phone=q['phone'],sources=[q['source'],q['request']]))
        for entity in matches:joins.append(dict(source='lookup:'+q['request'],target=entity,kind='matching_observed_line_phone',phone=q['phone'],facts=[states[entity]['phone_number']['fact']],sources=[q['source'],q['request']]))
        q['matching_observed_lines']=matches
        q['identity_status']='one_observed_match' if len(matches)==1 else 'ambiguous' if len(matches)>1 else 'not_established'
    for join in joins:edge(join['source'],join['target'],join['kind'],join.get('facts',[])+join.get('sources',[]))
    common=dict(sources=sources,observations=facts,latest_observed_fields=states,identity_queries=queries,joins=joins,rejected_structural_joins=rejected,
        meanings={'latest':'Latest observed value for that exact entity/field; unobserved later changes remain possible. A permission is not a phone setting or proof of service recovery.',
            'missing':'No usable observation here, not false or a proved fault. Query through permitted native tools before deciding.',
            'lookup':'Customer lookup does not identify every line as the requested phone. Match an observed line phone; preserve missing/ambiguous matches.',
            'effects':'Only narrow known native success receipt formats are interpreted. Executed effects do not prove the requested service works.',
            'graph':'Identity/reference/temporal edges are deterministic joins; they are not causal or responsibility verdicts.'})
    graph=dict(nodes=sorted(set(states)|{f['id'] for f in facts}|{j['source'] for j in joins}|{j['target'] for j in joins}),edges=edges)
    return common,graph
