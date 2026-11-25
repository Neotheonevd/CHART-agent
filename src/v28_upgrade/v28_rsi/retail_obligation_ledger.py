"""Deterministic source ledger. Absence of an observation always remains unknown."""
import json

def ledger(sources):
    pending={};pairs=[];latest={};seen={};stalled=[];generation=0
    for source,m in sources.items():
        for call in m.get('tool_calls') or []:
            pending[call['id']]=(source,call)
        if m.get('role')!='tool':continue
        item=pending.get(m.get('id') or m.get('tool_call_id'))
        if item is None:continue
        origin,call=item;name=call['name'];args=call.get('arguments',{})
        content=m.get('content','');content=content if isinstance(content,str) else json.dumps(content)
        error=bool(m.get('error')) or content.lower().startswith('error:')
        write=name.startswith(('modify_','cancel_','return_','exchange_'))
        if write and not error:generation+=1
        try:value=json.loads(content)
        except (ValueError,TypeError):value=None
        row={'call_source':origin,'receipt_source':source,'name':name,'arguments':args,'error':error,'write':write}
        pairs.append(row)
        if isinstance(value,dict) and value.get('order_id') and 'status' in value:
            latest[value['order_id']]={'status':value['status'],'source':source}
        if name.startswith(('get_','find_')):
            key=json.dumps([name,args],sort_keys=True)
            prior=seen.get(key)
            if prior and prior['content']==content and prior['generation']==generation:
                stalled.append({'name':name,'arguments':args,'previous_source':prior['source'],'source':source})
            seen[key]={'source':source,'content':content,'generation':generation}
    return {'calls_and_receipts':pairs,'order_states':latest,'stalled_reads':stalled,
            'unobserved_prerequisites':'unknown; never infer granted, denied or completed from absence'}

def merge_obligations(previous,proposals,sources):
    result=dict(previous)
    if not isinstance(proposals,list):return result
    for proposal in proposals:
        if not isinstance(proposal,dict):continue
        key=proposal.get('key');refs=proposal.get('sources',[])
        if not isinstance(key,str) or not refs or any(r not in sources for r in refs):continue
        status=proposal.get('status','open')
        if status not in ('open','completed','withdrawn','blocked'):continue
        receipts=proposal.get('receipt_sources',[])
        valid_receipts={x['receipt_source'] for x in ledger(sources)['calls_and_receipts'] if x['write'] and not x['error']}
        valid_information={r for r,m in sources.items() if m.get('role')=='assistant' and m.get('content')} if proposal.get('kind')=='information' else set()
        if status=='completed' and not any(r in valid_receipts | valid_information for r in receipts):
            status='open'
        if status=='withdrawn' and not any(sources[r].get('role')=='user' for r in refs):continue
        result[key]={**proposal,'status':status}
    return result
