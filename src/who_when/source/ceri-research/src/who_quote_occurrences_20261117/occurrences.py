"""Exact quote multiplicity in already visible windows; no causal verdict."""
from copy import deepcopy

NOTICE=(
    'These exact quotations occur at both candidate steps in the already supplied '
    'source windows. Citing the later occurrence alone does not establish unique '
    'authorship or a new decision basis. Shared text alone also does not prove '
    'causal dependence, equal runtime values, or retained responsibility. Resolve '
    'the proposed handoff from the actual observed choice and use; keep uncertainty '
    'when those facts are missing. No attribution winner is provided by this index.'
)


def quote_occurrences(packet):
    pair=packet['candidate_steps'];incumbent=pair['incumbent'];alternative=pair['alternative']
    assert type(incumbent) is int and type(alternative) is int and incumbent!=alternative
    sources=packet['source_windows'];receipt=packet.get('reader_receipt')
    if not isinstance(receipt,dict):return []
    fields={role:receipt.get(role+'_quote') for role in ('producer','consumer','boundary')}
    handoff=receipt.get('handoff',{})
    fields.update({'handoff.'+role:handoff.get(role+'_quote') for role in ('prior','choice','basis')})
    distinct={}
    for role,quote in fields.items():
        if isinstance(quote,str) and 4<=len(quote.strip())<=220:distinct.setdefault(quote,[]).append(role)
    rows=[]
    for quote,roles in distinct.items():
        hits=[]
        for source_id,source in sources.items():
            if source['step'] not in (incumbent,alternative):continue
            text=source['text'];start=0
            while True:
                offset=text.find(quote,start)
                if offset<0:break
                hits.append({'source_id':source_id,'step':source['step'],'start':offset,'end':offset+len(quote)})
                start=offset+1
        if {hit['step'] for hit in hits}=={incumbent,alternative}:
            rows.append({'quote':quote,'reader_fields':sorted(roles),'occurrences':hits,
                         'fact':'Exact text occurs at both candidate steps; no unique origin or causal relation inferred.'})
    return rows


def annotate(packet):
    result=deepcopy(packet);rows=quote_occurrences(packet)
    if rows:result['quote_occurrence_index']={'notice':NOTICE,'entries':rows}
    return result
