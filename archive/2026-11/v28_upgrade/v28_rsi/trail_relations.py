"""Typed, source-bound context for comparing local TRAIL failure hypotheses."""
import re

# Use concrete references rather than broad token similarity to avoid connecting unrelated failures.
ARTIFACT = re.compile(r'https?://[^\s"<>]+|(?:[\w.-]+/)+[\w.-]+\.(?:py|json|csv|txt|md|html|pdf|png|xlsx|yaml|yml)')


def trace_structure(raw, visible):
    parents, links, kinds = {}, {}, {}
    def visit(spans, enclosing=None):
        for span in spans:
            sid=span['span_id']
            parents[sid]=span.get('parent_span_id') or enclosing
            kinds[sid]=span.get('span_attributes',{}).get('openinference.span.kind')
            links[sid]=[x.get('span_id') or x.get('spanId') for x in (span.get('links') or []) if isinstance(x,dict)]
            visit(span.get('child_spans') or [],sid)
    visit(raw['spans'])
    info={}
    for sid in visible:
        parent=parents.get(sid); seen={sid}
        while parent and parent not in visible and parent not in seen:
            seen.add(parent)
            parent=parents.get(parent)
        info[sid]={'parent':parent if parent in visible and parent!=sid else None,
                   'kind':kinds.get(sid),'links':sorted({x for x in links.get(sid,[]) if isinstance(x,str) and x in visible and x!=sid})}
    return info


def relation_edges(catalog, quotations, candidate_locations):
    """Edges connect displayed source facts. They propose places to inspect, not causal labels."""
    nodes={entry['span']:entry for entry in catalog}
    order={span:i for i,span in enumerate(nodes)}
    active=set(candidate_locations)&set(nodes)
    receipts={span:[] for span in nodes}
    for entry in catalog+quotations:
        receipts[entry['span']].extend(entry['evidence'])
    artifacts={}
    for span,quotes in receipts.items():
        for quote in quotes:
            for match in ARTIFACT.findall(quote['text']):
                token=match.rstrip('.,);:]')
                if 8<=len(token)<=160:
                    artifacts.setdefault(token,{}).setdefault(span,quote['id'])
    edges={}
    def add(a,b,kind,**extra):
        if a not in nodes or b not in nodes or a==b or not ({a,b}&active): return
        key=(a,b,kind)
        if key not in edges: edges[key]={'from_span':a,'to_span':b,'observed_relation':kind,**extra}
    for span, entry in nodes.items():
        structure=entry.get('structure',{})
        if structure.get('parent'):
            add(structure['parent'],span,'recorded_ancestor')
        for target in structure.get('links',[]):
            add(span,target,'recorded_link')
    for token,matches in sorted(artifacts.items()):
        if not 2<=len(matches)<=6: continue
        ordered=sorted(matches,key=order.get)
        for a,b in zip(ordered,ordered[1:]):
            add(a,b,'same_artifact_reference',artifact=token,from_evidence=matches[a],to_evidence=matches[b])
    for a,b in zip(nodes,list(nodes)[1:]):
        pa=nodes[a].get('structure',{}).get('parent'); pb=nodes[b].get('structure',{}).get('parent')
        if pa and pa==pb:
            add(a,b,'consecutive_siblings')
    priority={'recorded_link':0,'recorded_ancestor':1,'same_artifact_reference':2,'consecutive_siblings':3}
    return sorted(edges.values(),key=lambda e:(priority[e['observed_relation']],
        abs(order[e['from_span']]-order[e['to_span']]),order[e['from_span']]))[:36]


def read_routes(catalog, candidate_locations, slots):
    """Keep the same candidate anchors, then spend the same context slots on different neighbors."""
    ordered=[item['span'] for item in catalog]
    positions={sid:i for i,sid in enumerate(ordered)}
    anchors=list(dict.fromkeys(sid for sid in candidate_locations if sid in positions))[:max(1,slots-5)]
    if not anchors:
        anchors=list(dict.fromkeys((ordered[0],ordered[-1])))[:slots]
    anchors_set=set(anchors)
    nearby=sorted((sid for sid in ordered if sid not in anchors_set),
                  key=lambda sid:min(abs(positions[sid]-positions[a]) for a in anchors))
    edges=relation_edges(catalog,[],anchors)
    linked=[edge['to_span'] if edge['from_span'] in anchors_set else edge['from_span'] for edge in edges]
    return {arm:sorted(list(dict.fromkeys(anchors+neighbors))[:slots],key=positions.get)
            for arm,neighbors in (('full',linked+nearby),('fixed_review',nearby))}


def apply_edits(draft, raw, evidence, categories, maximum):
    """Keep every shared draft item unless a bounded, witnessed edit names it."""
    accepted={item['id']:dict(item) for item in draft}
    actions=[]
    if not isinstance(raw,dict) or not isinstance(raw.get('edits'),list):
        return list(accepted.values()), actions, False
    for edit in raw['edits'][:maximum]:
        if not isinstance(edit,dict): continue
        op=edit.get('op'); ident=edit.get('id')
        if op in ('relabel','drop') and (not isinstance(ident,str) or ident not in accepted): continue
        span=accepted[ident]['location'] if op in ('relabel','drop') else edit.get('location')
        handle=edit.get('evidence_handle')
        binding=evidence.get(handle) if isinstance(handle,str) else None
        if not binding or binding[0]!=span: continue
        if op=='drop':
            if edit.get('reason_type')!='local_refutation' or not isinstance(edit.get('reason'),str) or not edit['reason'].strip(): continue
            accepted.pop(ident)
        elif op in ('add','relabel') and edit.get('category') in categories:
            if op=='add' and len(accepted)>=maximum: continue
            ident=ident if op=='relabel' else f'new{len(actions)}'
            accepted[ident]={'id':ident,'location':span,'category':edit['category'],'evidence_handle':handle,
                'description':edit.get('reason',''),'impact':edit.get('impact','MEDIUM')}
        else:
            continue
        actions.append({'op':op,'id':ident,'location':span,'evidence_handle':handle})
    return list(accepted.values()),actions,True
