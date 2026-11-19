"""Trace decisions back to model-visible evidence on earlier tasks, then count actual tool use."""
from collections import Counter
from functools import lru_cache

from audit import case_directory
from continue_study import FROZEN,FULL,load,original


@lru_cache(maxsize=None)
def public_feedback(folder):
    source=load(folder/'LAST_TRAJECTORY.json')['messages']
    classes={'assistant':original.N.messages.AssistantMessage,'tool':original.N.messages.ToolMessage,
             'user':original.N.messages.UserMessage,'system':original.N.messages.SystemMessage}
    messages=[classes[m['role']].model_validate(m) for m in source]
    visible=original.visible_messages(messages)
    with original.V.active('full'):
        rebuilt=original.A.final_feedback(visible)
    cp=load(folder/'EXPERIENCE.json')
    assert cp['observed'] and original.pack(rebuilt)==cp['native_feedback']
    return rebuilt,len(visible)


def graph_witnesses(row,rows):
    folder=case_directory(row,FULL)
    cp=load(folder/'EXPERIENCE.json')
    found=[]
    for stage,event in enumerate(cp['steps']):
        if 'witness_tasks' not in event:
            continue
        memory=original.unpack(cp['before']['state'])
        action=event['decision']
        key={'apply_graph_gap':'carrier_witnesses','apply_graph_commitment':'apn_witnesses'}[action]
        recorded=memory[key]
        assert list(sorted(recorded))==event['witness_tasks'] and all(i<row['index'] for i in recorded)
        witnesses=[]
        for index in sorted(recorded):
            earlier=case_directory(rows[index],FULL)
            feedback,visible_length=public_feedback(earlier)
            if action=='apply_graph_gap':
                evidence=feedback['carrier_witness']
                turns={k:evidence[k] for k in ('before','receipt','travel')}
            else:
                evidence=next(item for item in feedback['commitments'] if item['receipt'] is not None)
                turns={k:evidence[k] for k in ('pending','failed_retest','action_turn','receipt','goal_retest') if evidence[k] is not None}
            assert recorded[index]==evidence and all(isinstance(t,int) and 0<=t<visible_length for t in turns.values())
            witnesses.append(dict(source_case=index+1,source_visible_turns=turns,evidence_sha256=original.digest(evidence)))
        found.append(dict(target_case=row['index']+1,decision_ordinal=stage+1,decision=action,witnesses=witnesses))
    return found


def agent_tool_counts(folder):
    messages=load(folder/'LAST_TRAJECTORY.json')['messages']
    names=Counter(call['name'] for message in messages if message['role']=='assistant' for call in (message.get('tool_calls') or []))
    return dict(total=sum(names.values()),quota_reads=names['get_data_usage'])


def build(rows,pairs):
    events=[]
    utilization=[]
    for row,pair in zip(rows,pairs,strict=True):
        assert pair['case']==row['case']
        events.extend(graph_witnesses(row,rows))
        utilization.append(dict(case_number=row['index']+1,**{arm:agent_tool_counts(case_directory(row,arm)) for arm in (FULL,FROZEN)}))
    count=sum(len(pair[FULL]['graph_witnesses']) for pair in pairs)
    assert len(events)==count and all(not pair[FROZEN]['graph_witnesses'] for pair in pairs)
    totals={arm:{k:sum(row[arm][k] for row in utilization) for k in ('total','quota_reads')} for arm in (FULL,FROZEN)}
    return dict(cases_with_witnessed_graph_decisions=sorted({e['target_case'] for e in events}),
                unique_prior_witness_tasks=len({w['source_case'] for e in events for w in e['witnesses']}),
                verified_witness_links=sum(len(e['witnesses']) for e in events),events=events,
                count_semantics='One-based task and decision numbers. Source turn indices are zero-based within the agent-visible messages. Tool counts include only issued assistant tool calls.',
                agent_tool_totals=totals,actual_tool_counts=utilization)
