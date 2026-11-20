"""Rebuild both Telecom streams from their own feedback and check every native DB transition."""
import argparse
from collections import Counter
import json
from unittest.mock import patch

from continue_study import EXT,FROZEN,FULL,OUT,PREFIX,load,original,save,sha,verified_inputs,verify_case


def case_directory(row,arm):
    if row['index'] < 97:
        return PREFIX/row['case']/arm
    return (EXT if arm==FULL else OUT)/row['case']/arm


def replay(row,arm,stream,p):
    folder=case_directory(row,arm)
    transitions=[json.loads(line) for line in (folder/'STATE_TRANSITIONS.jsonl').read_text(encoding='utf-8').splitlines()]
    native_step=original.API.Orchestrator.step
    cursor=0
    def observed_step(orch):
        nonlocal cursor
        result=native_step(orch)
        expected=transitions[cursor]
        actual=dict(step=orch.step_count,from_role=orch.from_role.value,to_role=orch.to_role.value,
                    agent_db_hash=orch.environment.get_db_hash(),user_db_hash=orch.environment.get_user_db_hash(),messages=len(orch.trajectory))
        assert actual==expected,(row['index'],arm,cursor)
        cursor+=1
        return result
    with patch.object(original.API.Orchestrator,'step',observed_step):
        check=verify_case(folder,row,p,stream,arm==FULL,row['index']>=97 and arm==FROZEN)
    assert cursor==len(transitions)
    summary=load(folder/'CASE_SUMMARY.json')
    cp=load(folder/'EXPERIENCE.json')
    assert summary['status']=='scored' and summary['unknown_reserved_tokens']==0
    controlled=[s for s in cp['steps'] if s.get('planner_used')]
    # Export decision names, indices and counts only. Dialogues and tool arguments stay local.
    witnesses=[{'action':s['decision'],'witness_indices':s['witness_tasks']} for s in cp['steps'] if 'witness_tasks' in s]
    assert all(0<=w<row['index'] for item in witnesses for w in item['witness_indices'])
    dialogues=load(folder/'LAST_TRAJECTORY.json')['messages']
    public_actions=[(m['role'],[(t['name'],t['arguments']) for t in (m.get('tool_calls') or [])]) for m in dialogues if m.get('tool_calls')]
    return dict(index=row['index'],case=row['case'],arm=arm,**check,steps=cursor,
                cached_calls=summary['cached_calls'], physical_calls_at_branch_creation=summary['new_calls'],
                physical_tokens_at_branch_creation=summary['new_tokens'],
                prefix_end=summary['prefix_end'], graph_witnesses=witnesses,
                decisions=dict(Counter(s['decision'] for s in cp['steps'])),
                planner_decisions=dict(Counter(s['decision'] for s in controlled)),action_sequence_sha256=original.digest(public_actions),
                feedback_sha256=original.digest(cp['native_feedback']),receipt_sequence_sha256=sha(folder/'RESPONSE_SEQUENCE.json'),
                transitions_sha256=sha(folder/'STATE_TRANSITIONS.jsonl'), native_result_sha256=sha(folder/'EVALUATED_SIMULATION.json'))


def run(phase):
    _,p,rows,pairs=verified_inputs()
    output=OUT/('HISTORICAL_NATIVE.json' if phase=='history' else 'CONTINUED_NATIVE.json')
    streams={arm:original.fresh_stream() for arm in (FULL,FROZEN)}
    checked=[]
    if phase=='new':
        assert sha(OUT/'CONTINUATION.json')==load(OUT/'LIVE_DONE.json')['sha256']
        streams[FROZEN]=original.restore(PREFIX,rows,pairs,FROZEN)
    for row in rows:
        arms=([FULL,FROZEN] if row['index']<97 else [FULL]) if phase=='history' else ([FROZEN] if row['index']>=97 else [])
        for arm in arms:
            checked.append(replay(row,arm,streams[arm],p))
        if arms and (row['index']+1)%20==0:
            print(json.dumps(dict(phase=phase,through=row['index']+1,checked=len(checked))),flush=True)
    assert len(checked)==(211 if phase=='history' else 17)
    save(output,dict(passed=True,phase=phase,protocol_sha256=sha(OUT/'PROTOCOL.json'),
                     source_sha256=sha(__file__),replays=checked))
    print(json.dumps(dict(phase=phase,checked=len(checked),total_steps=sum(x['steps'] for x in checked))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('history','new'))
    run(parser.parse_args().phase)
