"""Offline audit of real chronological transfer and actual planner dispatch."""
import os
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
from pathlib import Path
import json
from hashlib import sha256
from unittest.mock import patch
from collections import Counter
from pydantic import TypeAdapter
from tau2.data_model.message import Message,UserMessage,AssistantMessage
from v28_rsi import tau2_dialogue_planner_feedback as p
from v28_rsi import tau2_dialogue_planner as old
from v28_rsi.tau2_evidence_graph import ACTIVE
from tau2.agent.llm_agent import LLMAgentState

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'studies/tau2_planner_revision_base114_20261114'
OUT=ROOT/'studies/tau2_feedback_comparison_20261114'


def run():
    from loguru import logger
    logger.remove()
    stream=p.PlannerExperience('ceri_graph_abc')
    fixed=p.PlannerExperience('ceri_graph_ab')
    parse=TypeAdapter(list[Message]);changes=[];executed=[];feedback=[];old_rows=[];switches=[];switch_dispatch=[];sources=[]
    for i in range(114):
        file=SOURCE/f'ceri_graph_abc/{i:03d}/TRAJECTORY.json'
        if not file.exists():continue
        raw=json.loads(file.read_text(encoding='utf-8'))
        history=p.visible_messages(parse.validate_python(raw['messages']))
        assert not any(getattr(m,'requestor',None)=='user' for m in history)
        sources.append({'case':i+1,'path':str(file),'sha256':sha256(file.read_bytes()).hexdigest()})
        # Query a held-out later trajectory before allowing it to train the stream.
        for j,m in enumerate(history):
            if not isinstance(m,UserMessage):continue
            prefix=history[:j+1];goal=p.requested_goal(prefix)
            rev=p.revision_for(prefix,goal)
            fixed.bottom = set(stream.bottom)
            a=p.propose_probe(rev,fixed);b=p.propose_probe(rev,stream)
            if a[0]!=b[0]:
                assert b[2]['planner_used']
                assert all(k<i for k in b[2]['policy_evidence']['tasks'])
                record={'case':i+1,'turn':j,'fixed':a[0],'learned':b[0],'event':b[2]}
                changes.append(record)
                # Exercise the real generate_next_message path, no network.
                agent=p.PlannerAgent(tools=[],domain_policy='Respect consent.',llm='offline',llm_args={},profile='ceri_graph_abc')
                state=LLMAgentState(system_messages=[],messages=history[:j])
                token=ACTIVE.set(stream)
                try:
                    with patch.object(agent,'_generate_next_message',return_value=AssistantMessage(role='assistant',content='offline fallback')):
                        response,_=agent.generate_next_message(m,state)
                    if response.content==p.QUESTIONS[b[0]]:
                        executed.append(dict(record,actual_message=response.content))
                finally:ACTIVE.reset(token)
            if stream.switch_enabled and rev.outcome=='failed':
                local=[e for e in rev.route_receipts if 'after_change' in e and e.get('retest',[None,None])[1]=='failed']
                if local:
                    switches.append({'case':i+1,'turn':j,'local':local,'trained_before':[x['task'] for x in stream.switch_votes]})
                    assert all(x<i for x in switches[-1]['trained_before'])
                    captured=[]
                    agent=p.PlannerAgent(tools=[],domain_policy='Respect consent.',llm='offline',llm_args={},profile='ceri_graph_abc')
                    state=LLMAgentState(system_messages=[],messages=history[:j])
                    def capture(message,state):
                        captured.extend(m.content for m in state.system_messages)
                        return AssistantMessage(role='assistant',content='offline fallback')
                    token=ACTIVE.set(stream)
                    try:
                        with patch.object(agent,'_generate_next_message',side_effect=capture):
                            agent.generate_next_message(m,state)
                    finally:ACTIVE.reset(token)
                    if any('locally corrected prerequisite' in t for t in captured):
                        switch_dispatch.append({'case':i+1,'turn':j,'model_hint':captured})
        fb=p.final_feedback(history);feedback.extend(fb['routes']);stream.observe(i,fb)
        old_rows.extend(old.revision_for(history,p.requested_goal(history)).route_receipts)
    assert executed, 'Learned decision never reaches actual execution'
    assert switches and switch_dispatch, 'Switch skill never reaches actor'
    # Boundary tests: intentions are not evidence; failed global retest does
    # not erase a verified clear local prerequisite; final feedback is included.
    def u(t):return UserMessage(role='user',content=t)
    def a(t):return AssistantMessage(role='assistant',content=t)
    prefix=[u("I cannot send MMS."),a('Please check Wi-Fi Calling and tell me whether it is on.'),u('Wi-Fi Calling is on.')]
    intention=prefix+[a('Turn it off.'),u("I will turn Wi-Fi Calling off.")]
    assert p.revision_for(intention,'mms').facts['wifi_calling'][1]=='blocked'
    verified=prefix+[a('Turn it off.'),u('Wi-Fi Calling is off.'),a('Please test sending MMS.'),u("I still can't send MMS.")]
    final=p.final_feedback(verified)['routes'][0]
    assert 'after_change' in final and final['retest'][1]=='failed'
    assert p.report_facts('The app does not have storage or SMS permissions.')['permissions']=='blocked'
    assert p.report_facts('I will reset the APN and set the MMSC URL: https://example.org')=={}
    assert 'travel' in p.propose_probe(p.revision_for([u('I cannot send MMS.'),a('Please test MMS.'),u("I still can't send MMS.")],'mms'),fixed)[2]['open_causes']
    from v28_rsi.tau2_method_baselines import DeliberativeAgent
    from tau2.agent import llm_agent
    calls=[]
    def fake(**kw):
        calls.append(kw)
        return AssistantMessage(role='assistant',content='Private evidence check.' if kw.get('call_name')!='agent_response' else 'Please check the next condition.')
    for mode in ('react','reflexion'):
        agent=DeliberativeAgent(mode=mode,tools=[],domain_policy='Respect consent.',llm='offline',llm_args={})
        state=LLMAgentState(system_messages=[],messages=verified[:-1])
        with patch.object(llm_agent,'generate',side_effect=fake):
            response,_=agent.generate_next_message(verified[-1],state)
        assert response.content=='Please check the next condition.'
        assert len(agent.reflections)==int(mode=='reflexion')
    assert len(calls)==4
    report={'model_calls':0,'sources':sources,'old_routes':len(old_rows),'new_routes':len(feedback),
            'local_verified':sum('after_change'in r for r in feedback),'retests':sum('retest'in r for r in feedback),
            'cross_task_changes':changes,'actual_dispatch':executed,'switch_opportunities':switches,
            'switch_dispatch':switch_dispatch,'lineage':stream.lineage,'boundary_tests_passed':True,'baseline_mock_calls':len(calls),
            'scope':'Chronological policy transfer, no live outcome or generalization score; learned state discarded before real batch',
            'planner_sha256':sha256(Path(p.__file__).read_bytes()).hexdigest()}
    OUT.mkdir(exist_ok=True)
    (OUT/'OFFLINE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:len(v) if isinstance(v,list) else v for k,v in report.items() if k!='sources'},ensure_ascii=False))

if __name__=='__main__':
    with patch('socket.socket.connect',side_effect=AssertionError('offline network forbidden')):
        run()
