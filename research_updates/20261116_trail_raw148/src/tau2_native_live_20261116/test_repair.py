from contextlib import contextmanager
from copy import deepcopy
import json
import shutil
import socket
import tempfile
import unittest
from unittest.mock import patch

from run_repair import *
from test_native import WireResponse


class RepairTests(unittest.TestCase):
    def test_original_source_roles_cannot_be_promoted_to_tool_truth(self):
        history=[N.messages.UserMessage(role='user',content='It still fails.'),
            N.messages.UserMessage(role='user',tool_calls=[N.messages.ToolCall(id='u1',name='check_status_bar',arguments={},requestor='user')]),
            N.messages.ToolMessage(role='tool',id='u1',requestor='user',content='PRIVATE_DEVICE_OBSERVATION')]
        sources,edges=sources_for(history,'Generic policy')
        self.assertNotIn('PRIVATE_DEVICE_OBSERVATION',canonical(sources))
        raw=dict(claims=[dict(id='f0',source='m0c0',claim='Failed',provenance='tool_observed')])
        flat,graph=verify_read(raw,sources,edges,dict(agent=[],user=[]))
        self.assertEqual(flat['claims']['f0']['provenance'],'user_reported')

    def test_source_handles_bind_to_exact_content_and_native_ids(self):
        tc=N.messages.ToolCall(id='a1',name='lookup',arguments={'x':1})
        history=[N.messages.AssistantMessage(role='assistant',tool_calls=[tc]),
            N.messages.ToolMessage(role='tool',id='a1',requestor='assistant',content='Observed result')]
        sources,edges=sources_for(history,'Policy')
        self.assertEqual(edges[0]['producer'],'m0t0');self.assertEqual(edges[0]['consumer'],'m1c0')
        self.assertEqual(sources['m1c0']['text'],history[1].content)
        raw=dict(claims=[dict(id='f0',source='missing',claim='invented')]);flat,graph=verify_read(raw,sources,edges,dict(agent=[],user=[]))
        self.assertFalse(flat['claims']);self.assertIn('unbound_claim',graph['rejected'])

    def test_arm_payload_facts_equal_and_graph_has_no_hard_path_gate(self):
        sources={'s':dict(kind='user_reported',text='Still fails')};packet=dict(policy='Policy',sources=sources,permitted_tools=dict(agent=[],user=[]))
        flat,graph=verify_read(dict(claims=[dict(id='f0',source='s',claim='Failure')]),sources,[],packet['permitted_tools'])
        graph_payload=plan_payload(packet,flat,graph,'graph_guided');flat_payload=plan_payload(packet,flat,graph,'flat_recheck')
        del graph_payload['evidence_graph'];self.assertEqual(graph_payload,flat_payload)
        plan=validate_plan(dict(guidance='Inspect then repair',used_claims=['f0'],probe=dict(actor=[],tool=[])),flat,packet['permitted_tools'])
        self.assertEqual(plan['used_claims'],['f0']);self.assertIsNone(plan['probe'])

    def test_late_user_fork_excludes_stop_and_keeps_complete_pairs(self):
        history=[N.messages.AssistantMessage(role='assistant',content='Hi'),N.messages.UserMessage(role='user',content='Still fails'),
            N.messages.AssistantMessage(role='assistant',content='Try again'),N.messages.UserMessage(role='user',content='###STOP###')]
        selected,cut=prefix(history);self.assertEqual(cut,2);self.assertEqual(selected[-1].content,'Still fails')

    def test_durable_usage_includes_unknown_reader_before_handle_return(self):
        parent=ROOT/'runs/test_tmp';parent.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='repair_usage_',dir=parent))
        try:
            save(tmp/'reader/api.json',dict(calls=1,used_tokens=0,unknown_reserved_tokens=123))
            self.assertEqual(durable_usage(tmp),dict(physical_calls=1,known_tokens=0,unknown_reserved_tokens=123))
        finally:
            self.assertTrue(tmp.resolve().is_relative_to(parent.resolve()));shutil.rmtree(tmp)

    def test_real_native_prefix_replay_and_continuation_without_gold(self):
        parent=ROOT/'runs/test_tmp';parent.mkdir(exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='repair_branch_',dir=parent))
        rows=load(BASELINE/'COHORT.json');folder=BASELINE/rows[0]['case'];task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
        sim=SimulationRun.model_validate(load(folder/'EVALUATED_SIMULATION.json'));history,cut=prefix(sim.messages)
        safe=inference_task(task);safe.initial_state.message_history=history
        count=0;captured=[]
        def open_(req,**kwargs):
            nonlocal count
            captured.append(json.loads(req.data));count+=1
            text='Let us verify the requested service again.' if count==1 else '###STOP###'
            return WireResponse(dict(id='repair_fixture_'+str(count),model='deepseek-flash',choices=[dict(index=0,finish_reason='stop',message=dict(role='assistant',content=text))],
                usage=dict(prompt_tokens=10,completion_tokens=2,total_tokens=12)))
        protocol=dict(max_native_calls=10,max_native_tokens=1000000,max_native_role_calls=dict(agent=4,user=4,judge=2),max_steps=20,max_errors=10,seed=300)
        try:
            with patch.dict(os.environ,{'DEEPSEEK_API_KEY':'offline_only'}),patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),patch('urllib.request.urlopen',side_effect=open_):
                result=run_branch(tmp,safe,task,dict(guidance='Recheck real goal, no hidden hints'),protocol)
            self.assertEqual(result['status'],'scored');self.assertEqual(count,2)
            actual=SimulationRun.model_validate(load(tmp/'EVALUATED_SIMULATION.json'))
            def stripped(message):
                row=message.model_dump(mode='json');row.pop('timestamp',None);row.pop('turn_idx',None);return row
            self.assertEqual([stripped(m) for m in actual.messages[:cut]],[stripped(m) for m in history])
            self.assertNotIn(task.id,canonical(captured));self.assertNotIn('evaluation_criteria',canonical(captured))
        finally:
            self.assertTrue(tmp.resolve().is_relative_to(parent.resolve()));shutil.rmtree(tmp)


if __name__=='__main__':unittest.main()
