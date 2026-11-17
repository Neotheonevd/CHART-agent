import unittest
from adapter import *
from tau2.agent.base import is_valid_agent_history_message


class Tests(unittest.TestCase):
    def test_actual_source_dispatch_and_uuid_replay(self):
        folder=ROOT/'runs'/('tau2_adapter_fixture_'+uuid.uuid4().hex)
        assert folder.resolve().is_relative_to((ROOT/'runs').resolve());folder.mkdir()
        path=ROOT/'runs/tau2_line_resolver4_20261117_01/task_94d47fedac1ecf7c/INFERENCE_TASK.json'
        safe=N.Task.model_validate(load(path));history=[m for m in safe.initial_state.message_history if is_valid_agent_history_message(m)]
        replies=[]
        for cached in (False,True):
            stream=PlannerExperience(PROFILE);before=snapshot(stream,execution=False)
            env=N.get_environment();agent,_=participants(safe,env);state=agent.get_init_state(history[:-1])
            with UUIDTape(folder/'UUID_TAPE.json',replay=cached),stream.dispatch():
                self.assertIs(ACTIVE.get(),stream)
                reply,state=agent.generate_next_message(history[-1],state)
            self.assertIsNone(ACTIVE.get());self.assertEqual(before,snapshot(stream,execution=False))
            self.assertEqual({c.arguments['id'] for c in reply.tool_calls},{'L1002','L1003'})
            self.assertTrue(all(c.name=='get_details_by_id' for c in reply.tool_calls));replies.append(comparable(reply))
        self.assertEqual(replies[0],replies[1])
    def test_distinct_completed_tasks_required_for_policy_update(self):
        stream=PlannerExperience(PROFILE);empty=stream.policy_hash
        feedback=dict(reader=None,planner=None,routes=[],carrier_witness={'before':0,'travel':1,'receipt':4})
        stream.observe(0,deepcopy(feedback));self.assertFalse(stream.carrier_validated);self.assertEqual(stream.policy_hash,empty)
        with self.assertRaises(ValueError):stream.observe(0,deepcopy(feedback))
        stream.observe(1,deepcopy(feedback));self.assertTrue(stream.carrier_validated);self.assertNotEqual(stream.policy_hash,empty)
        self.assertEqual(PlannerExperience(PROFILE).policy_hash,empty)
    def test_feedback_excludes_private_user_tool_receipts(self):
        folder=ROOT/'runs/tau2_online_resolver8_20261117_01/task_ceb48d6b504d5397/online_resolver'
        messages=SimulationRun.model_validate(load(folder/'EVALUATED_SIMULATION.json')).messages
        self.assertEqual(final_feedback(messages),final_feedback(visible_messages(messages)))
        self.assertFalse(any(m.role=='tool' and m.requestor=='user' for m in visible_messages(messages)))
    def test_changed_request_fails_cache_probe_before_response_use(self):
        folder=ROOT/'runs/tau2_online_resolver8_20261117_01/task_ceb48d6b504d5397/online_resolver'
        bridge=ProbeReplay(folder)
        with self.assertRaises(ReplayMismatch):bridge.generate('deepseek-flash',[N.messages.SystemMessage(role='system',content='different')],audit_role='agent')
        self.assertEqual(bridge.index,0)
    def test_role_budget_stops_before_dispatch(self):
        import types
        bridge=RoleBudgetBridge.__new__(RoleBudgetBridge)
        bridge.provider=types.SimpleNamespace(receipts=[],prepare=lambda _:({},100))
        bridge.role_token_caps={'agent':50}
        with self.assertRaises(StopNativeCase):bridge.generate('deepseek-flash',[N.messages.UserMessage(role='user',content='x')],audit_role='agent')


if __name__=='__main__':unittest.main()
