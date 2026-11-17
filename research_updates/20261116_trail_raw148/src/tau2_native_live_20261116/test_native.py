"""Offline API-boundary and real native orchestration tests, never model scores."""
from contextlib import contextmanager
import io
import json
from pathlib import Path
import shutil
import socket
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from run_native import *


class WireResponse:
    status=200
    def __init__(self,body):self.body=body
    def __enter__(self):return self
    def __exit__(self,*args):return False
    def read(self):return json.dumps(self.body).encode()


class NativeTests(unittest.TestCase):
    def setUp(self):
        for name in ('connect','connect_ex'):
            guard=patch.object(socket.socket,name,side_effect=AssertionError('No real network in tests'));guard.start();self.addCleanup(guard.stop)
        key=patch.dict(os.environ,{'DEEPSEEK_API_KEY':'offline_credential_never_persist'});key.start();self.addCleanup(key.stop)
        parent=ROOT/'runs/test_tmp';parent.mkdir(exist_ok=True)
        self.temp=Path(tempfile.mkdtemp(prefix='native_live_',dir=parent));self.addCleanup(self.clean)
        self.captured=[];self.count=0;self.addCleanup(setattr,ROUTER,'current',None)
    def clean(self):
        path=self.temp.resolve();self.assertTrue(path.is_relative_to((ROOT/'runs/test_tmp').resolve()));shutil.rmtree(path)
    def bridge(self,**kwargs):return NativeBridge(self.temp/'network',max_total_tokens=1000000,**kwargs)
    @contextmanager
    def responses(self,messages):
        queue=list(messages)
        def open_(req,**kwargs):
            self.captured.append(json.loads(req.data));self.count+=1
            if not queue:raise AssertionError('Unexpected extra dispatch')
            value=queue.pop(0)
            if isinstance(value,Exception):raise value
            envelope=dict(id='offline_'+str(self.count),model='deepseek-flash',created=1,system_fingerprint='offline_fixture',
                choices=[dict(index=0,finish_reason='tool_calls' if value.get('tool_calls') else 'stop',message=value)],
                usage=dict(prompt_tokens=10,completion_tokens=2,total_tokens=12))
            return WireResponse(envelope)
        with patch('urllib.request.urlopen',side_effect=open_):yield
    def text(self,value):return dict(role='assistant',content=value)
    def function(self,name,arguments):return dict(role='assistant',content=None,tool_calls=[dict(id='call_fixture',type='function',function=dict(name=name,arguments=json.dumps(arguments)))])

    def test_bootstrap_preserves_native_message_class_identity(self):
        from tau2.data_model.message import UserMessage,AssistantMessage
        self.assertIs(UserMessage,N.messages.UserMessage);self.assertIs(AssistantMessage,N.messages.AssistantMessage)

    def test_actual_agent_tool_transition_and_native_history_order(self):
        env=N.get_environment();task=inference_task(N.get_tasks()[0]);agent,_=participants(task,env)
        bridge=self.bridge();ROUTER.current=bridge;state=agent.get_init_state()
        with self.responses([self.function('get_customer_by_phone',{'phone_number':'555-123-2001'}),self.text('Thanks')]):
            msg,state=agent.generate_next_message(N.messages.UserMessage(role='user',content='My number is 555-123-2001'),state)
            response=env.get_response(msg.tool_calls[0]);self.assertFalse(response.error)
            self.assertEqual(msg.tool_calls[0].requestor,'assistant')
            agent.generate_next_message(response,state)
        body=self.captured[1];self.assertEqual(body['messages'][-1]['role'],'tool')
        self.assertEqual(body['messages'][-1]['tool_call_id'],'call_fixture')
        self.assertNotIn('name',body['messages'][-2]['tool_calls'][0]);self.assertNotIn('seed',body)
        self.assertEqual(bridge.provider.calls,2);self.assertEqual(bridge.role_counts['agent'],2)

    def test_user_device_tool_role_flip_and_permission_boundary(self):
        env=N.get_environment();_,user=participants(inference_task(N.get_tasks()[0]),env)
        bridge=self.bridge();ROUTER.current=bridge;state=user.get_init_state()
        with self.responses([self.function('check_status_bar',{}),self.text('###STOP###')]):
            msg,state=user.generate_next_message(N.messages.AssistantMessage(role='assistant',content='Check the phone'),state)
            self.assertEqual(msg.tool_calls[0].requestor,'user')
            result=env.get_response(msg.tool_calls[0]);self.assertFalse(result.error)
            stop,state=user.generate_next_message(result,state)
        self.assertTrue(API.UserSimulator.is_stop(stop))
        names={tool['function']['name'] for tool in self.captured[0]['tools']}
        self.assertIn('check_status_bar',names);self.assertNotIn('get_customer_by_phone',names)
        self.assertEqual(bridge.role_counts['user'],2)

    def test_unknown_stops_both_roles_and_preserves_exclusive_journal(self):
        bridge=self.bridge();msgs=[N.messages.UserMessage(role='user',content='Offline question')]
        with self.responses([urllib.error.URLError(TimeoutError())]):
            with self.assertRaises(StopNativeCase):bridge.generate('deepseek-flash',msgs,audit_role='user',num_retries=0)
            with self.assertRaises(StopNativeCase):bridge.generate('deepseek-flash',msgs,audit_role='agent',num_retries=0)
        self.assertEqual(self.count,1);self.assertEqual(bridge.provider.calls,1)
        self.assertGreater(bridge.provider.unknown_reserved_tokens,0)
        self.assertEqual(load(self.temp/'network/api.json')['receipts'][0]['status'],'UNKNOWN')
        with self.assertRaises(FileExistsError):self.bridge()
        for file in self.temp.rglob('*.json'):self.assertNotIn('offline_credential_never_persist',file.read_text(encoding='utf-8'))

    def test_completed_invalid_arguments_are_not_resent_or_used_as_actions(self):
        bad=self.function('check_status_bar',{});bad['tool_calls'][0]['function']['arguments']='{broken'
        bridge=self.bridge();msgs=[N.messages.UserMessage(role='user',content='Offline')]
        with self.responses([bad]):
            with self.assertRaises(StopNativeCase):bridge.generate('deepseek-flash',msgs,audit_role='agent')
            with self.assertRaises(StopNativeCase):bridge.generate('deepseek-flash',msgs,audit_role='user')
        self.assertEqual(self.count,1);self.assertEqual(bridge.provider.used_tokens,12)
        self.assertEqual(bridge.provider.receipts[0]['status'],'COMPLETE')

    def test_evaluator_route_is_audited_deepseek_with_json_and_no_tools(self):
        bridge=self.bridge();ROUTER.current=bridge
        from tau2.evaluator.evaluator_nl_assertions import NLAssertionsEvaluator
        result=dict(results=[dict(expectedOutcome='Said hello',metExpectation=True,reasoning='Fixture')])
        with self.responses([self.text(json.dumps(result))]):
            checks=NLAssertionsEvaluator.evaluate_nl_assertions([N.messages.AssistantMessage(role='assistant',content='hello')],['Said hello'])
        self.assertTrue(checks[0].met);self.assertEqual(bridge.role_counts['judge'],1)
        body=self.captured[0];self.assertEqual(body['model'],'deepseek-flash')
        self.assertEqual(body['response_format'],{'type':'json_object'});self.assertNotIn('tools',body)

    def test_gold_fields_and_task_id_cannot_enter_regular_agent_user_prompts(self):
        task=N.get_tasks()[0].model_copy(deep=True);task.ticket='PRIVATE_TICKET_SENTINEL'
        if task.description:task.description.notes='PRIVATE_NOTE_SENTINEL'
        task.evaluation_criteria.nl_assertions=['PRIVATE_CRITERION_SENTINEL']
        if task.evaluation_criteria.actions:task.evaluation_criteria.actions[0].info='PRIVATE_ACTION_HINT'
        sanitized=inference_task(task);agent,user=participants(sanitized,N.get_environment())
        exposed=canonical(dict(agent=agent.system_prompt,user=user.system_prompt))
        for marker in ('PRIVATE_TICKET_SENTINEL','PRIVATE_NOTE_SENTINEL','PRIVATE_CRITERION_SENTINEL','PRIVATE_ACTION_HINT',task.id):self.assertNotIn(marker,exposed)
        self.assertIsNone(sanitized.evaluation_criteria);self.assertIsNone(sanitized.description)

    def test_native_orchestrator_unknown_is_sealed_and_never_evaluated(self):
        task=N.get_tasks()[0];folder=self.temp/'case';sanitized=inference_task(task);agent,user=participants(sanitized,N.get_environment())
        save(folder/'INFERENCE_TASK.json',sanitized.model_dump(mode='json'));save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
        protocol=dict(max_calls_per_case=10,max_total_tokens_per_case=1000000,max_output_tokens=2048,max_calls_by_role=dict(agent=4,user=4,judge=2),max_steps=20,max_errors=10,seed=300)
        with self.responses([urllib.error.URLError(TimeoutError())]),patch.object(API,'evaluate_simulation',side_effect=AssertionError('Must not score unknown')):
            record=run_one(folder,task,protocol)
        self.assertEqual(record['status'],'transport_stopped');self.assertEqual(record['physical_calls'],1)
        self.assertGreater(record['unknown_reserved_tokens'],0);self.assertTrue((folder/'LAST_TRAJECTORY.json').exists())
        self.assertFalse((folder/'EVALUATED_SIMULATION.json').exists())

    def test_full_native_seal_precedes_real_environment_evaluator(self):
        task=next(task for task in N.get_tasks() if not task.evaluation_criteria.nl_assertions)
        folder=self.temp/'case';sanitized=inference_task(task);agent,user=participants(sanitized,N.get_environment())
        save(folder/'INFERENCE_TASK.json',sanitized.model_dump(mode='json'));save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
        protocol=dict(max_calls_per_case=10,max_total_tokens_per_case=1000000,max_output_tokens=2048,max_calls_by_role=dict(agent=4,user=4,judge=2),max_steps=20,max_errors=10,seed=300)
        real=API.evaluate_simulation
        def observed_evaluator(**kwargs):
            self.assertTrue((folder/'TRAJECTORY_FROZEN.json').exists());return real(**kwargs)
        with self.responses([self.text('###STOP###')]),patch.object(API,'evaluate_simulation',side_effect=observed_evaluator):record=run_one(folder,task,protocol)
        self.assertEqual(record['status'],'scored');self.assertEqual(record['reward'],0)
        self.assertTrue((folder/'EVALUATED_SIMULATION.json').exists());self.assertEqual(record['physical_calls'],1)

    def test_reservation_includes_large_schemas_and_rejects_unmatched_tool_result(self):
        provider=HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message'))
        req=dict(messages=[dict(role='user',content='Hello')],tools=[dict(type='function',function=dict(name='x',description='a'*5000,parameters=dict(type='object')))])
        _,large=provider.prepare(req);_,small=provider.prepare(dict(messages=req['messages']))
        self.assertGreater(large-small,5000)
        with self.assertRaises(ValueError):provider.prepare(dict(messages=[dict(role='tool',content='x',tool_call_id='missing')]))


if __name__=='__main__':unittest.main()
