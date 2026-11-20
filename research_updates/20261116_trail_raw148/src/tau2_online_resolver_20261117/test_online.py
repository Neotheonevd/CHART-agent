import unittest
from online_agent import *


class Stub:
    def __init__(self):self.calls=[]
    def generate(self,model,messages,tools=None,**kwargs):
        self.calls.append(wire_messages(messages))
        return N.messages.AssistantMessage(role='assistant',content='Continue ordinary native conversation.')


class Tests(unittest.TestCase):
    def setUp(self):
        self.env=N.get_environment();self.agent=OnlineResolver(tools=self.env.get_tools(),domain_policy=self.env.get_policy(),llm='deepseek-flash',llm_args={'audit_role':'agent'})
        self.stub=Stub();ROUTER.current=self.stub
    def tearDown(self):ROUTER.current=None
    def test_original_initial_prompt_and_request_preserved(self):
        base=API.LLMAgent(tools=self.env.get_tools(),domain_policy=self.env.get_policy(),llm='deepseek-flash',llm_args={'audit_role':'agent'})
        self.assertEqual(self.agent.system_prompt,base.system_prompt)
        msg=N.messages.UserMessage(role='user',content='Please help with my service.')
        self.agent.generate_next_message(msg,self.agent.get_init_state());candidate=self.stub.calls[-1]
        base.generate_next_message(msg,base.get_init_state());self.assertEqual(candidate,self.stub.calls[-1]);self.assertIsNone(self.agent.resolver)
    def test_late_lookup_triggers_once_and_native_repairs_remain_model_choices(self):
        state=self.agent.get_init_state()
        _,state=self.agent.generate_next_message(N.messages.UserMessage(role='user',content='Please help'),state)
        user=N.messages.UserMessage(role='user',content='My number is 7772223333.')
        request=N.messages.AssistantMessage(role='assistant',tool_calls=[N.messages.ToolCall(id='native_lookup',name='get_customer_by_phone',arguments={'phone_number':'7772223333'})])
        state.messages.extend([user,request])
        reply=N.messages.ToolMessage(role='tool',id='native_lookup',content=canonical({'customer_id':'C9','line_ids':['LA','LB']}))
        action,state=self.agent.generate_next_message(reply,state);self.assertEqual(action.tool_calls[0].name,'get_customer_by_phone')
        before=len(self.stub.calls)
        for data in ({'customer_id':'C9','line_ids':['LA','LB']},{'line_id':'LA','phone_number':'7772220000'},{'line_id':'LB','phone_number':'7772223333'}):
            tc=action.tool_calls[0]
            action,state=self.agent.generate_next_message(N.messages.ToolMessage(role='tool',id=tc.id,content=canonical(data)),state)
        self.assertEqual(self.agent.audit_record()['resolution']['target_line_id'],'LB')
        self.assertEqual(self.agent.serial,3);self.assertEqual(len(self.stub.calls),before+1)
        self.assertEqual(len(state.system_messages),2)
        self.agent.generate_next_message(N.messages.UserMessage(role='user',content='Thanks'),state)
        self.assertEqual(self.agent.serial,3);self.assertEqual(len(state.system_messages),2)
    def test_multiple_numbers_defer_without_acquisition(self):
        state=self.agent.get_init_state();self.agent.generate_next_message(N.messages.UserMessage(role='user',content='7772223333 or 7772224444'),state)
        self.assertIsNone(self.agent.resolver);self.assertEqual(self.agent.serial,0)


if __name__=='__main__':unittest.main()
