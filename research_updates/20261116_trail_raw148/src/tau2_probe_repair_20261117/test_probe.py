import unittest
from probe_repair import *


class ProbeTests(unittest.TestCase):
    def test_first_turn_is_bounded_and_native_resumes(self):
        env=N.get_environment()
        for arm in ARMS:
            a=ProbeAgent(tools=env.get_tools(),domain_policy=env.get_policy(),arm=arm,llm='deepseek-flash',llm_args={})
            state=a.get_init_state();m=N.messages.UserMessage(role='user',content='Still not working.')
            answer,state=a.generate_next_message(m,state)
            self.assertEqual(answer.content,OPENERS[arm]);self.assertFalse(answer.is_tool_call());self.assertTrue(a.opened)
            second=N.messages.AssistantMessage(role='assistant',content='Native next turn')
            with patch.object(API.LLMAgent,'generate_next_message',return_value=(second,state)) as original:
                result,_=a.generate_next_message(m,state);self.assertEqual(result,second);original.assert_called_once()
    def test_opener_changes_no_state_and_no_direct_user_tools(self):
        self.assertIn('check_network_status',OPENERS['network_probe'])
        self.assertNotIn('toggle_roaming',OPENERS['network_probe'])
        self.assertTrue(all('do not change' in text for text in OPENERS.values()))


if __name__=='__main__':unittest.main()
