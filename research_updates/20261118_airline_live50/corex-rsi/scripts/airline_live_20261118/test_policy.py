import json
import unittest
from unittest.mock import patch

from agent_policy import FALLBACK, MODEL, MODES, ReviewedAgent, get_environment, native


class ReviewTest(unittest.TestCase):
    def test_review_precedes_dispatch_and_keeps_only_admitted_messages(self):
        msg = native.N.messages
        env = get_environment()
        tool = "update_reservation_flights"
        args = {"reservation_id": "R", "cabin": "basic_economy", "flights": [{"flight_number": "B", "date": "2024-05-15"}]}
        old = {"reservation_id": "R", "cabin": "basic_economy", "flights": [{"flight_number": "A", "date": "2024-05-15"}]}
        seen = msg.ToolCall(id="lookup", name="get_reservation_details", arguments={"reservation_id": "R"})
        blocked = msg.ToolCall(id="write", name=tool, arguments=args)
        new = msg.ToolCall(id="read", name="get_reservation_details", arguments=seen.arguments)
        proposal = msg.AssistantMessage(role="assistant", tool_calls=[blocked])
        for mode in MODES[1:]:
            for extra in ([], [new]):
                agent = ReviewedAgent(mode=mode, tools=env.get_tools(), domain_policy=env.get_policy(), llm=MODEL)
                state = agent.get_init_state()
                state.messages.append(msg.AssistantMessage(role="assistant", tool_calls=[seen]))
                observation = msg.ToolMessage(id="lookup", content=json.dumps(old), role="tool", requestor="assistant", error=False)
                revision = msg.AssistantMessage(role="assistant", tool_calls=[blocked.model_copy(update={"id": "retry"}), *extra])
                with patch("tau2.agent.llm_agent.generate", return_value=proposal), patch.object(
                        native.ROUTER, "generate", return_value=revision) as review:
                    emitted, state = agent.generate_next_message(observation, state)
                review_prompt = review.call_args.args[1][0].content
                self.assertEqual("Prior message indices" in review_prompt, mode == "evidence")
                self.assertNotIn("Private pre-dispatch review", state.system_messages[0].content)
                self.assertTrue(agent.intervention["repeated_identical_write"])
                self.assertEqual(emitted.tool_calls, extra or None)
                self.assertEqual(emitted.content, None if extra else FALLBACK)
                self.assertIs(state.messages[-1], emitted)
                self.assertEqual(len(state.messages), 3)


if __name__ == "__main__":
    unittest.main()
