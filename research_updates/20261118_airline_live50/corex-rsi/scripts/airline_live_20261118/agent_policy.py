"""Reconsider one proposed airline write before it reaches the native environment."""

from datetime import datetime
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT.parent / "ceri-research"
BRIDGE = ARCHIVE / "src/tau2_native_live_20261116"
sys.path[:0] = [str(BRIDGE), str(ROOT / "scripts")]
import run_native as native
from airline_prefix_guard import Guard, study

from tau2.domains.airline.environment import get_environment, get_tasks


MODEL = "deepseek-flash"
MODES = ("native", "evidence", "neutral")
ALTERNATIVES = {
    "itinerary": "The observed reservation is basic economy and the proposed write changes the flight itinerary. A cabin-only change is a different case.",
    "departure": "A previously returned status for an original flight on this reservation indicates that it is flying or has landed. Check the policy for this cancellation or cabin change.",
    "eligibility": "The matching reservation, customer or flight records cited below exclude the registered eligibility routes for this cancellation or compensation. Check the specific policy conditions.",
}
FALLBACK = "I haven't submitted that change. Would you like me to look into a permitted alternative?"


def brief(call):
    return {"name": call.name, "arguments": call.arguments}


def replacement_message(revised, blocked):
    """Keep independent revised calls and suppress an immediate identical resubmission."""
    matches = [call for call in revised.tool_calls or [] if brief(call) == blocked]
    if not matches:
        return revised, False
    remaining = [call for call in revised.tool_calls if brief(call) != blocked]
    emitted = revised.model_copy(update={"tool_calls": remaining or None,
                                         "content": None if remaining else FALLBACK})
    emitted.validate()
    return emitted, True


class ReviewedAgent(native.API.LLMAgent):
    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        clock = re.search(r"The current time is ([\d-]+ [\d:]+) EST\.", self.domain_policy)
        if not clock:
            raise ValueError("Missing policy clock")
        self.guard = Guard(datetime.fromisoformat(clock[1]), reduced=True)
        self.intervention = None

    def generate_next_message(self, message, state):
        proposed, state = super().generate_next_message(message, state)
        if self.intervention or not proposed.tool_calls:
            return proposed, state
        prefix = study.projection([m.model_dump(mode="json") for m in state.messages[:-1]])
        for ordinal, call in enumerate(proposed.tool_calls):
            draft = {"id": call.id, **brief(call)}
            receipt = self.guard.before_call(prefix, draft, ordinal)
            if receipt:
                break
        else:
            return proposed, state

        blocked = brief(call)
        instruction = (
            "\n\nPrivate pre-dispatch review. This proposed tool batch has not been sent: "
            + json.dumps([brief(c) for c in proposed.tool_calls], ensure_ascii=False)
            + ". Reconsider the next response using the original policy and the observed interaction. "
              "You may choose a permitted alternative, ask the user for clarification, or explain the available options. "
              "Do not tell the customer that an unexecuted action succeeded."
        )
        if self.mode == "evidence":
            for family, steps in sorted(receipt["evidence"].items()):
                instruction += " " + ALTERNATIVES[family] + " Prior message indices (zero-based): " + str(steps) + "."
        systems = list(state.system_messages)
        systems[0] = systems[0].model_copy(update={"content": systems[0].content + instruction})
        self.intervention = {"receipt": receipt, "draft": blocked, "batch_size": len(proposed.tool_calls)}
        revised = native.ROUTER.generate(self.llm, [*systems, *state.messages[:-1]],
                                         tools=self.tools, **self.llm_args)
        emitted, repeated = replacement_message(revised, blocked)
        state.messages[-1] = emitted
        self.intervention.update(repeated_identical_write=repeated,
                                 emitted_calls=[brief(c) for c in emitted.tool_calls or []])
        return emitted, state


def participants(safe_task, env, mode):
    opts = dict(tools=env.get_tools(), domain_policy=env.get_policy(), llm=MODEL,
                llm_args={"audit_role": "agent", "temperature": 0, "num_retries": 0})
    agent = native.API.LLMAgent(**opts) if mode == "native" else ReviewedAgent(mode=mode, **opts)
    try:
        user_tools = env.get_user_tools()
    except ValueError:
        user_tools = None
    user = native.API.UserSimulator(tools=user_tools, instructions=str(safe_task.user_scenario), llm=MODEL,
                                    llm_args={"audit_role": "user", "temperature": 0, "num_retries": 0})
    return agent, user
