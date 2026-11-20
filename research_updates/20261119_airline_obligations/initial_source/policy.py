"""Reconsider one declined, closing, or handoff proposal against customer consent and tool returns."""
import json
from pathlib import Path
import sys

import evidence

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "airline_live_20261118"))
import agent_policy as prior
from agent_policy import native

ARMS = ("native","evidence","neutral","without_authorization","without_status")


def active(signals, arm):
    return {} if arm == "native" else {k:v for k,v in signals.items() if arm != "without_" + k}


def prompt(signals, arm, proposed):
    draft = dict(text=proposed["content"], tools=[dict(name=c["name"],arguments=c["arguments"]) for c in proposed["tool_calls"]])
    text = ("\n\nPrivate pre-dispatch review. Your next proposed reply or tool call is shown below and has not been sent. "
            "Review the observed interaction and the original airline policy, then choose one next message or allowed tool call. "
            "Keep a justified denial or handoff if appropriate. Only change a reservation when permitted by the policy and explicitly confirmed by the customer. "
            "The user will see only your new message or the actual tool action.\nProposed next turn: " + json.dumps(draft,ensure_ascii=False))
    if arm == "neutral":
        return text
    if "authorization" in signals:
        s = signals["authorization"]
        text += (f"\nAt assistant message {s['offer']['index']} an action was proposed. The customer's response at message "
                 f"{s['authorization']['index']} expresses consent. The subsequent visible tool returns do not confirm {', '.join(s['operations'])}"
                 f" for the identified scope {s['reservation_ids']}. Recheck the exact details, any later change of mind, eligibility, and the actual tool receipt. "
                 "A mentioned action can be conditional or already resolved. Ask for any missing detail before acting.")
    if "status" in signals:
        s = signals["status"]
        legs = ", ".join(v["flight_number"]+" on "+v["date"] for v in s["unchecked"])
        text += (f"\nCustomer messages {s['disruption']['index']} and {s['request']['index']} describe a disruption and the requested help. "
                 f"The tool return at message {s['reservation']['index']} already identifies reservation {s['reservation_id']} and {legs}. "
                 "There is no observed matching flight-status return for these listed legs. If relevant, verify the correct segment with the available read tool. "
                 "A reported disruption alone does not establish a refund, compensation eligibility, or consent to change a booking.")
    return text


class ReviewedAgent(native.API.LLMAgent):
    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode
        self.intervention = None

    def generate_next_message(self, message, state):
        proposed, state = super().generate_next_message(message,state)
        if self.intervention:
            return proposed,state
        draft = evidence.slim(proposed.model_dump(mode="json"))
        prefix = [evidence.slim(m.model_dump(mode="json")) for m in state.messages[:-1]]
        reasons = active(evidence.detect(prefix,draft),self.mode)
        if not reasons:
            return proposed,state
        instruction = prompt(reasons,self.mode,draft)
        systems = list(state.system_messages)
        systems[0] = systems[0].model_copy(update={"content":systems[0].content+instruction})
        self.intervention = dict(reasons=reasons, before=len(prefix), draft=draft,
               instruction_sha256=evidence.fingerprint(instruction), prefix_sha256=native.digest(prefix))
        revised = native.ROUTER.generate(self.llm,[*systems,*state.messages[:-1]],tools=self.tools,**self.llm_args)
        state.messages[-1] = revised
        self.intervention["revision"] = evidence.slim(revised.model_dump(mode="json"))
        return revised,state


def participants(task, env, mode):
    original,user = prior.participants(task,env,"native")
    if mode == "native":
        return original,user
    return ReviewedAgent(mode=mode,tools=env.get_tools(),domain_policy=env.get_policy(),llm=prior.MODEL,
                         llm_args={"audit_role":"agent","temperature":0,"num_retries":0}), user
