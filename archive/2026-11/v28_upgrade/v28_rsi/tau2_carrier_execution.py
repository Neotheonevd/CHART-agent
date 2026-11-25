"""Close the carrier-roaming repair edge with a verified Telecom receipt."""

import re

from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage

from v28_rsi.tau2_dialogue import actions_and_receipts, receipt_value
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, tool_response
from v28_rsi.tau2_dialogue_stopping import USER_TEST
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_graph_gap_rsi import carrier_gap
from v28_rsi.tau2_quota_gap import QuotaGapAgent


DECLINES_ROAMING = re.compile(
    r"\b(?:do not|don't|won't|not to|never)\b[^.!?\n]{0,45}\b(?:enable|turn on|activate)\b"
    r"[^.!?\n]{0,32}\broaming\b|\b(?:keep|leave)\b[^.!?\n]{0,30}\broaming off\b", re.I,
)
ENABLED = ("Roaming enabled successfully", "Roaming was already enabled")


def pending_carrier_action(history):
    decision = carrier_gap(history)
    if not decision or decision["action"] != "carrier_supported":
        return None
    if any(isinstance(m, UserMessage) and DECLINES_ROAMING.search((m.content or "").replace("’", "'"))
           for m in history):
        return None
    line = repair_state(history).line
    calls, _ = actions_and_receipts(history)
    if any(call.name == "enable_roaming" and call.arguments == line for call in calls.values()):
        return None
    return dict(decision, arguments=line)


def confirmed_receipt(history, incoming, execution):
    issued, _ = actions_and_receipts(history)
    launched = {event["tool_call_id"] for event in execution
                if event.get("decision") == "execute_carrier_roaming"}
    for receipt in incoming:
        if not (isinstance(receipt, ToolMessage) and receipt.id in launched and not receipt.error
                and receipt.requestor == "assistant" and receipt_value(receipt.content) in ENABLED):
            continue
        call = issued.get(receipt.id)
        if call and call.name == "enable_roaming" and call.arguments == repair_state(history).line:
            return receipt.id
    return None


class CarrierExecutionAgent(QuotaGapAgent):
    def generate_next_message(self, message, state):
        stream = ACTIVE.get()
        if not (stream and stream.profile == self.profile and stream.carrier_validated):
            return super().generate_next_message(message, state)
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        if receipt := confirmed_receipt(state.messages, incoming, stream.execution):
            reply = AssistantMessage(role="assistant", content=(
                "International roaming is enabled on your line at no cost. " + USER_TEST["mms"]))
            state.messages.extend((*incoming, reply))
            stream.execution.append({"decision": "verify_carrier_roaming", "tool_call_id": receipt})
            return reply, state
        if "enable_roaming" in self.tool_names and (pending := pending_carrier_action([*state.messages, message])):
            reply = tool_response(("enable_roaming", pending["arguments"]))
            state.messages.extend((message, reply))
            stream.execution.append(dict(pending, decision="execute_carrier_roaming", planner_used=True,
                                         tool_call_id=reply.tool_calls[0].id))
            return reply, state
        return super().generate_next_message(message, state)
