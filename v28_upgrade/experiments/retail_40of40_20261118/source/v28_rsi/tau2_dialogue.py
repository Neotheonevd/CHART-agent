"""CERI's v4 follow-up in τ²'s official half-duplex agent interface.

The agent sees the same conversation and assistant tools as the standard agent.
Device checks are requests to the user and there is no environment replay.
"""

import json
import re
from dataclasses import dataclass, replace
from uuid import uuid4

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolCall, ToolMessage, UserMessage


VERIFY = "Please try sending a picture message again and tell me whether it went through."
MMS = re.compile(r"\b(?:mms|picture messages?|photo messages?)\b", re.I)
STILL_FAILS = re.compile(
    r"\b(?:still (?:can(?:not|'t) send|does(?: not|n't) work|fail(?:s|ed)?|not working)|"
    r"(?:can(?:not|'t)|could(?: not|n't)) send|(?:did not|didn't|won't) (?:go through|send|work)|(?:sending|message) failed)\b", re.I
)
PHONE = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")


@dataclass(frozen=True)
class DialoguePolicy:
    contrast: bool = True
    planner_experience: bool = True
    component_experience: bool = True
    followup: bool = True
    evolving: bool = False


FULL = DialoguePolicy()
PROFILES = {
    "ceri_dialogue_v4": FULL,
    "ceri_dialogue_fixed": replace(FULL, planner_experience=False),
    "ceri_dialogue_contrast_off": replace(FULL, contrast=False),
    "ceri_dialogue_planner_off": replace(FULL, planner_experience=False),
    "ceri_dialogue_component_off": replace(FULL, component_experience=False),
    "ceri_dialogue_no_followup": replace(FULL, followup=False),
    "ceri_dialogue_evolving": replace(FULL, evolving=True),
    "ceri_dialogue_evolving_contrast_off": replace(FULL, evolving=True, contrast=False),
    "ceri_dialogue_evolving_planner_off": replace(FULL, evolving=True, planner_experience=False),
    "ceri_dialogue_evolving_component_off": replace(FULL, evolving=True, component_experience=False),
}


def receipt_value(body):
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body


def actions_and_receipts(history):
    calls, receipts = {}, []
    for idx, message in enumerate(history):
        if isinstance(message, AssistantMessage):
            calls.update({call.id: call for call in message.tool_calls or ()})
        elif isinstance(message, ToolMessage) and message.id in calls and not message.error and message.requestor == "assistant":
            receipts.append((idx, calls[message.id], message.content or ""))
    return calls, receipts


def verified_line(history, receipts):
    phones = {phone for message in history if isinstance(message, UserMessage)
              for phone in PHONE.findall(message.content or "")}
    if len(phones) != 1:
        return None
    phone = next(iter(phones))
    customer = next((receipt_value(body) for _, call, body in reversed(receipts)
                     if call.name == "get_customer_by_phone" and call.arguments.get("phone_number") == phone), None)
    if not isinstance(customer, dict) or customer.get("phone_number") != phone:
        return None
    account, candidates = customer.get("customer_id"), customer.get("line_ids")
    if not isinstance(account, str) or not isinstance(candidates, list):
        return None
    found = {line["line_id"] for _, call, body in receipts if call.name == "get_details_by_id"
             and isinstance(line := receipt_value(body), dict) and line.get("phone_number") == phone
             and isinstance(line.get("line_id"), str) and line["line_id"] in candidates
             and line["line_id"] == call.arguments.get("id")}
    if len(found) != 1:
        return None
    return {"customer_id": account, "line_id": next(iter(found))}


def next_repair_action(history, policy, tool_names):
    users = [message.content or "" for message in history if isinstance(message, UserMessage)]
    if not any(MMS.search(text) for text in users):
        return None, None
    _, receipts = actions_and_receipts(history)
    target = verified_line(history, receipts)
    roaming = [(idx, call, body) for idx, call, body in receipts if call.name in {"enable_roaming", "disable_roaming"}
               and target is not None and call.arguments == target]
    if not roaming or roaming[-1][1].name != "enable_roaming" or receipt_value(roaming[-1][2].strip()) != "Roaming enabled successfully":
        common = ("Verify the customer's affected line and ask for the device roaming state before choosing a fix. "
                  "Use only the permitted actions and domain policy.")
        comparison = ("Compare two explanations. If carrier roaming is blocked, the affected line receipt should show that the feature is disabled. "
                      "If the device setting is the blocker, the customer should report it off while the carrier line is enabled. ")
        return None, (comparison if policy.contrast else "") + common
    position = roaming[-1][0]
    if not policy.followup:
        return None, None
    checked = next((idx for idx, message in enumerate(history) if idx > position
                    and isinstance(message, AssistantMessage) and message.content == VERIFY), None)
    if policy.planner_experience:
        if checked is None:
            return ("message", VERIFY), None
        replies = [(idx, message.content or "") for idx, message in enumerate(history)
                   if idx > checked and isinstance(message, UserMessage)]
        if not replies:
            return None, None
        latest = replies[-1][1].replace("’", "'")
        if policy.evolving and policy.component_experience:
            from v28_rsi.tau2_dialogue_learning import ACTIVE, known_failure
            failure = known_failure(latest, ACTIVE.get())
        else:
            failure = bool(STILL_FAILS.search(latest))
        if not failure:
            return None, None

    if any(isinstance(message, AssistantMessage) and any(call.name == "get_data_usage" for call in message.tool_calls or ())
           for message in history[position + 1:]):
        return None, ("Keep the verified roaming change. Use the latest line usage receipt to resolve the remaining issue under the domain policy. "
                      "Ask the user to confirm the final MMS result.")
    if policy.component_experience and "get_data_usage" in tool_names:
        return ("tool", target), None
    return None, ("Keep the verified roaming change. The next check is the affected line's data balance. Confirm the account and exact line from "
                  "customer and tool evidence before reading usage. Ask the user to check phone-side settings when needed.")


class CeriDialogueAgent(LLMAgent):
    def __init__(self, *, tools, domain_policy, llm, llm_args, policy):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.policy = policy
        self.tool_names = {tool.name for tool in tools}

    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        action, hint = next_repair_action([*state.messages, *incoming], self.policy, self.tool_names)
        if action:
            kind, payload = action
            response = (AssistantMessage(role="assistant", content=payload) if kind == "message" else
                        AssistantMessage(role="assistant", tool_calls=[ToolCall(id=uuid4().hex,
                            name="get_data_usage", arguments=payload, requestor="assistant")]))
            state.messages.extend((*incoming, response))
            return response, state
        if hint is None:
            return super().generate_next_message(message, state)
        original = state.system_messages
        state.system_messages = [*original, SystemMessage(role="system", content=hint)]
        try:
            return super().generate_next_message(message, state)
        finally:
            state.system_messages = original


def register():
    from tau2.registry import registry

    def factory(policy):
        def create(tools, domain_policy, llm, llm_args, **_):
            return CeriDialogueAgent(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, policy=policy)
        return create

    for name, policy in PROFILES.items():
        registry.register_agent_factory(factory(policy), name)
