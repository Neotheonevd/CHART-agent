"""Carry verified account repairs through the rest of a Telecom dialogue."""

import re

from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, UserMessage

from v28_rsi.tau2_dialogue import actions_and_receipts
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, QUESTIONS
from v28_rsi.tau2_dialogue_recovery_actor import RecoveryAgent
from v28_rsi.tau2_dialogue_stopping import ACCOUNT_CHANGES, PHONE_CHECK
from v28_rsi.tau2_directional_learning import PlannerExperience, final_feedback, repair_state
from v28_rsi.tau2_pre_escalation_check import EXPLICIT_TRANSFER, next_check


# The official can_send_mms tool uses the app identified by "messaging".
PERMISSION_CHECK = ('Please run check_app_permissions with app_name="messaging" '
                    'and tell me whether SMS and storage permissions are granted.')
APP_NOT_FOUND = re.compile(r"app.{0,100}(?:not found|isn.t found|couldn.t find)|"
                           r"(?:not found|couldn.t find).{0,40}(?:messaging|app)", re.I | re.S)
CONTRARY = re.compile(r"(?:out of|no more|used up|exhausted).{0,28}(?:quota|data|allowance)|"
                      r"(?:quota|allowance).{0,28}(?:exhausted|used up)", re.I)


def reuse_credit(history, stream):
    if not stream.planner_enabled or "reuse_quota" not in stream.diagnostic_routes.get("verified_line", {}):
        return None
    state = repair_state(history)
    if state.revision.goal != "mms" or state.revision.outcome != "failed" or not state.line:
        return None
    receipt = state.projected_quota
    if receipt is None and state.quota and state.quota[-1][1] == "available":
        # Keep credit for a rechecked refuel as well as a projected one.
        last_change = next((turn for turn, value in reversed(state.quota) if value == "changed"), None)
        if last_change is not None:
            receipt = (state.quota[-1][0], "available")
    if receipt is None:
        return None
    _, calls = actions_and_receipts(history)
    if any(turn > receipt[0] and call.name in ACCOUNT_CHANGES
           and all(call.arguments.get(key) == value for key, value in state.line.items())
           for turn, call, _ in calls):
        return None
    if any(isinstance(m, UserMessage) and m.content and CONTRARY.search(m.content)
           for m in history[receipt[0]+1:]):
        return None
    return receipt[0], state.line


def repair_application_question(history, reply):
    if reply.content == QUESTIONS["permissions"]:
        return AssistantMessage(role="assistant", content=PERMISSION_CHECK)
    if not any(c.name == "transfer_to_human_agents" for c in reply.tool_calls or ()):
        return reply
    user_text = [m.content for m in history if isinstance(m, UserMessage) and m.content]
    if any(EXPLICIT_TRANSFER.search(text) for text in user_text):
        return reply
    for turn in range(len(history)-1, 0, -1):
        message = history[turn]
        if not isinstance(message, UserMessage) or not APP_NOT_FOUND.search(message.content or ""):
            continue
        # Retry only if the failed request was ambiguous. A failed bound
        # request goes back to the official policy rather than looping.
        request = next((m for m in reversed(history[:turn]) if isinstance(m, AssistantMessage)), None)
        if request and request.content == QUESTIONS["permissions"] and not any(
            isinstance(m, AssistantMessage) and m.content == PERMISSION_CHECK for m in history[turn+1:]
        ):
            return AssistantMessage(role="assistant", content=PERMISSION_CHECK)
        break
    return reply


def replace_redundant_quota(history, reply, credit):
    source, line = credit
    calls = reply.tool_calls or ()
    if len(calls) != 1 or calls[0].name != "get_data_usage" or calls[0].arguments != line:
        return reply
    if any(isinstance(m, UserMessage) and EXPLICIT_TRANSFER.search(m.content or "") for m in history):
        return reply
    # Match the old policy's next diagnostic step once quota has been read.
    # Avoid moving an app check ahead of the phone/network check.
    if not any(isinstance(m, AssistantMessage) and m.content == PHONE_CHECK
               for m in history[source+1:]):
        return AssistantMessage(role="assistant", content=PHONE_CHECK)
    candidate = next_check(history)
    if candidate:
        return AssistantMessage(role="assistant", content=candidate["question"])
    return reply


class PersistentRepairAgent(RecoveryAgent):
    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        history = [*state.messages, *incoming]
        stream = ACTIVE.get()
        credit = reuse_credit(history, stream) if stream and stream.profile == self.profile else None
        system = state.system_messages
        if credit:
            state.system_messages = [*system, SystemMessage(
                role="system", content="The verified line has usable data allowance after a confirmed refuel. "
                "Preserve this repair. Continue diagnosing the failed MMS goal with other public evidence. "
                "Recheck quota only if new observations contradict the account evidence or no other check is available.",
            )]
        try:
            reply, result = super().generate_next_message(message, state)
        finally:
            state.system_messages = system
        updated = replace_redundant_quota(history, reply, credit) if credit else reply
        updated = repair_application_question(history, updated)
        if updated is not reply:
            result.messages[-1] = updated
            if credit and reply.tool_calls and reply.tool_calls[0].name == "get_data_usage":
                stream.execution.append({"decision": "reuse_account_evidence",
                                         "planner_used": True, "avoided_probe": "quota",
                                         "source_turn": credit[0], "replacement": updated.content})
        return updated, result


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return PersistentRepairAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                         llm_args=llm_args, profile=profile)

        registry.register_agent_factory(create, profile)
