"""Check an unverified account prerequisite before automatic escalation."""

import re

from tau2.data_model.message import AssistantMessage, UserMessage

from v28_rsi.tau2_dialogue import actions_and_receipts
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, tool_response
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_graph_gap_rsi import GapResidualAgent, roaming_dependencies
from v28_rsi.tau2_pending_blockers import blocker_graph
from v28_rsi.tau2_pre_escalation_check import EXPLICIT_TRANSFER


PERMISSIONS_PRESENT = re.compile(r"\b(?:has|granted|allowed)\b[^.!?\n]{0,80}\bsms\b[^.!?\n]{0,65}\bstorage\b"
                                 r"|\b(?:has|granted|allowed)\b[^.!?\n]{0,80}\bstorage\b[^.!?\n]{0,65}\bsms\b", re.I)
NONFACT = re.compile(r"\b(?:not|don't|doesn't|missing|never|if|will|should|might|didn't)\b", re.I)


def quota_gap(history):
    state = repair_state(history)
    revision = state.revision
    if revision.goal != "mms" or revision.outcome != "failed" or not state.line:
        return None
    reports = [(i, message.content) for i, message in enumerate(history)
               if isinstance(message, UserMessage) and message.content]
    if any(EXPLICIT_TRANSFER.search(text) for _, text in reports):
        return None
    attribution = blocker_graph(history)["latest"]
    travel = attribution.get("travel")
    if (travel and travel[1] != "home") or (not travel and revision.facts.get("travel", (None, None))[1] != "clear"):
        return None
    network = roaming_dependencies(history)["network"]
    if not network or not network[1]:
        return None
    apn = revision.facts.get("apn")
    if not apn or apn[1] != "clear":
        return None
    # The goal result is anchored after both permissions were observed granted.
    permission = next((i for i, text in reversed(reports)
                       if i < revision.retest and any(PERMISSIONS_PRESENT.search(clause)
                       and not NONFACT.search(clause) for clause in re.split(r"[.!?\n]+", text))), None)
    if permission is None:
        return None
    later = revision.facts.get("permissions")
    if later and later[0] > permission and later[1] == "blocked":
        return None
    issued, _ = actions_and_receipts(history)
    if any(call.name in ("get_data_usage", "refuel_data") and
           all(call.arguments.get(key) == value for key, value in state.line.items())
           for call in issued.values()):
        return None
    return {"target": "check_unverified_quota", "line": state.line,
            "permissions_source": permission, "apn_source": apn[0],
            "network_source": network[0], "failed_retest": revision.retest}


class QuotaGapAgent(GapResidualAgent):
    def generate_next_message(self, message, state):
        history = [*state.messages, message]
        reply, state = super().generate_next_message(message, state)
        if (isinstance(message, UserMessage) and "get_data_usage" in self.tool_names
                and any(call.name == "transfer_to_human_agents" for call in reply.tool_calls or ())):
            previous_check = quota_gap(history)
            if previous_check:
                reply = tool_response(("get_data_usage", previous_check["line"]))
                state.messages[-1] = reply
                ACTIVE.get().execution.append(dict(previous_check, decision="apply_quota_gap"))
        return reply, state
