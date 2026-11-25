"""Resolve the missing edge before attributing a failed MMS retest to carrier roaming."""

from tau2.data_model.message import AssistantMessage, SystemMessage, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import actions_and_receipts, receipt_value
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, QUESTIONS, visible_messages
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_pending_blockers import blocker_graph
from v28_rsi.tau2_pre_escalation_check import EXPLICIT_TRANSFER
from v28_rsi.tau2_residual_graph_rsi import (
    GuardedResidualAgent, PlannerExperience as ResidualExperience, roaming_dependencies,
)
from v28_rsi.tau2_residual_graph_rsi import final_feedback as residual_feedback


ROUTE = "resolve_carrier_roaming_scope"


def carrier_gap(history):
    """Carrier disabled matters only when the verified line is used abroad."""
    if not history or not isinstance(history[-1], UserMessage):
        return None
    if any(isinstance(m, UserMessage) and EXPLICIT_TRANSFER.search(m.content or "") for m in history):
        return None
    state = repair_state(history)
    if state.revision.goal != "mms" or state.revision.outcome != "failed" or not state.line:
        return None
    facts = blocker_graph(history)["latest"]
    travel, phone = facts.get("travel"), facts.get("roaming")
    dependencies = roaming_dependencies(history)
    carrier, network = dependencies["carrier"], dependencies["network"]
    if not (carrier and carrier[1] is False and network and network[1] and phone and phone[1] == "clear"):
        return None
    asked = next((turn for turn, message in enumerate(history)
                  if turn > carrier[0] and isinstance(message, AssistantMessage)
                  and message.content == QUESTIONS["travel"]), None)
    retest = state.revision.retest
    if travel and travel[1] == "home":
        return None
    if travel and travel[1] == "abroad" and (retest == len(history) - 1 or travel[0] == len(history) - 1):
        action = "carrier_supported"
    elif travel is None and asked is None and retest == len(history) - 1:
        action = "ask_travel"
    else:
        return None
    return {"target": ROUTE, "action": action, "line": state.line["line_id"], "carrier_source": carrier[0],
            "network_source": network[0], "phone_source": phone[0], "travel_source": travel[0] if travel else None,
            "failed_retest": retest}


def carrier_witness(history):
    """A public account intervention validates the carrier node, irrespective of final reward."""
    _, receipts = actions_and_receipts(history)
    for turn, call, response in receipts:
        if call.name != "enable_roaming" or receipt_value(response) != "Roaming enabled successfully":
            continue
        prefix = history[:turn]
        earlier = roaming_dependencies(prefix)["carrier"]
        line = repair_state(prefix).line
        travel = blocker_graph(prefix)["latest"].get("travel")
        if earlier and earlier[1] is False and travel and travel[1] == "abroad" and call.arguments == line:
            return {"before": earlier[0], "receipt": turn, "travel": travel[0]}
    return None


def final_feedback(messages):
    history = visible_messages(messages)
    return dict(residual_feedback(history), carrier_witness=carrier_witness(history))


class PlannerExperience(ResidualExperience):
    def __init__(self, profile):
        super().__init__(profile)
        self.carrier_witnesses = {}
        self.carrier_validated = False

    @property
    def policy_hash(self):
        return digest({"base": super().policy_hash, ROUTE: self.carrier_validated})

    def observe(self, index, feedback):
        super().observe(index, feedback)
        witness = feedback.get("carrier_witness")
        if not self.planner_enabled or witness is None:
            return
        self.carrier_witnesses[index] = witness
        if len(self.carrier_witnesses) >= 2 and not self.carrier_validated:
            parent = self.policy_hash
            self.carrier_validated = True
            self.lineage.append({"layer": "graph_gap", "route": ROUTE, "state": "activated",
                                 "task": index, "parent": parent, "successor": self.policy_hash})


class GapResidualAgent(GuardedResidualAgent):
    def generate_next_message(self, message, state):
        stream = ACTIVE.get()
        if not (isinstance(message, UserMessage) and stream
                and stream.profile == self.profile and stream.carrier_validated):
            return super().generate_next_message(message, state)
        decision = carrier_gap([*state.messages, message])
        if not decision:
            return super().generate_next_message(message, state)
        stream.execution.append(dict(decision, decision="apply_graph_gap", planner_used=True,
                                     witness_tasks=sorted(stream.carrier_witnesses)))
        if decision["action"] == "ask_travel":
            reply = AssistantMessage(role="assistant", content=QUESTIONS["travel"])
            state.messages.extend((message, reply))
            return reply, state
        saved = state.system_messages
        state.system_messages = [*saved, SystemMessage(
            role="system", content="Public evidence reports that the user is abroad and phone roaming is on, "
            "but carrier roaming is disabled on the verified affected line. Check this unresolved prerequisite "
            "with the normal Telecom policy, obtain any required confirmation, and retest after any change.")]
        try:
            return super().generate_next_message(message, state)
        finally:
            state.system_messages = saved
