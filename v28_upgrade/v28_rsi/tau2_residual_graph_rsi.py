"""Use cross-trajectory repair receipts to prioritize a remaining supported cause."""

import re

from tau2.data_model.message import AssistantMessage, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import actions_and_receipts, receipt_value
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, visible_messages
from v28_rsi.tau2_graph_commitment import CommitmentAgent, PlannerExperience as CommitmentExperience
from v28_rsi.tau2_graph_commitment import apn_commitments, final_feedback as commitment_feedback
from v28_rsi.tau2_pending_blockers import REQUESTS, before_handoff, blocker_graph
from v28_rsi.tau2_pre_escalation_check import next_check


TOOLS = {"roaming": "toggle_roaming", "wifi_calling": "toggle_wifi_calling"}
NO_LINK = re.compile(r"\b(?:no (?:cellular service|signal)|sim(?: card)?(?: status)?\s*(?::|is)?\s*(?:missing|not detected)|"
                     r"(?:mobile )?data(?: is)? (?:off|disabled))\b", re.I)
LINK = re.compile(r"\b(?:excellent|strong|poor|good) (?:cellular )?signal\b|"
                  r"\bcellular connection\s*(?::|is)?\s*connected\b", re.I)


def roaming_dependencies(history):
    """Distinguish carrier provisioning from the phone toggle and its prerequisites."""
    state = repair_state(history)
    _, receipts = actions_and_receipts(history)
    carrier = None
    for turn, call, body in receipts:
        observed = receipt_value(body)
        if not state.line:
            break
        if (call.name == "get_details_by_id" and call.arguments.get("id") == state.line["line_id"]
                and isinstance(observed, dict) and observed.get("line_id") == state.line["line_id"]
                and type(observed.get("roaming_enabled")) is bool):
            carrier = (turn, observed["roaming_enabled"])
        elif call.arguments == state.line and observed in ("Roaming enabled successfully",
                                                            "Roaming disabled successfully"):
            carrier = (turn, observed == "Roaming enabled successfully")
    network = None
    for turn, message in enumerate(history):
        if not isinstance(message, UserMessage) or not message.content:
            continue
        if NO_LINK.search(message.content):
            network = (turn, False)
        elif LINK.search(message.content):
            network = (turn, True)
    return {"carrier": carrier, "network": network}


def graph_decision(history, eligible=TOOLS):
    """A failed retest reopens the goal while the earlier local repair remains valid."""
    if not history or not isinstance(history[-1], UserMessage):
        return None
    state = repair_state(history)
    if state.revision.retest != len(history) - 1 or state.revision.outcome != "failed":
        return None
    known = before_handoff(history)
    if not known or known[0] not in eligible:
        return None
    route, source, _ = known
    apn = next((edge.completed for edge in reversed(apn_commitments(history))
                if edge.completed is not None and edge.completed < state.revision.retest), None)
    quota = state.projected_quota[0] if state.projected_quota else None
    local = [(turn, name) for name, turn in (("apn", apn), ("quota", quota))
             if turn is not None and turn < state.revision.retest]
    if not local:
        return None
    receipt, preserved = max(local)
    alternative = next_check(history)
    return {"target": route, "action": REQUESTS[route], "failed_retest": state.revision.retest,
            "blocker_source": source["source_turn"], "travel_source": source["travel_source"],
            "preserved_repair": preserved, "repair_receipt": receipt,
            "alternative_check": alternative["check"] if alternative else None}


def observed_switches(history):
    """Bind the changed local state to the actual corrective request."""
    for turn, message in enumerate(history):
        if not isinstance(message, AssistantMessage) or not message.content:
            continue
        for route, tool in TOOLS.items():
            if tool not in message.content:
                continue
            for end in range(turn - 1, -1, -1):
                if not isinstance(history[end], UserMessage):
                    continue
                state = repair_state(history[:end + 1])
                if state.revision.retest == end:
                    opportunity = graph_decision(history[:end + 1], (route,))
                    break
            else:
                continue
            if not opportunity or turn - end > 10:
                continue
            prior = blocker_graph(history[:turn])["latest"].get(route)
            if not prior or prior[1] != "blocked":
                continue
            response = next((i for i in range(turn + 1, len(history))
                             if isinstance(history[i], (AssistantMessage, UserMessage))
                             and history[i].content), None)
            if response is None or not isinstance(history[response], UserMessage):
                continue
            outcome = blocker_graph(history[:response + 1])["latest"].get(route)
            if outcome and outcome[0] == response:
                yield dict(opportunity, requested=turn, observed=response, outcome=outcome[1])


def final_feedback(messages):
    history = visible_messages(messages)
    return dict(commitment_feedback(history), residual_switches=list(observed_switches(history)))


class PlannerExperience(CommitmentExperience):
    def __init__(self, profile):
        super().__init__(profile)
        self.switch_examples = {}
        self.active_switches = {}

    @property
    def policy_hash(self):
        return digest({"base": super().policy_hash, "residual_switches": self.active_switches})

    def observe(self, index, feedback):
        super().observe(index, feedback)
        if not self.planner_enabled:
            return
        for row in feedback.get("residual_switches", ()):
            route = row["target"]
            witnesses = self.switch_examples.setdefault(route, {})
            witnesses.setdefault(index, row)
            supports = sorted(task for task, event in witnesses.items() if event["outcome"] == "clear")
            contradicts = [event for event in witnesses.values() if event["outcome"] == "blocked"]
            active = route in self.active_switches
            admissible = len(supports) >= 2 and not contradicts
            if active == admissible:
                continue
            parent = self.policy_hash
            if admissible:
                self.active_switches[route] = supports
            else:
                del self.active_switches[route]
            self.lineage.append({"task": index, "route": route, "layer": "graph_switch",
                                 "state": "activated" if admissible else "reverted",
                                 "parent": parent, "successor": self.policy_hash})


class ResidualGraphAgent(CommitmentAgent):
    require_roaming_dependencies = False

    def generate_next_message(self, message, state):
        stream = ACTIVE.get()
        if isinstance(message, UserMessage) and stream and stream.profile == self.profile and stream.active_switches:
            if decision := graph_decision([*state.messages, message], stream.active_switches):
                if decision["target"] == "roaming" and self.require_roaming_dependencies:
                    prerequisites = roaming_dependencies([*state.messages, message])
                    decision["prerequisites"] = prerequisites
                    if not all(node and node[1] for node in prerequisites.values()):
                        stream.execution.append(dict(decision, decision="defer_graph_switch"))
                        return super().generate_next_message(message, state)
                action = AssistantMessage(role="assistant", content=decision["action"])
                stream.execution.append(dict(decision, decision="apply_graph_switch", planner_used=True,
                                             witness_tasks=stream.active_switches[decision["target"]]))
                state.messages.extend((message, action))
                return action, state
        return super().generate_next_message(message, state)


class GuardedResidualAgent(ResidualGraphAgent):
    require_roaming_dependencies = True
