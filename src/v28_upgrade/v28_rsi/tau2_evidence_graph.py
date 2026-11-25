"""Evidence-graph RSI for the official Telecom assistant and user simulator."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from uuid import uuid4

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolCall, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import MMS, STILL_FAILS, VERIFY, actions_and_receipts, receipt_value, verified_line
from v28_rsi.tau2_dialogue_learning import RESOLVED, classify


CLARIFY = "Could you confirm whether the picture arrived?"
RETEST_AFTER_QUOTA = "Please try sending an MMS again now that the data balance has changed, and tell me whether it went through."
NETWORK = "Please check whether mobile data and data roaming are enabled on your phone, and tell me what you see."
DEVICE_OFF = re.compile(r"\b(?:mobile data|data roaming)(?: enabled)?\s*(?::|is|are)?\s*(?:off|disabled|no)\b", re.I)
DEVICE_ON = re.compile(r"\b(?:mobile data|data roaming)(?: enabled)?\s*(?::|is|are)?\s*(?:on|enabled|yes)\b", re.I)
ARMS = {"ceri_graph_a": (False, False), "ceri_graph_ab": (True, False), "ceri_graph_abc": (True, True)}
ACTIVE = ContextVar("tau2_evidence_graph_policy", default=None)


def quota_state(value, target):
    if not isinstance(value, dict) or value.get("line_id") != target["line_id"]:
        return None
    try:
        used, limit, extra = (Decimal(str(value.get(key))) for key in
                              ("data_used_gb", "data_limit_gb", "data_refueling_gb"))
    except InvalidOperation:
        return None
    if any(not x.is_finite() or x < 0 for x in (used, limit, extra)):
        return None
    return "exhausted" if used >= limit + extra else "available"


def user_status(text):
    text = text.replace("’", "'")
    if STILL_FAILS.search(text):
        return "failed"
    if RESOLVED.search(text) and not re.search(r"\b(?:not|never|hasn't|haven't|didn't)\b", text, re.I):
        return "resolved"
    return "unknown"


@dataclass
class Graph:
    line: dict
    carrier: int
    edges: list
    retest: int | None = None
    reports: tuple = ()
    quota: tuple | None = None
    quota_repair: int | None = None
    device: tuple | None = None
    attempted_quota: bool = False
    asked_device: bool = False
    asked_clarify: bool = False


def build_graph(history):
    """Bind edges to message positions visible to the assistant."""
    if not any(isinstance(m, UserMessage) and MMS.search(m.content or "") for m in history):
        return None
    issued, receipts = actions_and_receipts(history)
    target = verified_line(history, receipts)
    if not target:
        return None
    changes = [(i, call.name, receipt_value(text)) for i, call, text in receipts
               if call.arguments == target and call.name in {"enable_roaming", "disable_roaming"}]
    if not changes or changes[-1][1:] != ("enable_roaming", "Roaming enabled successfully"):
        return None
    carrier = changes[-1][0]
    graph = Graph(target, carrier, [{"type": "carrier_changed", "source": carrier}])
    after = list(enumerate(history[carrier + 1:], carrier + 1))
    graph.retest = next((i for i, m in after if isinstance(m, AssistantMessage) and m.content == VERIFY), None)
    graph.asked_clarify = any(isinstance(m, AssistantMessage) and m.content == CLARIFY for _, m in after)
    device_request = next((i for i, m in after if isinstance(m, AssistantMessage) and m.content == NETWORK), None)
    graph.asked_device = device_request is not None
    graph.attempted_quota = any(call.name == "get_data_usage" and call.arguments == target
                               for _, m in after if isinstance(m, AssistantMessage)
                               for call in m.tool_calls or () if call.id in issued)
    if graph.retest is not None:
        graph.reports = tuple((i, user_status(m.content), classify(m.content.replace("’", "'")))
                              for i, m in after if i > graph.retest and isinstance(m, UserMessage) and m.content)
        for i, state, pattern in graph.reports:
            if state == "unknown" and pattern is None:
                continue
            graph.edges.append({"type": "retest_report", "from": carrier, "test": graph.retest,
                                "source": i, "status": state, "pattern": pattern})
    for i, call, text in receipts:
        if i > carrier and call.name == "get_data_usage" and call.arguments == target:
            value = quota_state(receipt_value(text), target)
            if value:
                graph.quota = (i, value)
    if graph.quota:
        graph.edges.append({"type": "line_quota", "from": carrier, "source": graph.quota[0], "status": graph.quota[1]})
        for i, call, text in receipts:
            if (i > graph.quota[0] and call.name == "refuel_data"
                    and all(call.arguments.get(key) == value for key, value in target.items())
                    and isinstance(receipt_value(text), dict)
                    and "new_data_refueling_gb" in receipt_value(text)):
                graph.quota_repair = i
        if graph.quota_repair is not None:
            graph.edges.append({"type": "quota_repaired", "from": graph.quota[0], "source": graph.quota_repair})
            followup = next((i for i, m in after if i > graph.quota_repair
                             and isinstance(m, AssistantMessage) and m.content == RETEST_AFTER_QUOTA), None)
            if followup is not None:
                graph.edges.append({"type": "quota_retest_requested", "from": graph.quota_repair, "source": followup})
                outcome = next(((i, state) for i, state, _ in graph.reports
                                if i > followup and state != "unknown"), None)
                if outcome:
                    graph.edges.append({"type": "quota_retest_result", "from": graph.quota_repair,
                                        "test": followup, "source": outcome[0], "status": outcome[1]})
    if device_request is not None:
        for i, m in after:
            if i <= device_request or not isinstance(m, UserMessage) or not m.content:
                continue
            value = "disabled" if DEVICE_OFF.search(m.content) else "enabled" if DEVICE_ON.search(m.content) else None
            if value:
                graph.device = (i, value)
        if graph.device:
            graph.edges.append({"type": "device_status", "query": device_request,
                                "source": graph.device[0], "status": graph.device[1]})
    return graph


def feedback(graph):
    """Gold-free observations for two independently deployable experience layers."""
    if graph is None or not graph.reports:
        return None, {}
    first, status, pattern = graph.reports[0]
    cutoff = graph.quota_repair
    explicit = next(((i, state) for i, state, _ in graph.reports
                     if state != "unknown" and (cutoff is None or i < cutoff)), None)
    bottom = ((pattern, explicit[1] == "failed", first, explicit[0])
              if status == "unknown" and pattern and explicit else None)
    # A diagnostic edge is decisive only when its receipt verifies a residual
    # blocker. An absent lookup is missing feedback, never a negative outcome.
    outcomes = {}
    if explicit and explicit[1] == "failed":
        for route, edge, decisive in (("quota", graph.quota, "exhausted"),
                                      ("device", graph.device, "disabled")):
            if edge and edge[0] > explicit[0] and (cutoff is None or edge[0] < cutoff):
                outcomes[route] = {"hit": edge[1] == decisive, "source": edge[0], "retest": explicit[0]}
    return bottom, outcomes


class RepairExperience:
    """Publish only previously validated policies to the next dialogue."""

    def __init__(self, profile):
        self.profile = profile
        self.bottom_enabled, self.planner_enabled = ARMS[profile]
        self.bottom = set()
        self.drafts = {}
        self.lineage = []
        self.planner_evidence = defaultdict(list)
        self.planner_route = "quota"
        self.seen = set()
        self.execution = []

    @property
    def policy_hash(self):
        return digest({"bottom": sorted(self.bottom), "first_residual_check": self.planner_route})

    @contextmanager
    def dispatch(self):
        token = ACTIVE.set(self)
        try:
            yield self.policy_hash
        finally:
            ACTIVE.reset(token)

    def observe(self, index, graph):
        if index in self.seen:
            raise ValueError("A dialogue cannot validate its own successor or be counted twice")
        self.seen.add(index)
        bottom, routes = feedback(graph)
        if self.bottom_enabled and bottom:
            pattern, supports, first, confirmation = bottom
            if not supports and pattern in self.bottom:
                parent = self.policy_hash
                self.bottom.remove(pattern)
                self.lineage.append({"layer": "reader", "pattern": pattern, "task": index,
                                     "parent": parent, "state": "reverted", "successor": self.policy_hash})
            elif pattern not in self.bottom:
                if pattern in self.drafts:
                    draft = self.drafts[pattern]
                    draft["validation"].append({"task": index, "supports": supports,
                                                "report": first, "confirmation": confirmation})
                    if not supports or len(draft["validation"]) >= 2:
                        parent = self.policy_hash
                        if supports:
                            self.bottom.add(pattern)
                        self.lineage.append(dict(draft, state="activated" if supports else "rejected",
                                                 parent=parent, successor=self.policy_hash))
                        del self.drafts[pattern]
                elif supports:
                    prior = next((x for x in reversed(self.lineage) if x.get("pattern") == pattern), None)
                    self.drafts[pattern] = {"layer": "reader", "pattern": pattern, "created_on": index,
                                            "inherits": digest(prior) if prior else None, "validation": []}
        if self.planner_enabled and len(routes) == 2:
            # Use within-dialogue paired checks. Do not compare a route executed
            # on easy cases with another route executed only after failures.
            for route, receipt in routes.items():
                self.planner_evidence[route].append({"task": index, **receipt})
            a, b = (sum(x["hit"] for x in self.planner_evidence[r]) for r in ("quota", "device"))
            preferred = "device" if b >= a + 2 else "quota" if a >= b + 2 else self.planner_route
            if preferred != self.planner_route:
                parent = self.policy_hash
                self.planner_route = preferred
                self.lineage.append({"layer": "planner", "task": index, "state": "activated",
                                     "route": preferred, "parent": parent, "successor": self.policy_hash})

    def export(self):
        return {"policy": self.policy_hash, "active_reader": sorted(self.bottom), "route": self.planner_route,
                "drafts": self.drafts, "lineage": self.lineage, "planner_evidence": dict(self.planner_evidence),
                "execution": self.execution, "observed_tasks": sorted(self.seen)}


def next_step(graph, stream, tools):
    if graph is None:
        return None, None, "missing_carrier_edge"
    if graph.retest is None:
        return ("message", VERIFY), None, "missing_retest_edge"
    if not graph.reports:
        return None, None, "missing_user_report"
    if graph.quota_repair is not None and not any(
            edge["type"] == "quota_retest_requested" for edge in graph.edges):
        return ("message", RETEST_AFTER_QUOTA), None, "verify_quota_repair"
    _, state, pattern = next((report for report in reversed(graph.reports)
                              if report[1] != "unknown" or report[2] is not None), graph.reports[-1])
    if graph.quota_repair is not None and not any(
            edge["type"] == "quota_retest_result" for edge in graph.edges):
        return None, "Ask whether the MMS sent successfully after the data change.", "awaiting_quota_retest"
    if state == "resolved":
        return None, "The user reported that MMS works. Use the domain policy to conclude if nothing remains.", "confirmed_resolved"
    learned = state == "unknown" and bool(pattern and stream and pattern in stream.bottom)
    if state == "unknown" and not learned:
        return (("message", CLARIFY), None, "ambiguous_retest") if not graph.asked_clarify else (
            None, "Clarify the current outcome before choosing a repair.", "ambiguous_retest")
    if graph.quota and graph.quota[1] == "exhausted" and graph.quota_repair is None:
        return None, "The verified line is over quota. Obtain any required authorization under the domain policy before changing the line, then retest.", "quota_supported"
    if graph.device and graph.device[1] == "disabled":
        return None, "The user reported a phone setting is disabled. Address it with the user under the domain policy and retest.", "device_supported"
    # Preserve the last explicit failure while the user answers a diagnostic
    # question. An unrelated new utterance must not erase that evidence.
    order = ("device", "quota") if stream and stream.planner_route == "device" else ("quota", "device")
    for route in order:
        if route == "quota" and "get_data_usage" in tools and not graph.attempted_quota:
            return ("quota", graph.line), None, "learned_residual_quota" if learned else "residual_quota"
        if route == "device" and not graph.asked_device:
            return ("message", NETWORK), None, "learned_residual_device" if learned else "residual_device"
    return None, "Use the verified carrier, quota and phone observations to investigate the remaining symptom. Preserve confirmed fixes.", "residual_unresolved"


class EvidenceGraphAgent(LLMAgent):
    def __init__(self, *, tools, domain_policy, llm, llm_args, profile):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.tool_names = {tool.name for tool in tools}
        self.profile = profile

    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        history = [*state.messages, *incoming]
        stream = ACTIVE.get()
        if stream and stream.profile != self.profile:
            raise ValueError("Cross-arm repair experience is not allowed")
        graph = build_graph(history)
        action, hint, why = next_step(graph, stream, self.tool_names)
        if stream and graph:
            stream.execution.append({"policy": stream.policy_hash, "decision": why, "action": action[0] if action else None,
                                     "planned_probe": ("quota" if action and action[0] == "quota" else
                                                       "device" if action == ("message", NETWORK) else None),
                                     "edge_sources": [edge["source"] for edge in graph.edges]})
        if action:
            kind, payload = action
            response = (AssistantMessage(role="assistant", content=payload) if kind == "message" else
                        AssistantMessage(role="assistant", tool_calls=[ToolCall(id=uuid4().hex,
                            name="get_data_usage", arguments=payload, requestor="assistant")]))
            state.messages.extend((*incoming, response))
            return response, state
        if hint is None and graph is None and any(isinstance(m, UserMessage) and MMS.search(m.content or "") for m in history):
            hint = ("Compare carrier-side and phone-side explanations using separate observations. "
                    "Verify the affected line before changing account settings. Use the domain policy and official tools.")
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

    def factory(profile):
        def create(tools, domain_policy, llm, llm_args, **_):
            return EvidenceGraphAgent(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, profile=profile)
        return create

    for profile in ARMS:
        registry.register_agent_factory(factory(profile), profile)
