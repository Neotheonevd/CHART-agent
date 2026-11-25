"""Learn from verified residual MMS failures in the official half-duplex dialogue."""

from collections import defaultdict
from dataclasses import dataclass
import re
from uuid import uuid4

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolCall, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import MMS, STILL_FAILS, actions_and_receipts, receipt_value, verified_line
from v28_rsi.tau2_evidence_graph import ACTIVE, EvidenceGraphAgent, RepairExperience, quota_state


PHONE_CHECK = (
    "Please check the phone's network status and tell me whether it has cellular service "
    "and whether mobile data is on. If you are abroad, also tell me whether data roaming is on."
)
RETEST = "Please run the MMS sending check again and tell me whether the messaging app can send MMS."
LOCAL_REPAIR = re.compile(
    r"\b(?:"
    r"(?:i\s+)?(?:re[- ]?seated|re[- ]?inserted) (?:the |my )?sim(?: card)?"
    r"|(?:the )?sim(?: card)?(?: status)? (?:is now|now (?:shows|says)(?: it'?s)?) active"
    r"|mobile data (?:is now|is back) (?:on|enabled)"
    r"|(?:i |we )?(?:turned|switched|toggled) mobile data on"
    r"|(?:airplane mode|wi.fi calling) is now off"
    r"|(?:turned|switched|toggled) (?:airplane mode|wi.fi calling) off"
    r"|(?:granted|enabled) (?:the )?(?:storage|sms) permission"
    r"|(?:storage|sms) permission (?:has been|is now|is) granted"
    r"|(?:reboot|restart) (?:is|has) complete"
    r"|(?:the )?(?:phone|device) has rebooted"
    r"|(?:i |we )?(?:rebooted|restarted) (?:the |my )?(?:phone|device)"
    r")\b",
    re.I,
)
RETEST_RESULT = re.compile(r"\b(?:i (?:just )?(?:tried|checked|ran)|mms check|app (?:still )?(?:says|can)|went through)\b", re.I)
SUCCESS = re.compile(r"\b(?:can (?:now )?send mms|able to send mms|went through successfully|went through this time|works now)\b", re.I)
DATA_ON = re.compile(r"\b(?:mobile )?data (?:is |was )?(?:now )?(?:enabled|on)\b|\bmobile data(?: enabled)?:\s*(?:yes|on|enabled)\b", re.I)
DATA_OFF = re.compile(r"\bmobile data (?:is |was )?(?:still )?(?:disabled|off)\b|\bmobile data(?: enabled)?:\s*(?:no|off|disabled)\b", re.I)
SERVICE_UP = re.compile(r"\b(?:cellular (?:connection|service)(?: is|:)?\s*(?:connected|working|available)|(?:connected (?:to|on) (?:a )?)?(?:excellent|good) (?:cellular |5g )?signal|(?:excellent|good) 5g)\b", re.I)
SERVICE_DOWN = re.compile(r"\b(?:no (?:cellular )?service|cellular (?:connection|service)(?: is|:)?\s*disconnected)\b", re.I)
ROAMING_OFF = re.compile(r"\b(?:data )?roaming (?:is |was )?(?:disabled|off)\b|\bdata roaming(?: enabled)?:\s*(?:no|off|disabled)\b", re.I)
ROAMING_ON = re.compile(r"\b(?:data )?roaming (?:is |was )?(?:enabled|on)\b|\bdata roaming(?: enabled)?:\s*(?:yes|on|enabled)\b", re.I)
ABROAD = re.compile(r"\b(?:i am|i'm|currently|we are) (?:currently )?(?:abroad|overseas|internationally)\b", re.I)
CHANGE_REPORT = re.compile(r"\b(?:turned|switched|toggled|changed|rebooted|re[- ]?seated|re[- ]?inserted|granted|reset)\b", re.I)
FAILED_CHANGE = re.compile(r"\b(?:couldn't|didn't|wasn't able to)\b[^.!?]{0,35}\b(?:reboot|grant|turn|reseat)\b", re.I)
ROUTES = ("quota", "phone")


def message_text(message):
    return (message.content or "").replace("’", "'").replace("‑", "-")


def phone_state(text, abroad):
    if DATA_OFF.search(text) or SERVICE_DOWN.search(text) or (abroad and ROAMING_OFF.search(text)):
        return "blocked"
    if DATA_ON.search(text) and SERVICE_UP.search(text) and (not abroad or ROAMING_ON.search(text)):
        return "ready"
    return None


def mms_result(text, prompted):
    if not (MMS.search(text) or prompted):
        return None
    if STILL_FAILS.search(text) and (prompted or RETEST_RESULT.search(text)):
        return "failed"
    if SUCCESS.search(text) and not re.search(r"\b(?:not|never|can't|cannot|didn't)\b", text, re.I):
        return "resolved"
    return None


@dataclass
class Residual:
    line: dict
    repair: int
    repair_kind: str
    retest: int
    result: str
    quota: tuple | None
    phone: tuple | None
    incidental_phone: tuple | None
    asked_phone: bool
    attempted_quota: bool

    @property
    def context(self):
        return "phone_report_ready" if self.incidental_phone and self.incidental_phone[1] == "ready" else "other"


def build_graph(history):
    """Use only messages and tool receipts visible to the assistant."""
    if not any(isinstance(m, UserMessage) and MMS.search(message_text(m)) for m in history):
        return None
    _, receipts = actions_and_receipts(history)
    line = verified_line(history, receipts)
    if not line:
        return None
    carrier = {}
    quota = None
    attempts = []
    for i, call, body in receipts:
        if not all(call.arguments.get(k) == v for k, v in line.items()):
            continue
        value = receipt_value(body.strip())
        if call.name == "get_data_usage":
            attempts.append(i)
            status = quota_state(value, line)
            if status:
                quota = (i, status)
        elif call.name == "enable_roaming" and value == "Roaming enabled successfully":
            carrier[i] = "carrier_roaming"
        elif (call.name == "refuel_data" and isinstance(value, dict)
              and "new_data_refueling_gb" in value):
            carrier[i] = "quota_refueled"
            quota = None

    abroad = any(isinstance(m, UserMessage) and ABROAD.search(message_text(m)) for m in history)
    last_assistant = ""
    repair = None
    observed = None
    incidental = None
    phone = None
    asked = False
    for i, message in enumerate(history):
        if i in carrier:
            repair = (i, carrier[i])
            phone = incidental = None
            asked = False
        if isinstance(message, AssistantMessage):
            last_assistant = message_text(message)
            if last_assistant == PHONE_CHECK:
                asked = True
            continue
        if not isinstance(message, UserMessage):
            continue
        value = message_text(message)
        if LOCAL_REPAIR.search(value) and not FAILED_CHANGE.search(value):
            repair = (i, "phone_changed")
            phone = incidental = None
            asked = False
        status = mms_result(value, bool(MMS.search(last_assistant)))
        if status is None and CHANGE_REPORT.search(value) and not LOCAL_REPAIR.search(value):
            phone = incidental = None
            asked = False
        if status:
            observed = (i, status)
        device = phone_state(value, abroad)
        if device and repair:
            if last_assistant == PHONE_CHECK:
                phone = (i, device)
            else:
                incidental = (i, device)

    if not repair or not observed or observed[0] < repair[0]:
        return None
    return Residual(line, *repair, *observed, quota, phone, incidental, asked, bool(attempts))


class ResidualExperience(RepairExperience):
    """Each arm starts with empty evidence and learns from completed dialogues."""

    def __init__(self, profile):
        super().__init__(profile)
        self.bottom_votes = []
        self.planner_evidence = defaultdict(list)
        self.routes = {}
        self.current_graphs = []

    @property
    def policy_hash(self):
        return digest({"reuse_ready_phone": bool(self.bottom), "route_by_context": self.routes})

    def observe(self, index, graph):
        # The runner supplies the prefix recorded at the actual decision and
        # receipts from the same epoch, without reading the evaluator.
        if index in self.seen:
            raise ValueError("A dialogue may only contribute once")
        self.seen.add(index)
        if not graph:
            return
        if self.bottom_enabled and graph["paired_phone"]:
            agrees = graph["paired_phone"][0][1] == graph["paired_phone"][1][1]
            if agrees and (not self.bottom_votes or not self.bottom_votes[-1]["agrees"]):
                self.lineage.append({"layer": "reader", "state": "proposed", "task": index})
            self.bottom_votes.append({"task": index, "agrees": agrees, "sources": graph["paired_phone"]})
            if not agrees and self.bottom:
                parent = self.policy_hash
                self.bottom.clear()
                self.lineage.append({"layer": "reader", "state": "reverted", "task": index,
                                     "parent": parent, "successor": self.policy_hash})
            if not self.bottom and len(self.bottom_votes) >= 3 and all(
                    item["agrees"] for item in self.bottom_votes[-3:]):
                parent = self.policy_hash
                self.bottom.add("reuse_ready_phone")
                self.lineage.append({"layer": "reader", "state": "activated", "task": index,
                                     "validated": self.bottom_votes[-3:], "parent": parent,
                                     "successor": self.policy_hash})
        if self.planner_enabled and graph["paired_routes"]:
            context, q, phone = graph["paired_routes"]
            evidence = self.planner_evidence[context]
            evidence.append({"task": index, "quota": q, "phone": phone})
            advantage = sum((item["phone"][1] == "blocked") - (item["quota"][1] == "exhausted")
                            for item in evidence)
            preferred = "phone" if advantage >= 2 else "quota" if advantage <= 0 else self.routes.get(context, "quota")
            if self.routes.get(context, "quota") != preferred:
                parent = self.policy_hash
                self.routes[context] = preferred
                self.lineage.append({"layer": "planner", "state": "activated", "task": index,
                                     "context": context, "route": preferred, "paired_tasks": [v["task"] for v in evidence],
                                     "parent": parent, "successor": self.policy_hash})

    def export(self):
        return dict(super().export(), bottom_votes=self.bottom_votes, routes=self.routes)


def decide(graph, stream, tools):
    if graph is None:
        return None, None, {"decision": "no_verified_residual"}
    event = {"repair": graph.repair, "repair_kind": graph.repair_kind, "retest": graph.retest,
             "result": graph.result, "context": graph.context, "phone": graph.phone,
             "incidental_phone": graph.incidental_phone, "quota": graph.quota}
    if graph.result == "resolved":
        return None, None, dict(event, decision="goal_resolved")
    quota_blocked = graph.quota and graph.quota[1] == "exhausted"
    phone_blocked = (graph.phone and graph.phone[1] == "blocked"
                     or graph.incidental_phone and graph.incidental_phone[1] == "blocked")
    if quota_blocked:
        return None, ("The verified line is over quota and the MMS retest failed. Follow the existing domain policy "
                      "on discussing options and obtaining authorization. Retest after any change."), dict(event, decision="quota_supported")
    if phone_blocked:
        return None, ("The user confirmed a phone-side blocker. Address it under the domain policy, then retest MMS."), dict(event, decision="phone_supported")
    possible = {
        "quota": "get_data_usage" in tools and not graph.attempted_quota,
        "phone": not graph.asked_phone and not graph.phone,
    }
    fixed = next((route for route in ROUTES if possible[route]), None)
    preferred = stream.routes.get(graph.context, "quota") if stream and stream.planner_enabled else "quota"
    order = (preferred, next(route for route in ROUTES if route != preferred))
    without_reader = next((route for route in order if possible[route]), None)
    if stream and stream.bottom and graph.context == "phone_report_ready":
        possible["phone"] = False
    chosen = next((route for route in order if possible[route]), None)
    without_planner = next((route for route in ROUTES if possible[route]), None)
    event.update(decision="residual_probe" if chosen else "residual_checks_complete", planned_probe=chosen,
                 fixed_probe=fixed, reader_used=chosen != without_reader, planner_used=chosen != without_planner)
    if chosen == "quota":
        return ("quota", graph.line), None, event
    if chosen == "phone":
        return ("message", PHONE_CHECK), None, event
    return None, "The local repair helped but MMS still fails. Preserve it and use the verified evidence to check remaining causes or follow escalation policy.", event


def collect_feedback(graphs):
    """Select a chronological pair from the same unchanged repair episode."""
    out = {"paired_phone": None, "paired_routes": None}
    for graph in graphs:
        if graph.result != "failed":
            continue
        if (not out["paired_phone"] and graph.phone and graph.incidental_phone
                and graph.incidental_phone[1] == "ready" and graph.incidental_phone[0] < graph.phone[0]):
            out["paired_phone"] = (graph.incidental_phone, graph.phone)
        phone = graph.phone or graph.incidental_phone
        if (not out["paired_routes"] and phone and graph.quota
                and min(phone[0], graph.quota[0]) >= graph.retest):
            out["paired_routes"] = (graph.context, graph.quota, phone)
    return out


class ResidualAgent(EvidenceGraphAgent):
    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        stream = ACTIVE.get()
        if stream is None or stream.profile != self.profile:
            raise ValueError("Missing matching experience stream")
        history = [*state.messages, *incoming]
        graph = build_graph(history)
        action, hint, event = decide(graph, stream, self.tool_names)
        if graph:
            stream.execution.append(event)
            stream.current_graphs.append(graph)
        elif any(isinstance(m, UserMessage) and MMS.search(message_text(m)) for m in history):
            hint = ("Compare line and device explanations using separate observations. Verify the affected line "
                    "before changing account settings. Follow the domain policy and verify MMS after local changes.")
            _, receipts = actions_and_receipts(history)
            if (receipts and receipts[-1][0] == len(history) - 1 and receipts[-1][1].name == "refuel_data"
                    and isinstance(value := receipt_value(receipts[-1][2]), dict)
                    and "new_data_refueling_gb" in value):
                action = ("message", RETEST)
        if action:
            kind, payload = action
            response = (AssistantMessage(role="assistant", content=payload) if kind == "message" else
                        AssistantMessage(role="assistant", tool_calls=[ToolCall(
                            id=uuid4().hex, name="get_data_usage", arguments=payload, requestor="assistant")]))
            state.messages.extend((*incoming, response))
            return response, state
        original = state.system_messages
        if hint:
            state.system_messages = [*original, SystemMessage(role="system", content=hint)]
        try:
            return LLMAgent.generate_next_message(self, message, state)
        finally:
            state.system_messages = original


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return ResidualAgent(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, profile=profile)
        registry.register_agent_factory(create, profile)
