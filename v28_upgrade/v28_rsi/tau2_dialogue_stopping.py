"""Line-grounded residual diagnosis and learned stopping for Telecom."""

from dataclasses import dataclass
import re
from uuid import uuid4

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolCall, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import MMS, PHONE, actions_and_receipts, receipt_value, verified_line
from v28_rsi.tau2_dialogue_residual import (
    ABROAD, DATA_OFF, DATA_ON, FAILED_CHANGE, LOCAL_REPAIR, PHONE_CHECK,
    RETEST, ROAMING_OFF, SERVICE_DOWN, ResidualExperience, message_text,
    mms_result, phone_state,
)
from v28_rsi.tau2_evidence_graph import ACTIVE, quota_state


ACCOUNT_TOOLS = {"enable_roaming", "disable_roaming", "get_data_usage", "refuel_data", "suspend_line", "resume_line"}
ACCOUNT_CHANGES = ACCOUNT_TOOLS - {"get_data_usage"}
DATA_PROBLEM = re.compile(r"\b(?:mobile data|cellular data|internet (?:connection|speed)|data connectivity)\b", re.I)
DATA_RETEST = "Please run the mobile-data speed test again and tell me the result."
DATA_TEST = re.compile(r"\b(?:speed test|speedtest|run_speed_test)\b", re.I)
DATA_FAIL = re.compile(r"\b(?:no (?:internet )?connection|failed|no (?:internet|data) access|still (?:slow|not working|(?:can'?t|cannot) connect)|(?:very|extremely) slow)\b", re.I)
DATA_OK = re.compile(r"\b(?:excellent|very fast|working (?:now|again)|now works)\b", re.I)
DATA_RATE = re.compile(r"\b\d+(?:\.\d+)?\s*mbps\b", re.I)
SERVICE_SIGNAL = re.compile(r"\b(?:3g|4g|5g|lte)\b", re.I)
STATE_CHANGE = re.compile(r"\b(?:turned|switched|toggled|changed|rebooted|re[- ]?seated|re[- ]?inserted|reset)\b", re.I)
USER_TEST = {"mms": RETEST, "data": DATA_RETEST}


def line_lookup(history, receipts, tools):
    """Resolve the one user-reported number from account and line receipts."""
    numbers = {p for m in history if isinstance(m, UserMessage) for p in PHONE.findall(message_text(m))}
    if len(numbers) != 1 or "get_details_by_id" not in tools:
        return ()
    number = next(iter(numbers))
    accounts = [value for _, call, body in receipts if call.name == "get_customer_by_phone"
                and call.arguments.get("phone_number") == number
                and isinstance(value := receipt_value(body), dict) and value.get("phone_number") == number]
    if not accounts or not isinstance(accounts[-1].get("line_ids"), list):
        return ()
    issued, _ = actions_and_receipts(history)
    looked_up = {c.arguments.get("id") for c in issued.values() if c.name == "get_details_by_id"}
    return tuple(dict.fromkeys(k for k in accounts[-1]["line_ids"] if isinstance(k, str) and k not in looked_up))


def requested_goal(history):
    opening = next((message_text(m) for m in history if isinstance(m, UserMessage) and m.content), "")
    if MMS.search(opening):
        return "mms"
    return "data" if DATA_PROBLEM.search(opening) else None


def data_result(text, previous):
    if not DATA_TEST.search(text) and not DATA_TEST.search(previous):
        return None
    if DATA_FAIL.search(text):
        return "failed"
    if DATA_OK.search(text) and DATA_RATE.search(text):
        return "resolved"
    return None


@dataclass
class Evidence:
    goal: str
    line: dict
    repair: int
    retest: int
    result: str
    quota: tuple | None
    phone: tuple | None
    spontaneous: tuple | None
    phone_asked: bool
    quota_attempted: bool


def graph_for(history, receipts, line, goal):
    if not line or not goal:
        return None
    account_repair, quota = set(), None
    for i, call, body in receipts:
        if not all(call.arguments.get(k) == v for k, v in line.items()):
            continue
        value = receipt_value(body.strip())
        if call.name in ACCOUNT_CHANGES:
            quota = None
        if call.name == "get_data_usage":
            quota = (i, quota_state(value, line) or "unreadable")
        elif call.name == "enable_roaming" and value == "Roaming enabled successfully":
            account_repair.add(i)
        elif call.name == "refuel_data" and isinstance(value, dict) and "new_data_refueling_gb" in value:
            account_repair.add(i)

    repair = observed = phone = spontaneous = None
    phone_asked = False
    last_assistant = ""
    abroad = any(isinstance(m, UserMessage) and ABROAD.search(message_text(m)) for m in history)
    for i, message in enumerate(history):
        if i in account_repair:
            repair = i
            phone = spontaneous = None
            phone_asked = False
        if isinstance(message, AssistantMessage):
            last_assistant = message_text(message)
            if last_assistant == PHONE_CHECK:
                phone_asked = True
        if not isinstance(message, UserMessage):
            continue
        value = message_text(message)
        changed = LOCAL_REPAIR.search(value) and not FAILED_CHANGE.search(value)
        changed = changed or (re.search(r"\b(?:turned on mobile data|turned on data roaming)\b", value, re.I)
                              and not FAILED_CHANGE.search(value))
        if changed:
            repair = i
        if changed or (STATE_CHANGE.search(value) and not FAILED_CHANGE.search(value)):
            phone = spontaneous = None
            phone_asked = False
        outcome = mms_result(value, bool(MMS.search(last_assistant))) if goal == "mms" else data_result(value, last_assistant)
        if outcome:
            observed = (i, outcome)
        state = phone_state(value, abroad)
        cue = ("ready_short" if not state and not abroad and DATA_ON.search(value)
               and SERVICE_SIGNAL.search(value) and not (DATA_OFF.search(value) or SERVICE_DOWN.search(value)
                                                          or ROAMING_OFF.search(value)) else None)
        if repair is not None and (state or cue):
            if last_assistant == PHONE_CHECK and state:
                phone = (i, state)
            elif last_assistant != PHONE_CHECK:
                spontaneous = (i, state or cue)
    if repair is None or not observed or observed[0] < repair:
        return None
    return Evidence(goal, line, repair, *observed, quota, phone, spontaneous, phone_asked, quota is not None)


class StoppingExperience(ResidualExperience):
    """Learn from distinct completed tasks, starting from the fixed policy."""

    def __init__(self, profile):
        super().__init__(profile)
        self.stops = set()
        self.planner_evidence = {}

    @property
    def policy_hash(self):
        return digest({"reader": sorted(self.bottom), "planner": sorted(self.stops)})

    def observe(self, index, feedback):
        if index in self.seen:
            raise ValueError("A task may only contribute once")
        self.seen.add(index)
        for layer, enabled, target, observations, store in (
            ("reader", self.bottom_enabled, self.bottom, feedback["reader"], self.bottom_votes),
            ("planner", self.planner_enabled, self.stops, feedback["planner"], self.planner_evidence.setdefault("covered_phone", [])),
        ):
            if not enabled or observations is None:
                continue
            old = self.policy_hash
            row = dict(observations, task=index)
            if row["agrees"] and not target and (not store or not store[-1]["agrees"]):
                self.lineage.append({"layer": layer, "state": "proposed", "task": index})
            store.append(row)
            if not row["agrees"] and target:
                target.clear()
                state = "reverted"
            elif not target and len(store) >= 3 and all(v["agrees"] for v in store[-3:]):
                target.add("covered_phone" if layer == "planner" else "short_phone_status")
                state = "activated"
            else:
                continue
            self.lineage.append({"layer": layer, "state": state, "task": index, "evidence": store[-3:],
                                 "parent": old, "successor": self.policy_hash})

    def export(self):
        return dict(super().export(), stops=sorted(self.stops))


def choose(graph, stream, tools):
    event = {"decision": "no_verified_residual"}
    if graph is None:
        return None, None, event
    event.update(repair=graph.repair, retest=graph.retest, goal=graph.goal, result=graph.result,
                 quota=graph.quota, phone=graph.phone, spontaneous=graph.spontaneous)
    if graph.result == "resolved":
        return None, None, dict(event, decision="goal_resolved")
    goal = "MMS" if graph.goal == "mms" else "mobile data"
    if graph.quota and graph.quota[1] == "exhausted":
        return None, (f"The verified line is over quota and the {goal} retest failed. Follow the domain policy "
                      "and obtain authorization before any change. Retest after the change."), dict(event, decision="quota_supported")
    if any(edge and edge[1] == "blocked" for edge in (graph.phone, graph.spontaneous)):
        return None, (f"The user confirmed a device blocker. Address it under the domain policy and retest {goal}."), dict(event, decision="phone_supported")
    if "get_data_usage" in tools and not graph.quota_attempted:
        return ("quota", graph.line), None, dict(event, decision="residual_probe", planned_probe="quota")
    if not graph.phone_asked and not graph.phone:
        phone_status = graph.spontaneous[1] if graph.spontaneous else None
        quota_clear = graph.quota is not None and graph.quota[1] == "available"
        if quota_clear and phone_status == "ready" and stream and stream.stops:
            return None, (f"The latest {goal} test still failed. The same repair episode already establishes "
                          "service and data enabled, and the verified line has remaining quota. Use the next "
                          "unchecked cause in the domain policy."), dict(event, decision="evidence_sufficient",
                                                                         planner_used=True, avoided_probe="phone")
        if phone_status == "ready_short" and stream and stream.bottom:
            return None, ("The latest report indicates a data-enabled 3G/4G/5G connection. Continue with the next "
                          "unchecked cause under the domain policy."), dict(event, decision="reader_reused",
                                                                           reader_used=True, avoided_probe="phone")
        return ("message", PHONE_CHECK), None, dict(event, decision="residual_probe", planned_probe="phone")
    return None, (f"The local repair helped but {goal} still fails. Preserve it and use the verified evidence "
                  "to check remaining causes or follow escalation policy."), dict(event, decision="residual_checks_complete")


def collect_feedback(graphs):
    """Validate a skipped question against the actual answer from the same epoch."""
    feedback = {"reader": None, "planner": None}
    for graph in graphs:
        if graph.result != "failed" or not graph.phone or not graph.spontaneous:
            continue
        source, prior = graph.spontaneous
        answer, final = graph.phone
        if not graph.repair <= source < answer:
            continue
        row = {"agrees": final == "ready", "sources": [source, answer], "goal": graph.goal}
        if prior == "ready_short" and feedback["reader"] is None:
            feedback["reader"] = row
        if prior == "ready" and graph.quota and graph.quota[1] == "available" and feedback["planner"] is None:
            feedback["planner"] = dict(row, quota=graph.quota[0])
    return feedback


def tool_response(*calls):
    return AssistantMessage(role="assistant", tool_calls=[
        ToolCall(id=uuid4().hex, name=name, arguments=arguments, requestor="assistant")
        for name, arguments in calls
    ])


def wrong_line_calls(response, line):
    return [call.name for call in response.tool_calls or () if call.name in ACCOUNT_TOOLS and (
        line is None or any(call.arguments.get(k) != v for k, v in line.items()))]


class StoppingAgent(LLMAgent):
    def __init__(self, *, tools, domain_policy, llm, llm_args, profile):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.profile = profile
        self.tool_names = {tool.name for tool in tools}

    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        stream = ACTIVE.get()
        if stream is None or stream.profile != self.profile:
            raise ValueError("Missing matching experience stream")
        history = [*state.messages, *incoming]
        _, receipts = actions_and_receipts(history)
        line = verified_line(history, receipts)
        goal = requested_goal(history)
        graph = graph_for(history, receipts, line, goal)
        action, hint, event = choose(graph, stream, self.tool_names)
        if graph:
            stream.execution.append(event)
            stream.current_graphs.append(graph)
        if not line and (ids := line_lookup(history, receipts, self.tool_names)):
            response = tool_response(*(("get_details_by_id", {"id": key}) for key in ids))
            stream.execution.append({"decision": "verify_line", "lookups": len(ids)})
        elif action and action[0] == "quota":
            response = tool_response(("get_data_usage", action[1]))
        elif action:
            response = AssistantMessage(role="assistant", content=action[1])
        elif (goal and line and receipts and receipts[-1][0] >= len(history) - len(incoming)
              and receipts[-1][1].name == "refuel_data" and all(
                  receipts[-1][1].arguments.get(k) == v for k, v in line.items())
              and isinstance(value := receipt_value(receipts[-1][2]), dict) and "new_data_refueling_gb" in value):
            response = AssistantMessage(role="assistant", content=USER_TEST[goal])
        else:
            response = None
        if response is not None:
            state.messages.extend((*incoming, response))
            return response, state

        if hint is None and goal and graph is None:
            hint = ("Compare account and device explanations. Verify the affected line before changing "
                    "account settings. Follow the domain policy and retest the reported goal after local changes.")
        system = state.system_messages
        if hint:
            state.system_messages = [*system, SystemMessage(role="system", content=hint)]
        try:
            proposed = self._generate_next_message(message, state)
        finally:
            state.system_messages = system
        rejected = wrong_line_calls(proposed, line)
        if rejected:
            stream.execution.append({"decision": "blocked_unverified_account_action", "tools": rejected})
            proposed = AssistantMessage(role="assistant", content=(
                "I need to verify the affected phone number before making any changes. Please confirm the number."
                if line is None else "I've verified the affected line. Let me continue using only that line."))
        state.messages.append(proposed)
        return proposed, state


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return StoppingAgent(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, profile=profile)
        registry.register_agent_factory(create, profile)
