"""Plan the next explicit check from public Telecom dialogue evidence."""

from collections import defaultdict
from dataclasses import dataclass
import re

from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue_residual import FAILED_CHANGE, LOCAL_REPAIR, message_text, mms_result
from v28_rsi.tau2_dialogue_stopping import (
    StoppingAgent, StoppingExperience, choose, data_result, graph_for, line_lookup,
    requested_goal, tool_response, wrong_line_calls, USER_TEST,
)
from v28_rsi.tau2_dialogue import actions_and_receipts, receipt_value, verified_line
from v28_rsi.tau2_evidence_graph import ACTIVE


QUESTIONS = {
    "wifi_calling": "Please check whether Wi-Fi Calling is on or off and tell me the result.",
    "apn": "Please check the APN settings and tell me whether a picture-messaging MMSC URL is configured.",
    "permissions": "Please check whether your default messaging app has both SMS and storage permissions and tell me the result.",
    "travel": "Are you currently abroad or at home? This matters for which roaming checks apply.",
    "roaming": "Please check whether data roaming on your phone is on or off and tell me the result.",
}
PREDICTIONS = {
    "wifi_calling": ("Wi-Fi Calling on", "Wi-Fi Calling off"),
    "permissions": ("SMS or storage permission missing", "both permissions present"),
    "apn": ("MMSC URL missing after any pending reset", "MMSC URL present"),
    "travel": ("user abroad, so roaming prerequisites apply", "user at home, so check other causes"),
    "roaming": ("phone data roaming off", "phone data roaming on, so check the carrier line"),
}
DESCRIPTIONS = {
    "wifi_calling": "Wi-Fi Calling is on",
    "permissions": "the messaging app is missing a required permission",
    "apn": "the picture-messaging APN is missing an MMSC URL",
    "roaming": "the user is abroad and phone data roaming is off",
}
TRAVEL = re.compile(r"\b(?:abroad|overseas|international roaming|outside (?:the |my )?(?:country|u\.s\.|united states|home network)|(?:currently|now) in (?:france|europe))\b", re.I)
DOMESTIC = re.compile(r"\b(?:at home|not (?:abroad|overseas|traveling|roaming)|within (?:the )?(?:u\.s\.|united states))\b", re.I)
WIFI = re.compile(r"\bwi.fi calling(?: status)?\s*(?:\*\*)?[:=-]?\s*(?:(?:is|was|currently|now|turned|set to)\s+)*(on|off|enabled|disabled)\b", re.I)
ROAM = re.compile(r"\bdata roaming(?: enabled)?\s*(?:\*\*)?[:=-]?\s*(?:(?:is|was|currently|now|turned|set to|turned)\s+)*(on|off|enabled|disabled|yes|no)\b", re.I)
MMSC = re.compile(r"\bmmsc(?: url)?(?:\s*\([^)]*\))?\s*(?:\*\*)?\s*(?:is|:|=)\s*(?:[“\"\x60* ]*)(https?://[^\s,)\"”]+|not set|missing|unset|empty|configured)\b", re.I)
FAIL = re.compile(r"\b(?:cannot|can't|won't|didn't|doesn't|not able to) (?:send|go through|work)|\bstill (?:fails|failed|not working)\b", re.I)
APN_PENDING = re.compile(r"\b(?:will reset at reboot|set to reset|(?:needs?|need to) reboot)\b", re.I)
REBOOTED = re.compile(r"\b(?:reboot (?:is )?(?:complete|done)|rebooted|restarted)\b", re.I)
DONE = re.compile(r"\b(?:done|have|has|i(?:'ve)?|completed)\b", re.I)
FUTURE = re.compile(r"\b(?:i'll|i will|i can|i could|should i|do you want me to)\b", re.I)
VERIFY_GOAL = re.compile(r"\b(?:check|test|try|retest|run|send)\b", re.I)


def wifi_state(text):
    match = WIFI.search(text)
    return ("blocked" if match[1].lower() in ("on", "enabled") else "clear") if match else None


def report_facts(text):
    facts = {}
    if wifi := wifi_state(text):
        facts["wifi_calling"] = wifi
    if match := ROAM.search(text):
        facts["roaming"] = "blocked" if match[1].lower() in ("off", "disabled", "no") else "clear"
    if DOMESTIC.search(text):
        facts["travel"] = "clear"
    elif TRAVEL.search(text):
        facts["travel"] = "blocked"
    if match := MMSC.search(text):
        facts["apn"] = "blocked" if match[1].lower() in {"not set", "missing", "unset", "empty"} else "clear"
    if re.search(r"\b(?:sms|storage) permissions?\b|\bpermission", text, re.I):
        lacking = any(re.search(pattern, text, re.I) for pattern in (
            r"\b(?:missing|no|without|lack|does(?:n't| not) have)\b[^.\n]{0,52}\b(?:sms|storage)\b",
            r"\bonly has\b[^.\n]{0,35}\bphone\b"))
        if lacking:
            facts["permissions"] = "blocked"
        elif re.search(r"\bsms\b", text, re.I) and re.search(r"\bstorage\b", text, re.I):
            facts["permissions"] = "clear"
        elif re.search(r"\b(?:sms|storage) permission\b[^.\n]{0,35}\bgranted\b|\bgranted\b[^.\n]{0,35}\b(?:sms|storage) permission", text, re.I):
            facts["permissions"] = "partial"
    return facts


@dataclass
class Revision:
    goal: str | None
    retest: int
    outcome: str
    facts: dict
    asked: dict
    reader_receipt: dict | None
    route_receipts: tuple
    had_intervention: bool
    context: str


def revision_for(history, goal):
    facts, asked = {}, {}
    outcome, retest = "", -1
    last = ""
    reader, routes = None, []
    had_intervention = False
    pending = None
    permission_grants = set()
    for i, message in enumerate(history):
        if isinstance(message, AssistantMessage):
            last = message_text(message)
            for name, text in QUESTIONS.items():
                if last == text:
                    asked[name] = i
                    if outcome == "failed":
                        pending = (name, i, planning_context(facts))
            continue
        if not isinstance(message, UserMessage) or not message.content:
            continue
        text = message_text(message)
        during_test = bool(MMS_CONTEXT.search(last) and VERIFY_GOAL.search(last))
        state = mms_result(text, during_test) if goal == "mms" else data_result(text, last) if goal == "data" else None
        if goal == "mms" and not state and during_test and FAIL.search(text):
            state = "failed"
        if state:
            # An explicit later retest can falsify a candidate which was
            # confirmed and changed after a diagnostic question.
            for event in routes:
                if "after_change" in event and "retest" not in event:
                    event["retest"] = (i, state)
            outcome, retest = state, i
        if APN_PENDING.search(text) or (REBOOTED.search(text) and facts.get("apn", (0, ""))[1] in ("blocked", "pending")):
            facts["apn"] = (i, "pending")
            had_intervention |= bool(REBOOTED.search(text))
        if LOCAL_REPAIR.search(text) and not FAILED_CHANGE.search(text) and not FUTURE.search(text):
            had_intervention = True
        if (not FUTURE.search(text) and DONE.search(text) and re.search(
                r"\b(?:turned|switched|toggled|granted|re[- ]?seated|have set|reset|changed)\b", text, re.I)):
            had_intervention = True
        incoming = report_facts(text)
        if incoming.get("permissions") == "blocked":
            permission_grants.clear()
        elif incoming.get("permissions") == "partial" and not FUTURE.search(text):
            permission_grants.update(re.findall(r"\b(sms|storage)\b", text.lower()))
            if permission_grants == {"sms", "storage"}:
                incoming["permissions"] = "clear"
        for name, value in incoming.items():
            earlier = facts.get(name)
            if name == "wifi_calling" and last == QUESTIONS[name] and earlier and retest >= 0 and (
                    earlier[0] < asked[name] and earlier[1] in ("blocked", "clear")):
                reader = {"agrees": earlier[1] == value, "sources": [earlier[0], i], "check": name}
            if pending and pending[0] == name and value in ("blocked", "clear"):
                routes.append({"route": name, "answer": value, "sources": [pending[1], i],
                               "goal": goal, "context": pending[2]})
                pending = None
            elif value == "clear":
                for event in routes:
                    if event["route"] == name and event["answer"] == "blocked" and "after_change" not in event:
                        if (had_intervention and not FUTURE.search(text) and not FAILED_CHANGE.search(text)
                                and (LOCAL_REPAIR.search(text) or name in ("apn", "permissions"))):
                            event["after_change"] = i
            facts[name] = (i, value)
    return Revision(goal, retest, outcome, facts, asked, reader, tuple(routes), had_intervention, planning_context(facts))


def planning_context(facts):
    if facts.get("apn", (0, ""))[1] == "pending":
        return "after_apn_change"
    travel = facts.get("travel", (0, ""))[1]
    if travel == "blocked":
        return "abroad"
    if travel == "clear":
        return "domestic"
    return "travel_unknown"


MMS_CONTEXT = re.compile(r"\b(?:mms|picture message|photo message|can_send_mms)\b", re.I)


class PlannerExperience(StoppingExperience):
    def __init__(self, profile):
        super().__init__(profile)
        self.route_votes = defaultdict(list)
        self.active_routes = {}

    @property
    def policy_hash(self):
        return digest({"reader": sorted(self.bottom), "planner": sorted(self.stops), "routes": self.active_routes})

    def observe(self, index, feedback):
        super().observe(index, feedback)
        observations = feedback.get("routes", ())
        if not self.planner_enabled or not observations:
            return
        touched = set()
        for row in observations:
            key = (row["context"], row["route"])
            if key not in touched:
                self.route_votes[key].append(dict(row, task=index))
                touched.add(key)
        for context in sorted({row["context"] for row in observations}):
            eligible = []
            for (ctx, name), records in self.route_votes.items():
                if ctx != context:
                    continue
                recent = records[-5:]
                hits = sum(r["answer"] == "blocked" and r.get("retest", [None, None])[1] == "resolved"
                           for r in recent)
                if len(recent) >= 3 and hits >= 2 and hits / len(recent) >= 2 / 3:
                    eligible.append((hits / len(recent), len(recent), name))
            next_route = max(eligible)[2] if eligible else None
            if next_route == self.active_routes.get(context):
                continue
            parent = self.policy_hash
            if next_route:
                self.active_routes[context] = next_route
            else:
                self.active_routes.pop(context, None)
            self.lineage.append({"layer": "planner", "state": "route_activated" if next_route else "route_reverted",
                                 "task": index, "route": next_route, "context": context,
                                 "evidence": self.route_votes[context, next_route][-5:] if next_route else [],
                                 "parent": parent, "successor": self.policy_hash})

    def export(self):
        return dict(super().export(), route_votes=[{"context": c, "route": r, "observations": v}
                    for (c, r), v in self.route_votes.items()], active_routes=self.active_routes)


def propose_probe(revision, stream):
    if revision.goal != "mms" or revision.outcome != "failed":
        return None, None, None
    facts = revision.facts
    supported = {name: {"source": facts[name][0], "prediction": PREDICTIONS[name][0]}
                 for name in DESCRIPTIONS if facts.get(name, (0, ""))[1] == "blocked"
                 and (name != "roaming" or facts.get("travel", (0, ""))[1] == "blocked")}
    if supported:
        return None, ("The latest MMS retest failed. The user reported that " + " and ".join(DESCRIPTIONS[k] for k in supported)
                      + ". Address the supported prerequisite under the official policy. Request only one action "
                        "at a time if needed, confirm its effect and retest before escalating."), {
                            "decision": "act_on_supported_cause", "cause_evidence": supported,
                            "retest": revision.retest, "result": revision.outcome}
    names = ["wifi_calling", "permissions", "apn"]
    if "roaming" in facts and "travel" not in facts:
        names.append("travel")
    if facts.get("travel", (0, ""))[1] == "blocked":
        names.append("roaming")
    candidates = []
    for name in names:
        prior = facts.get(name)
        missing = not prior or prior[1] in ("partial", "pending")
        if missing and (name not in revision.asked or prior and prior[0] > revision.asked[name]
                        and prior[1] in ("partial", "pending")):
            candidates.append(name)
    # A recorded change invalidates the APN check. An unknown travel context can
    # distinguish carrier/phone roaming from issues that were already ruled out.
    candidates.sort(key=lambda name: (0 if name == "apn" and facts.get(name, (0, ""))[1] == "pending" else
                                      1 if name == "travel" else 2))
    refresh_wifi = facts.get("wifi_calling", (0, ""))[1] == "clear" and "wifi_calling" not in revision.asked
    chosen = list(candidates)
    if refresh_wifi and not stream.bottom:
        chosen.append("wifi_calling")
    if not chosen:
        if refresh_wifi:
            return None, "The earlier Wi-Fi Calling check still applies. Continue with the next unchecked cause.", {
                "decision": "reader_reused", "reader_used": True, "avoided_probe": "wifi_calling",
                "repair": revision.retest, "retest": revision.retest, "goal": revision.goal, "result": revision.outcome}
        return None, None, None
    first = chosen[0]
    preferred = stream.active_routes.get(revision.context)
    selected = preferred if preferred in chosen else first
    reused_wifi = refresh_wifi and bool(stream.bottom) and preferred == "wifi_calling"
    return selected, None, {"decision": "revision_probe", "cause": selected, "fixed_cause": first,
                            "repair": revision.retest, "retest": revision.retest, "goal": revision.goal,
                            "result": revision.outcome, "planner_used": selected != first,
                            "context": revision.context, "predictions": PREDICTIONS[selected],
                            "open_causes": chosen, "evidence": facts,
                            "reader_used": reused_wifi, "avoided_probe": "wifi_calling" if reused_wifi else None}


def collect_feedback(graphs):
    from v28_rsi.tau2_dialogue_stopping import collect_feedback as stopping_feedback

    original = stopping_feedback([g for g in graphs if not isinstance(g, Revision)])
    revisions = [g for g in graphs if isinstance(g, Revision)]
    original["reader"] = next((g.reader_receipt for g in reversed(revisions) if g.reader_receipt), None)
    original["routes"] = list(revisions[-1].route_receipts) if revisions else []
    return original


class PlannerAgent(StoppingAgent):
    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        stream = ACTIVE.get()
        if stream is None or stream.profile != self.profile:
            raise ValueError("Missing matching experience stream")
        history = [*state.messages, *incoming]
        _, receipts = actions_and_receipts(history)
        line = verified_line(history, receipts)
        goal = requested_goal(history)
        revision = revision_for(history, goal)
        graph = graph_for(history, receipts, line, goal)
        if graph:
            stream.current_graphs.append(graph)
        stream.current_graphs.append(revision)
        action, hint, event = choose(graph, stream, self.tool_names)
        # The reader's Wi-Fi evidence rule is independent of the earlier
        # phone-status normalization experiment.
        if event.get("reader_used"):
            action, hint, event = choose(graph, None, self.tool_names)
        route, revision_hint, decision = propose_probe(revision, stream)
        if (revision.outcome == "failed" and line and revision.facts.get("travel", (0, ""))[1] == "blocked"
                and revision.facts.get("roaming", (0, ""))[1] == "clear"):
            carrier = None
            for _, call, body in receipts:
                receipt = receipt_value(body)
                if (call.name == "get_details_by_id" and call.arguments.get("id") == line["line_id"]
                        and isinstance(receipt, dict) and receipt.get("line_id") == line["line_id"]):
                    carrier = receipt.get("roaming_enabled")
                elif call.name == "enable_roaming" and call.arguments == line and receipt == "Roaming enabled successfully":
                    carrier = True
            if carrier is False:
                carrier_hint = ("Public evidence shows phone roaming is on, but account roaming is off on the "
                                "verified affected line. Follow the policy for enabling it and ask for a retest.")
                revision_hint = (revision_hint + " " if revision_hint else "") + carrier_hint
        if not line and (ids := line_lookup(history, receipts, self.tool_names)):
            response = tool_response(*(("get_details_by_id", {"id": key}) for key in ids))
            stream.execution.append({"decision": "verify_line", "lookups": len(ids)})
        elif action and action[0] == "quota":
            response = tool_response(("get_data_usage", action[1]))
            stream.execution.append(event)
        elif (goal and line and receipts and receipts[-1][0] >= len(history) - len(incoming)
              and receipts[-1][1].name == "refuel_data"
              and all(receipts[-1][1].arguments.get(k) == v for k, v in line.items())
              and isinstance(value := receipt_value(receipts[-1][2]), dict) and "new_data_refueling_gb" in value):
            response = AssistantMessage(role="assistant", content=USER_TEST[goal])
        elif route and not revision_hint and revision.had_intervention and (decision["planner_used"] or event["decision"] in (
                "residual_checks_complete", "evidence_sufficient", "no_verified_residual")):
            if event.get("planner_used"):
                stream.execution.append(event)
            stream.execution.append(dict(decision, planned_probe=route))
            response = AssistantMessage(role="assistant", content=QUESTIONS[route])
        elif action and not revision_hint:
            response = AssistantMessage(role="assistant", content=action[1])
            stream.execution.append(event)
        else:
            response = None
        if response:
            state.messages.extend((*incoming, response))
            return response, state
        hint = revision_hint or hint
        if decision and (decision.get("reader_used") or decision["decision"] == "act_on_supported_cause"):
            event = decision
        if hint is None and goal and graph is None:
            hint = ("Compare verified network and device causes. Match the affected line to the user's number. "
                    "Retest the user's reported goal after each attempted repair.")
        original = state.system_messages
        if hint:
            state.system_messages = [*original, SystemMessage(role="system", content=hint)]
        try:
            proposed = self._generate_next_message(message, state)
        finally:
            state.system_messages = original
        if wrong_line_calls(proposed, line):
            proposed = AssistantMessage(role="assistant", content="Please confirm the phone number for the affected line.")
        if any(c.name == "transfer_to_human_agents" for c in proposed.tool_calls or ()) and revision.outcome == "failed":
            if route and not revision_hint and stream.planner_enabled and stream.active_routes.get(revision.context) == route:
                event = dict(decision, planner_used=True, decision="reopen_before_transfer",
                             planned_probe=route)
                proposed = AssistantMessage(role="assistant", content=QUESTIONS[route])
        if graph or event.get("decision") in ("reopen_before_transfer", "act_on_supported_cause") or event.get("reader_used"):
            stream.execution.append(event)
        state.messages.append(proposed)
        return proposed, state


def register(arms):
    from tau2.registry import registry
    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return PlannerAgent(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, profile=profile)
        registry.register_agent_factory(create, profile)
