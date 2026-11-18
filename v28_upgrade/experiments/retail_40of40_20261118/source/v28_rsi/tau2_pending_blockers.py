"""Retain publicly confirmed unresolved prerequisites before automatic handoff."""

import re

from tau2.data_model.message import AssistantMessage, MultiToolMessage, UserMessage

from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, ROAM, report_facts
from v28_rsi.tau2_dialogue_stopping import USER_TEST
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_persistent_repair import PersistentRepairAgent, PlannerExperience, final_feedback
from v28_rsi.tau2_pre_escalation_check import EXPLICIT_TRANSFER

ROAM_NEGATED = re.compile(r"\bdata roaming (?:is |was )?not enabled\b", re.I)
ABROAD = re.compile(r"\b(?:i.m|i am|currently|now|i live|i.ll be)\b.{0,32}\b(?:abroad|overseas|in france)\b", re.I)
HOME = re.compile(r"\b(?:not (?:abroad|overseas)|(?:back|currently|now) (?:at )?home)\b", re.I)
REQUESTS = {
    "roaming": "Your phone's data roaming is off and you're abroad. Please turn Data Roaming ON using "
               "toggle_roaming, then tell me whether it is enabled.",
    "wifi_calling": "The last check showed Wi-Fi Calling is on. Please turn Wi-Fi Calling OFF "
                    "using toggle_wifi_calling, then tell me its status.",
}


def blocker_graph(history):
    """Latest explicit public evidence supersedes a prior observation."""
    latest = {}
    for turn, message in enumerate(history):
        if not isinstance(message, UserMessage) or not message.content:
            continue
        for part in re.split(r"[.?!\n]+", message.content):
            if HOME.search(part):
                latest["travel"] = (turn, "home")
            elif ABROAD.search(part) and not re.search(r"\b(?:if|might|i.ll)\b", part, re.I):
                latest["travel"] = (turn, "abroad")
            if "?" in message.content and re.match(r"\s*(?:should|can|could|do)\b", part, re.I):
                continue
            observed = report_facts(part)
            for route in ("wifi_calling",):
                if route in observed:
                    latest[route] = (turn, observed[route])
            if ROAM_NEGATED.search(part):
                latest["roaming"] = (turn, "blocked")
            elif (match := ROAM.search(part)) and not re.search(r"\b(?:if|will|should|can)\b", part, re.I):
                latest["roaming"] = (turn, "blocked" if match[1].lower() in ("off", "disabled", "no") else "clear")
    pending = {}
    for route, request in REQUESTS.items():
        fact = latest.get(route)
        if not fact or fact[1] != "blocked":
            continue
        if route == "roaming" and latest.get("travel", (None, ""))[1] != "abroad":
            continue
        tried = any(isinstance(m, AssistantMessage) and m.content == request for m in history)
        pending[route] = {"source_turn": fact[0], "tried": tried,
                          "travel_source": latest.get("travel", (None, ""))[0] if route == "roaming" else None}
    return {"latest": latest, "pending": pending}


def before_handoff(history):
    state = repair_state(history)
    if state.revision.goal != "mms" or state.revision.outcome != "failed":
        return None
    if any(isinstance(m, UserMessage) and EXPLICIT_TRANSFER.search(m.content or "") for m in history):
        return None
    for route, blocker in blocker_graph(history)["pending"].items():
        if not blocker["tried"]:
            return route, blocker, AssistantMessage(role="assistant", content=REQUESTS[route])
    return None


def completed_guard_retest(history):
    if not history or not isinstance(history[-1], UserMessage):
        return None
    request = next((m for m in reversed(history[:-1]) if isinstance(m, AssistantMessage)), None)
    if request is None:
        return None
    route = next((name for name, text in REQUESTS.items() if request.content == text), None)
    if route and blocker_graph(history)["latest"].get(route) == (len(history)-1, "clear"):
        return route
    return None


class PendingBlockerAgent(PersistentRepairAgent):
    def generate_next_message(self, message, state):
        incoming = list(message.tool_messages) if isinstance(message, MultiToolMessage) else [message]
        history = [*state.messages, *incoming]
        stream = ACTIVE.get()
        if not isinstance(message, MultiToolMessage) and (route := completed_guard_retest(history)):
            if not EXPLICIT_TRANSFER.search(getattr(message, "content", "") or ""):
                reply = AssistantMessage(role="assistant", content=USER_TEST["mms"])
                stream.execution.append({"decision": "verify_retained_blocker_repair", "blocker": route})
                state.messages.extend((message, reply))
                return reply, state
        reply, updated = super().generate_next_message(message, state)
        if any(call.name == "transfer_to_human_agents" for call in reply.tool_calls or ()):
            pending = before_handoff(history)
            if pending:
                route, evidence, corrected = pending
                updated.messages[-1] = corrected
                stream.execution.append({"decision": "retained_blocker_before_transfer",
                                         "blocker": route, **evidence})
                return corrected, updated
        return reply, updated


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return PendingBlockerAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                       llm_args=llm_args, profile=profile)

        registry.register_agent_factory(create, profile)
