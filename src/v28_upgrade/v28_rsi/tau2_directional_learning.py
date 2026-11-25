"""Learn which public observation distinguishes remaining Telecom causes."""

from dataclasses import dataclass

from tau2.data_model.message import AssistantMessage, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import actions_and_receipts, receipt_value, verified_line
from v28_rsi.tau2_dialogue_planner_feedback import (
    ACTIVE, DESCRIPTIONS, QUESTIONS, requested_goal, revision_for, tool_response,
    visible_messages,
)
from v28_rsi.tau2_dialogue_stopping import ACCOUNT_CHANGES
from v28_rsi.tau2_dialogue_recovery_actor import (
    PlannerExperience as PreviousExperience, RecoveryAgent, final_feedback as previous_feedback,
)
from v28_rsi.tau2_evidence_graph import quota_state
from v28_rsi.tau2_pre_escalation_check import EXPLICIT_TRANSFER, linked_graphs, next_check


@dataclass
class State:
    revision: object
    direction: dict | None
    line: dict | None
    quota: tuple
    projected_quota: tuple | None


def repair_state(history):
    revision = revision_for(history, requested_goal(history))
    graphs = linked_graphs(revision, [(i, m.content) for i, m in enumerate(history)
                                      if isinstance(m, UserMessage) and m.content])
    _, receipts = actions_and_receipts(history)
    line = verified_line(history, receipts)
    quota = []
    last_read = None
    projected = None
    if line:
        for turn, call, body in receipts:
            if any(call.arguments.get(key) != identifier for key, identifier in line.items()):
                continue
            value = receipt_value(body)
            if call.name == "get_data_usage" and (status := quota_state(value, line)):
                quota.append((turn, status))
                last_read = value
                projected = None
            elif call.name == "refuel_data" and isinstance(value, dict) and "new_data_refueling_gb" in value:
                quota.append((turn, "changed"))
                updated = (dict(last_read, data_refueling_gb=value["new_data_refueling_gb"])
                           if quota_state(last_read, line) == "exhausted" else None)
                projected = (turn, "available") if quota_state(updated, line) == "available" else None
                last_read = None
            elif call.name in ACCOUNT_CHANGES:
                projected = last_read = None
    return State(revision, graphs["learning_target"], line, tuple(quota), projected)


def contrast(state):
    target = state.direction
    return target if target and target["kind"] == "distinguish_remaining_causes" else None


def final_feedback(messages):
    history = visible_messages(messages)
    feedback = previous_feedback(history)
    current = repair_state(history)
    calls, receipts = actions_and_receipts(history)
    issued_at = {call.id: i for i, m in enumerate(history) if isinstance(m, AssistantMessage)
                 for call in m.tool_calls or () if call.id in calls}
    candidate_observations = []
    for turn, call, body in receipts:
        if call.name != "get_data_usage":
            continue
        probe = issued_at[call.id]
        before = repair_state(history[:probe])
        target = contrast(before)
        if not before.line or before.line != current.line or call.arguments != before.line:
            continue
        status = quota_state(receipt_value(body), before.line)
        if (status and before.projected_quota and before.revision.goal == "mms"
                and before.revision.outcome == "failed"
                and before.revision.retest > before.projected_quota[0]):
            candidate_observations.append({
                "route": "reuse_quota", "context": "verified_line",
                "answer": status, "sources": [before.projected_quota[0], turn],
                "direction": {"kind": "preserve_verified_repair"},
            })
        known = before.quota[-1][1] if before.quota else None
        if target and status and known in (None, "changed"):
            candidate_observations.append({"route": "quota", "context": before.revision.context,
                                           "answer": status, "sources": [probe, turn],
                                           "direction": target})
    for row in feedback["directional_attempts"]:
        if row["information_gain"] and row["route"] in QUESTIONS:
            candidate_observations.append({
                "route": row["route"], "context": row["context"], "answer": row["answer"],
                "sources": row["sources"], "direction": row["learning_target"],
            })
    return dict(feedback, routes=[], diagnostic_observations=candidate_observations)


class PlannerExperience(PreviousExperience):
    def __init__(self, profile):
        super().__init__(profile)
        self.diagnostic_examples = {}
        self.diagnostic_routes = {}

    @property
    def policy_hash(self):
        return digest({"previous": super().policy_hash, "diagnostic_routes": self.diagnostic_routes})

    def observe(self, index, feedback):
        super().observe(index, dict(feedback, routes=[]))
        if not self.planner_enabled:
            return
        for row in feedback.get("diagnostic_observations", ()):
            # The same verified-line quota calculation applies in every
            # device context. Phone reports keep their original scope.
            context = "verified_line" if row["route"] == "quota" else row["context"]
            key = (context, row["route"])
            witnesses = self.diagnostic_examples.setdefault(key, {})
            if index in witnesses:
                continue
            witnesses[index] = row
            answers = {example["answer"] for example in witnesses.values()}
            if row["route"] == "reuse_quota":
                if len(witnesses) < 2 or answers != {"available"}:
                    routes = self.diagnostic_routes.get(context, {})
                    if row["route"] in routes:
                        parent = self.policy_hash
                        del routes[row["route"]]
                        self.lineage.append({"layer": "diagnostic", "state": "reverted", "task": index,
                                             "route": row["route"], "context": context,
                                             "parent": parent, "successor": self.policy_hash})
                    continue
            elif len(witnesses) < 2 or (row["route"] != "quota" and len(answers) < 2):
                continue
            routes = self.diagnostic_routes.get(context, {})
            if row["route"] in routes:
                continue
            parent = self.policy_hash
            self.diagnostic_routes[context] = routes
            routes[row["route"]] = {"score": 1, "tasks": sorted(witnesses)}
            self.lineage.append({"layer": "diagnostic", "state": "activated", "task": index,
                                 "route": row["route"], "context": context,
                                 "parent": parent, "successor": self.policy_hash})

    def export(self):
        return dict(super().export(), diagnostic_routes=self.diagnostic_routes,
                    diagnostic_examples=[{"context": context, "route": route, "cases": cases}
                                         for (context, route), cases in self.diagnostic_examples.items()])


def learned_check(history, stream, tools):
    if not history or not isinstance(history[-1], UserMessage):
        return None
    if EXPLICIT_TRANSFER.search(history[-1].content or ""):
        return None
    state = repair_state(history)
    target = contrast(state)
    if state.revision.outcome != "failed" or state.revision.retest != len(history) - 1:
        return None
    routes = {**stream.diagnostic_routes.get(state.revision.context, {}),
              **stream.diagnostic_routes.get("verified_line", {})}
    if not routes:
        return None
    if ("reuse_quota" in routes and state.projected_quota
            and (not state.direction or state.direction["kind"] == "distinguish_remaining_causes")
            and state.revision.retest > state.projected_quota[0]
            and (candidate := next_check(history)) and candidate["check"] in DESCRIPTIONS):
        return ("reuse_quota", AssistantMessage(role="assistant", content=candidate["question"]),
                {"kind": "preserve_verified_repair", "source_turn": state.projected_quota[0]},
                routes["reuse_quota"])
    if not target:
        return None
    if ("quota" in routes and "get_data_usage" in tools and state.line
            and (not state.quota or state.quota[-1][1] == "changed")):
        return "quota", tool_response(("get_data_usage", state.line)), target, routes["quota"]
    defaults = next_check(history, {state.revision.context: routes})
    if defaults and defaults.get("policy_evidence") and defaults["check"] in DESCRIPTIONS:
        return (defaults["check"], AssistantMessage(role="assistant", content=defaults["question"]),
                target, defaults["policy_evidence"])
    return None


class DirectionalAgent(RecoveryAgent):
    def generate_next_message(self, message, state):
        stream = ACTIVE.get()
        if stream is not None and stream.profile == self.profile and stream.planner_enabled:
            if action := learned_check([*state.messages, message], stream, self.tool_names):
                route, response, target, evidence = action
                stream.execution.append({"decision": "learned_diagnostic_probe", "planned_probe": route,
                                         "planner_used": True, "result": "failed",
                                         "learning_target": target, "policy_evidence": evidence})
                state.messages.extend((message, response))
                return response, state
        return super().generate_next_message(message, state)


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return DirectionalAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                    llm_args=llm_args, profile=profile)

        registry.register_agent_factory(create, profile)
