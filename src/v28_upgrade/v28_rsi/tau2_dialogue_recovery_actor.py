"""An opt-in Telecom actor that validates a proposed handoff against current evidence."""
from tau2.data_model.message import AssistantMessage

from v28_rsi.tau2_dialogue_planner_feedback import (
    ACTIVE, PlannerAgent, PlannerExperience, final_feedback as previous_feedback,
    requested_goal, revision_for, visible_messages,
)

__all__ = ["PlannerExperience", "final_feedback", "register"]
from v28_rsi.tau2_pre_escalation_check import linked_graphs, next_check


def final_feedback(messages):
    history = visible_messages(messages)
    revision = revision_for(history, requested_goal(history))
    graphs = linked_graphs(revision, [
        (turn, m.content) for turn, m in enumerate(history) if m.role == "user"
    ])
    feedback = previous_feedback(messages)
    # Learn follow-up probes only from a completed earlier intervention with
    # a failed goal retest. Keep all graph evidence for audit.
    attempts = []
    for route in feedback["routes"]:
        probe, answer = route["sources"]
        # Use the graph as it stood when the agent chose the probe. Final
        # observations must not decide what the earlier agent could know.
        prefix = history[:probe]
        prior = linked_graphs(revision_for(prefix, requested_goal(prefix)), [
            (turn, m.content) for turn, m in enumerate(prefix) if m.role == "user"
        ])
        target = prior["learning_target"]
        if (not target or target["kind"] != "distinguish_remaining_causes"
                or route["route"] in target["prerequisites"]):
            continue
        observed = dict(route)
        observed["learning_target"] = target
        if "after_change" in observed and observed["after_change"] <= answer:
            observed.pop("after_change")
            observed.pop("retest", None)
        retest = observed.get("retest")
        clear = observed.get("after_change")
        observed["accepted"] = bool(
            observed["information_gain"] and observed["answer"] == "blocked"
            and clear is not None and retest and clear < retest[0]
            and retest[1] == "resolved"
        )
        attempts.append(observed)
    # Preserve incomplete or unsuccessful attempts. Generalization and net
    # gain are measured separately against the fixed actor on later tasks.
    return dict(feedback, routes=[row for row in attempts if row["accepted"]],
                repair_graphs=graphs, directional_attempts=attempts)


class RecoveryAgent(PlannerAgent):
    """Use the existing actor and override only an eligible transfer proposal."""

    def _generate_next_message(self, message, state):
        response = super()._generate_next_message(message, state)
        if not any(call.name == "transfer_to_human_agents" for call in response.tool_calls or ()):
            return response
        # The original actor has already appended the visible incoming message.
        stream = ACTIVE.get()
        candidate = next_check(state.messages, getattr(stream, "active_routes", {}))
        if candidate is None:
            return response
        # Keep the fallback bounded on the current public history. A later
        # episode can earn another check through a fresh, failed goal retest.
        if any(
            event.get("decision") == "verify_before_transfer"
            and event.get("retest") == candidate["failed_retest"]
            and event.get("question_turn", len(state.messages)) < len(state.messages)
            and state.messages[event["question_turn"]].content == event.get("question")
            for event in stream.execution
        ):
            return response
        stream.execution.append({
            "decision": "verify_before_transfer",
            "planned_probe": candidate["check"],
            "source_turn": candidate["source_turn"],
            "question_turn": len(state.messages),
            "question": candidate["question"],
            "retest": candidate["failed_retest"],
            "result": "failed",
            "planner_used": bool(candidate.get("policy_evidence")),
            "fixed_check": candidate.get("fixed_check", candidate["check"]),
            "policy_evidence": candidate.get("policy_evidence"),
            "corrected_but_unresolved": candidate.get("corrected_but_unresolved", []),
            "learning_target": candidate.get("learning_target"),
        })
        return AssistantMessage(role="assistant", content=candidate["question"])


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return RecoveryAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                 llm_args=llm_args, profile=profile)

        registry.register_agent_factory(create, profile)
