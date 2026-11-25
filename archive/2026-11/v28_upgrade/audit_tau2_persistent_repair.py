"""Validate purchase evidence reuse and recovery from a bad permission query."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

from pydantic import TypeAdapter
from tau2.data_model.message import AssistantMessage, Message, UserMessage
from v28_rsi.additive_io import durable_save
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, tool_response, visible_messages
from v28_rsi.tau2_dialogue_recovery_actor import RecoveryAgent
from v28_rsi.tau2_directional_learning import final_feedback, repair_state
from v28_rsi.tau2_persistent_repair import (
    PERMISSION_CHECK, PersistentRepairAgent, PlannerExperience, reuse_credit,
)
from v28_rsi.tau2_dialogue_stopping import PHONE_CHECK

SOURCE = Path("studies/tau2_directional_recovery_20261115/ceri_graph_abc")
PAIRED = Path("studies/tau2_diagnostic_checkpoint13_20261115")
ADAPTER = TypeAdapter(list[Message])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def public(path):
    return visible_messages(ADAPTER.validate_python(read(path)["messages"]))


def respond(history, proposed, stream):
    assert isinstance(history[-1], UserMessage)
    agent = object.__new__(PersistentRepairAgent)
    agent.profile = stream.profile
    state = SimpleNamespace(messages=list(history[:-1]), system_messages=[])

    def recorded_proposal(self, message, state):
        state.messages.extend((message, proposed))
        return proposed, state

    token = ACTIVE.set(stream)
    try:
        with patch.object(RecoveryAgent, "generate_next_message", recorded_proposal):
            result, after = agent.generate_next_message(history[-1], state)
        assert result is after.messages[-1] and not after.system_messages
        return result
    finally:
        ACTIVE.reset(token)


def main():
    stream = PlannerExperience("ceri_graph_abc")
    fixed = PlannerExperience("ceri_graph_ab")
    for case in (1, 3):
        feedback = final_feedback(public(SOURCE / f"{case-1:03d}" / "TRAJECTORY.json"))
        stream.observe(case-1, feedback)
        fixed.observe(case-1, feedback)
    assert stream.diagnostic_routes["verified_line"]["reuse_quota"]["tasks"] == [0, 2]
    rows = []
    for row in read(PAIRED / "PROTOCOL.json")["cases"]:
        case = row["case"]
        original = ADAPTER.validate_python(read(SOURCE / f"{case-1:03d}" / "TRAJECTORY.json")["messages"])
        history = visible_messages(original[:row["full_prefix_length"]])
        proposal = tool_response(*row["fixed_tools"])
        assert respond(history, proposal, fixed) is proposal
        replayed = respond(history, proposal, stream)
        assert replayed.content == PHONE_CHECK
        line = repair_state(history).line
        unavailable = UserMessage(role="user", content="My data allowance is exhausted again.")
        assert not reuse_credit([*history, unavailable], stream)
        helpful_report = UserMessage(role="user", content="The phone has cellular service and mobile data is on.")
        continued = [*history, replayed, helpful_report]
        assert reuse_credit(continued, stream)
        second = respond(continued, tool_response(("get_data_usage", line)), stream)
        assert not second.tool_calls
        rows.append({"case": case, "replaces_quota_with": replayed.content,
                     "preserves_credit_on_next_turn": True, "next_question": second.content})
    history = public(PAIRED / "064" / "learned" / "TRAJECTORY.json")
    transfer_turn = next(i for i, message in enumerate(history)
                         if any(c.name == "transfer_to_human_agents"
                                for c in getattr(message, "tool_calls", None) or ()))
    prefix = history[:transfer_turn]
    assert respond(prefix, history[transfer_turn], fixed).content == PERMISSION_CHECK
    wants_transfer = [*prefix, UserMessage(role="user", content="Please transfer me to a human.")]
    assert respond(wants_transfer, history[transfer_turn], fixed) is history[transfer_turn]
    durable_save(Path("studies/tau2_persistent_repair_dev_20261115/OFFLINE.json"),
                 {"model_calls": 0, "rows": rows, "case_64_permission_retry": PERMISSION_CHECK})
    print("Recorded proposals checked:", len(rows), "permission retry verified on case 64")


if __name__ == "__main__":
    main()
