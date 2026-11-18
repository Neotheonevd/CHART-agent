"""Learn to finish an evidenced local intervention before reopening diagnosis."""

from dataclasses import dataclass
import re

from tau2.data_model.message import AssistantMessage, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue_planner_feedback import ACTIVE, FUTURE, MMS_CONTEXT, VERIFY_GOAL, visible_messages
from v28_rsi.tau2_dialogue_stopping import USER_TEST
from v28_rsi.tau2_directional_learning import repair_state
from v28_rsi.tau2_pending_blockers import PendingBlockerAgent, PlannerExperience as PreviousExperience
from v28_rsi.tau2_pending_blockers import final_feedback as previous_feedback
from v28_rsi.tau2_pre_escalation_check import EXPLICIT_TRANSFER


APN_PENDING = re.compile(
    r"\bapn\b[^.\n!?]{0,90}\breset(?:ting)? (?:at|on|upon|after) (?:the )?(?:next )?reboot\b"
    r"|\bapn\b[^.\n!?]{0,65}\bthey.ll reset at reboot\b", re.I,
)
APN_COMPLETED = re.compile(
    r"\b(?:rebooted|restarted)\b[^.!?\n]{0,64}\b(?:reset|restored|applied)\b[^.!?\n]{0,50}\bapn\b"
    r"|\b(?:rebooted|restarted)\b[^.!?\n]{0,64}\bapn (?:settings|reset)\b"
    r"[^.!?\n]{0,30}\b(?:reset|restored|applied)\b"
    r"|\bapn\b[^.!?\n]{0,65}\b(?:applied|reset|restored)\b[^.!?\n]{0,50}\b(?:after|following) (?:the )?reboot\b", re.I,
)
REBOOT_REQUEST = re.compile(r"\b(?:please|use|run|go ahead)\b[^.!?\n]{0,75}\b(?:reboot_device|reboot|restart)\b", re.I)
NONASSERTION = re.compile(r"\b(?:if|maybe|might|did not|didn't|hasn't|never)\b", re.I)
APN_REBOOT = ("Please use reboot_device to finish applying the APN reset, then tell me "
              "whether the phone restarted and the APN reset was applied.")
MODE = "finish_apn_reset"


@dataclass
class Commitment:
    pending: int
    asked: int | None = None
    completed: int | None = None


def apn_commitments(history):
    """Link a current prerequisite to its action and local receipt."""
    commitments = []
    for turn, message in enumerate(history):
        text = (message.content or "").replace("’", "'")
        if isinstance(message, UserMessage):
            clauses = re.split(r"(?<=[.!?])\s+|\n", text)
            for clause in clauses:
                if clause.endswith("?") or NONASSERTION.search(clause) or FUTURE.search(clause):
                    continue
                if APN_PENDING.search(clause):
                    if not commitments or commitments[-1].completed is not None:
                        commitments.append(Commitment(turn))
                elif APN_COMPLETED.search(clause):
                    if commitments and commitments[-1].completed is None and commitments[-1].asked is not None:
                        commitments[-1].completed = turn
        elif isinstance(message, AssistantMessage) and commitments:
            current = commitments[-1]
            if current.completed is None and current.asked is None and REBOOT_REQUEST.search(text):
                current.asked = turn
    return commitments


def graph_decision(history):
    if not history or not isinstance(history[-1], UserMessage):
        return None
    if any(isinstance(m, UserMessage) and EXPLICIT_TRANSFER.search(m.content or "") for m in history):
        return None
    state = repair_state(history)
    if state.revision.goal != "mms" or state.revision.outcome != "failed":
        return None
    commitments = apn_commitments(history)
    if not commitments:
        return None
    latest = commitments[-1]
    # Keep an in-progress intervention bound to the failure that motivated it.
    # A newer failed retest cannot attest that the APN reset was applied.
    if latest.completed is None and latest.asked is None and latest.pending == len(history) - 1:
        return {"target": MODE, "action": APN_REBOOT, "pending": latest.pending,
                "failed_retest": state.revision.retest}
    if latest.completed == len(history) - 1 and history[latest.asked].content == APN_REBOOT:
        return {"target": "verify_goal_after_apn", "action": USER_TEST["mms"],
                "pending": latest.pending, "confirmed": latest.completed,
                "failed_retest": state.revision.retest}
    return None


def observed_commitments(history):
    """Credit local progress; record the goal retest separately."""
    observations = []
    edges = apn_commitments(history)
    for number, edge in enumerate(edges):
        before = repair_state(history[:edge.pending + 1]).revision
        if before.goal != "mms" or before.outcome != "failed" or before.retest >= edge.pending:
            continue
        limit = edges[number + 1].pending if number + 1 < len(edges) else len(history)
        test = next((turn for turn, msg in enumerate(history[:limit])
                     if turn > (edge.completed if edge.completed is not None else edge.pending)
                     and isinstance(msg, AssistantMessage) and MMS_CONTEXT.search(msg.content or "")
                     and VERIFY_GOAL.search(msg.content or "")), None)
        if test is None:
            continue
        outcome = next((turn for turn in range(test + 1, limit)
                        if isinstance(history[turn], UserMessage)
                        and repair_state(history[:turn + 1]).revision.retest == turn), None)
        if outcome is None:
            continue
        observations.append({"pending": edge.pending, "failed_retest": before.retest,
                             "action_turn": edge.asked, "receipt": edge.completed,
                             "goal_retest": outcome, "goal_outcome": repair_state(history[:outcome + 1]).revision.outcome})
    return observations


def final_feedback(messages):
    history = visible_messages(messages)
    return dict(previous_feedback(history), commitments=observed_commitments(history))


class PlannerExperience(PreviousExperience):
    def __init__(self, profile):
        super().__init__(profile)
        self.apn_witnesses = {}
        self.apn_examples = {}
        self.apn_validated = False

    @property
    def policy_hash(self):
        return digest({"base": super().policy_hash, MODE: self.apn_validated})

    def observe(self, index, feedback):
        super().observe(index, feedback)
        if not self.planner_enabled or not (examples := feedback.get("commitments")):
            return
        self.apn_examples[index] = examples
        confirmed = next((row for row in examples if row["receipt"] is not None), None)
        if confirmed is None:
            return
        self.apn_witnesses[index] = confirmed
        if len(self.apn_witnesses) == 2 and not self.apn_validated:
            parent = self.policy_hash
            self.apn_validated = True
            self.lineage.append({"layer": "diagnostic", "state": "activated", "task": index,
                                 "route": MODE, "parent": parent, "successor": self.policy_hash,
                                 "witness_tasks": sorted(self.apn_witnesses)})

    def export(self):
        return dict(super().export(), apn_validated=self.apn_validated,
                    apn_examples=self.apn_examples)


class CommitmentAgent(PendingBlockerAgent):
    def generate_next_message(self, message, state):
        stream = ACTIVE.get()
        if stream and stream.profile == self.profile and stream.apn_validated:
            if decision := graph_decision([*state.messages, message]):
                action = AssistantMessage(role="assistant", content=decision["action"])
                stream.execution.append(dict(decision, decision="apply_graph_commitment", planner_used=True,
                                             witness_tasks=sorted(stream.apn_witnesses)))
                state.messages.extend((message, action))
                return action, state
        return super().generate_next_message(message, state)


def register(arms):
    from tau2.registry import registry

    for profile in arms:
        def create(tools, domain_policy, llm, llm_args, profile=profile, **_):
            return CommitmentAgent(tools=tools, domain_policy=domain_policy, llm=llm,
                                   llm_args=llm_args, profile=profile)

        registry.register_agent_factory(create, profile)
