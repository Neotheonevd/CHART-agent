"""Choose one unresolved, task-relevant check before automatic Telecom escalation."""
import re

from v28_rsi.tau2_dialogue_planner_feedback import (
    FUTURE, MMS_CONTEXT, QUESTIONS, VERIFY_GOAL, requested_goal, revision_for,
)
from v28_rsi.tau2_dialogue_stopping import USER_TEST

EXPLICIT_TRANSFER = re.compile(
    r"\b(?:please transfer|connect me|speak (?:to|with)|talk (?:to|with)|"
    r"yes.{0,30}(?:transfer|human)|escalate (?:this|me))\b", re.I,
)
PERMISSION_STATE = re.compile(r"\b(sms|storage)\b\s*:\s*(not granted|granted|denied)\b", re.I)


def permission_evidence(reports):
    """Accumulate explicit per-permission observations; intentions are not receipts."""
    observed = {}
    latest = -1
    for index, text in reports:
        if FUTURE.search(text):
            continue
        values = PERMISSION_STATE.findall(text.replace("**", ""))
        for key, value in values:
            observed[key.lower()] = value.lower()
            latest = index
    if not observed:
        return None
    status = ("blocked" if any(v != "granted" for v in observed.values()) else
              "clear" if len(observed) == 2 else "partial")
    return latest, status


def repair_evidence(revision):
    """Link a confirmed blocker to its later local state and any goal retest."""
    return [
        {"prerequisite": route["route"], "probe_turn": route["sources"][0],
         "blocked_turn": route["sources"][1], "clear_turn": route.get("after_change"),
         "goal_retest": route.get("retest")}
        for route in revision.route_receipts if route["answer"] == "blocked"
    ]


def linked_graphs(revision, reports=()):
    """Use public message positions as shared identifiers across the two graphs."""
    facts = dict(revision.facts)
    permission = permission_evidence(reports)
    if permission and permission[0] >= facts.get("permissions", (-1, None))[0]:
        facts["permissions"] = permission
    attribution = {
        name: {"source_turn": turn, "status": status}
        for name, (turn, status) in facts.items()
    }
    repairs = repair_evidence(revision)
    corrected = sorted({
        edge["prerequisite"] for edge in repairs
        if edge["goal_retest"] == (revision.retest, "failed")
        and attribution.get(edge["prerequisite"], {}).get("status") == "clear"
    })
    graphs = {"goal": revision.goal, "attribution": attribution, "repairs": repairs,
              "retest": revision.retest, "outcome": revision.outcome,
              "corrected_but_unresolved": corrected}
    graphs["learning_target"] = learning_target(graphs)
    return graphs


def learning_target(graphs):
    """Choose the next capability to validate from the observed repair state."""
    if graphs["goal"] != "mms" or graphs["outcome"] == "resolved":
        return None
    facts = graphs["attribution"]
    awaiting_test = [
        edge for edge in graphs["repairs"]
        if edge["clear_turn"] is not None and edge["clear_turn"] > graphs["retest"]
        and edge["goal_retest"] is None
        and facts.get(edge["prerequisite"], {}).get("status") == "clear"
    ]
    if awaiting_test:
        latest = max(awaiting_test, key=lambda edge: edge["clear_turn"])
        return {"kind": "verify_goal_after_change", "prerequisites": [latest["prerequisite"]],
                "source_turn": latest["clear_turn"]}
    if graphs["outcome"] != "failed":
        return None
    supported = sorted(
        name for name, fact in facts.items()
        if name in QUESTIONS and name != "travel" and fact["status"] == "blocked"
        and (name != "roaming" or facts.get("travel", {}).get("status") == "blocked")
    )
    if supported:
        return {"kind": "act_on_supported_cause", "prerequisites": supported,
                "source_turn": max(facts[name]["source_turn"] for name in supported)}
    corrected = graphs["corrected_but_unresolved"]
    if corrected:
        return {"kind": "distinguish_remaining_causes", "prerequisites": corrected,
                "source_turn": graphs["retest"]}
    return None


def next_check(history, learned_routes=None):
    """Return a read-only question and its source, or defer to the original action."""
    if requested_goal(history) != "mms":
        return None
    reports = [(i, m.content) for i, m in enumerate(history) if m.role == "user" and m.content]
    if not reports or any(EXPLICIT_TRANSFER.search(text) for _, text in reports):
        return None
    revision = revision_for(history, "mms")
    if revision.outcome != "failed":
        return None
    graphs = linked_graphs(revision, reports)
    target = graphs["learning_target"]

    # A locally cleared blocker after the previous failure needs a new
    # goal test. The older test says nothing about the updated state.
    if target and target["kind"] == "verify_goal_after_change" and not any(
        m.role == "assistant" and m.content
        and MMS_CONTEXT.search(m.content) and VERIFY_GOAL.search(m.content)
        for m in history[target["source_turn"] + 1:]
    ):
        return {"check": "mms_retest", "question": USER_TEST["mms"],
                "source_turn": target["source_turn"], "failed_retest": revision.retest,
                "learning_target": target}

    # A general network check can inform diagnosis, but it does not retest MMS.
    # If it displaced the last goal test, restore the actual task feedback first.
    latest_index, latest_text = reports[-1]
    if latest_index > revision.retest and re.search(
        r"speed test|network status", latest_text, re.I
    ):
        question = USER_TEST["mms"]
        if not any(m.role == "assistant" and m.content == question
                   for m in history[revision.retest + 1:]):
            return {"check": "mms_retest", "question": question,
                    "source_turn": latest_index, "failed_retest": revision.retest,
                    "learning_target": target}

    facts = {name: (node["source_turn"], node["status"])
             for name, node in graphs["attribution"].items()}

    # A completed APN reset and an unchanged goal retest make another APN
    # check low priority unless a later report again implicates that setting.
    applied_apn = max((i for i, text in reports if re.search(
        r"apn reset (?:has been |was )?applied|reset (?:the )?apn settings and rebooted",
        text, re.I,
    )), default=-1)
    candidates = []
    travel = facts.get("travel", (-1, None))
    if travel[1] == "blocked":
        candidates.append(("roaming", travel[0]))
    if travel[1] is None and "roaming" in facts:
        candidates.append(("travel", facts["roaming"][0]))
    candidates.extend((name, revision.retest) for name in ("permissions", "apn", "wifi_calling"))
    # Learned experience only ranks eligible open branches after an observed
    # local fix failed to restore the goal.
    routes = ((learned_routes or {}).get(revision.context, {})
              if target and target["kind"] == "distinguish_remaining_causes" else {})
    eligible = []
    for name, anchor in candidates:
        position, state = facts.get(name, (-1, None))
        if name == "apn" and position <= applied_apn < revision.retest and applied_apn >= 0:
            continue
        # A prior question can be unanswered. A partial report or a state
        # invalidated by a repair can justify one focused follow-up.
        if state not in (None, "partial", "pending"):
            continue
        prior_question = revision.asked.get(name, -1)
        if prior_question >= 0 and not (state in ("partial", "pending") and position > prior_question):
            continue
        if any(m.role == "assistant" and m.content == QUESTIONS[name] for m in history):
            continue
        eligible.append((name, max(position, anchor)))
    if not eligible:
        return None
    fixed = eligible[0][0]
    name, anchor = max(eligible, key=lambda pair: routes.get(pair[0], {}).get("score", 0))
    return {"check": name, "question": QUESTIONS[name], "source_turn": anchor,
            "failed_retest": revision.retest, "fixed_check": fixed,
            "policy_evidence": routes.get(name) if name != fixed else None,
            "corrected_but_unresolved": graphs["corrected_but_unresolved"],
            "learning_target": target}
