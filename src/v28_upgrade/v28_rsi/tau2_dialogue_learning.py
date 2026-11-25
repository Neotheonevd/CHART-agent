"""Cross-task evidence for the official Telecom dialogue policy."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal, InvalidOperation
import re

from tau2.data_model.message import AssistantMessage, UserMessage

from v28_rsi.core import digest
from v28_rsi.tau2_dialogue import (MMS, STILL_FAILS, VERIFY, actions_and_receipts, receipt_value, verified_line)

RULES = {
    "delivery_stalled": re.compile(r"\b(?:stuck (?:on|at|sending|in)|keeps? (?:spinning|trying)|stays? (?:pending|on sending))\b", re.I),
    "delivery_error": re.compile(r"\b(?:red exclamation|red error|not delivered|undelivered|failed to upload)\b", re.I),
    "no_arrival": re.compile(r"\b(?:never arrived|never shows? up|never got (?:it|the picture)|nothing arrived)\b", re.I),
}
RESOLVED = re.compile(r"\b(?:went through|was delivered|picture arrived|can send (?:it|mms) now)\b", re.I)
NEGATED = re.compile(r"\b(?:no longer|not anymore|not stuck|not pending|no red|now works|isn't|is not|wasn't|was not)\b", re.I)
ACTIVE = ContextVar("tau2_ceri_active_skill", default=())


def classify(text):
    if STILL_FAILS.search(text) or NEGATED.search(text) or RESOLVED.search(text):
        return None
    return next((name for name, pattern in RULES.items() if pattern.search(text)), None)


def known_failure(text, active):
    return bool(STILL_FAILS.search(text) or classify(text) in active)


def observation(messages):
    """Extract a pattern only from statements visible to the customer-service agent."""
    if not any(isinstance(m, UserMessage) and MMS.search(m.content or "") for m in messages):
        return None
    _, receipts = actions_and_receipts(messages)
    target = verified_line(messages, receipts)
    if not target:
        return None
    carrier = [i for i, call, body in receipts if call.name == "enable_roaming" and call.arguments == target
               and receipt_value(body.strip()) == "Roaming enabled successfully"]
    if not carrier:
        return None
    verify = next((i for i, m in enumerate(messages) if i > carrier[-1] and isinstance(m, AssistantMessage)
                   and m.content == VERIFY), None)
    if verify is None:
        return None
    reports = [(i, (m.content or "").replace("’", "'")) for i, m in enumerate(messages)
               if i > verify and isinstance(m, UserMessage) and m.content]
    if not reports:
        return None
    first, reply = reports[0]
    rule = classify(reply)
    if rule is None:
        return None
    outcome = next(((i, "failed" if STILL_FAILS.search(t) else "resolved")
                    for i, t in reports[1:] if STILL_FAILS.search(t) or
                    (RESOLVED.search(t) and not NEGATED.search(t))), None)
    if outcome is None:
        return None
    if outcome[1] == "resolved":
        return rule, False
    # A later public clarification plus an account-bound quota receipt validates the read route.
    for i, call, body in receipts:
        if i <= first or call.name != "get_data_usage" or call.arguments != target:
            continue
        data = receipt_value(body)
        if not isinstance(data, dict) or data.get("line_id") != target["line_id"]:
            continue
        try:
            used, cap, added = (Decimal(str(data.get(key))) for key in
                                ("data_used_gb", "data_limit_gb", "data_refueling_gb"))
        except InvalidOperation:
            continue
        if all(value.is_finite() and value >= 0 for value in (used, cap, added)):
            return rule, used >= cap + added
    return None


class SkillStream:
    def __init__(self, *, frozen=False):
        self.frozen = frozen
        self.active = set()
        self.drafts = {}
        self.lineage = []
        self.seen = set()

    @property
    def policy_hash(self):
        return digest(sorted(self.active))

    @contextmanager
    def dispatch(self):
        token = ACTIVE.set(tuple(sorted(self.active)))
        try:
            yield self.policy_hash
        finally:
            ACTIVE.reset(token)

    def observe(self, ordinal, messages):
        if ordinal in self.seen:
            raise ValueError("Task already observed by this skill stream")
        self.seen.add(ordinal)
        feedback = observation(messages)
        if self.frozen or feedback is None:
            return
        rule, positive = feedback
        if rule in self.active and not positive:
            parent = self.policy_hash
            self.active.remove(rule)
            self.lineage.append({"rule": rule, "state": "reverted", "task": ordinal,
                                 "parent": parent, "policy": self.policy_hash})
            return
        if rule in self.active:
            return
        draft = self.drafts.get(rule)
        if draft is None:
            if positive:
                earlier = next((row for row in reversed(self.lineage) if row["rule"] == rule), None)
                self.drafts[rule] = {"rule": rule, "parent": self.policy_hash, "construction": ordinal,
                                     "validation": [], "inherits": digest(earlier) if earlier else None}
            return
        draft["validation"].append({"task": ordinal, "supports": positive})
        outcomes = Counter(item["supports"] for item in draft["validation"])
        if outcomes[False] or outcomes[True] >= 2:
            if not outcomes[False]:
                self.active.add(rule)
            draft.update(state="rejected" if outcomes[False] else "activated", policy=self.policy_hash)
            self.lineage.append(draft)
            del self.drafts[rule]

    def export(self):
        return {"active": sorted(self.active), "policy": self.policy_hash, "drafts": self.drafts,
                "lineage": self.lineage, "observed_tasks": sorted(self.seen)}

