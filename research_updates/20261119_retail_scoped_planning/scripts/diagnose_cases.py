"""Trace all full-versus-peer outcome changes using native messages and action receipts."""
from collections import defaultdict
import re

from study import ARMS, OUT, evidence, plan, store


ADDRESS = "modify_pending_order_address"
ADDRESS_LANGUAGE = re.compile(
    r"shipping address|ship(?:ped)? (?:it |to )|sent to|send (?:it |to )|delivery address|change the address",
    re.I,
)


def load_episode(group, case, arm):
    directory = OUT / group / "cases" / case / arm
    result = store.read(directory / "RESULT.json")
    messages = store.read(directory / "MESSAGES.json")
    assert result["conversation_sha256"] == store.sha(directory / "MESSAGES.json")
    return result, messages


def accepted_writes(messages):
    calls = {c["id"]: c for m in messages if m["role"] == "assistant" for c in m.get("tool_calls") or []}
    _, _, facts = evidence.observed(messages)
    for fact in facts:
        message = messages[fact["receipt_message"]]
        order = calls[message["id"]]["arguments"]["order_id"]
        yield order, {key: fact[key] for key in (
            "action", "before", "after", "before_message", "call_message", "receipt_message", "receipt_digest")}


def trace(group, case, arm, result, messages, aliases):
    directory = OUT / group / "cases" / case / arm
    grade = store.read(directory / "GRADE.json")
    actions = store.read(directory / "ACTIONS.json")
    assert result["grade_sha256"] == store.sha(directory / "GRADE.json")
    assert result["actions_sha256"] == store.sha(directory / "ACTIONS.json")
    writes = []
    for order, fact in accepted_writes(messages):
        alias = aliases.setdefault(order, len(aliases) + 1)
        writes.append(dict(order=alias, **fact))
    address_mentions = [i for i, m in enumerate(messages) if m["role"] == "user" and ADDRESS_LANGUAGE.search(m.get("content") or "")]
    return dict(success=result["success"], logical_calls=result["logical_calls"], conversation_sha256=result["conversation_sha256"],
                grade_sha256=result["grade_sha256"], grade_components=grade["reward_breakdown"], reviewed_at=[
                    e["scope_review"]["at"] for e in actions if "scope_review" in e],
                user_shipping_mentions=address_mentions, accepted_writes=writes)


def main():
    protocol = plan()
    changes = {}
    accepted_after = defaultdict(list)
    for group in ("validation", "test_A", "test_B"):
        changes[group] = {}
        for case in protocol["cohorts"][group]:
            episodes = {a: load_episode(group, case, a) for a in ARMS}
            aliases = {}
            different = episodes["full"][0]["success"] != episodes["peer"][0]["success"]
            if different:
                changes[group][case] = {a: trace(group, case, a, *episodes[a], aliases) for a in ARMS}
            for arm, (_, messages) in episodes.items():
                for _, fact in accepted_writes(messages):
                    if fact["action"] == ADDRESS and fact["before"] == "pending (item modified)":
                        accepted_after[group].append(dict(case=case, arm=arm, **fact))
    policy = store.OFFICIAL / "data/tau2/domains/retail/policy.md"
    store.save(OUT / "CASE_PATHS.json", dict(changed=changes, address_receipts_after_item_change=dict(accepted_after),
        policy_sha256=store.sha(policy), tool_source_sha256=store.sha(store.OFFICIAL / "src/tau2/domains/retail/tools.py")))
    print("All discordant tasks", {g: list(rows) for g, rows in changes.items()}, flush=True)


if __name__ == "__main__":
    main()
