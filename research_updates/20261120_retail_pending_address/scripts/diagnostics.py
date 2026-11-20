"""Recheck the two predeclared Retail design cases against actual receipts after scoring."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retail_trial import OUT, GROUPS, arm_name, store
from scope import ADDRESS, ITEMS, address_receipts, same_address
from retail_evidence import observed


def main():
    tasks = {t["id"]: t for t in store.read(store.OFFICIAL / "data/tau2/domains/retail/tasks.json")}
    published = store.read(OUT / "CASES.json")
    result = {}
    for group in GROUPS:
        result[group] = {}
        for case in ("97", "104", "111"):
            if case not in published[group]:
                continue
            arms = result[group][case] = {}
            for mode in ("peer", "experience", "policy", "neutral"):
                directory = OUT / group / "cases" / case / arm_name(mode)
                row = published[group][case][mode]
                if not row["scored"]:
                    arms[mode] = {"unavailable": True}
                    continue
                messages = store.read(directory / "MESSAGES.json")
                assert store.sha(directory / "MESSAGES.json") == row["conversation"]
                output = arms[mode] = dict(questions=row["questions"], reward=row["reward"], database=row["database_match"],
                                            proposed_reviews=row["actions"], applied_addresses=row["address_writes"],
                                            open_shipping_at_write=row["open_item_events"], conversation=row["conversation"])
                if case != "111":
                    continue
                checks = []
                for i, m in enumerate(messages):
                    calls = [c for c in m.get("tool_calls") or [] if c["name"] == ITEMS]
                    if not calls or m["role"] != "assistant":
                        continue
                    prefix = messages[:i]
                    ny = [j for j, q in enumerate(prefix) if q["role"] == "user" and re.search(r"\b(?:NYC|New York(?: City)?)\b", q.get("content") or "", re.I)]
                    orders, _, _ = observed(prefix)
                    _, profiles = address_receipts(prefix)
                    expected = [a["arguments"] for a in tasks[case]["evaluation_criteria"]["actions"] if a["name"] == ADDRESS]
                    for c in calls:
                        oid = c["arguments"].get("order_id")
                        if oid not in orders:
                            continue
                        order = orders[oid][1]
                        profile = profiles.get(order["user_id"])
                        if not profile:
                            continue
                        checks.append(dict(at=i, order_receipt=orders[oid][0], mentioned_city_before_write=ny,
                                           profile_matches_named_city=str(profile.get("city") or "").strip().casefold() in ("new york", "new york city", "nyc"),
                                           order_address_equals_profile=same_address(order.get("address"), profile),
                                           evaluator_requires_other_address=any(a["order_id"] == oid and not same_address(a, profile) for a in expected)))
                output["destination_checks_after_evaluation"] = checks
    store.save(OUT / "CASE_DIAGNOSIS.json", result)
    print("verified trace coordinates and native state for audited Retail cases", flush=True)


if __name__ == "__main__":
    main()
