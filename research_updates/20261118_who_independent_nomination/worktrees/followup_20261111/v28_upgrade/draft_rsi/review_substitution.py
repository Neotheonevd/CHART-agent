"""Decide when the incumbent is invariant to a well-formed final facts judgment."""

ARMS = ("full", "without_new_candidate", "without_corroboration", "early_only",
        "late_only", "without_guard", "reference")
LOCKED = {"no_reader_receipt", "opposing_direction", "preserved_input"}


def facts_boundary(head, receipt):
    if head == "direct":
        return "direct_review"
    if head != "facts":
        raise ValueError("Unexpected parent adjudication")
    if not receipt:
        return "no_reader_receipt"
    if receipt["direction"] != "alternative":
        return "opposing_direction"
    if receipt.get("handoff", {}).get("status") == "preserved":
        return "preserved_input"
    return "open_facts"


def substitute(arm, boundary, affordable):
    if arm not in ARMS:
        raise ValueError("Unknown review substitution")
    if not affordable or arm == "reference":
        return False
    if boundary == "no_candidate":
        return arm != "late_only"
    if boundary in LOCKED:
        return arm != "early_only"
    return arm == "without_guard" and boundary in ("direct_review", "open_facts")


def choose(arm, nomination, seed, proposal, corroboration, witness):
    if not nomination or nomination == seed or not witness:
        return False
    if arm == "without_new_candidate" and proposal != nomination:
        return False
    return arm == "without_corroboration" or corroboration in ("proposal", "unnumbered", "reader_action")
