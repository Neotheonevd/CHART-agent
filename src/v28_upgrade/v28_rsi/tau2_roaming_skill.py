"""Public evidence and ordered interventions for competing roaming explanations."""

import re

from draft_rsi.repair_predicates import observed_permissions


CARRIER = "carrier"
DEVICE = "device"
BOTH = "both"
OPTIONS = (CARRIER, DEVICE, BOTH)


def mms_failed(trial):
    receipts = [r["result"] for r in trial["outcome"]["tool_results"] if r["name"] == "can_send_mms"]
    return bool(receipts and receipts[-1] == "Your messaging app cannot send MMS messages.")


def applied_roaming(trial):
    return any(
        (r["name"] == "enable_roaming" and r["result"] == "Roaming enabled successfully")
        or (r["name"] == "toggle_roaming" and r["result"].startswith("Data Roaming is now ON."))
        for r in trial["outcome"]["tool_results"]
    )


def permission_proposal(trial, evidence, residual):
    """Check actual app permissions at this exact prefix before adding repairs."""
    env = evidence.env
    plan = trial["changes"]
    outcome = trial["outcome"]
    if outcome.get("errors") or outcome.get("interventions_executed") != plan or not mms_failed(trial):
        return None
    query = residual.change("check_app_permissions", {"app_name": "messaging"})
    if evidence.cached(query, plan) is None and (env.queries >= env.query_cap or env.replays >= env.replay_cap - 1):
        return None
    permissions = observed_permissions(query, evidence.check(query, plan))
    if permissions is None:
        return None
    needed = sorted({"sms", "storage"} - permissions)
    if not needed:
        return None
    additions = [residual.change("grant_app_permission", {"app_name": "messaging", "permission": p}) for p in needed]
    # A trial receipt identifies pure reads; their removal frees action slots, while the last MMS check is retained.
    edited = residual.append_before_verification(plan, additions)
    if len(edited) > 10:
        writes = [action for action, receipt in zip(plan, outcome["tool_results"], strict=True) if receipt["mutating"]]
        edited = residual.append_before_verification(writes, additions)
    return edited if len(edited) <= 10 else None


def matched_actions(trial, evidence, public, residual):
    """Resolve separate device and carrier facts using only public tool receipts."""
    outcome = trial["outcome"]
    plan = trial["changes"]
    if (not public["abroad"] or not plan or outcome.get("errors")
            or plan != outcome.get("interventions_executed")):
        return None
    network = outcome.get("public_diagnostics", {}).get("check_network_status", "")
    device = re.search(r"^Data Roaming Enabled: (Yes|No)$", network, re.M)
    if not device:
        return None
    actions = {}
    if device[1] == "No":
        actions[DEVICE] = residual.change("toggle_roaming")
    carrier = None
    carrier_writes = {"enable_roaming", "disable_roaming"}
    if public["phone"] and not any(a["name"] in carrier_writes and a["requestor"] == "assistant" for a in plan):
        def checked(name, args):
            query = residual.change(name, args, "assistant")
            if evidence.cached(query) is None and evidence.env.queries >= evidence.env.query_cap:
                return ""
            return residual.text(evidence.check(query))

        customer = checked("get_customer_by_phone", {"phone_number": public["phone"]})
        account = residual.ACCOUNT_RE.search(customer)
        lines = residual.LINES_RE.search(customer)
        if account and lines:
            ids = re.findall(r"L\d+", lines[1])
            ids.sort(key=lambda line: evidence.cached(residual.change("get_details_by_id", {"id": line}, "assistant")) is None)
            for line in ids:
                detail = checked("get_details_by_id", {"id": line})
                identity = residual.LINE_RE.search(detail)
                if not identity or identity.groups() != (line, public["phone"]):
                    continue
                state = re.search(r"\broaming_enabled=(True|False)\b", detail)
                if state:
                    carrier = state[1] == "True"
                    if not carrier:
                        actions[CARRIER] = residual.change("enable_roaming", {"customer_id": account[1], "line_id": line}, "assistant")
                break
    signature = f"device_{device[1].lower()}_carrier_{str(carrier).lower()}"
    proposals = {key: residual.append_before_verification(plan, [a]) for key, a in actions.items()}
    if CARRIER in actions and DEVICE in actions:
        proposals[BOTH] = residual.append_before_verification(plan, [actions[CARRIER], actions[DEVICE]])
    return signature, {key: plan for key, plan in proposals.items() if len(plan) <= 10}


def fixed_choice(proposals):
    return next((key for key in (BOTH, CARRIER, DEVICE) if key in proposals), None)


def learn_roaming_choices(contrasts):
    """Prefer a smaller sufficient intervention and keep unsupported states gated."""
    signatures = sorted({case["signature"] for case in contrasts})
    rules = {}
    for signature in signatures:
        rows = [case for case in contrasts if case["signature"] == signature]
        ranked = []
        for key in OPTIONS:
            outcomes = [case["branches"][key] for case in rows if key in case["branches"]]
            successes = sum(outcome["success"] for outcome in outcomes)
            if successes:
                ranked.append((-successes, -(len(outcomes)), key == BOTH, key))
        if ranked:
            rules[signature] = [row[-1] for row in sorted(ranked)]
    return rules
