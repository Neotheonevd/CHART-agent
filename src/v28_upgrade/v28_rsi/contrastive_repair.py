"""Executable evidence-stopping skills and receipt-based revision."""


def should_stop_for_evidence(policy, supported_routes, next_route, read_depth):
    minimum = policy.get("ready_after")
    if not minimum:
        return False
    minimum = policy.get("minimum_support_by_route", {}).get(next_route, minimum)
    return len(supported_routes) >= minimum and read_depth >= policy["minimum_read_depth"]


def evaluate_stop_skill(policy, contrasts):
    decisions = []
    for pair in contrasts:
        context = pair["context"]
        stop = should_stop_for_evidence(
            policy, context["supported_routes"], context["next_route"], context["read_depth"]
        )
        reference = pair["continue"]
        selected = pair["stop"] if stop else reference
        regression = reference["success"] and not selected["success"]
        useful_stop = (
            stop and selected["success"] and reference["success"]
            and selected["replays"] <= reference["replays"]
            and selected["queries"] <= reference["queries"]
            and (selected["replays"], selected["queries"]) != (reference["replays"], reference["queries"])
        )
        decisions.append({
            "contrast": pair["id"], "ordinal": pair["ordinal"], "context": context,
            "selected": "stop" if stop else "continue", "success": selected["success"],
            "first_replay_success": selected["first_replay"]["success"],
            "queries": selected["queries"], "replays": selected["replays"],
            "lost_reference_success": regression, "useful_stop": useful_stop,
        })
    return {
        "decisions": decisions,
        "lost_reference_successes": [d["ordinal"] for d in decisions if d["lost_reference_success"]],
        "useful_stops": [d["ordinal"] for d in decisions if d["useful_stop"]],
        "queries_saved": sum(p["continue"]["queries"] - d["queries"] for p, d in zip(contrasts, decisions, strict=True)),
        "replays_saved": sum(p["continue"]["replays"] - d["replays"] for p, d in zip(contrasts, decisions, strict=True)),
    }


def revise_from_failure(policy, feedback):
    """Raise the evidence requirement only for the route missed by the parent."""
    failure = next((d for d in feedback["decisions"] if d["lost_reference_success"]), None)
    if failure is None:
        return None
    context = failure["context"]
    route = context["next_route"]
    support = len(context["supported_routes"])
    guards = policy.get("minimum_support_by_route", {})
    minimum = support + 1
    if minimum <= guards.get(route, policy["ready_after"]):
        raise ValueError("Failed decision did not satisfy its parent skill")
    return {
        "policy": {**policy, "minimum_support_by_route": {**guards, route: minimum}},
        "inherited_failure": failure["contrast"],
        "validation_target": {"next_route": route, "support_below": minimum, "support_at_least": minimum},
    }
