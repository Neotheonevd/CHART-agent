"""Run role-aware explanation graphs with a separately admitted investigation skill."""

from collections import Counter

from draft_rsi import who_explanation_graph as graph, who_graph_full as prior, who_role_skill as skill
from draft_rsi.source_actions import ReadCheckpoint

VERIFY = prior.VERIFY + """ Independently review each focal handoff in role_checks. Return a responsibility object keyed by original focal step. Each entry has role, input, action, effect, basis, reason. Classify role as relay, adoption, or unresolved. Relay means the actor faithfully transmits the existing defect. Adoption means that the actor makes an additional consequential choice under its own control, such as endorsing a defective result, executing it, omitting an assigned check, or blocking recovery. For either resolved role bind input to the earlier handoff, action to the actor's own step, and effect to an observed later use or consequence. Use bare exact excerpt IDs in the three respective allowed handle lists, without descriptions. For adoption give basis endorsed, executed, omitted_check, or blocked_recovery. A failed lookup matters when the final result depends on its incompleteness or the actor commits to an unsupported replacement. Flag insufficient evidence as unresolved; do not infer adoption solely from repeated wording or the reference answer."""
JUDGE = prior.JUDGE + """ A responsibility-bearing adoption only qualifies when its own action and downstream effect are bound to original evidence. Compare causal mechanisms, not the size of their supporting prose. Check whether the alternative better explains the same failure and whether the incumbent is only a consequence, a corrected error, or a separate defect. Do not change a valid incumbent merely because another incorrect action is visible. Copy the selected candidate key exactly."""


class Policy:
    """Planner state changes only at completed block boundaries."""

    def __init__(self, active, switches, frozen=False):
        self.active = active
        self.switches = switches
        self.frozen = frozen
        self.weights = Counter()
        self.ledger = []

    def route(self):
        return skill.PARENT if self.frozen else self.active

    def priority(self, candidate):
        kind = candidate["category"]
        return (self.weights[kind, "resolved"] + 1) / (self.weights[kind, "tested"] + 2)

    def observe(self, record):
        for focus in record["foci"]:
            resolved = str(focus["step"]) in record["role_evidence"]
            self.ledger.append({"case": record["case"], "focus": focus["step"], "route": record["active_route"],
                                "category": focus["category"], "role": record["role_evidence"].get(str(focus["step"]))})
            if self.switches["planner"] and not self.frozen:
                self.weights[focus["category"], "tested"] += 1
                self.weights[focus["category"], "resolved"] += resolved

    def export(self):
        return {"active_route": self.route(), "frozen": self.frozen, "experience": self.ledger,
                "planner": {f"{category}/{label}": count for (category, label), count in self.weights.items()}}


def select_foci(proposals, terminal, incumbent, policy):
    candidates = []
    reached = graph.reaching(proposals.values(), terminal["step"])
    for after in proposals.values():
        focus = after["from"]
        if after["to"] not in reached:
            continue
        for before in proposals.values():
            if before["to"] != focus:
                continue
            earlier = before["from"]
            category = "initial" if focus == incumbent["step"] else "upstream" if focus < incumbent["step"] else "downstream"
            item = {"step": focus, "incoming": earlier, "outgoing": after["to"], "category": category,
                    "query": skill.topic_query(before["claim"] + " " + after["claim"], "handoff")}
            # Prefer a complete path and the neighborhood of the choice at issue.
            rank = (-policy.priority(item), focus != incumbent["step"], abs(focus-incumbent["step"]),
                    -(after["to"] == terminal["step"]), focus, earlier)
            candidates.append((rank, item))
    result = []
    seen = set()
    for _, item in sorted(candidates, key=lambda value: value[0]):
        if item["step"] not in seen:
            result.append(item)
            seen.add(item["step"])
            if len(result) == 2:
                break
    return result


def merge_windows(evidence, history, foci, route):
    handles_by_excerpt = {(item["step"], item["quote"]): key for key, item in evidence.items()}
    for focus in foci:
        available = skill.context(history, focus["step"], focus["incoming"], focus["outgoing"], focus["query"], route)
        ids = []
        for item in available.values():
            key = (item["step"], item["quote"])
            if key not in handles_by_excerpt:
                handle = f"Q{len(evidence)+1}"
                handles_by_excerpt[key] = handle
                evidence[handle] = {**item, "routes": [route]}
            ids.append(handles_by_excerpt[key])
        step = focus["step"]
        focus["route_handles"] = ids
        ranked = sorted(evidence, key=lambda handle: (handle not in ids, abs(evidence[handle]["step"]-step)))
        focus["allowed_inputs"] = [h for h in ranked if evidence[h]["step"] < step][:8]
        focus["allowed_actions"] = [h for h in ranked if evidence[h]["step"] == step][:4]
        focus["allowed_effects"] = [h for h in ranked if evidence[h]["step"] > step][:8]


def apply_roles(checked, terminal, edges, roles, evidence, foci):
    raw = checked.get("responsibility")
    if not isinstance(raw, dict):
        return {}
    linked = [edge for edge in edges.values() if edge["state"] == "linked"]
    reached = graph.reaching(linked, terminal["step"])
    observations = {}
    for focus in foci:
        step = focus["step"]
        if step not in reached:
            continue
        reply = raw.get(str(step))
        if not isinstance(reply, dict) or any(reply.get(key) not in focus[allowed] for key, allowed in (
            ("input", "allowed_inputs"), ("action", "allowed_actions"), ("effect", "allowed_effects")
        )):
            continue
        incoming = {edge["from"] for edge in linked if edge["to"] == step}
        outgoing = {edge["to"] for edge in linked if edge["from"] == step and edge["to"] in reached}
        endpoints = {(a, b) for a in incoming for b in outgoing}
        role = skill.bound_role(reply, step, evidence, endpoints=endpoints)
        if role == "unresolved":
            continue
        observations[str(step)] = {key: reply.get(key) for key in ("role", "input", "action", "effect", "basis", "reason")}
        roles[step] = {"role": "independent" if role == "adoption" else "relay", "handle": reply["action"]}
    return observations


def run(folder, gate, row, incumbent, policy, draft):
    history, shared, native, _ = graph.source_payload(row, incumbent)
    terminal, proposals, disputes = graph.normalize(draft, history)
    reachable = graph.reaching(proposals.values(), terminal["step"])
    eligible = [d for d in disputes if proposals[d["edge"]]["to"] in reachable]
    if eligible:
        eligible.sort(key=lambda d: (incumbent["step"] not in (proposals[d["edge"]]["from"], proposals[d["edge"]]["to"]),
                                     -proposals[d["edge"]]["to"]))
    dispute = eligible[0] if eligible else None
    evidence = graph.evidence_for(history, terminal, proposals, dispute, ("declared", "retrieval"), False)
    extra = prior.add_repair_windows(evidence, native, history, terminal, dispute)
    foci = select_foci(proposals, terminal, incumbent, policy)
    route = policy.route()
    merge_windows(evidence, history, foci, route)
    packet = {**shared, "terminal": terminal, "edges": proposals, "source_excerpts": evidence,
              "repair_windows": sorted(extra), "role_checks": foci}
    if dispute and policy.switches["contrast"]:
        packet["dispute"] = dispute
    checked = graph.ask(folder / "evidence", gate, VERIFY, packet)
    edges, roles = graph.adjudicate(checked, proposals, evidence)
    repairs = prior.reopen(checked, edges, evidence, terminal["step"])
    edges.update(repairs)
    original_roles = {step: value.copy() for step, value in roles.items()}
    observations = apply_roles(checked, terminal, edges, roles, evidence, foci)
    options = prior.choices_for(terminal, edges, roles, incumbent)
    decision, fallback, picked = incumbent, "no_graph_alternative", None
    if len(options) > 1:
        payload = {**packet, "incumbent": incumbent, "v28_evidence": native,
                   "reviewed_edges": edges, "reviewed_roles": roles, "allowed_choices": options,
                   "bound_role_evidence": observations}
        observation = checked.get("dispute")
        if dispute and policy.switches["contrast"] and isinstance(observation, dict):
            raw = observation.get("handles")
            handles = [h for h in raw if isinstance(h, str) and h in evidence] if isinstance(raw, list) else []
            outcome = observation.get("outcome")
            if handles and isinstance(outcome, str) and outcome in {"first", "second", "neither"}:
                payload["dispute_observation"] = {"outcome": outcome, "handles": handles,
                                                   "why": str(observation.get("why", ""))[:480]}
        answer = graph.ask(folder / "judger", gate, JUDGE + (prior.LOCAL if policy.switches["contrast"] else prior.INDEPENDENT), payload)
        picked = answer.get("choice")
        if not isinstance(picked, str) or picked not in options:
            fallback = "invalid_choice"
        else:
            checkpoint = ReadCheckpoint(row["case"], row["request"], history)
            decision, fallback = graph.finish({"choice": options[picked]["step"], "reason": answer.get("reason")},
                terminal, edges, roles, evidence, checkpoint, incumbent, history)
    return {"case": row["case"], "decision": decision, "fallback": fallback, "terminal": terminal, "edges": edges,
            "roles": roles, "roles_before": original_roles, "role_evidence": observations, "foci": foci,
            "active_route": route, "repair_edges": list(repairs), "allowed_choices": options, "judge_choice": picked}

