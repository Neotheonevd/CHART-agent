"""Offline local graph decisions and verified repair-state transitions."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True, order=True)
class Edge:
    source: str
    target: str
    relation: str


@dataclass(frozen=True)
class Source:
    step: int
    quote: str


@dataclass(frozen=True)
class Hypothesis:
    name: str
    decision: tuple[str, ...]
    edges: frozenset[Edge]
    predictions: dict[str, frozenset[str]]


@dataclass(frozen=True)
class Check:
    name: str
    cost: int
    feasible: bool = True


def verify_sources(history, sources):
    if not sources:
        raise ValueError("A resolved observation requires trace evidence")
    for ref in sources:
        if (type(ref.step) is not int or not 0 <= ref.step < len(history)
                or not ref.quote.strip() or ref.quote not in history[ref.step]):
            raise ValueError("Source does not match the original event")
    return [asdict(ref) for ref in sources]


def local_region(hypotheses, terminal):
    """Trace candidate relationships backward from the observed failure."""
    edge_sets = [set(h.edges) for h in hypotheses]
    edges = set.union(*edge_sets)
    common = set.intersection(*edge_sets)
    reachable = {terminal}
    region = set()
    while True:
        found = {edge for edge in edges - region if edge.target in reachable}
        if not found:
            break
        region.update(found)
        reachable.update(edge.source for edge in found)
    return {"terminal": terminal, "common": [asdict(e) for e in sorted(region & common)],
            "disputed": [asdict(e) for e in sorted(region - common)]}


def select_check(hypotheses, checks):
    """Use an unweighted decision reduction proxy per slot, with no calibrated outcome model."""
    ranked = []
    decisions = {h.decision for h in hypotheses}
    for check in checks:
        if not check.feasible:
            continue
        if check.cost <= 0:
            raise ValueError("Check cost must be positive")
        outcomes = set().union(*(h.predictions.get(check.name, ()) for h in hypotheses))
        removed = []
        for outcome in outcomes:
            possible = {h.decision for h in hypotheses
                        if check.name not in h.predictions or outcome in h.predictions[check.name]}
            if possible:
                removed.append(len(decisions - possible))
        total = sum(removed)
        if total:
            ranked.append((total / len(removed) / check.cost, total / len(removed), -check.cost, check.name))
    ranked.sort(reverse=True)
    return (ranked[0][-1] if ranked else None), [
        {"check": name, "mean_decisions_removed": removal, "cost": -neg_cost}
        for _, removal, neg_cost, name in ranked
    ]


def resolve(history, hypotheses, checks, reader, budget=None):
    """Keep every candidate compatible with the verified observations."""
    remaining = list(hypotheses)
    if not remaining:
        raise ValueError("An initial hypothesis is required")
    pending = list(checks)
    findings = []
    spent = 0
    stop = None
    while len({h.decision for h in remaining}) > 1:
        if budget is not None:
            pending = [check for check in pending if check.cost + spent <= budget]
        name, ranking = select_check(remaining, pending)
        if name is None:
            stop = "no_discriminating_check"
            break
        actual = next(check for check in pending if check.name == name)
        pending.remove(actual)
        spent += actual.cost
        value, refs = reader(name)
        event = {"check": name, "ranked": ranking, "observation": value}
        findings.append(event)
        if value is None:
            continue
        event["sources"] = verify_sources(history, refs)
        surviving = [h for h in remaining if name not in h.predictions or value in h.predictions[name]]
        if not surviving:
            stop = "reopen_hypotheses"
            break
        event["excluded"] = [h.name for h in remaining if h not in surviving]
        remaining = surviving
    decisions = sorted({h.decision for h in remaining})
    common_edges = set.intersection(*(set(h.edges) for h in remaining))
    possible_edges = set.union(*(set(h.edges) for h in remaining))
    return {
        "stop": stop or "decision_resolved",
        "decision": list(decisions[0]) if stop is None else None,
        "compatible": [h.name for h in remaining],
        "supported_in_surviving_hypotheses": [asdict(e) for e in sorted(common_edges)],
        "unresolved_edges": [asdict(e) for e in sorted(possible_edges - common_edges)],
        "checks": findings,
        "spent_slots": spent,
    }


class RepairGraph:
    """Track a diagnosed local condition separately from the end-to-end result."""

    def __init__(self, history):
        self.history = history
        self.states = {}
        self.latest = {}
        self.goal = "unverified"
        self.log = []

    def observe(self, node, state, ref, *, invalidates=False):
        allowed = {"blocked", "pending", "executed_unverified", "verified"}
        if state not in allowed:
            raise ValueError("Invalid local state")
        sources = verify_sources(self.history, [ref])
        if ref.step <= self.latest.get(node, -1):
            raise ValueError("Stale evidence cannot change the local state")
        if self.states.get(node) == "verified" and state != "verified" and not invalidates:
            raise ValueError("A verified state needs a newer local observation to reopen")
        self.states[node] = state
        self.latest[node] = ref.step
        self.log.append({"node": node, "local_state": state, "sources": sources})

    def retest(self, passed, ref):
        sources = verify_sources(self.history, [ref])
        self.goal = "passed" if passed else "failed"
        self.log.append({"goal": self.goal, "sources": sources})

    def next_action(self, rules):
        if self.goal == "passed":
            return None
        for node, state, action in rules:
            if self.states.get(node) == state:
                return action
        return "read_unverified_prerequisite"
