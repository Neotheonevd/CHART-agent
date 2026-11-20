"""Test a third nomination against a full-trajectory diagnosis blind to the candidates."""

from collections import defaultdict
from fractions import Fraction

from . import independent_nomination as independent
from . import outcome_review
from . import who_proposal_roles as proposals


RULES = ("retain", "coordinate", "anchored", "exclusive", "actor_anchored", "blind_alone")
VIEWS = ("indexed", "original")


def base_limits(caps, seeds, divisor):
    """Hold back a share of remaining calls and tokens after the actual seed replies."""
    if divisor not in (0, 4, 8):
        raise ValueError("Unsupported reserved share")
    remaining = {key: caps[key] - seeds[key] for key in ("calls", "tokens")}
    if min(remaining.values()) < 0:
        raise ValueError("Initial diagnoses exceeded the phase budget")
    return {key: caps[key] - (amount // divisor if divisor else 0) for key, amount in remaining.items()}


def priority(items):
    """Multiple sources means a seed and a proposal, not two fields of the same proposal."""
    authored = [item for item in items if item["cite"]]
    support = max((int(item["in_seed"]) + int(item["in_probe"] or bool(item["roles"])) for item in authored), default=0)
    explicit = any(item["seed_positive"] or item["probe_positive"] for item in authored)
    return support, int(explicit)


def inspect_view(trace, public, third, parsed, explanation):
    """Anchor the independent reason in an authored span, then test recurrence on the entire record."""
    named = independent.register(parsed, trace.cards)
    actor = parsed.get("predicted_agent") if parsed else None
    coordinates = {item["decision"]["step"]: item["cite"] for item in third if item["cite"]}
    eligible = set(coordinates)
    if named:
        eligible.add(named["step"])
    query = outcome_review.anchors(explanation)
    background = set(outcome_review.anchors(public["question"])) | set(outcome_review.anchors(public["reference_task_answer"]))
    matches = {}
    positions = defaultdict(set)
    for step in sorted(eligible):
        if trace.coord(step)["agent"] != actor:
            continue
        choices = []
        for unit in trace.units.get(step, ()):
            snippet = trace.history[step]["content"][unit.start:unit.end]
            occurrence = outcome_review.anchors(snippet)
            for key in query.keys() & occurrence.keys():
                left, right = occurrence[key]
                if 4 <= right-left <= 220:
                    choices.append((key, unit.start+left, unit.start+right))
                    positions.setdefault(key, set())
        if choices:
            matches[step] = choices
    if positions:
        for step, event in enumerate(trace.history):
            for key in positions.keys() & outcome_review.anchors(event["content"]).keys():
                positions[key].add(step)
    cited = {}
    for step, choices in matches.items():
        def order(item):
            key, left, right = item
            exclusive = key not in background and positions[key] == {step}
            return (not exclusive, key[0] != "literal", -(right-left), left, key)
        key, left, right = min(choices, key=order)
        cited[step] = dict(cite=proposals.text.source.locator(trace.history, step, left, right),
                           kind=key[0], unique=not order((key, left, right))[0])
    hits = sorted(step for step in coordinates if step in cited and cited[step]["unique"])
    result = dict(named=named, selected=None, supported=None, exclusive=None, relocated=None, blind=None)
    if named:
        step = named["step"]
        if step in coordinates:
            result["selected"] = dict(decision=named, cite=coordinates[step])
        if step in cited:
            mark = dict(decision=named, cite=cited[step]["cite"])
            result["blind"] = mark
            if step in coordinates:
                result["supported"] = mark
                if cited[step]["unique"]:
                    result["exclusive"] = mark
    if len(hits) == 1:
        step = hits[0]
        result["relocated"] = dict(decision=trace.coord(step), cite=cited[step]["cite"])
    return result


def select(view, rule):
    if rule not in RULES:
        raise ValueError("Unknown evidence rule")
    if rule == "retain" or view is None:
        return None
    if rule == "actor_anchored":
        return view["exclusive"] or view["relocated"]
    field = {"coordinate": "selected", "anchored": "supported", "exclusive": "exclusive", "blind_alone": "blind"}
    return view[field[rule]]


class ViewExperience:
    """Select a reading format using only trace-anchored agreement observed during calibration."""
    def __init__(self):
        self.counts = {view: [0, 0] for view in VIEWS}

    def observe(self, view, supported):
        cell = self.counts[view]
        cell[0] += int(supported)
        cell[1] += 1

    def best(self):
        def rank(view):
            positive, total = self.counts[view]
            return Fraction(positive+1, total+2), -VIEWS.index(view)
        return max(VIEWS, key=rank)

    def snapshot(self):
        return {key: list(values) for key, values in self.counts.items()}
