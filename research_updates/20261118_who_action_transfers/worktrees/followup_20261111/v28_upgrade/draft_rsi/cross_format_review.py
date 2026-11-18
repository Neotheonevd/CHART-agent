"""Calibrate two presentations of a trajectory, then compare competing attributions locally."""
from collections import Counter

from . import coordinate_binding as binding
from . import distinguishing_actions, transfer_retrieval


VIEWS = ("indexed", "original")
CONTEXTS = ("agrees", "same_actor", "different_actor", "missing")


def coordinate(offer):
    return (offer["agent"], offer["step"]) if offer else None


def decode(history, cards, parsed, reason, view):
    """Decode each response independently. Retrieval may only search the speaker it actually named."""
    claim, _ = binding.transfers.diagnostic(reason or "")
    actor = (parsed or {}).get("predicted_agent")
    strict = binding.independent_nomination.register(parsed, cards)
    literal = binding.offer(history, cards, strict["step"], claim, view, require_witness=False) if strict else None
    ranked = binding.ranked(history, cards, actor, claim) if actor and claim else None
    return dict(literal=literal, ranked=ranked)


def witness(view):
    """A teaching signal from the *other* request: both source address and explicit text must agree."""
    literal, ranked = view["literal"], view["ranked"]
    if literal and (literal["supported"] or coordinate(literal) == coordinate(ranked)):
        return coordinate(literal)
    return None


def fit_components(examples):
    stats = {v: {k: dict(use_text=0, use_number=0) for k in ("unbound", "conflict")} for v in VIEWS}
    for views in examples:
        for v, other in (VIEWS, VIEWS[::-1]):
            if v not in views or other not in views:
                continue
            target = witness(views[other])
            raw, located = (coordinate(views[v][k]) for k in ("literal", "ranked"))
            if not target or not located or raw == located or target[0] != located[0]:
                continue
            votes = stats[v]["conflict" if raw else "unbound"]
            if located == target:
                votes["use_text"] += 1
            elif raw == target:
                votes["use_number"] += 1
    return {v: {k: {**votes, "use_text_rule": votes["use_text"] >= votes["use_number"] + 2}
                for k, votes in bins.items()} for v, bins in stats.items()}


def select(view, decoded, state, learned):
    literal, ranked = decoded["literal"], decoded["ranked"]
    if coordinate(literal) == coordinate(ranked):
        return ranked or literal
    bucket = "conflict" if literal else "unbound"
    if learned and ranked and state[view][bucket]["use_text_rule"]:
        return ranked
    return literal


def context(incumbent, first):
    proposal = coordinate(first["literal"]) if first else None
    if not proposal:
        return "missing"
    if coordinate(incumbent) == proposal:
        return "agrees"
    return "same_actor" if incumbent and incumbent["agent"] == proposal[0] else "different_actor"


def local_witness(history, offer, rival):
    """A vote needs text favoring its own source event over the alternative event's text."""
    steps = [offer["step"], rival["step"]]
    texts = [history[i]["content"] for i in steps]
    reason = offer["reason"]
    ranked = transfer_retrieval.Index(texts).rank(reason)
    if not ranked or ranked["index"] != 0:
        return None
    cert = distinguishing_actions.certify(texts, steps, 0, reason)
    if not cert["passed"]:
        return None
    mark = cert["rivals"][0]["distinguishing"]
    left, right = mark["field_span"]
    return dict(start=left, end=right, kind="contrast_term")


def adjudicate(history, incumbent, seed_offer, fresh, contrast):
    """Require agreement from two distinct requests. A local contest breaks ties in favor of the incumbent."""
    if not incumbent:
        raise ValueError("This review requires a registered incumbent")
    candidates = [o for o in (seed_offer, *fresh) if o]
    count = Counter(coordinate(o) for o in candidates)
    old = coordinate(incumbent)
    challenger = next((o for o in fresh if o and coordinate(o) != old and count[coordinate(o)] >= 2), None)
    if not challenger:
        return None, dict(status="no_corroborated_rival")
    pair = coordinate(challenger)
    audit = dict(rival=list(pair), raw_votes=count[pair], raw_incumbent=count[old])
    if not contrast:
        return challenger, {**audit, "status":"direct_agreement"}
    rival_marks, incumbent_marks = [], []
    for o in candidates:
        location = coordinate(o)
        if location not in (old, pair):
            continue
        mark = local_witness(history, o, incumbent if location == pair else challenger)
        if mark:
            (rival_marks if location == pair else incumbent_marks).append((o, mark))
    audit.update(rival_witnesses=len(rival_marks), incumbent_witnesses=len(incumbent_marks))
    if len(rival_marks) <= len(incumbent_marks):
        return None, {**audit, "status":"retain_after_contrast"}
    chosen, mark = rival_marks[0]
    return {**chosen, "action":mark}, {**audit, "status":"switch_after_contrast"}


def fit_planning(examples, components):
    counts = {k: dict(observed=0, changed=0) for k in CONTEXTS}
    for history, incumbent, seed, views in examples:
        if not incumbent or not all(v in views for v in VIEWS):
            continue
        first, second = [select(v, views[v], components, True) for v in VIEWS]
        before = adjudicate(history, incumbent, seed, [first], True)[0]
        after = adjudicate(history, incumbent, seed, [first, second], True)[0]
        bin_counts = counts[context(incumbent, views[VIEWS[0]])]
        bin_counts["observed"] += 1
        bin_counts["changed"] += int(coordinate(before) != coordinate(after))
    total = sum(d["observed"] for d in counts.values())
    changes = sum(d["changed"] for d in counts.values())
    for d in counts.values():
        # Allocate the second read to observed categories at or above its pooled marginal yield.
        # An unseen category keeps the conventional two-view schedule.
        d["read_second"] = (d["observed"] == 0 or
                            (d["changed"] > 0 and (d["changed"]+1)*(total+2) >= (changes+1)*(d["observed"]+2)))
    return counts
