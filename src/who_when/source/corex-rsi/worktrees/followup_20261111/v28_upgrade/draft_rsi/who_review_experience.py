"""Choose a final reviewer and audit a proposed switch using frozen, label-free experience."""
from collections import Counter, defaultdict


CONTEXTS = ("terminal", "edge", "unverified")


def context(evidence):
    if evidence["terminal"]:
        return "terminal"
    return "edge" if evidence["edge"] else "unverified"


def default_head(group):
    return "direct" if group == "terminal" else "facts"


def fit(examples):
    """Each calibration case has at most one vote for routing and one for switch admission."""
    routing = defaultdict(Counter)
    switches = defaultdict(Counter)
    for row in examples:
        group = row["context"]
        witness = row["witness"]
        if group not in CONTEXTS or witness is None:
            continue
        choices = row["head_decisions"]
        if choices["facts"] != choices["direct"]:
            for head, prediction in choices.items():
                if prediction == witness:
                    routing[group][head] += 1
        if row["candidate"] in choices.values():
            if witness == row["candidate"]:
                switches[group]["support"] += 1
            elif witness == row["incumbent"]:
                switches[group]["oppose"] += 1
    state = {}
    for group in CONTEXTS:
        default = default_head(group)
        other = "facts" if default == "direct" else "direct"
        votes = routing[group]
        switch = switches[group]
        state[group] = dict(
            head=other if votes[other] - votes[default] >= 2 else default,
            hold_switch=switch["oppose"] - switch["support"] >= 2,
            routing_votes={key: votes[key] for key in ("facts", "direct")},
            switch_votes={key: switch[key] for key in ("support", "oppose")},
        )
    return state
