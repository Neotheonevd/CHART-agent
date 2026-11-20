"""Learn where to use a source graph from grounded blind nominations during a fixed prefix."""
from .outcome_review import LITERAL

ENGINES = ("compact", "graph")
BUCKETS = ("repeated_state", "other")
KINDS = ("changed_by_source_order", "other_proof")


def context(history, seed):
    step = seed.get("step")
    if type(step) is not int or not 0 <= step < len(history):
        return "other"
    prior, lines = set(), set()
    for line in history[step]["content"].splitlines():
        line = line.strip().casefold()
        if not line or line in lines:
            continue
        lines.add(line)
        found = {m.group().rstrip(".,:!?)]}") for m in LITERAL.finditer(line)}
        if prior & found:
            return "repeated_state"
        prior.update(found)
    return "other"


def initial():
    return dict(routes={b:{k:dict(trials=0, witnessed=0, matched=0) for k in ENGINES} for b in BUCKETS},
                proof={k:dict(supported=0, contradicted=0) for k in KINDS})


def route(state, bucket, *, training=False, learn=True):
    fallback = "graph" if bucket == "repeated_state" else "compact"
    other = next(e for e in ENGINES if e != fallback)
    local = state["routes"][bucket]
    if training:
        return fallback if local[fallback]["trials"] <= local[other]["trials"] else other
    if not learn or min(c["witnessed"] for c in local.values()) < 2:
        return fallback
    def posterior(engine):
        c = local[engine]
        return (c["matched"] + 1) / (c["witnessed"] + 2)
    return other if posterior(other) > posterior(fallback) else fallback


def proof_kind(graph, without_within):
    return "changed_by_source_order" if graph["side"] != without_within["side"] else "other_proof"


def trust(state, kind):
    cell = state["proof"][kind]
    return cell["contradicted"] - cell["supported"] < 2


def observe(state, bucket, engine, prediction, witness, *, chosen=None, competitor=None, kind=None):
    used = state["routes"][bucket][engine]
    used["trials"] += 1
    if witness is None:
        return
    used["witnessed"] += 1
    used["matched"] += int(witness == prediction)
    if engine == "graph" and chosen is not None and competitor is not None and chosen != competitor:
        cell = state["proof"][kind]
        cell["supported"] += int(witness == chosen)
        cell["contradicted"] += int(witness == competitor)
