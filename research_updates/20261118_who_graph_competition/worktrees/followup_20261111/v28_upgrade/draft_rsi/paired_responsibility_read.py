"""Request matched source windows for two independently proposed responsibility locations."""
from collections import defaultdict
import hashlib

from .independent_nomination import witness
from .outcome_review import anchors


def build(public, fixed, first, second, case_key, scope):
    if not fixed or (first["agent"], first["step"]) == (second["agent"], second["step"]):
        raise ValueError("Two different candidates and one observed outcome are required")
    ordered = sorted((first, second), key=lambda c: (c["step"], c["agent"]))
    if hashlib.sha256(("paired-responsibility-read\0" + case_key).encode()).digest()[0] & 1:
        ordered.reverse()
    history = public["history"]
    sides = ("c0", "c1")
    queries = defaultdict(list)
    supports = []
    for cand in ordered:
        step = cand["step"]
        text = history[step]["content"]
        found = witness(text, cand["reason"])
        snippet = text[found["start"]:found["end"]] if found else ""
        queries[step].append(snippet)
        supports.append(anchors(snippet))
    followups = []
    for cand, lookup in zip(ordered, supports, strict=True):
        if not lookup:
            continue
        for i in range(cand["step"] + 1, fixed["step"] + 1):
            text = history[i]["content"]
            found = anchors(text)
            shared = lookup.keys() & found.keys()
            if shared:
                selected = min(shared, key=lambda k: (k[0] != "literal", -len(k[1]), k))
                a, b = found[selected]
                followups.append((i, text[a:b]))
                break
    for i, query in followups:
        queries[i].append(query)
    # Both agents see the same window if they name the same source event.
    by_step = {step: min(values, key=lambda q: (-len(q), q)) for step, values in queries.items()}
    anonymous = [dict(agent=c["agent"], step=c["step"], reason="") for c in ordered]
    question = "Which candidate made the controlling choice used in the observed result, and what did the other do?"
    test = dict(question=question, query=fixed["quote"], observable_step=fixed["step"],
                c0_prediction="The c0 action controls the observed use; check for relay, replacement and joint inputs.",
                c1_prediction="The c1 action controls the observed use; check for relay, replacement and joint inputs.")
    required = {c["step"] for c in ordered} | {fixed["step"]}
    reads = [dict(step=i, query=by_step[i]) for i in sorted({i for i, _ in followups} - required)]
    planned = dict(alternative=anonymous[1], test=test, reads=reads,
                   candidate_queries={s: by_step[c["step"]] for s, c in zip(sides, ordered, strict=True)})
    packet = scope(public, anonymous[0], fixed, planned)
    assert set(packet["candidates"]) == set(sides)
    visible = {s["step"] for s in packet["sources"].values()}
    assert required <= visible and len(packet["read_attempts"]) <= 5
    return packet
