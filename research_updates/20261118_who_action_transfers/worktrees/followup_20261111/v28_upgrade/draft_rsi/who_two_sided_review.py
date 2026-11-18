"""Verify whether a Reader relation physically joins the two rivals and continues into the observed outcome."""

import hashlib

from . import outcome_review


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def terminal_link(consumer, quote, terminal, sources, task_text, path_steps):
    entries = sorted(terminal.items(), key=lambda item:(item[1]["step"],item[0]))
    for handle, entry in entries:
        if sources.get(handle) != entry:
            raise ValueError("Terminal source differs from the registered source collection")
        if entry["step"] == consumer["step"] and entry["speaker"] == consumer["speaker"] and quote in entry["text"]:
            start = entry["text"].index(quote)
            return dict(kind="same_turn", handle=handle, step=entry["step"], start=start, end=start+len(quote),
                        sha256=digest(quote))
    # Count shared objects in the supplied evidence, excluding the question and task answer.
    query = outcome_review.anchors(quote)
    candidates = query.keys() - outcome_review.anchors(task_text).keys()
    if not candidates:
        return None
    permitted = set(path_steps) | {entry["step"] for _,entry in entries if entry["step"] >= consumer["step"]}
    for value in sources.values():
        if value["step"] not in permitted:
            candidates = candidates - outcome_review.anchors(value["text"]).keys()
    for handle,entry in entries:
        if entry["step"] <= consumer["step"]:
            continue
        hits = outcome_review.anchors(entry["text"])
        common = candidates & hits.keys()
        if common:
            key = min(common, key=lambda k:(k[0] != "literal",query[k][0],k))
            start,end = hits[key]
            return dict(kind=key[0],handle=handle,step=entry["step"],start=start,end=end,
                        sha256=digest(entry["text"][start:end]))
    return None


def inspect(pair, receipt, sources, terminal, task_text):
    if not receipt or receipt.get("relation") not in ("own_decision","changed_input","unchanged_input","bypassed_input"):
        return None
    if receipt.get("direction") not in ("incumbent","alternative"):
        return None
    roles = ["producer","consumer"]
    if receipt["relation"] == "bypassed_input":
        roles.append("boundary")
    citations = {}
    for role in roles:
        handle = receipt.get(role)
        source = sources.get(handle)
        raw = receipt.get(role+"_quote")
        if not source or not isinstance(raw,str) or not 4 <= len(raw.strip()) <= 220 or raw not in source["text"]:
            return None
        start = source["text"].index(raw)
        citations[role] = dict(handle=handle, step=source["step"], start=start, end=start+len(raw), sha256=digest(raw))
    first,last = citations["producer"]["step"],citations["consumer"]["step"]
    if first >= last or not set(receipt.get("directed",())).intersection(x["handle"] for x in citations.values()):
        return None
    boundary = citations.get("boundary")
    if boundary and not first < boundary["step"] <= last:
        return None
    steps = {citation["step"] for citation in citations.values()}
    candidates = set(pair.values())
    if len(candidates) != 2 or not candidates.intersection(steps):
        return None
    link = terminal_link(sources[receipt["consumer"]],receipt["consumer_quote"],terminal,sources,task_text,steps)
    return dict(direction=receipt["direction"], relation=receipt["relation"], both=candidates <= steps,
                terminal=link, citations=citations)


def promote(mode, proof, quotable_pair):
    if mode == "all_pairs":
        return quotable_pair
    if not proof:
        return False
    if mode == "any_verified":
        return True
    if mode == "pair_only":
        return proof["both"]
    if mode == "terminal_only":
        return bool(proof["terminal"])
    if mode not in ("paired_terminal","paired_bound"):
        raise ValueError("Unknown evidence policy")
    return bool(proof["both"] and proof["terminal"])


def jointly_cited(proof, raw, pair, sources):
    """Require both final excerpts to overlap certified Reader excerpts at the same observed steps."""
    if not proof or not proof["both"] or not isinstance(raw,dict):
        return False
    for side,step in pair.items():
        quoted = raw.get(side+"_quote")
        chosen = sources.get(raw.get(side+"_span"))
        if not chosen or chosen["step"] != step or not isinstance(quoted,str) or not quoted.strip() or quoted not in chosen["text"]:
            return False
        certified = []
        for ref in proof["citations"].values():
            if ref["step"] == step:
                original = sources[ref["handle"]]["text"][ref["start"]:ref["end"]]
                if digest(original) != ref["sha256"]:
                    raise ValueError("Certified relation excerpt changed")
                certified.append(original)
        if not any((quoted in value or value in quoted) for value in certified):
            return False
    return True
