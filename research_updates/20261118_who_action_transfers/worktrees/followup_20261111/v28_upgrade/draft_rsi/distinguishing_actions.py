"""Require a source-grounded distinction for every rival before changing a step."""
from hashlib import sha256

from . import transfer_retrieval as retrieval


ARMS = ("two_certificates","owned_certificate","response_certificate","agreement","control")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def spans(text, terms):
    found = {}
    for m in retrieval.WORD.finditer(text):
        key = m.group().casefold()
        if key in terms and key not in found:
            found[key] = m.span()
    return found


def certify(texts, steps, winner, query):
    """A repeated or more frequent term cannot distinguish two observed operations."""
    index = retrieval.Index(texts)
    eligible = {t for t in set(retrieval.words(query)) & index.idf.keys()
                if any(i == winner for i,_ in index.postings[t])}
    q = spans(query, eligible)
    chosen = spans(texts[winner], eligible)
    rows = []
    for i, text in enumerate(texts):
        if i == winner:
            continue
        # Check the complete rival field, including the part beyond the ranker's length cap.
        present = spans(text, set(chosen))
        distinct = chosen.keys() - present.keys()
        evidence = None
        if distinct:
            key = min(distinct,key=lambda k:(-index.idf[k],q[k][0],k))
            l,r = chosen[key]
            evidence = dict(term=digest(key), query_span=list(q[key]), field_span=[l,r],
                            field_quote_sha256=digest(texts[winner][l:r]))
        rows.append(dict(rival=steps[i], comparison_field_sha256=digest(text), distinguishing=evidence))
    return dict(passed=bool(rows) and all(r["distinguishing"] for r in rows),
                selected_field_sha256=digest(texts[winner]), rivals=rows)


def inspect(history, seed, groups):
    family, options = retrieval.offers(history,groups,seed)
    chosen = retrieval.select("fixed_agreement",family,options,None)
    if not chosen or chosen["step"] == seed["step"]:
        return family, options, None
    episodes = groups[seed["agent"],family]
    i, = [i for i,e in enumerate(episodes) if e.chain.shape()==chosen["chain"]]
    claim, _ = retrieval.transfer.diagnostic(seed["reason"])
    steps = [e.step for e in episodes]
    if family=="delegation_author" and chosen["step"]==episodes[i].chain.delivery:
        steps=[e.chain.delivery for e in episodes]
    assert steps[i]==chosen["step"]
    evidence = {side:certify([getattr(e,side) for e in episodes],steps,i,claim) for side in ("own","other")}
    return family,options,evidence


def choose(arm, options, certificates):
    if arm not in ARMS:
        raise ValueError("Unknown distinguishing-evidence policy")
    if certificates is None or arm=="control":
        return None
    sides={"two_certificates":("own","other"),"owned_certificate":("own",),"response_certificate":("other",),"agreement":()}
    return options["own"] if all(certificates[s]["passed"] for s in sides[arm]) else None
