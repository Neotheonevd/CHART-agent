"""Test whether a source–response ranking depends on one discriminating query term."""
import hashlib

from . import transfer_retrieval as retrieval


ARMS = ("both_stable", "own_stable", "response_stable", "agreement", "control")


def term_stability(index, query, expected):
    terms = sorted(set(retrieval.words(query)) & index.idf.keys())
    checks = []
    for dropped in terms:
        reduced = " ".join(t for t in terms if t != dropped)
        result = index.rank(reduced)
        checks.append((dropped, result["index"] if result else None))
    failures = [hashlib.sha256(t.encode()).hexdigest() for t,winner in checks if winner != expected]
    return dict(tested=len(checks), failures=failures, stable=bool(checks) and not failures)


def inspect(history, seed, groups):
    family, options = retrieval.offers(history,groups,seed)
    proposal = retrieval.select("fixed_agreement",family,options,None)
    if not proposal or proposal["step"] == seed["step"]:
        return family, options, None
    claim, _ = retrieval.transfer.diagnostic(seed["reason"])
    episodes = groups[seed["agent"],family]
    winner, = [i for i,e in enumerate(episodes) if e.chain.shape() == proposal["chain"]]
    proof = {}
    for side in ("own","other"):
        index = retrieval.Index([getattr(e,side) for e in episodes])
        ranked = index.rank(claim)
        assert ranked is not None and ranked["index"] == winner
        proof[side] = term_stability(index,claim,winner)
    return family, options, proof


def choose(arm, options, checks):
    if arm not in ARMS:
        raise ValueError("Unknown stability arm")
    if not checks or arm=="control":
        return None
    need = {"both_stable":("own","other"), "own_stable":("own",), "response_stable":("other",), "agreement":()}
    return options["own"] if all(checks[k]["stable"] for k in need[arm]) else None
