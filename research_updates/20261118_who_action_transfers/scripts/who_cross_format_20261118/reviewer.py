"""Two independent presentation reads, with admission before any response is opened."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "who_binding_fallback_20261118"))
import fallback as retained
from selective_worktree_rules import cross_format_review as policy

b = retained.b
ARMS = {"full": (True, True, True), "fixed_planning": (False, True, True),
        "strict_coordinates": (True, False, True), "direct_vote": (True, True, False),
        "all_removed": (False, False, False), "first_only": (True, True, True)}


def seed_view(public, cards, seed):
    if not b.policy.bound(seed, cards):
        return None
    claim, _ = b.policy.transfers.diagnostic(seed.get("reason", ""))
    return b.policy.offer(public["history"], cards, seed["step"], claim, "seed", require_witness=False)


class ArchiveViews:
    def __init__(self):
        self.views = {v: b.nom.PlainArchive(v) for v in policy.VIEWS}

    def read(self, view, row, public, cards, prior):
        if len(prior) >= 3 and not any(c["stage"] == view for c in prior):
            return None, [], dict(view=view, status="call_limit")
        archive = self.views[view]
        request = archive.request(row, public)
        matches = [c for c in prior if c["request"] == request[2]]
        if not matches and not b.nom.fits(prior, request[1]):
            return None, [], dict(view=view, status="reservation_limit")
        candidate, reason, status, charge = archive.receive(row, request, cards)
        assert charge["request"] == request[2] and charge["tokens"] <= request[1]
        assert not matches or matches == [charge]
        parsed = archive.predictions[row["case"]]["parsed"]
        decoded = policy.decode(public["history"], cards, parsed, reason, view)
        if decoded["literal"]:
            assert policy.coordinate(decoded["literal"]) == policy.coordinate(candidate)
        note = dict(view=view, status=status, request=charge["request"], reused=bool(matches),
                    literal=public_pair(decoded["literal"]), ranked=public_pair(decoded["ranked"]))
        return decoded, ([] if matches else [charge]), note


def public_pair(offer):
    return list(policy.coordinate(offer)) if offer else None


def decide(row, public, seed, incumbent, prior, state, arm, reader):
    b.entry.native.reject_gold(public)
    b.entry.native.reject_gold(seed)
    assert arm in ARMS
    learn_plan, learn_component, contrast = ARMS[arm]
    cards = b.registry(public)
    if not b.policy.bound(incumbent, cards):
        return dict(decision=incumbent, citation=None, status="unbound_incumbent", added=[], reads=[])
    offers, added, reads = [], [], []
    context = None
    for view in policy.VIEWS:
        if view == "original" and (arm == "first_only" or learn_plan and not state["planning"][context]["read_second"]):
            reads.append(dict(view=view, status="policy_stop"))
            break
        decoded, extra, note = reader.read(view, row, public, cards, prior+added)
        added.extend(extra)
        reads.append(note)
        if view == "indexed":
            context = policy.context(incumbent, decoded)
        if decoded:
            offer = policy.select(view, decoded, state["components"], learn_component)
            offers.append(offer)
            note["selected"] = public_pair(offer)
    assert len(prior+added) <= 3 and sum(c["tokens"] for c in prior+added) <= 200000
    candidate, detail = policy.adjudicate(public["history"], incumbent, seed_view(public, cards, seed), offers, contrast)
    result = dict(decision=incumbent, citation=None, added=added, reads=reads, context=context, **detail)
    if candidate:
        target = {k: candidate[k] for k in ("agent", "step")}
        actual = seed or {**target, "reason":candidate["reason"]}
        bound, history, _, _ = b.entry.native.bootstrap(row["case"], public, actual)
        decision, status, cite = b.nom.commit(bound, history, target, candidate["action"], candidate["reason"])
        assert decision == target and status == "committed" and b.policy.bound(target, cards)
        result.update(decision=decision, citation=cite)
    return result


def run_case(row, public, seed, fee, folder, gate, base_source, reader, state, arm="full"):
    parent, base_extra, _ = retained.run_case(row, public, seed, fee, folder, gate, base_source)
    prior = gate.charges + base_extra
    return decide(row, public, seed, parent["decision"], prior, state, arm, reader), prior
