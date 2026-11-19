"""Check a prior claim's own evidence and the destination of a proposed responsibility transfer."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"indexed_policy.py").is_file():
    sys.path.insert(0, str(HERE.parent/"trail_indexed_20261119"))
import indexed_policy as policy

VARIANTS = ("full", "open", "no_nomination_screen", "no_transfer_check", "no_prior_overlap", "no_drops", "no_additions", "no_joint")


def build(desc, intervals, events, taxonomy, expose):
    if not expose:
        req, atoms, roles = policy.materialize(desc, events, taxonomy, "indexed_no_endpoint")
        return req, desc, atoms, roles
    data = deepcopy(desc)
    atom_ids = {tuple(x):i for i,x in enumerate(data["atoms"])}
    visible = [{i for _, rr in groups for i in rr} for _,groups in data["nodes"]]
    supports = []
    for (node, _), (a, b) in zip(data["draft"], intervals, strict=True):
        assert 0 <= a < b <= len(events[node]["content"]) and b-a <= 400
        ids, extra = [], []
        for lo, hi in policy.pieces(events[node]["content"][a:b], width=180):
            key = (node, a + lo, a + hi)
            if key not in atom_ids:
                atom_ids[key] = len(data["atoms"])
                data["atoms"].append(list(key))
            idx = atom_ids[key]
            ids.append(idx)
            if idx not in visible[node]:
                extra.append(idx)
                visible[node].add(idx)
        if extra:
            data["nodes"][node][1].append(["previously_cited_by_draft", extra])
        supports.append(ids)
    req, atoms, roles = policy.materialize(data,events,taxonomy,"indexed_no_endpoint")
    payload = json.loads(req["messages"][1]["content"])
    for entry, rr in zip(payload["draft"], supports, strict=True):
        entry["prior_support_indices"] = rr
    req["messages"][1]["content"] = json.dumps(payload,ensure_ascii=False,separators=(",", ":"))
    return req, data, atoms, roles


def decide(desc, intervals, events, taxonomy, answer, expose, variant="full"):
    assert variant in VARIANTS
    _, data, atoms, _ = build(desc,intervals,events,taxonomy,expose)
    pairs, actions, parse_rejections = policy.decide(data, events, taxonomy, "indexed_no_endpoint", answer)
    if variant == "open":
        return pairs, actions, {}, parse_rejections
    cats = taxonomy["categories"]
    prior = {(events[n]["span_id"], cats[c]): (n, ab) for (n,c),ab in zip(desc["draft"],intervals,strict=True)}
    leads = {(events[n]["span_id"], cats[c]) for n,c in desc["leads"]}
    all_drops = {tuple(a["pair"]) for a in actions if a["op"] == "drop"}
    rejects = Counter()
    adds, groups = [], {}
    for a in actions:
        if a["op"] != "add":
            continue
        if a["relation"] == "joint":
            other, endpoint = a["supports"]
            groups.setdefault((tuple(sorted((a["at"], other))), endpoint), []).append(a)
        else:
            groups[(a["at"], tuple(a["pair"]))] = [a]
    for group in groups.values():
        if variant == "no_additions" or variant == "no_joint" and group[0]["relation"] == "joint":
            rejects["additions_disabled"] += len(group)
        elif variant != "no_nomination_screen" and not all(tuple(a["pair"]) in leads or a["relation"] == "direct" for a in group):
            rejects["missing_prior_expert_or_direct_failure"] += len(group)
        else:
            adds.extend(group)
    secure = (set(prior) - all_drops) | {tuple(a["pair"]) for a in adds}
    keep, accepted = set(prior), []
    for a in actions:
        if a["op"] != "drop":
            continue
        pair = tuple(a["pair"])
        local, rival = atoms[a["at"]], atoms[a["supports"][0]]
        assert local["span"] == pair[0] and rival["span"] != pair[0]
        if variant == "no_drops":
            rejects["drops_disabled"] += 1
            continue
        if a["relation"] == "misattributed":
            if variant != "no_transfer_check" and (rival["span"], pair[1]) not in secure:
                rejects["no_surviving_rival_with_same_category"] += 1
                continue
        elif a["relation"] == "contradicted":
            node, (lo, hi) = prior[pair]
            src = events[node]["content"]
            start, end = max(lo,local["start"]), min(hi,local["end"])
            overlap = sum(not c.isspace() for c in src[start:end]) if start < end else 0
            required = min(12, sum(not c.isspace() for c in src[lo:hi]))
            if variant != "no_prior_overlap" and (required < 6 or overlap < required):
                rejects["counterexample_does_not_address_old_citation"] += 1
                continue
        else:
            raise ValueError("Unexpected challenge relation")
        keep.remove(pair)
        accepted.append(a)
    keep.update(tuple(a["pair"]) for a in adds)
    accepted.extend(adds)
    if variant != "no_transfer_check":
        assert all((atoms[a["supports"][0]]["span"], a["pair"][1]) in keep for a in accepted if a["relation"] == "misattributed")
    return sorted(keep), accepted, dict(rejects), parse_rejections
