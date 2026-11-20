"""Bind a proposed responsibility relation to two retrieved sources and a recorded outcome."""
from collections import Counter
from copy import deepcopy
import json

import claims


OUTCOMES = {"root_agent_return_as_logged","final_response_as_logged","answer_tool_argument"}
VERDICTS = {"upstream_origin","downstream_change","independent","joint_block","corrected","unresolved"}
INSTRUCTIONS = """Review each listed comparison locally. The IDs describe hypotheses, not established causal edges. Compare the actual source and target values/commitments. An upstream mistake that a later component faithfully transmits belongs upstream; changing a valid value can introduce a downstream fault. For a separate local violation, each assigned category needs its own positive evidence. A successful later fix does not erase a historical error. Joint blocking needs evidence that two distinct faults both constrain the recorded outcome, rather than merely occurring together. If the returned endpoints do not distinguish the possibilities, record unresolved.
In addition to the usual challenges, additions and joint, return relation_verdicts. For each successfully read pair use at most one record: {"relation_id":0,"verdict":"upstream_origin|downstream_change|independent|joint_block|corrected|unresolved","source_at":12,"target_at":24,"source_category":null,"target_category":null,"outcome_at":null}. Cite source_at and target_at from that pair's respective lists. Specify the exact printed leaf category of an error you endorse, otherwise null. For upstream_origin the source category names the fault that downstream only passed on. For joint_block both categories and a third, separately listed recorded outcome are required. Do not diagnose from a failed query or a missing unobserved fact. No explanatory prose."""


def augment(base, receipts, events):
    d = deepcopy(base)
    positions = {tuple(a):i for i,a in enumerate(d["atoms"])}
    targets = {n:[] for n in range(len(events))}
    for field, indices in d["endpoints"]:
        for i in indices:
            n = d["atoms"][i][0]
            targets[n].append([field,[i]])
    for n, groups in targets.items():
        d["nodes"][n][1].extend(groups)
    evidence_ids = {}
    # Identical reads yield the same node presentation independent of query order and policy.
    for q in sorted(receipts["reads"],key=lambda x:(x["node"],x["start"],x["end"],x["id"])):
        n, start, end = q["node"],q["start"],q["end"]
        text = events[n]["content"][start:end]
        ids = []
        for a,b in claims.prior.policy.pieces(text):
            if b <= a:
                continue
            key = (n,start+a,start+b)
            if key not in positions:
                positions[key] = len(d["atoms"])
                d["atoms"].append(list(key))
            ids.append(positions[key])
        evidence_ids[q["id"]] = ids
        field = ["retrieved_original",ids]
        if ids and field not in d["nodes"][n][1]:
            d["nodes"][n][1].append(field)
    tests = [dict(relation_id=x["offer"],hypothesis=x["relation"],source=evidence_ids[x["source"]],
                  target=evidence_ids[x["target"]],both_observations_usable=x["usable"]) for x in receipts["tests"]]
    ends = sorted({i for field,ix in d["endpoints"] if field in OUTCOMES for i in ix})
    return d, tests, ends


def request(d, intervals, events, taxonomy, tests, ends, graph):
    req, _, atoms, _ = claims.prior.build(d,intervals,events,taxonomy,True)
    packet = json.loads(req["messages"][1]["content"])
    packet["recorded_outcome_evidence_indices"] = ends
    if graph:
        packet["tested_relations"] = tests
        req["messages"][0]["content"] += "\n" + INSTRUCTIONS
    req["messages"][1]["content"] = json.dumps(packet,ensure_ascii=False,separators=(",",":"))
    return req, atoms


def public_answer(raw, tax):
    raw = raw if isinstance(raw,dict) else {}
    answer = claims.public_answer(raw,tax["categories"])
    records = raw.get("relation_verdicts")
    answer["relation_verdicts"] = []
    if isinstance(records,list):
        for row in records[:12]:
            if not isinstance(row,dict):
                continue
            verdict = row.get("verdict")
            vals = {k:claims.prior.policy.index_of(row.get(k)) for k in ("relation_id","source_at","target_at","outcome_at")}
            vals["verdict"] = verdict if isinstance(verdict,str) and verdict in VERDICTS else None
            for key in ("source_category","target_category"):
                v = row.get(key)
                vals[key] = v if v in tax["categories"] else None
            answer["relation_verdicts"].append(vals)
    return answer


def decide(d,intervals,events,tax,answer,tests,ends,atoms,variation="graph"):
    pairs, baseline_actions, _, _ = claims.prior.decide(d,intervals,events,tax,answer,True)
    if variation == "flat":
        return pairs, [], {}
    point = set(pairs)
    already = set()
    outcomes = Counter()
    changes = []
    by_id = {x["relation_id"]:x for x in tests}
    draft = {(events[n]["span_id"],tax["categories"][c]) for n,c in d["draft"]}
    added = sum(a["op"]=="add" for a in baseline_actions)
    dropped = sum(a["op"]=="drop" for a in baseline_actions)
    for row in answer["relation_verdicts"]:
        rid = row["relation_id"]
        t = by_id.get(rid)
        verdict = row["verdict"]
        if t is None or rid in already or verdict is None:
            outcomes["unbound_or_repeated"] += 1
            continue
        already.add(rid)
        outcomes["reported_"+verdict] += 1
        if verdict in ("unresolved","corrected"):
            continue
        i,j,z = row["source_at"],row["target_at"],row["outcome_at"]
        if (not t["both_observations_usable"] or i not in t["source"] or j not in t["target"]
                or i not in atoms or j not in atoms or atoms[i]["span"]==atoms[j]["span"]
                or min(len(atoms[k]["text"].strip()) for k in (i,j))<6):
            outcomes["missing_bound_evidence"] += 1
            continue
        ca,cb = row["source_category"],row["target_category"]
        left,right = atoms[i]["span"],atoms[j]["span"]
        add,drop = set(),set()
        if verdict == "upstream_origin":
            if variation == "no_reassignment" or not ca or not claims.signature(atoms[i]["text"]) & claims.signature(atoms[j]["text"]):
                continue
            add.add((left,ca))
            if (right,ca) in draft:
                drop.add((right,ca))
        elif verdict == "downstream_change":
            if variation == "no_reassignment" or not cb or atoms[i]["text"].strip()==atoms[j]["text"].strip():
                continue
            add.add((right,cb))
        else:
            if not ca or not cb:
                continue
            if verdict == "joint_block":
                if variation == "no_joint" or z not in ends or z not in atoms or atoms[z]["span"] in (left,right):
                    outcomes["missing_joint_outcome"] += 1
                    continue
            add.update(((left,ca),(right,cb)))
        add -= point
        drop &= point
        if added+len(add)>6 or dropped+len(drop)>3:
            outcomes["edit_cap"] += 1
            continue
        if add or drop:
            point.difference_update(drop)
            point.update(add)
            added += len(add)
            dropped += len(drop)
            changes.append(dict(relation_id=rid,verdict=verdict,source=i,target=j,outcome=z if verdict=="joint_block" else None,
                                add=[list(v) for v in sorted(add)],drop=[list(v) for v in sorted(drop)]))
    return sorted(point),changes,dict(outcomes)
