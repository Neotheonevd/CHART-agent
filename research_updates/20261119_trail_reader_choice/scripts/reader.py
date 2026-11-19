"""Select paired source checks before opening their endpoints, and charge every lookup."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import re

import front


def prepare(source):
    native = front.native
    nodes = {event["span_id"]: i for i, event in enumerate(source.events)}
    edges = {edge["id"]: edge for edge in source.edges}
    visible = defaultdict(list)
    for span, text in source.lookup.values():
        visible[span].append(text)
    nominated = {row["location"] for row in source.floor + source.leads}
    terminal = {e["span_id"] for e in source.events if e["name"] == "FinalAnswerTool"
                or e["name"] == "CodeAgent.run" and e["structure"]["parent"] is None}
    reaches = set(terminal)
    for _ in range(2):
        reaches |= {edge["from_span"] for edge in source.edges if edge["to_span"] in reaches}
    pairs, singles, private = [], [], {}
    count = 0
    for item in native.entries(source.compared, "comparisons")[:16]:
        if not isinstance(item, dict):
            continue
        candidate = item.get("candidate_span")
        if not isinstance(candidate, str) or candidate not in nodes:
            continue
        if not all(str(item.get(k, ""))[:320] for k in ("error_explanation","alternative_explanation","decisive_observable")):
            continue
        edge_id = item.get("relation_id")
        edge = edges.get(edge_id) if isinstance(edge_id, str) else None
        queries = []
        for query in native.entries(item, "queries")[:2]:
            if not isinstance(query, dict) or count >= native.MAX_REQUESTS:
                continue
            span, mode, term = (query.get(k) for k in ("span","mode","needle"))
            if not isinstance(span, str) or span not in nodes or mode not in native.MODES or not isinstance(term, str):
                continue
            term = term[:100]
            qid = count
            count += 1
            private[qid] = term
            q = dict(id=qid,node=nodes[span],kind=source.events[nodes[span]]["structure"]["kind"] or "unknown",
                     mode=mode,known=bool(term and any(term.casefold() in f.casefold() for f in visible[span])),
                     length=len(source.events[nodes[span]]["content"]),needle_sha=hashlib.sha256(term.encode()).hexdigest())
            queries.append(q)
        if edge is None:
            singles.append(queries)
            continue
        ends = [edge["from_span"], edge["to_span"]]
        if candidate not in ends or len(queries) != 2 or {q["node"] for q in queries} != {nodes[s] for s in ends}:
            continue
        by_node = {q["node"]: q for q in queries}
        pairs.append(dict(id=len(pairs), relation=edge["type"], nominated=sum(s in nominated for s in ends),
                          reaches_outcome=ends[1] in reaches, source=by_node[nodes[ends[0]]],target=by_node[nodes[ends[1]]]))
    count_pairs = min(native.MAX_PAIRED_TESTS, len(pairs))
    widths = {side:min([1500]+[p[side]["length"] for p in pairs]) for side in ("source","target")}
    for pair in pairs:
        for side in widths:
            pair[side]["width"] = widths[side]
    singles = [g[j] for j in (0,1) for g in singles if len(g)>j][:native.READ_SLOTS-2*count_pairs]
    for q in singles:
        q["width"] = min(1500,q["length"])
    return {"pairs":pairs,"singles":singles,"count":count_pairs}, private


def feature_keys(pair):
    a, b = pair["source"], pair["target"]
    def query(q):
        return q["kind"] + "/" + q["mode"] + "/" + str(int(q["known"]))
    return ["all", "relation/"+pair["relation"], "source/"+query(a), "target/"+query(b),
            "modes/"+a["mode"]+"/"+b["mode"], "roles/"+a["kind"]+"/"+b["kind"],
            "context/"+str(pair["nominated"])+"/"+str(int(pair["reaches_outcome"]))]


def fit(state, observations):
    updated = deepcopy(state)
    for keys, usable, reward in observations:
        for key in keys:
            values = updated.setdefault(key,[0,0,0])
            values[0] += int(usable)
            values[1] += int(reward)
            values[2] += 1
    return updated


def estimates(pair, state):
    keys = feature_keys(pair)
    usable, reward, total = state.get("all",(0,0,0))
    prior = (usable + reward + 2) / (2*total + 4)
    estimates = []
    for key in keys[1:]:
        usable, reward, total = state.get(key,(0,0,0))
        estimates.append((usable + reward + 8*prior)/(2*total+8))
    return sum(estimates)/len(estimates)


def ranked(plan, method, state):
    pairs = plan["pairs"]
    if method == "order":
        return list(range(plan["count"]))
    def utility(pair):
        if method == "learned":
            return estimates(pair,state)
        assert method == "manual"
        checks = (pair["source"],pair["target"])
        direct = sum(q["kind"] in ("TOOL","LLM") for q in checks)
        address = sum(q["mode"] == "term" and q["known"] for q in checks)
        return (direct+address+pair["nominated"]+int(pair["reaches_outcome"]))/7
    used = Counter()
    selected = []
    for _ in range(plan["count"]):
        def score(p):
            reuse = sum(used[p[side]["node"],p[side]["mode"]] for side in ("source","target"))
            return utility(p) - 0.12*reuse, -p["id"]
        chosen = max((p for p in pairs if p["id"] not in selected), key=score)
        selected.append(chosen["id"])
        for side in ("source","target"):
            q = chosen[side]
            used[q["node"],q["mode"]] += 1
    return selected


def lookup(events, query, term, initial):
    node, width, mode = query["node"],query["width"],query["mode"]
    e = events[node]
    text = e["content"]
    assert query["length"] == len(text) and 0 <= width <= min(1500,len(text))
    assert query["needle_sha"] == hashlib.sha256(term.encode()).hexdigest()
    hit = None
    if mode == "term" and term:
        hit = re.search(re.escape(term), text, re.IGNORECASE)
    elif mode == "diagnostic":
        hit = next(reversed(list(front.native.SIGNAL.finditer(text))), None)
    start = len(text)-width if mode == "tail" else 0
    if hit:
        start = max(0,min(hit.start()-min(300,width//4),len(text)-width))
    end = start + width
    located = bool(hit is not None and start <= hit.start() and hit.end() <= end)
    unseen = sum(not ch.isspace() and all(pos < a or pos >= b for a,b in initial[e["span_id"]])
                 for pos,ch in enumerate(text[start:end],start))
    return dict(id=query["id"],node=node,start=start,end=end,found=located,
                hit=[hit.start(),hit.end()] if located else None,
                usable=len(text[start:end].strip()) >= 6 and (mode != "term" or located),
                novel=unseen >= 12)


def execute(plan, selected, get):
    assert len(selected) == plan["count"] and len(set(selected)) == len(selected)
    reads, tests = [], []
    for index in selected:
        pair = plan["pairs"][index]
        a,b = [get(pair[side]) for side in ("source","target")]
        reads.extend((a,b))
        tests.append(dict(offer=index,source=a["id"],target=b["id"],relation=pair["relation"],
                          usable=a["usable"] and b["usable"],novel=a["novel"] or b["novel"]))
    reads.extend(get(q) for q in plan["singles"])
    return dict(selected=selected,reads=reads,tests=tests,lookups=len(reads),
                source_characters=sum(q["end"]-q["start"] for q in reads))
