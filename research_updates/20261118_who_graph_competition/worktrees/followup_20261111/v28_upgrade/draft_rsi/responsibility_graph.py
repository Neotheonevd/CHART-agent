"""Compare two attributed actions on the same observed, source-bound outcome graph."""
import hashlib
import re


ACTIVE = {"used", "transformed"}
RESET = {"replaced", "corrected", "independent"}
ROLES = {"authored", "executed"}
OUTCOME = "o0"


def source_span(source, quote):
    """Locate one unambiguous occurrence in the displayed original window."""
    if not isinstance(quote, str) or len(quote.strip()) < 4 or len(quote) > 220:
        return None
    start = source["text"].find(quote)
    if start < 0 or source["text"].find(quote, start + 1) >= 0:
        return None
    start += source["offset"]
    return source["step"], start, start + len(quote)


def anchored_overlap(first, second, source):
    if first is None or second is None or first[0] != second[0]:
        return False
    start, end = max(first[1], second[1]), min(first[2], second[2])
    if end - start < 4:
        return False
    offset = source["offset"]
    shared = source["text"][start-offset:end-offset]
    return (len(set(re.findall(r"[^\W\d_]{3,}", shared.casefold()))) >= 2
            or bool(re.search(r"\d", shared)) or bool(re.search(r"\w{6,}", shared)))


def same_event_edges(packet, raw, flat):
    """Restore explicitly attested transitions occurring in trace order within one turn."""
    nodes, sources = flat["nodes"], packet["sources"]
    spans = {k: source_span(sources[n["source"]], n["quote"]) for k, n in nodes.items()}
    restored = []
    entries = raw.get("edges") if isinstance(raw, dict) else None
    for entry in entries[:12] if isinstance(entries, list) else ():
        if not isinstance(entry, dict):
            continue
        ids, out, source, rel = (entry.get(k) for k in ("inputs", "output", "source", "relation"))
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 3
                or not all(isinstance(k, str) and k in nodes for k in ids) or len(set(ids)) != len(ids)
                or not isinstance(out, str) or out not in nodes or out in ids
                or not isinstance(source, str) or source not in sources
                or not isinstance(rel, str) or rel not in ACTIVE | RESET):
            continue
        end = sources[nodes[out]["source"]]["step"]
        steps = [sources[nodes[k]["source"]]["step"] for k in ids]
        if max(steps) != end or sources[source]["step"] != end:
            continue
        provenance = source_span(sources[source], entry.get("quote"))
        if not anchored_overlap(spans[out], provenance, sources[source]):
            continue
        same = [k for k in ids if sources[nodes[k]["source"]]["step"] == end]
        if any(spans[k] is None or spans[k][2] > spans[out][1]
               or nodes[k]["state"].strip().casefold() == nodes[out]["state"].strip().casefold() for k in same):
            continue
        restored.append(dict(inputs=ids, output=out, relation=rel, source=source,
                             quote=entry["quote"], active=rel in ACTIVE))
    return restored


def terminal_aliases(packet, nodes, nested):
    """A nested quote must name the same physical characters as the locked outcome."""
    aliases = set()
    if OUTCOME not in nodes:
        return aliases
    sources, target = packet["sources"], nodes[OUTCOME]
    target_source = sources[target["source"]]
    target_span = source_span(target_source, target["quote"])
    for key, node in nodes.items():
        if key == OUTCOME:
            continue
        source = sources[node["source"]]
        if source["step"] != target_source["step"]:
            continue
        span = source_span(source, node["quote"])
        if span is None or target_span is None:
            continue
        if span == target_span and node["quote"] == target["quote"]:
            aliases.add(key)
        elif nested and node["role"] in ROLES | {"state", "relay"}:
            contains = ((span[1] <= target_span[1] and target_span[2] <= span[2])
                        or (target_span[1] <= span[1] and span[2] <= target_span[2]))
            if contains and anchored_overlap(span, target_span, source):
                aliases.add(key)
    return aliases


def ownership(packet, nodes):
    sources, candidates = packet["sources"], packet["candidates"]
    owners = {side: {} for side in candidates}
    for side, cand in candidates.items():
        for key, node in nodes.items():
            source = sources[node["source"]]
            if (node["role"] not in ROLES or node["candidate"] not in (side, None)
                    or node["actor"] != cand["agent"] or source["step"] != cand["step"]):
                continue
            span = source_span(source, node["quote"])
            if span is None:
                continue
            actor = cand["agent"]
            binding = "recorded_speaker"
            if actor != source["speaker"]:
                signed = re.search(r"(?:^|\n)\s*(?:from\s+)?(?:\[" + re.escape(actor) +
                                   r"\]|" + re.escape(actor) + r"\s*:)", node["quote"], re.I)
                if not signed:
                    continue
                binding = "embedded_signature"
            owners[side][key] = dict(step=cand["step"], agent=actor, start=span[1], end=span[2],
                                     sha256=hashlib.sha256(node["quote"].encode()).hexdigest(), binding=binding)
    return owners


def closure(roots, edges, removed=frozenset(), require_all=True):
    reached = set(roots) - removed
    while True:
        added = {end for inputs, end in edges if end not in removed
                 and (inputs <= reached if require_all else bool(inputs & reached))}
        if added <= reached:
            return reached
        reached.update(added)


def compare(packet, flat, raw, *, within=True, nested=True, compete=True):
    """Node deletion measures the represented explanation, not a simulated causal repair."""
    nodes = flat["nodes"]
    candidates = packet["candidates"]
    owners = ownership(packet, nodes)
    alias = terminal_aliases(packet, nodes, nested)
    extra = same_event_edges(packet, raw, flat) if within else []
    project = {k: (OUTCOME if k in alias else k) for k in nodes}
    incoming, resets, edges = set(), set(), []
    for edge in [*flat["edges"], *extra]:
        inputs = frozenset(project[k] for k in edge["inputs"])
        end = project[edge["output"]]
        if end in inputs:
            continue
        if edge["relation"] in RESET:
            resets.add(end)
        if edge["relation"] in ACTIVE:
            incoming.add(end)
            edges.append((inputs, end))
    roots = (set(project.values()) - incoming - {OUTCOME}) | resets
    projected = {side: {project[k] for k in records} for side, records in owners.items()}
    if OUTCOME not in incoming and any(OUTCOME in ids for ids in projected.values()):
        roots.add(OUTCOME)
    derived = OUTCOME in closure(roots, edges)
    traces = {}
    for side, cand in candidates.items():
        candidates_for_path = sorted(owners[side], key=lambda k: (owners[side][k]["start"], k))
        supporting = [k for k in candidates_for_path if OUTCOME in closure({project[k]}, edges, require_all=False)]
        removed = projected[side]
        cuts = bool(supporting and derived and OUTCOME not in closure(roots, edges, removed))
        observed = any(packet["sources"][n["source"]]["step"] == cand["step"]
                       for k, n in nodes.items() if k != OUTCOME)
        traces[side] = dict(observed=observed, owners=sorted(owners[side]), supporting=supporting,
                            disconnects=cuts, citation=owners[side][supporting[0]] if supporting else None)
    decisions = [side for side, trace in traces.items() if trace["disconnects"]]
    side = None
    status = "unresolved"
    if len(candidates) == 2 and all(t["observed"] for t in traces.values()):
        if compete and len(decisions) == 1:
            side, status = decisions[0], "unique_disconnection"
        elif compete and len(decisions) == 2:
            status = "both_disconnect"
        elif not compete and traces["c1"]["supporting"]:
            side, status = "c1", "challenger_path"
    return dict(side=side, status=status, evidence=traces, terminal_aliases=sorted(alias),
                restored=[dict(inputs=e["inputs"], output=e["output"], relation=e["relation"]) for e in extra],
                derived_outcome=derived)
