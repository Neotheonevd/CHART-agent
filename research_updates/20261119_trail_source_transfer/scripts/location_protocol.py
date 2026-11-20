"""Sensitivity analysis implementing Sauron Appendix D.3 from public span structure."""
SYSTEM = {"Tool Definition Issues", "Environment Setup Errors", "Rate Limiting", "Authentication Errors", "Service Errors",
          "Resource Not Found", "Resource Exhaustion", "Timeout Issues"}


def mapped_pairs(pairs, desc, events):
    ids = [e["span_id"] for e in events]
    index = {s: i for i, s in enumerate(ids)}
    kinds = desc["kinds"]
    parents = [n[0] for n in desc["nodes"]]
    steps = {i for i, e in enumerate(events) if kinds[i] == "CHAIN" and e["name"].startswith("Step ")}
    within = {i: {"TOOL": [], "LLM": []} for i in steps}
    previous = []
    last = None
    for i, kind in enumerate(kinds):
        previous.append(last)
        if kind == "LLM":
            last = i
        if kind not in ("LLM", "TOOL"):
            continue
        parent = parents[i]
        visited = {i}
        while parent is not None:
            assert parent not in visited
            if parent in steps:
                within[parent][kind].append(i)
                break
            visited.add(parent)
            parent = parents[parent]
    result, moved = set(), []
    for sid, category in pairs:
        i = index[sid]
        dest = None
        if i in steps:
            if category in SYSTEM:
                calls = within[i]["TOOL"]
                dest = calls[0] if calls else None
            else:
                calls = within[i]["LLM"]
                dest = calls[-1] if calls else previous[i]
        elif kinds[i] == "TOOL" and category not in SYSTEM:
            dest = previous[i]
        loc = sid if dest is None else ids[dest]
        result.add((loc, category))
        if loc != sid:
            moved.append([sid, loc, category])
    assert {c for _, c in result} == {c for _, c in pairs}
    return sorted(result), moved
