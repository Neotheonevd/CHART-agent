"""Project field provenance onto windows that were already read by CoREx."""
import ast
from collections import defaultdict
import json
import re


def public_renderer(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    outer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "trail_public")
    fn = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "render")
    scope = {"json": json}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["render"]


def unpack(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def field_ranges(event, attrs, render):
    keys = ("input.value", "output.value", "tool.name", "tool.description", "tool.parameters")
    public = {k: attrs[k] for k in keys if k in attrs}
    text = event["content"]
    assert render(public) == text
    regions = defaultdict(list)
    start = 0
    for key, value in public.items():
        start += len(key) + 2
        displayed = render(value)
        assert text[start:start + len(displayed)] == displayed
        obj = unpack(value)
        if key in ("input.value", "output.value"):
            if isinstance(obj, dict):
                offset = start
                for name, inner in obj.items():
                    offset += len(str(name)) + 2
                    inner_text = render(inner)
                    assert text[offset:offset + len(inner_text)] == inner_text
                    regions[key + "." + str(name)].append((offset, offset + len(inner_text)))
                    offset += len(inner_text) + 1
            else:
                regions[key].append((start, start + len(displayed)))
        start += len(displayed) + 1
    return regions


def union(ranges):
    result = []
    for start, end in sorted(ranges):
        if start >= end:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def admitted(events, catalogue, reads, signal):
    by_id = {e["span_id"]: e["content"] for e in events}
    assert [e["span"] for e in catalogue] == list(by_id)
    ranges = defaultdict(list)
    width = max(220, min(1450, 57000 // len(events)))
    for item in catalogue:
        span = item["span"]
        text = by_id[span]
        for window in item["evidence"]:
            kind = window["id"].rsplit("_", 1)[1]
            quote = window["text"]
            if kind == "tail":
                offset = len(text) - len(quote)
            elif kind == "signal":
                matches = list(signal.finditer(text))
                offset = max(0, matches[len(matches) // 2].start() - width // 10)
            else:
                assert kind in ("all", "head")
                offset = 0
            assert text[offset:offset + len(quote)] == quote
            ranges[span].append((offset, offset + len(quote)))
    for row in reads:
        start, quote = row["offset"], row["quote"]
        assert by_id[row["span"]][start:start + len(quote)] == quote
        ranges[row["span"]].append((start, start + len(quote)))
    return {span: union(rr) for span, rr in ranges.items()}


def clipped(ranges, visible):
    return union((max(a, x), min(b, y)) for a, b in ranges for x, y in visible)


def excerpts(parts, limit):
    if sum(b - a for a, b in parts) <= limit:
        return parts
    half = limit // 2
    head, tail = [], []
    for indexes, budget, reverse in ((head, half, False), (tail, limit - half, True)):
        for a, b in (reversed(parts) if reverse else parts):
            n = min(budget, b - a)
            if n > 0:
                indexes.append((b - n, b) if reverse else (a, a + n))
            budget -= n
            if budget == 0:
                break
    return union(head + tail)


def project(events, raw, catalogue, reads, render, signal):
    allowed = admitted(events, catalogue, reads, signal)
    spans = {}
    stack = list(raw["spans"])
    while stack:
        span = stack.pop()
        stack.extend(span.get("child_spans", []))
        if span["span_id"] in allowed:
            assert span["span_id"] not in spans
            spans[span["span_id"]] = span["span_attributes"]
    labels = {e["span_id"]: "s" + str(i) for i, e in enumerate(events)}
    cap = max(155, min(1100, 29500 // len(events)))
    nodes, atoms, endpoints = [], {}, []
    for e in events:
        sid = e["span_id"]
        label = labels[sid]
        kind = e["structure"]["kind"]
        fields = field_ranges(e, spans[sid], render)
        visible = {k: clipped(r, allowed[sid]) for k, r in fields.items()}
        local = []

        def extract(field, role, limit, target):
            for a, b in excerpts(visible.get(field, []), limit):
                quote = e["content"][a:b]
                if len(quote.strip()) < 4 or quote.strip() in ("None", "True", "False"):
                    continue
                assert any(x <= a < b <= y for x, y in allowed[sid])
                ident = label + "." + str(a) + "." + str(b)
                atom = dict(handle=ident, node=label, field=role, text=quote)
                atoms[ident] = dict(span=sid, start=a, end=b, source_field=field, text=quote)
                target.append(atom)

        if kind == "LLM":
            for field in ("output.value.content", "output.value.tool_calls", "output.value"):
                extract(field, "model_output", cap, local)
            if not local:
                extract("input.value.messages", "received_history", min(cap, 220), local)
        elif kind == "TOOL":
            for field in ("input.value.args", "input.value.kwargs", "input.value"):
                extract(field, "arguments_received_by_tool", cap // 2, local)
            for field in visible:
                if field.startswith("output.value"):
                    extract(field, "tool_return", cap, local)
        else:
            for field in visible:
                if field.startswith("output.value"):
                    extract(field, "agent_return" if kind == "AGENT" else "step_return", cap, local)
            if not local and kind == "CHAIN":
                extract("input.value.memory_step", "received_state", min(cap, 200), local)
        parent = labels.get(e["structure"].get("parent"))
        nodes.append(dict(node=label, name=e["name"], parent=parent, observations=local))
        if kind == "AGENT" and parent is None and e["name"] == "CodeAgent.run":
            extract("input.value.task", "root_task_as_requested", 1650, endpoints)
            extract("output.value", "root_agent_return_as_logged", 400, endpoints)
        if e["name"] == "FinalAnswerTool":
            extract("input.value.args", "answer_tool_argument", 350, endpoints)
        if kind == "LLM" and parent is None:
            for field in ("output.value.content", "output.value"):
                if any(re.search(r"\bFINAL ANSWER\s*:", e["content"][a:b], re.I) for a, b in visible.get(field, [])):
                    extract(field, "final_response_as_logged", 400, endpoints)
    assert len(nodes) == len(spans) == len(events)
    return nodes, endpoints, atoms, labels
