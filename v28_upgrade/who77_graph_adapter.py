"""Source-bound local graph review for the sealed 77-point attribution chain."""

from copy import deepcopy
import json

from v28_rsi.additive_io import durable_save as save
from v28_rsi.core import reject_gold

BEFORE = """
Organize the causal explanation as a short failure graph grounded in original_events.
Find the observed failed outcome, then trace only material links back to earlier
actions. An event may introduce or independently adopt a defect, merely pass it
through, or correct it. For the single dispute requested above, compare only the
local link that would change attribution. Keep the original dispute fields and
also return explanation_graph with terminal_span (an original excerpt ID) and
edges (up to six objects with from_span, to_span, and relation). Relations are
introduces, adopts, relays, corrects, independent, unrelated. Use exact handles
from the original events. Omit edges whose evidence is unavailable. No invented
failure or claim of causality from the reference answer alone."""
AFTER = """
Review the local graph together with the independent observation and the actual
reads. To move responsibility, identify the actor's own consequential action
or required check and what later event actually used it. A repeated bad value,
an observed local tool error that recovered, or an earlier discussion alone
does not displace a grounded incumbent. For independent adoption, identify what
the recipient committed to beyond faithful transmission. Add graph_review with
role (introduces, adopts, independent, relays, corrects, unrelated or unresolved),
action_span and effect_span (exact supplied source handles), and why (short).
Treat the draft graph as hypotheses. If graph evidence changes a link, keep the
original decision and dispute response contracts. Inconclusive graph evidence
does not override a valid original evidence assessment."""
RELATIONS = {"introduces", "adopts", "relays", "corrects", "independent", "unrelated"}
EXCLUDES = {"relays", "corrects", "unrelated"}


def source_steps(payload):
    items = {}
    for event in payload.get("original_events", []):
        if type(event.get("step")) is not int:
            continue
        for snippet in event.get("excerpts", []):
            if isinstance(snippet.get("id"), str):
                items[snippet["id"]] = event["step"]
    for receipt in payload.get("actual_reads", []):
        handle, step = receipt.get("handle"), receipt.get("step")
        if receipt.get("status") == "read" and isinstance(handle, str) and type(step) is int:
            items[handle] = step
    return items


def bind_graph(value, sources):
    if not isinstance(value, dict):
        return {}
    terminal, edges = value.get("terminal_span"), value.get("edges")
    if not isinstance(terminal, str) or terminal not in sources or not isinstance(edges, list):
        return {}
    bound = []
    seen = set()
    for edge in edges[:6]:
        if not isinstance(edge, dict):
            continue
        a, b, relation = edge.get("from_span"), edge.get("to_span"), edge.get("relation")
        if not all(isinstance(x, str) for x in (a, b, relation)) or relation not in RELATIONS:
            continue
        if a not in sources or b not in sources or not sources[a] < sources[b] <= sources[terminal]:
            continue
        key = (sources[a], sources[b])
        if key in seen:
            continue
        seen.add(key)
        bound.append({"from_span": a, "to_span": b, "relation": relation, "from_step": key[0], "to_step": key[1]})
    return {"terminal_span": terminal, "terminal_step": sources[terminal], "edges": bound}


def bind_review(value, sources, alternative):
    if not isinstance(value, dict) or type(alternative) is not int:
        return {}
    role, action, effect, why = (value.get(key) for key in ("role", "action_span", "effect_span", "why"))
    if not all(isinstance(x, str) for x in (role, action, effect, why)):
        return {}
    if role not in RELATIONS or not why.strip() or sources.get(action) != alternative or sources.get(effect, -1) <= alternative:
        return {}
    return {"role": role, "action_span": action, "effect_span": effect, "action_step": alternative,
            "effect_step": sources[effect], "why": why[:500]}


class GraphGate:
    """Add graph facts to the existing first and last slots."""

    def __init__(self, inner):
        self.inner = inner
        self.fragment = {}
        self.review = {}
        self.alternative = None
        self.veto = False

    def generate(self, folder, request, output=4096):
        stage = folder.name
        if stage not in {"before", "after"}:
            return self.inner.generate(folder, request, output=output)
        changed = deepcopy(request)
        payload = json.loads(changed["messages"][1]["content"])
        sources = source_steps(payload)
        if stage == "before":
            changed["messages"][0]["content"] += BEFORE
        else:
            if self.fragment:
                payload["draft_failure_graph"] = self.fragment
            changed["messages"][0]["content"] += AFTER
            changed["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
        reject_gold(payload)
        save(folder / "GRAPH_REQUEST.json", changed)
        raw = self.inner.generate(folder, changed, output=output)
        save(folder / "GRAPH_RESULT.json", raw)
        if not isinstance(raw, dict):
            return raw
        response = dict(raw)
        if stage == "before":
            self.fragment = bind_graph(response.pop("explanation_graph", None), sources)
            self.alternative = response.get("alternative_step")
        else:
            self.review = bind_review(response.pop("graph_review", None), sources, self.alternative)
            if self.review.get("role") in EXCLUDES and response.get("verdict") in {"alternative", "revised"}:
                response["verdict"] = "inconclusive"
                self.veto = True
        return response

    def receipt(self):
        return {"draft": self.fragment, "review": self.review, "excluded_alternative": self.veto}
