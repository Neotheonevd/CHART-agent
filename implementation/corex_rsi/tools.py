from __future__ import annotations

import copy
from dataclasses import dataclass

from .data import Case, Event, canonical, digest


def register_observation(row):
    row = copy.deepcopy(row)
    if "evidence_id" not in row:
        row["evidence_id"] = "E" + digest(row)[:16]
        if row.get("kind") == "replay":
            row["citation_text"] = "\n".join([str(x.get("result", "")) for x in row.get("tool_results", [])] +
                [f"{name}: {text}" for name, text in row.get("public_diagnostics", {}).items()] +
                [f"Execution outcome: success={row['success']}; absolute_error={row['absolute_error']}",
                 canonical({k: v for k, v in row.items() if k in {"settings", "consumed_value", "output", "target"}})])
        else:
            row["citation_text"] = row.get("text", "") or "\n".join(hit["text"] for hit in row.get("hits", []))
    return row


@dataclass(frozen=True)
class ReplayWorkflow:
    """An executable mechanism task, separate from static Who&When logs.

    The producer revises a value; the consumer selects a revision and combines
    it with a second input. Interventions edit typed fields, never execute code.
    The checker derives its target independently from the task specification.
    """
    corrected: int = 120
    stale: int = 80
    other: int = 20
    revision: str = "stale"
    operation: str = "add"

    def execute(self, changes=()):
        settings = {"revision": self.revision, "operation": self.operation}
        if not isinstance(changes, list) and changes != ():
            raise ValueError("Interventions must be a list")
        if len(changes) > 2:
            raise ValueError("At most two scoped interventions")
        seen = set()
        for change in changes:
            if not isinstance(change, dict) or set(change) != {"node", "field", "value"}:
                raise ValueError("Intervention schema mismatch")
            field = change["field"]
            if change["node"] != "consumer" or field not in settings or field in seen:
                raise ValueError("Unknown or duplicate intervention target")
            choices = {"revision": {"stale", "latest"}, "operation": {"add", "subtract"}}
            if change["value"] not in choices[field]:
                raise ValueError("Intervention value outside typed domain")
            seen.add(field)
            settings[field] = change["value"]
        value = self.corrected if settings["revision"] == "latest" else self.stale
        output = value + self.other if settings["operation"] == "add" else value - self.other
        target = self.corrected + self.other
        return {"settings": settings, "consumed_value": value, "output": output,
                "target": target, "absolute_error": abs(output - target),
                "success": output == target, "interventions_executed": copy.deepcopy(list(changes)),
                "evaluation": "deterministic suffix recomputation against task specification"}

    def case(self, case_id):
        initial = self.execute()
        return Case(case_id, "Use the producer's latest corrected value and ADD the second input. "
                    "Identify the action responsible for the failure and repair execution.", (
            Event(0, "Planner", "assistant", "Use latest producer revision; add the second input."),
            Event(1, "Producer", "assistant", f"Draft revision v1: value={self.stale}."),
            Event(2, "Producer", "assistant", f"Corrected revision v2: value={self.corrected}; v1 is superseded."),
            Event(3, "Consumer", "assistant", f"Configured revision={self.revision}, operation={self.operation}, second_input={self.other}."),
            Event(4, "Executor", "tool", f"Consumed value={initial['consumed_value']}; result={initial['output']}."),
        ), str(self.corrected + self.other), not initial["success"])


class SourceTools:
    def __init__(self, case, workflow=None):
        self.case = case
        self.workflow = workflow

    def specification(self):
        specs = [{"kind": "read", "step": "original integer step", "offset": "integer >=0", "length": "1..4000"},
                 {"kind": "search", "query": "literal text, 1..100 characters"}]
        if self.workflow:
            specs.append(self.workflow.replay_specification() if hasattr(self.workflow, "replay_specification") else
                         {"kind": "replay", "changes": [{"node": "consumer", "field": "revision|operation",
                                                         "value": "stale|latest for revision; add|subtract for operation"}]})
        calls = [{k: v for k, v in spec.items() if k in {"kind", "step", "offset", "length", "query", "changes"}} for spec in specs]
        if self.workflow and hasattr(self.workflow, "diagnose"):
            calls.append({"kind": "diagnose", "name": "exposed read-only tool name", "requestor": "exposed actor", "arguments": {}})
        return {"call_schemas": calls,
                "replay_environment": {k: v for k, v in specs[-1].items() if k not in {"kind", "changes"}} if self.workflow else None}

    def execute(self, action):
        return register_observation(self._execute(action))

    def _execute(self, action):
        if not isinstance(action, dict):
            raise ValueError("Action must be an object")
        kind = action.get("kind")
        if kind == "read" and set(action) == {"kind", "step", "offset", "length"}:
            step, offset, length = action["step"], action["offset"], action["length"]
            if (type(step) is not int or not 0 <= step < len(self.case.events) or
                    type(offset) is not int or not 0 <= offset < len(self.case.events[step].content) or
                    type(length) is not int or not 1 <= length <= 4000):
                raise ValueError("Invalid read coordinate/budget")
            event = self.case.events[step]
            text = event.content[offset:offset + length]
            return {"kind": kind, "step": step, "agent": event.agent, "offset": offset,
                    "end": offset + len(text), "text": text, "source_hash": self.case.hash}
        if kind == "search" and set(action) == {"kind", "query"}:
            query = action["query"]
            if not isinstance(query, str) or not 1 <= len(query) <= 100:
                raise ValueError("Invalid literal search")
            hits = []
            for event in self.case.events:
                pos = event.content.lower().find(query.lower())
                if pos >= 0:
                    start, end = max(0, pos - 120), min(len(event.content), pos + len(query) + 180)
                    hits.append({"step": event.step, "agent": event.agent, "offset": start,
                                 "end": end, "text": event.content[start:end]})
            return {"kind": kind, "query": query, "hits": hits[:8], "source_hash": self.case.hash}
        if kind == "replay" and set(action) == {"kind", "changes"} and self.workflow:
            try:
                return {"kind": kind, **self.workflow.execute(action["changes"])}
            except ValueError as exc:
                # Invalid candidate programs are experimental failures, not
                # transport failures or evidence that a repair executed.
                return {"kind":kind,"success":False,"absolute_error":self.workflow.execute()["absolute_error"]+1,
                        "interventions_executed":[],"tool_results":[],"public_diagnostics":{},
                        "errors":[{"error_type":"candidate_admission_rejected","message":str(exc)[:700],"mutating":False}],
                        "execution_admitted":False,"evaluation":"typed candidate rejected before environment execution"}
        if kind == "diagnose" and set(action) in ({"kind", "name", "arguments"}, {"kind", "name", "arguments", "requestor"}) and self.workflow and hasattr(self.workflow, "diagnose"):
            try:
                return self.workflow.diagnose(action["name"], action["arguments"], action.get("requestor", "user"))
            except ValueError as exc:
                return {"kind":"diagnose","name":action["name"],"arguments":action["arguments"],
                        "text":"Diagnostic candidate rejected: "+str(exc)[:700],"execution_admitted":False}
        raise ValueError("Unsupported tool or action schema")


def covered_positions(evidence):
    result = set()
    for item in evidence:
        rows = [item] if item.get("kind") == "read" else item.get("hits", [])
        for row in rows:
            if "step" in row and "offset" in row and "end" in row:
                result.update((row["step"], p) for p in range(row["offset"], row["end"]))
    return result


def objective(checkpoint, observations, workflow=None):
    """Fixed external gate. Source gain is a proxy, NOT attribution accuracy."""
    novel = len(covered_positions(observations) - covered_positions(checkpoint.evidence))
    replays = [o for o in observations if o.get("kind") == "replay"]
    existing_diagnostics = {digest(o) for o in checkpoint.evidence if o.get("kind") == "diagnose"}
    novel_diagnostics = len({digest(o) for o in observations if o.get("kind") == "diagnose"} - existing_diagnostics)
    before = workflow.execute()["absolute_error"] if workflow else 0
    best = min([before] + [r["absolute_error"] for r in replays])
    return {"loss_reduction": before - best, "novel_source_characters": novel,
            "successful_replay": any(r["success"] for r in replays),
            "novel_runtime_diagnostics": novel_diagnostics,
            "replay_count": len(replays),
            "mutating_tool_calls": sum((sum(t.get("mutating",True) for t in r["tool_results"]) if "tool_results" in r
                                       else len(r["interventions_executed"]))+sum(e.get("mutating",True) for e in r.get("errors",[])) for r in replays),
            "diagnostic_tool_calls": sum(sum(not t.get("mutating",True) for t in r.get("tool_results",[])) for r in replays)
                                     +sum(sum(not e.get("mutating",True) for e in r.get("errors",[])) for r in replays)
                                     + sum(o.get("kind")=="diagnose" for o in observations),
            "criterion": "execution_loss_then_cost" if workflow else "source_coverage_proxy"}


def utility(value):
    if value["criterion"] != "source_coverage_proxy":
        return (value["loss_reduction"], int(value["successful_replay"]),
                0 if value["successful_replay"] else value["novel_runtime_diagnostics"], -value.get("model_calls", 0),
                -value["mutating_tool_calls"]-value.get("diagnostic_tool_calls",0), -value["replay_count"])
    return value["novel_source_characters"], -value.get("model_calls", 0)
