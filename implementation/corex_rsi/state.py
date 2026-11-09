from __future__ import annotations

import copy
from dataclasses import dataclass, field

from .data import Case, digest


INITIAL_RULES = {
    "D": {
        "D.evidence": "Read original context and test actual downstream use; preserve source coordinates.",
        "D.attribution": "Compare 2-4 plausible responsibility arguments when alternatives exist. Name each separating premise, actual downstream use and responsibility boundary. Trace whether an earlier mistake was adopted, corrected or bypassed: earlier is not automatically responsible, and a later wrong report need not be the decisive introduction. Distinguish observation from an agent's claim; missing evidence is unknown, not falsity. Select the evidence-supported causal responsibility argument.",
    },
    "R": {
        "R.scope": "Repair the diagnosed evidence or execution gap with a scoped intervention.",
        "R.validation": "Check that the intervention executed, its local effect occurred, and the task outcome changed independently.",
    },
    "U": {
        "U.target": "Distinguish an explanation gap, missing evidence and a defective operational rule before proposing a revision.",
        "U.propose": "Propose a minimal D/R/U rule revision tied to a disputed premise and a checkable operational prediction.",
        "U.admit": "Compare the candidate to unchanged policies from the same checkpoint; use observed evidence, not a self-awarded correctness score.",
    },
}


@dataclass
class Workspace:
    case: Case
    premises: dict = field(default_factory=dict)
    explanations: dict = field(default_factory=dict)
    relations: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    rules: dict = field(default_factory=lambda: {
        layer: {key: {"instruction": text, "trigger": "when relevant", "premises": [],
                      "version": 0, "origin": "initial"} for key, text in rows.items()}
        for layer, rows in INITIAL_RULES.items()})
    generation: int = 0
    decision: dict | None = None
    events: list = field(default_factory=list)
    improvement_memory: list = field(default_factory=list)

    def clone(self):
        return copy.deepcopy(self)

    def view(self):
        return {"case": self.case.public_context(), "premises": copy.deepcopy(self.premises),
                "explanations": list(copy.deepcopy(self.explanations).values()),
                "relations": copy.deepcopy(self.relations), "evidence": [
                    {k: copy.deepcopy(v) for k, v in e.items() if
                     (k != "citation_text" if e.get("kind") != "replay" else
                      k in {"kind", "evidence_id", "citation_text", "success", "absolute_error", "interventions_executed", "errors", "evaluation"})}
                    for e in self.evidence],
                "rules": {layer: {rid: copy.deepcopy(rule) for rid, rule in rows.items()
                                  if not rule.get("needs_review", False)} for layer, rows in self.rules.items()},
                "suspended_rules": [rid for rows in self.rules.values() for rid, rule in rows.items()
                                    if rule.get("needs_review", False)], "generation": self.generation,
                "improvement_memory": copy.deepcopy(self.improvement_memory[-8:])}

    @property
    def hash(self):
        return digest(self.view())

    def _citations(self, citations):
        if not isinstance(citations, list) or not citations or len(citations) > 8:
            raise ValueError("Need bounded source citations")
        def verified(c):
            if self.case.verify(c):
                return True
            if not isinstance(c, dict) or set(c) != {"evidence_id", "quote"} or not isinstance(c["quote"], str) or not 0 < len(c["quote"]) <= 1200:
                return False
            return any(e.get("evidence_id") == c["evidence_id"] and c["quote"] in e.get("citation_text", "") for e in self.evidence)
        for index,citation in enumerate(citations):
            if not verified(citation):
                if isinstance(citation,dict) and "evidence_id" in citation:
                    source=next((e.get("citation_text",e.get("text","")) for e in self.evidence if e.get("evidence_id")==citation["evidence_id"]),"unknown evidence ID")
                elif isinstance(citation,dict) and type(citation.get("step")) is int and 0<=citation["step"]<len(self.case.events):
                    source=self.case.events[citation["step"]].content
                else:
                    source="Use an existing original step or evidence ID and its exact displayed text."
                raise ValueError("Unverified source citation "+str(index)+"; actual source excerpt: "+source[:700])

    def ingest_judgement(self, value):
        """Validate a complete batch before changing any live state."""
        required = {"premises", "explanations", "decision", "gap"}
        if not isinstance(value, dict) or set(value) != required:
            raise ValueError("Judger schema mismatch")
        if not isinstance(value["premises"], list) or not isinstance(value["explanations"], list):
            raise ValueError("Judgement collections must be lists")
        if len(value["premises"]) > 12 or len(value["explanations"]) > 6:
            raise ValueError("Unbounded judgement")
        for rows in (value["premises"], value["explanations"]):
            if any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in rows):
                raise ValueError("Invalid record ID")
            if len({row["id"] for row in rows}) != len(rows):
                raise ValueError("Duplicate record ID")
        staged = self.clone()
        changed = []
        for row in value["premises"]:
            if set(row) != {"id", "statement", "status", "citations"}:
                raise ValueError("Premise schema mismatch")
            if not row["id"] or not row["statement"] or row["status"] not in {"supported", "contradicted", "unknown"}:
                raise ValueError("Invalid premise")
            if row["status"] != "unknown":
                self._citations(row["citations"])
            elif row["citations"]:
                self._citations(row["citations"])
            previous = staged.premises.get(row["id"])
            version = previous["version"] if previous else 0
            differs = previous and any(previous[k] != row[k] for k in ("statement", "status", "citations"))
            if differs:
                version += 1
                changed.append(row["id"])
            staged.premises[row["id"]] = {**copy.deepcopy(row), "version": version}
        for h in staged.explanations.values():
            if set(h["premises"]) & set(changed):
                h["needs_review"] = True
        for layer in staged.rules.values():
            for rule in layer.values():
                if set(rule["premises"]) & set(changed):
                    rule["needs_review"] = True
        for row in value["explanations"]:
            if set(row) != {"id", "agent", "step", "error", "impact", "boundary", "premises", "citations", "status"}:
                raise ValueError("Explanation schema mismatch")
            step = row["step"]
            if type(step) is not int or not 0 <= step < len(self.case.events) or row["agent"] != self.case.events[step].agent:
                raise ValueError("Explanation coordinate mismatch")
            self._citations(row["citations"])
            if not any(c.get("step") == step for c in row["citations"]):
                raise ValueError("Candidate action needs a citation at its original step")
            if not row["error"] or not row["impact"] or not row["boundary"]:
                raise ValueError("Missing failure mechanism")
            if row["status"] not in {"supported", "challenged", "unresolved", "rejected"}:
                raise ValueError("Unknown explanation status")
            if not isinstance(row["premises"], list) or not row["premises"] or not set(row["premises"]) <= set(staged.premises):
                raise ValueError("Explanation has dangling premise dependencies")
            status = row["status"]
            if status == "supported" and any(staged.premises[p]["status"] != "supported" for p in row["premises"]):
                status = "unresolved"
            staged.explanations[row["id"]] = {**copy.deepcopy(row), "status": status, "needs_review": False,
                "premise_versions": {p: staged.premises[p]["version"] for p in row["premises"]}}
        decision = value["decision"]
        if decision is not None:
            if set(decision) - {"hypothesis_id", "agent", "step", "reason", "error_mode"} or not {"hypothesis_id", "agent", "step", "reason"} <= set(decision):
                raise ValueError("Decision schema mismatch")
            if decision.get("error_mode") is not None and decision["error_mode"] not in (self.case.error_taxonomy or {}):
                raise ValueError("Error mode is outside the public taxonomy")
            h = staged.explanations.get(decision["hypothesis_id"])
            if (not h or h["needs_review"] or h["status"] != "supported" or
                    (decision["agent"], decision["step"]) != (h["agent"], h["step"]) or not decision["reason"]):
                raise ValueError("Unsupported final decision")
        if not isinstance(value["gap"], dict) or set(value["gap"]) != {"kind", "premise_ids", "rule_ids", "reason"}:
            raise ValueError("Gap schema mismatch")
        if value["gap"]["kind"] not in {"none", "evidence", "explanation", "procedure"}:
            raise ValueError("Invalid gap kind")
        if not set(value["gap"]["premise_ids"]) <= set(staged.premises):
            raise ValueError("Gap has unknown premises")
        if not set(value["gap"]["rule_ids"]) <= {rid for rows in staged.rules.values() for rid in rows}:
            raise ValueError("Gap has unknown rules")
        retained = False
        if decision is None and self.decision is not None:
            incumbent = self.explanations[self.decision["hypothesis_id"]]
            # Additional search may abstain without invalidating an already
            # supported answer. Only unchanged, still-supported dependencies
            # qualify; a contradicted/revised premise can retract the answer.
            still_valid = all(p in staged.premises and staged.premises[p]["status"] == "supported" and
                staged.premises[p]["version"] == version for p, version in incumbent["premise_versions"].items())
            if still_valid:
                decision = copy.deepcopy(self.decision)
                staged.explanations[incumbent["id"]] = copy.deepcopy(incumbent)
                retained = True
        staged.decision = copy.deepcopy(decision)
        self.premises, self.explanations, self.rules = staged.premises, staged.explanations, staged.rules
        self.decision = staged.decision
        self.events.append({"type": "judgement", "changed_premises": changed,
                            "gap": copy.deepcopy(value["gap"]), "decision": decision,
                            "incumbent_retained": retained})
        return value["gap"]

    def validate_patch(self, patch, allow_u=True):
        if not isinstance(patch, dict) or set(patch) != {"layer", "rule_id", "instruction", "trigger", "premises"}:
            raise ValueError("Rule patch schema mismatch")
        layer, rid = patch["layer"], patch["rule_id"]
        if layer not in ({"D", "R", "U"} if allow_u else {"D", "R"}) or not isinstance(rid, str) or not rid.startswith(layer + "."):
            raise ValueError("Patch target is outside editable policy scope")
        if (not isinstance(patch["instruction"], str) or not 8 <= len(patch["instruction"]) <= 4000 or
                not isinstance(patch["trigger"], str) or not patch["trigger"]):
            raise ValueError("Invalid operational rule")
        if not isinstance(patch["premises"], list) or not set(patch["premises"]) <= set(self.premises):
            raise ValueError("Patch has dangling dependencies")
        if len(self.rules[layer]) >= 12 and rid not in self.rules[layer]:
            raise ValueError("Rule budget exhausted")

    def apply_patch(self, patch, allow_u=True):
        self.validate_patch(patch, allow_u)
        layer, rid = patch["layer"], patch["rule_id"]
        old = self.rules[layer].get(rid)
        if old and all(old[k] == patch[k] for k in ("instruction", "trigger", "premises")):
            raise ValueError("No-op rule patch")
        self.rules[layer][rid] = {k: copy.deepcopy(patch[k]) for k in ("instruction", "trigger", "premises")}
        self.rules[layer][rid].update(version=old["version"] + 1 if old else 1, origin="model", needs_review=False)
        self.generation += 1
        # A program revision does not erase a source-supported explanation.
        # Explicit premise changes in ingest_judgement handle invalidation.
        self.events.append({"type": "rule_adopted", "layer": layer, "rule_id": rid,
                            "generation": self.generation, "rule": copy.deepcopy(self.rules[layer][rid])})
