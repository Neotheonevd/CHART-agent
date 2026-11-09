from __future__ import annotations

import copy
import json
from pathlib import Path

from .data import canonical, digest
from .prompts import CONTRACTS, request
from .state import Workspace
from .tools import SourceTools, covered_positions, objective, register_observation, utility


class SessionBudget(RuntimeError):
    pass


class Session:
    """Within-case D/R/U adaptation with isolated, externally checked probes.

    Probe calls and rejected proposals consume the same session budget. U probes
    generate downstream edits, not just next-tool orders. Admission uses a fixed
    operational objective; attribution gold is inaccessible to this class.
    """
    def __init__(self, case, provider, output, *, arm="rsi", workflow=None,
                 max_calls=18, max_rounds=3, warm_start=None, warm_calls=0,
                 diagnostic_validation="blind_review", meta_on_stagnation=True, probe_horizon=2):
        if arm not in {"rsi", "fixed_u"} or max_calls <= 0 or max_rounds <= 0:
            raise ValueError("Invalid session configuration")
        self.workspace = Workspace(case)
        self.provider = provider
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.tools = SourceTools(case, workflow)
        self.workflow, self.arm = workflow, arm
        if diagnostic_validation not in {"blind_review", "coverage"}:
            raise ValueError("Unknown diagnostic validation mode")
        self.diagnostic_validation = diagnostic_validation
        self.meta_on_stagnation = meta_on_stagnation
        if type(probe_horizon) is not int or not 1<=probe_horizon<=4:
            raise ValueError("Probe horizon must be between one and four")
        self.probe_horizon=probe_horizon
        self.max_calls, self.max_rounds = max_calls, max_rounds
        self.calls = 0
        self.warm_calls = warm_calls
        self.prepared_start = warm_start is not None
        self.log = []
        self.status = "initialized"
        self.round = 0
        self.accepted_repair = None
        self.best_repair = None
        self.pending_u = None
        self.reuse_validated_diagnosis = False
        # A bounded preview is identical in both arms. Full history stays behind
        # tools; inspecting a source actually acquires previously unseen text.
        for event in case.events:
            if event.content:
                self.workspace.evidence.append(self.tools.execute(
                    {"kind": "read", "step": event.step, "offset": 0, "length": min(240, len(event.content))}))
        if workflow:
            self.workspace.evidence.append(register_observation({"kind": "replay", **workflow.execute()}))
        if warm_start is not None:
            if warm_start.case.hash != case.hash or not 0 <= warm_calls <= max_calls:
                raise ValueError("Invalid shared diagnostic checkpoint")
            self.workspace = warm_start.clone()
            self.calls = warm_calls
            self.log.append({"type": "shared_diagnostic_checkpoint", "hash": self.workspace.hash,
                             "logical_calls_charged": warm_calls})
        self.merge_evidence(list(self.workspace.evidence))
        self.save()

    def save(self):
        value = {"case_id": self.workspace.case.case_id, "source_hash": self.workspace.case.hash,
                 "arm": self.arm, "status": self.status, "calls": self.calls,
                 "round": self.round, "max_calls": self.max_calls, "max_rounds": self.max_rounds,
                 "shared_logical_calls": self.warm_calls,
                 "diagnostic_validation": self.diagnostic_validation,
                 "probe_horizon":self.probe_horizon,
                 "workspace": self.workspace.view(), "decision": self.workspace.decision,
                 "state_events": self.workspace.events, "log": self.log,
                 "accepted_repair": self.accepted_repair,
                 "best_observed_repair": self.best_repair,
                 "initial_u_hash": digest(Workspace(self.workspace.case).rules["U"]),
                 "scope": getattr(self.workflow, "evaluation_scope", "controlled_executable_workflow") if self.workflow else "static_trace_attribution",
                 "admission_limit": "Blind model review is a fallible attribution proxy; coverage alone is not semantic correctness; replay checks only the specified controlled task."}
        target = self.output / "session.json"
        pending = target.with_suffix(".pending")
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(target)

    def ask(self, role, workspace=None, extra=None, *, live=False):
        if self.calls >= self.max_calls:
            raise SessionBudget("Session call limit reached")
        ws = workspace or self.workspace
        req = request(role, ws, self.tools, extra)
        req["request_hash"] = digest(req)
        entry = {"type": "model", "role": role, "live": live, "round": self.round,
                 "checkpoint": ws.hash, "active_u_hash": digest(ws.view()["rules"]["U"]),
                 "request": req, "status": "dispatching"}
        self.log.append(entry)
        self.calls += 1
        self.save()
        try:
            value = self.provider.generate(req)
            entry.update(status="complete", response=value)
            # A harmless JSON-mode annotation is not an operational field.
            # Preserve the raw response and record this exact normalization.
            allowed = set(CONTRACTS[role][1])
            if set(value) - allowed:
                entry["ignored_nonoperational_keys"] = sorted(set(value) - allowed)
                value = {k: v for k, v in value.items() if k in allowed}
                entry["normalized_response"] = copy.deepcopy(value)
            if role in {"improver", "meta_reflector"} and live and self.pending_u:
                entry["recursive_parent"] = copy.deepcopy(self.pending_u)
                entry["new_u_actually_invoked"] = entry["active_u_hash"] == self.pending_u["u_hash"]
            return value
        except Exception as exc:
            entry.update(status="error", error_type=type(exc).__name__)
            raise
        finally:
            self.save()

    def validated_ask(self, role, validator, workspace=None, extra=None, *, live=False):
        """At most ONE explicit schema-correction call, charged to both budgets.

        This never retries a failed/unknown transport request. Invalid proposals
        are durable and are not adopted. Validators that mutate state are atomic.
        """
        context = copy.deepcopy(extra or {})
        for attempt in range(2):
            value = self.ask(role, workspace, context, live=live)
            request_entry = self.log[-1]
            try:
                validated = validator(value)
                request_entry["validation_status"]="passed"
                return value, validated
            except ValueError as exc:
                request_entry["validation_status"]="rejected"
                self.log.append({"type": "validation_rejection", "role": role, "attempt": attempt,
                                 "reason": str(exc), "rejected_response": copy.deepcopy(value)})
                self.save()
                if attempt:
                    raise
                context["schema_correction"] = {"invalid_response": value, "validation_error": str(exc),
                    "instruction": "Correct the invalid JSON proposal. Copy quotes exactly from visible source; omit unsupported relations/explanations. Do not add wrapper/type fields."}

    def actions(self, value, cap=3):
        if not isinstance(value, dict) or "actions" not in value or set(value) - {"actions", "focus"}:
            raise ValueError("Action response schema mismatch")
        if not isinstance(value["actions"], list) or len(value["actions"]) > cap or not isinstance(value.get("focus", ""), str):
            raise ValueError("Invalid bounded action plan")
        schemas = {"read": {"kind", "step", "offset", "length"}, "search": {"kind", "query"},
                   "replay": {"kind", "changes"}, "diagnose": {"kind", "name", "arguments", "requestor"}}
        effective = []
        for action in value["actions"]:
            if not isinstance(action, dict) or action.get("kind") not in schemas:
                raise ValueError("Unsupported action kind")
            effective.append({k: v for k, v in action.items() if k in schemas[action["kind"]]})
        # Validate/execute the entire proposal before exposing any observation.
        observations = [self.tools.execute(a) for a in effective]
        self.log.append({"type": "tool_execution", "round": self.round,
                         "actions": copy.deepcopy(effective), "raw_actions": copy.deepcopy(value["actions"]),
                         "observations": copy.deepcopy(observations)})
        self.save()
        return observations

    def merge_evidence(self, observations):
        seen = {digest(o) for o in self.workspace.evidence}
        for observation in observations:
            observation = register_observation(observation)
            key = digest(observation)
            if key not in seen:
                self.workspace.evidence.append(copy.deepcopy(observation))
                seen.add(key)
            if observation.get("kind") == "replay" and observation["success"]:
                if self.best_repair is None or len(observation["interventions_executed"]) < len(self.best_repair["interventions_executed"]):
                    self.best_repair = copy.deepcopy(observation)

    def relations(self, value):
        if set(value) != {"relations", "actions", "focus"} or not isinstance(value["relations"], list) or len(value["relations"]) > 6:
            raise ValueError("Relation response schema mismatch")
        rows = []
        for row in value["relations"]:
            if set(row) != {"from_step", "to_step", "kind", "claim", "citations"} or row["kind"] not in {"uses", "corrects", "delegates"}:
                raise ValueError("Invalid relation")
            a, b = row["from_step"], row["to_step"]
            if any(type(s) is not int or not 0 <= s < len(self.workspace.case.events) for s in (a, b)) or a == b:
                raise ValueError("Relation coordinate mismatch")
            try:
                self.workspace._citations(row["citations"])
            except ValueError as exc:
                self.log.append({"type": "relation_rejection", "relation": copy.deepcopy(row), "reason": str(exc)})
                continue
            if not {a, b} <= {c.get("step") for c in row["citations"]} or not row["claim"]:
                raise ValueError("Both relation endpoints need original evidence")
            rows.append(copy.deepcopy(row))
        observations = self.actions({"actions": value["actions"], "focus": value["focus"]}, cap=2)
        return rows, observations

    def proposal(self, value, ws, allow_u):
        if not isinstance(value, dict) or set(value) != {"patch", "reason", "predicted_effect"}:
            raise ValueError("Improvement response schema mismatch")
        if not isinstance(value["reason"], str) or not isinstance(value["predicted_effect"], str):
            raise ValueError("Improvement rationale must be text")
        if value["patch"] is not None:
            ws.validate_patch(value["patch"], allow_u)
            if self.workflow is None and value["patch"]["layer"] == "R":
                raise ValueError("Static traces have no execution repair: revise D for attribution/diagnostic repair, or U for its improvement process")
            trial = ws.clone()
            trial.apply_patch(value["patch"], allow_u)  # rejects no-op before a paid probe
        return value

    def branch(self, checkpoint, patch, *, meta=False):
        start_calls = self.calls
        branch = checkpoint.clone()
        if patch is not None:
            branch.apply_patch(patch)
        descendant = None
        if meta:
            descendant, _ = self.validated_ask("descendant", lambda v: self.proposal(v, branch, False), branch,
                {"editable_layers": ["D", "R"] if self.workflow else ["D"], "probe": "generate a later revision under this U"})
            if descendant["patch"] is not None:
                branch.apply_patch(descendant["patch"], allow_u=False)
        observations, plans, executed = [], [], []
        for step in range(self.probe_horizon):
            plan, fresh = self.validated_ask("executor", self.actions, branch,
                {"frozen_branch": True, "no_further_policy_updates": True, "descendant_proposal": descendant,
                 "probe_step": step + 1, "probe_horizon": self.probe_horizon,
                 "instruction": "Use observations from earlier probe steps to refine the actual repair; rules stay frozen."})
            executed.extend(copy.deepcopy(self.log[-1]["actions"]))
            plans.append(plan)
            observations.extend(fresh)
            seen = {digest(o) for o in branch.evidence}
            branch.evidence.extend(copy.deepcopy(o) for o in fresh if digest(o) not in seen)
            if not fresh or any(o.get("kind") == "replay" and o["success"] for o in fresh):
                break
        score = objective(checkpoint, observations, self.workflow)
        judgement = None
        if self.workflow is None and self.diagnostic_validation == "blind_review":
            judgement, _ = self.validated_ask("judger", branch.ingest_judgement, branch,
                {"frozen_branch": True, "instruction": "Reassess the attribution under these rules and the actual acquired evidence."})
        score["model_calls"] = self.calls - start_calls
        return {"descendant": descendant, "plan": plan, "plans": plans, "observations": observations,
                "executed_actions": executed,
                "objective": score, "checkpoint_after": branch.hash, "judgement": judgement,
                "diagnosis": {"decision": copy.deepcopy(branch.decision), "premises": copy.deepcopy(branch.premises),
                              "explanations": list(copy.deepcopy(branch.explanations).values())}}

    def review_pair(self, checkpoint, branches):
        neutral = checkpoint.clone()
        neutral.premises, neutral.explanations, neutral.relations = {}, {}, []
        neutral.rules = {"D": {}, "R": {}, "U": {}}
        neutral.improvement_memory, neutral.events, neutral.generation = [], [], 0
        seen = {digest(o) for o in neutral.evidence}
        for branch in branches.values():
            for observation in branch["observations"]:
                if digest(observation) not in seen:
                    neutral.evidence.append(copy.deepcopy(observation))
                    seen.add(digest(observation))
        labels = ["new", "old"] if int(digest({"checkpoint": checkpoint.hash, "round": self.round})[:2], 16) % 2 else ["old", "new"]
        mapping = dict(zip(("A", "B"), labels))
        def validate(value):
            if set(value) != {"preferred", "reason", "citations", "concerns"} or value["preferred"] not in {"A", "B", "tie"}:
                raise ValueError("Blind review schema mismatch")
            if not isinstance(value["reason"], str) or not isinstance(value["concerns"], dict) or set(value["concerns"]) != {"A", "B"}:
                raise ValueError("Invalid blind review rationale")
            if value["preferred"] != "tie":
                neutral._citations(value["citations"])
            elif value["citations"]:
                neutral._citations(value["citations"])
            return value
        review, _ = self.validated_ask("pair_reviewer", validate, neutral,
            {"candidates": {label: branches[name]["diagnosis"] for label, name in mapping.items()},
             "instruction": "Judge source-grounded causal attribution only. No candidate program identities are supplied."})
        preferred = mapping.get(review["preferred"])
        unsupported = preferred is not None and branches[preferred]["diagnosis"]["decision"] is None
        return {"blind_label_mapping": mapping, "review": review,
                "preferred_branch": None if unsupported else preferred,
                "unsupported_preference_ignored": unsupported,
                "limitation": "Fallible label-free model reviewer; attribution gold is only used after the study terminates."}

    def evaluate_patch(self, proposal):
        patch = proposal["patch"]
        meta = patch["layer"] == "U"
        diagnostic_review = self.workflow is None and self.diagnostic_validation == "blind_review"
        needed = (2*(self.probe_horizon+int(meta)+1)+1) if diagnostic_review else 2*(self.probe_horizon+int(meta))
        if meta:
            # Reserve a real subsequent U invocation and a D/R validation pair.
            # A U edit that can only be installed after the budget ends cannot
            # serve a recursive improvement process in this diagnosis.
            needed += 1 + (2*(self.probe_horizon+1)+1 if diagnostic_review else 2*self.probe_horizon)
        if self.max_calls - self.calls < needed:
            raise SessionBudget("Insufficient budget for complete matched branch test")
        checkpoint = self.workspace.clone()
        before = checkpoint.hash
        # Alternate order independently of model outcomes. Both branches start
        # from the identical frozen checkpoint and cannot see each other's output.
        order = ["old", "new"] if self.round % 2 else ["new", "old"]
        branches = {}
        errors = {}
        for label in order:
            try:
                branches[label] = self.branch(checkpoint, patch if label == "new" else None, meta=meta)
            except ValueError as exc:
                errors[label] = type(exc).__name__
        if self.workspace.hash != before:
            raise AssertionError("Counterfactual branch mutated live state")
        changed_descendant = bool(not meta or (not errors and
            branches["new"]["descendant"]["patch"] is not None and
            branches["new"]["descendant"]["patch"] != branches["old"]["descendant"]["patch"]))
        changed_actions = bool(not errors and branches["new"]["executed_actions"] != branches["old"]["executed_actions"])
        changed_diagnosis = bool(not errors and branches["new"]["diagnosis"] != branches["old"]["diagnosis"])
        review = self.review_pair(checkpoint, branches) if diagnostic_review and not errors else None
        observed_improvement = (review["preferred_branch"] == "new") if review else (
            not errors and utility(branches["new"]["objective"]) > utility(branches["old"]["objective"]))
        admitted = bool(not errors and changed_descendant and (changed_actions or changed_diagnosis) and observed_improvement)
        if self.workflow and not errors:
            new,old=branches["new"]["objective"],branches["old"]["objective"]
            # Cheap failed/no-op trials are not evidence of repair improvement.
            # Cost can break a tie only after an actual positive repair effect.
            actual_progress=(new["loss_reduction"]>old["loss_reduction"] or
                (new["loss_reduction"]==old["loss_reduction"] and
                 (new["loss_reduction"]>0 or new["successful_replay"]) and observed_improvement))
            admitted=admitted and actual_progress
        audit = {"type": "matched_probe", "round": self.round, "checkpoint": before,
                 "proposal": copy.deepcopy(proposal), "meta": meta, "branch_order": order,
                 "branches": branches, "errors": errors, "changed_descendant": changed_descendant,
                 "changed_actions": changed_actions, "admitted": admitted,
                 "changed_diagnosis": changed_diagnosis, "blind_review": review,
                 "criterion": "blind source-grounded model preference (proxy, not gold)" if review else "strict externally observed utility improvement; no attribution gold"}
        self.log.append(audit)
        self.workspace.improvement_memory.append({"round": self.round, "proposal": copy.deepcopy(proposal),
            "old_objective": branches.get("old", {}).get("objective"),
            "new_objective": branches.get("new", {}).get("objective"), "errors": errors,
            "changed_descendant": changed_descendant, "changed_actions": changed_actions,
            "diagnostic_feedback": copy.deepcopy(review),
            "old_decision": branches.get("old", {}).get("diagnosis", {}).get("decision"),
            "new_decision": branches.get("new", {}).get("diagnosis", {}).get("decision"),
            "admitted": admitted, "feedback": "Improve proposal/test procedure when proposals repeat without measurable benefit; no mandatory U edit."})
        # All paid-for observations remain available, including rejected probes.
        # This is done AFTER the isolated comparison, identically for both arms.
        for result in branches.values():
            self.merge_evidence(result["observations"])
        if review and review["preferred_branch"] is not None:
            selected = branches[review["preferred_branch"]]["judgement"]
            self.workspace.ingest_judgement(selected)
            self.reuse_validated_diagnosis = True
        if admitted:
            generating_request = next((e for e in reversed(self.log) if e["type"]=="model" and e.get("live") and
                e["role"] in {"improver","meta_reflector"}),None)
            if generating_request and generating_request.get("new_u_actually_invoked"):
                audit["recursive_revision_validated"]=copy.deepcopy(generating_request["recursive_parent"])
            self.workspace.apply_patch(patch, allow_u=self.arm == "rsi")
            self.reuse_validated_diagnosis = True
            if meta:
                self.pending_u = {"rule_id": patch["rule_id"], "generation": self.workspace.generation,
                                  "u_hash": digest(self.workspace.view()["rules"]["U"]), "round": self.round}
            else:
                # A successful replay is a concrete repair, not a textual promise.
                successful = [o for o in branches["new"]["observations"] if o.get("kind") == "replay" and o["success"]]
                if successful:
                    self.accepted_repair = copy.deepcopy(successful[-1])
        self.save()
        return audit

    def diagnose(self):
        if self.workflow is None and self.workspace.premises and len(covered_positions(self.workspace.evidence)) >= sum(len(e.content) for e in self.workspace.case.events):
            _, gap = self.validated_ask("judger", self.workspace.ingest_judgement, live=True,
                extra={"source_complete": True, "instruction": "All original source text is already acquired; reassess under the current rules without redundant reads."})
            return gap
        checkpoint = self.workspace.clone()
        reader, observations = self.validated_ask("reader", self.actions, checkpoint, live=True)
        relation, (links, other) = self.validated_ask("relation", self.relations, checkpoint, live=True)
        self.merge_evidence(observations + other)
        self.workspace.relations = links
        if self.workflow and not getattr(self.workflow,"requires_attribution",True):
            # A controlled state-recovery case has no historical erroneous
            # agent action to judge. Record exact observable facts instead.
            premises=[]
            for event in self.workspace.case.events[1:]:
                quote=event.content[:500]
                premises.append({"id":"P_source_"+str(event.step),"statement":"Initial public diagnostic: "+quote,
                                 "status":"supported","citations":[{"step":event.step,"quote":quote}]})
            replays=[e for e in self.workspace.evidence if e.get("kind")=="replay"][-4:]
            for result in replays:
                quote=f"Execution outcome: success={result['success']}; absolute_error={result['absolute_error']}"
                premises.append({"id":"P_"+result['evidence_id'],"statement":quote,"status":"supported",
                                 "citations":[{"evidence_id":result['evidence_id'],"quote":quote}]})
            gap={"kind":"none" if self.best_repair else "evidence","premise_ids":[p['id'] for p in premises],"rule_ids":[],
                 "reason":"Controlled state recovery: use exact diagnostics and executed outcomes; no historical attribution is requested."}
            self.workspace.ingest_judgement({"premises":premises,"explanations":[],"decision":None,"gap":gap})
            self.log.append({"type":"controlled_observation_fact_bank","premise_count":len(premises)})
            return gap
        if self.workflow and self.best_repair and not getattr(self.workflow, "requires_attribution", True):
            gap = {"kind": "none", "premise_ids": [], "rule_ids": [],
                   "reason": "An actual replay already satisfied the controlled task; no historical attribution is required."}
            self.log.append({"type": "repair_completed_during_evidence_acquisition", "gap": gap})
            return gap
        judged, gap = self.validated_ask("judger", self.workspace.ingest_judgement, live=True)
        return gap

    def repair(self):
        checkpoint = self.workspace.clone()
        plan, observations = self.validated_ask("repairer", self.actions, live=True,
            extra={"goal": "execute and verify actual task recovery", "already_succeeded": bool(self.best_repair)})
        effective_plan = {"actions": copy.deepcopy(self.log[-1]["actions"]), "focus": plan.get("focus", "")}
        self.merge_evidence(observations)
        self.workspace.improvement_memory.append({"type": "live_repair_feedback", "round": self.round,
            "active_r_hash": digest(self.workspace.view()["rules"]["R"]),
            "plan": effective_plan, "objective": objective(checkpoint, observations, self.workflow),
            "task_restored": bool(self.best_repair),
            "feedback": "Use real failure and effect feedback to improve candidate generation or testing; a failed repair is not itself proof that U is defective."})
        self.save()

    def prepare(self):
        self.status, self.round = "preparing", 1
        try:
            self.diagnose()
            if self.workflow and not self.best_repair:
                self.repair()
            self.status = "prepared"
        except Exception as exc:
            self.status = "error"
            self.log.append({"type": "preparation_error", "error_type": type(exc).__name__})
        self.save()
        return self.status == "prepared"

    def run(self):
        self.status = "running"
        try:
            for self.round in range(1, self.max_rounds + 1):
                if self.workflow and self.best_repair:
                    self.status = "repaired"
                    break
                # Neither expert sees the other's output from this round.
                if (self.round == 1 and self.prepared_start) or self.reuse_validated_diagnosis:
                    gap = next(e["gap"] for e in reversed(self.workspace.events) if e["type"] == "judgement")
                    self.reuse_validated_diagnosis = False
                else:
                    gap = self.diagnose()
                    if self.workflow:
                        self.repair()
                if self.workflow and self.best_repair:
                    self.status = "repaired"
                    break
                if self.calls >= self.max_calls:
                    raise SessionBudget("No budget for improvement generation")
                rejected_trials = [e for e in self.workspace.improvement_memory if "admitted" in e and not e["admitted"]]
                incomplete_trials=[e for e in self.workspace.improvement_memory if "admitted" in e and
                                   not (e.get("new_objective") or {}).get("successful_replay",False)] if self.workflow else []
                meta_due = self.meta_on_stagnation and self.arm == "rsi" and bool(rejected_trials or incomplete_trials) and self.pending_u is None
                role = "meta_reflector" if meta_due else "improver"
                def validate_revision(value):
                    self.proposal(value, self.workspace, self.arm == "rsi")
                    if meta_due and value["patch"] is not None and value["patch"]["layer"] != "U":
                        raise ValueError("Meta reflection must revise the later-improvement procedure, or abstain")
                    return value
                proposal, _ = self.validated_ask(role, validate_revision, extra={"gap": gap,
                    "editable_layers": (["U"] if meta_due else
                        (["D", "R", "U"] if self.workflow else ["D", "U"]) if self.arm == "rsi" else
                        (["D", "R"] if self.workflow else ["D"])),
                    "objective": "actual task recovery and execution cost" if self.workflow else "source-grounded attribution",
                    "repair_already_observed": bool(self.best_repair),
                    "arm": self.arm}, live=True)
                if proposal["patch"] is None:
                    if (self.workspace.decision and gap["kind"] == "none") or (self.workflow and self.best_repair):
                        self.status = "repaired" if self.workflow else "resolved"
                        break
                    self.log.append({"type": "no_rule_revision", "round": self.round, "reason": proposal["reason"]})
                else:
                    self.evaluate_patch(proposal)
                    if self.workflow and self.best_repair:
                        self.status = "repaired"
                        break
                self.save()
            else:
                self.status = "round_limit"
        except SessionBudget:
            self.status = "call_limit"
        except Exception as exc:
            # Keep sanitized failures durable; no automatic API retry.
            self.status = "error"
            self.log.append({"type": "session_error", "error_type": type(exc).__name__,
                             "validation_message": str(exc) if type(exc) is ValueError else None})
        finally:
            self.save()
        return json.loads((self.output / "session.json").read_text(encoding="utf-8"))
