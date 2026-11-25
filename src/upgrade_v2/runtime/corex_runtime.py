"""Bounded offline D/R/U execution kernel; no generated code, models or network.

This is an engineering harness, not evidence of learned recursive improvement.
Providers and evaluators are trusted Python adapters. Data proposals may only
change the explicitly enumerated policy fields, never the evaluation kernel.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Protocol


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


DEFAULT_POLICIES = {
    "D": {"evidence_scope": "full"},
    "R": {"propagate_correction": False},
    "U": {"failure_analysis": "outcome_only"},
}
ALLOWED = {
    "D": {"evidence_scope": ("terminal", "full")},
    "R": {"propagate_correction": (False, True)},
    "U": {"failure_analysis": ("outcome_only", "effect_first")},
}
OBSERVABLES = {
    "local_effect_verified", "task_recovered", "responsibility_supported", "next_edit_target"
}


def validate_policies(value: dict) -> None:
    if not isinstance(value, dict) or set(value) != set(ALLOWED):
        raise ValueError("Policy has exactly the editable D/R/U components")
    for component, schema in ALLOWED.items():
        if not isinstance(value[component], dict) or set(value[component]) != set(schema):
            raise ValueError(f"Unexpected fields in {component}")
        for name, permitted in schema.items():
            item = value[component][name]
            if not any(type(item) is type(choice) and item == choice for choice in permitted):
                raise ValueError(f"Invalid policy value {component}.{name}")


@dataclass(frozen=True)
class State:
    policies_json: str
    generation: int = 0
    parent_hash: str | None = None

    @classmethod
    def create(cls, policies: dict | None = None, generation: int = 0,
               parent_hash: str | None = None) -> State:
        policies = DEFAULT_POLICIES if policies is None else policies
        validate_policies(policies)
        if type(generation) is not int or generation < 0:
            raise ValueError("Invalid generation")
        return cls(canonical(policies), generation, parent_hash)

    @property
    def policies(self) -> dict:
        # A caller receives a copy, not the live state.
        return json.loads(self.policies_json)

    @property
    def hash(self) -> str:
        return digest(asdict(self))

    @property
    def u_hash(self) -> str:
        return digest(self.policies["U"])


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    target: str
    changes: dict
    hypothesis: str
    alternative: str
    intervention: str
    predicted_observable: dict
    used_u_hash: str = ""

    def validate(self) -> None:
        for name in ("proposal_id", "hypothesis", "alternative", "intervention"):
            item = getattr(self, name)
            if not isinstance(item, str) or not item.strip() or len(item) > 2000:
                raise ValueError(f"Missing or invalid {name}")
        if self.target not in ALLOWED:
            raise ValueError("Only D/R/U may be edited; scorer and budget are immutable")
        if not isinstance(self.changes, dict) or len(self.changes) != 1:
            raise ValueError("Register one policy edit per proposal")
        for key, item in self.changes.items():
            choices = ALLOWED[self.target].get(key, ())
            if not any(type(item) is type(choice) and item == choice for choice in choices):
                raise ValueError("Unknown field or invalid policy value")
        prediction = self.predicted_observable
        if not isinstance(prediction, dict) or set(prediction) != {"name", "expected"}:
            raise ValueError("Pre-register exactly name and expected observation")
        if prediction["name"] not in OBSERVABLES:
            raise ValueError("Unknown predicted observable")
        if prediction["name"] == "next_edit_target":
            if prediction["expected"] not in ALLOWED:
                raise ValueError("Invalid predicted edit target")
        elif type(prediction["expected"]) is not bool:
            raise ValueError("Effect predictions must be Boolean")


@dataclass(frozen=True)
class Observation:
    """Only public source/execution evidence, never hidden-label correctness.

    responsibility_supported may be None when source evidence is insufficient.
    A task scorer's gold-label match must not be copied into this field.
    """
    task_id: str
    local_effect_verified: bool
    task_recovered: bool
    responsibility_supported: bool | None
    note: str


@dataclass(frozen=True)
class Evaluation:
    task_score: float
    meta_score: float
    observations: tuple[Observation, ...]
    evidence_kind: str


@dataclass(frozen=True)
class View:
    state: State
    history_json: str

    @property
    def history(self) -> list:
        return json.loads(self.history_json)


class Proposer(Protocol):
    def propose(self, view: View) -> Proposal | None: ...


class Evaluator(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def evaluate(self, state: State) -> Evaluation: ...


class Environment(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def run(self, diagnosis_policy: dict, repair_policy: dict) -> Observation: ...


class ScoringRule(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def score(self, state: State, observations: tuple[Observation, ...]) -> tuple[float, float]: ...


@dataclass(frozen=True)
class EvaluationAdapter:
    """Compose replay environments and a separate trusted scoring adapter."""
    environments: tuple[Environment, ...]
    scoring_rule: ScoringRule
    evidence_kind: str

    @property
    def fingerprint(self) -> str:
        return digest({"environments": [e.fingerprint for e in self.environments],
                       "scoring_rule": self.scoring_rule.fingerprint, "evidence_kind": self.evidence_kind})

    def evaluate(self, state: State) -> Evaluation:
        policies = state.policies
        observations = tuple(e.run(json.loads(canonical(policies["D"])),
                                   json.loads(canonical(policies["R"]))) for e in self.environments)
        task_score, meta_score = self.scoring_rule.score(state, observations)
        return Evaluation(task_score, meta_score, observations, self.evidence_kind)


@dataclass(frozen=True)
class Limits:
    max_proposals: int = 4
    max_evaluations: int = 5

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.max_proposals, self.max_evaluations)):
            raise ValueError("Limits must be positive integers")


class Runtime:
    """Kernel controls admission, external evaluation, accounting and checkpoints.

    Runtime does not grant a proposal write access to itself or to the scorer.
    Python adapters run with normal process privileges, so they must be trusted.
    Evaluation and proposal counters are calls, not a guarantee about token cost.
    """

    def __init__(self, state: State, proposer: Proposer, evaluator: Evaluator,
                 limits: Limits = Limits()):
        validate_policies(state.policies)
        self.state, self.proposer, self.evaluator, self.limits = state, proposer, evaluator, limits
        self.evaluator_fingerprint = evaluator.fingerprint
        self.initial_u_hash = state.u_hash
        self.proposals = self.evaluations = 0
        self.records: list[dict] = []
        self.current: Evaluation | None = None
        self.used_ids: set[str] = set()
        self.task_ids: tuple[str, ...] | None = None

    def _evaluate(self, state: State) -> Evaluation:
        if self.evaluator.fingerprint != self.evaluator_fingerprint:
            raise RuntimeError("Evaluator changed during the run")
        if self.evaluations >= self.limits.max_evaluations:
            raise RuntimeError("Evaluation budget exhausted")
        self.evaluations += 1  # Failed evaluations are still charged.
        result = self.evaluator.evaluate(state)
        if not result.observations:
            raise ValueError("Empty evaluation denominator")
        task_ids = tuple(o.task_id for o in result.observations)
        if any(not isinstance(i, str) or not i for i in task_ids) or len(set(task_ids)) != len(task_ids):
            raise ValueError("Evaluation tasks must be uniquely identified")
        if self.task_ids is not None and task_ids != self.task_ids:
            raise ValueError("Evaluation denominator or task order changed")
        for observation in result.observations:
            if type(observation.local_effect_verified) is not bool or type(observation.task_recovered) is not bool:
                raise ValueError("Invalid public observation")
            if observation.responsibility_supported is not None and type(observation.responsibility_supported) is not bool:
                raise ValueError("Responsibility support must be Boolean or unknown")
        for value in (result.task_score, result.meta_score):
            if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Evaluator returned invalid score")
        if self.evaluator.fingerprint != self.evaluator_fingerprint:
            raise RuntimeError("Evaluator changed during evaluation")
        self.task_ids = task_ids
        return result

    @staticmethod
    def _public(result: Evaluation) -> list[dict]:
        return [asdict(observation) for observation in result.observations]

    def step(self) -> bool:
        if self.proposals >= self.limits.max_proposals:
            return False
        if self.current is None:
            self.current = self._evaluate(self.state)
        if self.evaluations >= self.limits.max_evaluations:
            return False
        self.proposals += 1  # Provider errors/empty proposals consume the call.
        active_hash, active_u = self.state.hash, self.state.u_hash
        # Do not send hidden scorer outputs to the proposer.
        public_history = [
            {key: row[key] for key in ("proposal", "accepted", "reason", "before", "after") if key in row}
            for row in self.records
        ]
        public_history.append({"current_observations": self._public(self.current)})
        record = {"round": self.proposals, "active_state_hash": active_hash,
                  "executed_u_hash": active_u,
                  "changed_meta_strategy_supplied": active_u != self.initial_u_hash,
                  "changed_meta_strategy_executed": False}
        try:
            proposal = self.proposer.propose(View(self.state, canonical(public_history)))
            if proposal is None:
                record.update(accepted=False, reason="provider_stopped")
                self.records.append(record)
                return False
            proposal.validate()
            if proposal.used_u_hash != active_u:
                raise ValueError("Provider did not acknowledge the active meta-policy version")
            record["changed_meta_strategy_executed"] = active_u != self.initial_u_hash
            record["meta_policy_receipt"] = proposal.used_u_hash
            if proposal.proposal_id in self.used_ids:
                raise ValueError("Duplicate proposal ID")
            self.used_ids.add(proposal.proposal_id)
            record["proposal"] = asdict(proposal)
            policies = self.state.policies
            policies[proposal.target].update(proposal.changes)
            candidate = State.create(policies, self.state.generation + 1, self.state.hash)
            if policies == self.state.policies:
                raise ValueError("No-op policy update")
            record.update(candidate_hash=candidate.hash,
                          candidate_u_hash=candidate.u_hash,
                          preregistered_before_evaluation=True,
                          before=self._public(self.current))
            measured = self._evaluate(candidate)
            record["after"] = self._public(measured)
            # Acceptance of U requires independent meta evaluation, not task score alone.
            no_regression = measured.task_score >= self.current.task_score and measured.meta_score >= self.current.meta_score
            improved = (measured.meta_score > self.current.meta_score if proposal.target == "U"
                        else measured.task_score > self.current.task_score)
            accepted = no_regression and improved
            prediction = proposal.predicted_observable
            if prediction["name"] == "next_edit_target":
                prediction_check = {"status": "pending_next_provider_call", "matches": None}
            else:
                observed = [getattr(o, prediction["name"]) for o in measured.observations]
                unknown = any(value is None for value in observed)
                prediction_check = {"status": "unresolved" if unknown else "observed", "values": observed,
                                    "matches": None if unknown else all(v == prediction["expected"] for v in observed)}
            record.update(accepted=accepted, reason="independent_improvement" if accepted else "no_verified_net_improvement",
                          prediction_check=prediction_check,
                          private_scores={"task": measured.task_score, "meta": measured.meta_score},
                          evidence_kind=measured.evidence_kind,
                          responsibility_credit="not_inferred_from_task_score")
            # Resolve any preceding meta prediction only after a real proposal exists.
            for previous in self.records:
                check = previous.get("prediction_check", {})
                if check.get("status") == "pending_next_provider_call" and previous.get("accepted"):
                    expected = previous["proposal"]["predicted_observable"]["expected"]
                    check.update(status="observed_next_provider_call", actual=proposal.target,
                                 matches=expected == proposal.target)
            if accepted:
                self.state, self.current = candidate, measured
        except Exception as exc:
            record.update(accepted=False, reason="rejected_or_failed", error=f"{type(exc).__name__}: {exc}",
                          rollback_state_hash=self.state.hash)
        self.records.append(record)
        return True

    def run(self) -> dict:
        while self.step():
            pass
        return self.report()

    def report(self) -> dict:
        return {
            "status": "engineering_validation_only",
            "state": asdict(self.state), "state_hash": self.state.hash,
            "initial_u_hash": self.initial_u_hash, "final_u_hash": self.state.u_hash,
            "meta_strategy_changed": self.state.u_hash != self.initial_u_hash,
            "changed_meta_strategy_executed": any(r["changed_meta_strategy_executed"] for r in self.records),
            "scientific_recursive_gain_demonstrated": False,
            "calls": {"proposals": self.proposals, "evaluations": self.evaluations,
                      "network_calls_by_kernel": 0},
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "records": self.records,
        }

    def checkpoint(self) -> dict:
        payload = {"schema": 1, "state": asdict(self.state), "initial_u_hash": self.initial_u_hash,
                   "limits": asdict(self.limits), "evaluator_fingerprint": self.evaluator_fingerprint,
                   "proposals": self.proposals, "evaluations": self.evaluations,
                   "records": self.records, "used_ids": sorted(self.used_ids),
                   "task_ids": self.task_ids,
                   "current": asdict(self.current) if self.current else None}
        # A corruption check, not a signature or security boundary.
        return {"payload": payload, "sha256": digest(payload)}

    @classmethod
    def restore(cls, checkpoint: dict, proposer: Proposer, evaluator: Evaluator,
                limits: Limits) -> Runtime:
        payload = checkpoint["payload"]
        if checkpoint.get("sha256") != digest(payload):
            raise ValueError("Checkpoint checksum mismatch")
        if payload["schema"] != 1 or payload["limits"] != asdict(limits):
            raise ValueError("Checkpoint schema or frozen budget mismatch")
        if payload["evaluator_fingerprint"] != evaluator.fingerprint:
            raise ValueError("Checkpoint evaluator mismatch")
        saved_state = payload["state"]
        state = State.create(json.loads(saved_state["policies_json"]), saved_state["generation"], saved_state["parent_hash"])
        instance = cls(state, proposer, evaluator, limits)
        for name, upper in (("proposals", limits.max_proposals), ("evaluations", limits.max_evaluations)):
            value = payload[name]
            if type(value) is not int or not 0 <= value <= upper:
                raise ValueError("Invalid saved budget counter")
            setattr(instance, name, value)
        instance.initial_u_hash = payload["initial_u_hash"]
        instance.records = payload["records"]
        instance.used_ids = set(payload["used_ids"])
        instance.task_ids = tuple(payload["task_ids"]) if payload["task_ids"] is not None else None
        value = payload["current"]
        if value is not None:
            instance.current = Evaluation(value["task_score"], value["meta_score"],
                tuple(Observation(**row) for row in value["observations"]), value["evidence_kind"])
        return instance


def relay(start: State, meta_policies: dict[str, dict], proposer_factory,
          evaluator_factory, limits: Limits) -> dict:
    """Engineering interface: same initial D/R and limits, varied U, no cache carryover.

    Fresh independent task/evaluator adapters are supplied by the experimenter.
    This function alone supplies neither unseen data nor statistical evidence.
    """
    reports = {}
    for name, meta_policy in meta_policies.items():
        policies = start.policies
        policies["U"] = meta_policy
        state = State.create(policies)
        runtime = Runtime(state, proposer_factory(), evaluator_factory(), limits)
        reports[name] = runtime.run()
    return {"evidence_kind": "engineering_interface_only", "common_D_R_hash": digest({
        "D": start.policies["D"], "R": start.policies["R"]}),
        "common_limits": asdict(limits), "reports": reports}
