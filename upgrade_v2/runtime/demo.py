"""Scripted control-flow fixture. No learned agent and no scientific RSI result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .corex_runtime import (EvaluationAdapter, Limits, Observation, Proposal, Runtime,
                               State, View, digest, relay)
except ImportError:
    from corex_runtime import (EvaluationAdapter, Limits, Observation, Proposal, Runtime,
                              State, View, digest, relay)


class SyntheticCacheEnvironment:
    """Fixed tiny world: source correction must invalidate a downstream cache."""

    @property
    def fingerprint(self):
        return digest({"environment": "cache-world-v1"})

    def run(self, diagnosis_policy, repair_policy):
        source_selected = diagnosis_policy["evidence_scope"] == "full"
        corrected_source = source_selected
        compensatory_terminal_override = not source_selected
        task_recovered = compensatory_terminal_override or repair_policy["propagate_correction"]
        return Observation("synthetic-cache-case", True, task_recovered, source_selected,
            "Source fixed but stale cached value persists" if corrected_source and not task_recovered
            else "Compensation repairs output but does not certify original responsibility" if not source_selected
            else "Source fix reached downstream consumer")


class SyntheticScoringRule:
    """Independent hand-authored fixture, not learned optimizer evaluation.

    The meta score is an explicitly hand-authored engineering fixture. It
    checks the two configured meta modes, not learned optimizer efficiency.
    """
    @property
    def fingerprint(self):
        return digest({"score": "fixed-unit-fixture-v1"})

    def score(self, state, observations):
        policies = state.policies
        meta_fixture_score = float(policies["U"]["failure_analysis"] == "effect_first")
        return sum(o.task_recovered for o in observations) / len(observations), meta_fixture_score


class SyntheticEvaluator(EvaluationAdapter):
    def __init__(self):
        super().__init__((SyntheticCacheEnvironment(),), SyntheticScoringRule(),
                         "hand_authored_synthetic_fixture_not_capability_evidence")


class ScriptedProposer:
    def propose(self, view: View):
        """The explicit branch proves the adopted U changes the next decision."""
        policy = view.state.policies
        if policy["U"]["failure_analysis"] == "outcome_only":
            return Proposal("scripted-meta-update", "U", {"failure_analysis": "effect_first"},
                "Recovery can fail because a verified local fix is not propagated",
                "The selected source itself is wrong",
                "Change the improver to inspect local adoption before choosing a component",
                {"name": "next_edit_target", "expected": "R"}, used_u_hash=view.state.u_hash)
        if not policy["R"]["propagate_correction"]:
            return Proposal("scripted-repair-update", "R", {"propagate_correction": True},
                "The corrected source is not consumed downstream",
                "The diagnosed source is incorrect",
                "Invalidate the cached result and recompute it",
                {"name": "task_recovered", "expected": True}, used_u_hash=view.state.u_hash)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "demo_output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = Runtime(State.create(), ScriptedProposer(), SyntheticEvaluator())
    report = runtime.run()
    (args.output / "trace.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "checkpoint.json").write_text(json.dumps(runtime.checkpoint(), ensure_ascii=False, indent=2), encoding="utf-8")
    comparison = relay(State.create(), {
        "U0": {"failure_analysis": "outcome_only"},
        "U1": {"failure_analysis": "effect_first"},
    }, ScriptedProposer, SyntheticEvaluator, Limits(max_proposals=2, max_evaluations=3))
    (args.output / "relay_interface.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "scripted_meta_version_adopted": report["changed_meta_strategy_executed"],
                      "calls": report["calls"], "output": str(args.output.resolve()),
                      "capability_gain_claim": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
