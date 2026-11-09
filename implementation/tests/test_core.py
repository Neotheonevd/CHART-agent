import copy
import json
import tempfile
import unittest
from pathlib import Path

from corex_rsi.data import Case, canonical, score_whowhen, whowhen_public
from corex_rsi.engine import Session
from corex_rsi.state import Workspace
from corex_rsi.tools import ReplayWorkflow, SourceTools, covered_positions, objective
from run_experiment import aggregate, summarize

TEMP_ROOT = Path(__file__).resolve().parent / "tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def patch(layer, name, text):
    return {"layer": layer, "rule_id": layer + "." + name, "instruction": text,
            "trigger": "superseded input remains in use", "premises": ["P1"]}


def judgement(case, gap="procedure"):
    return {"premises": [{"id": "P1", "statement": "The consumer uses a superseded revision.",
                          "status": "supported", "citations": [{"step": 3, "quote": "revision=stale"}]}],
            "explanations": [{"id": "H1", "agent": "Consumer", "step": 3,
                              "error": "Selects superseded value", "impact": "Wrong result despite corrected producer",
                              "boundary": "Producer corrected before consumer selection", "premises": ["P1"],
                              "citations": [{"step": 3, "quote": "revision=stale"}], "status": "supported"}],
            "decision": {"hypothesis_id": "H1", "agent": "Consumer", "step": 3, "reason": "Superseded revision consumed"},
            "gap": {"kind": gap, "premise_ids": ["P1"], "rule_ids": ["U.propose"], "reason": "Need operational repair"}}


class ScriptedProvider:
    """Engineering fixture, NOT a model or an experimental accuracy result."""
    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(copy.deepcopy(request))
        body = json.loads(request["messages"][1]["content"])
        role, ws = body["role"], body["workspace"]
        evolved_u = "U.check_consumption" in ws["rules"]["U"]
        repaired_d = "D.check_consumption" in ws["rules"]["D"]
        repaired_r = "R.check_composition" in ws["rules"]["R"]
        if role in {"reader", "executor", "repairer"}:
            changes = [{"node": "consumer", "field": "revision", "value": "latest"}]
            if repaired_r:
                changes.append({"node": "consumer", "field": "operation", "value": "add"})
            actions = [{"kind": "replay", "changes": changes}] if role in {"executor", "repairer"} and repaired_d else []
            return {"actions": actions, "focus": "Check actual downstream revision"}
        if role == "relation":
            return {"relations": [], "actions": [], "focus": "No additional relation"}
        if role == "judger":
            return judgement(None, "none" if repaired_d else "procedure")
        if role in {"descendant", "improver"}:
            new_patch = None
            if evolved_u and not repaired_d:
                new_patch = patch("D", "check_consumption", "Replay the consumer with latest revision and compare the task loss.")
            elif evolved_u and repaired_d and not repaired_r:
                new_patch = patch("R", "check_composition", "Replay both latest revision and addition; test the complete repair after the partial effect.")
            elif role == "improver" and not evolved_u and body["context"].get("arm") != "fixed_u":
                new_patch = patch("U", "check_consumption", "When selecting a D/R edit, first test actual consumption with a replay and prefer a scoped revision rule.")
            return {"patch": new_patch, "reason": "Controlled procedure fixture", "predicted_effect": "Downstream proposal and actual replay differ"}
        raise AssertionError(role)


class SourceAndReplayTests(unittest.TestCase):
    def test_gold_is_absent_from_public_input_and_model_requests(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            source = Path(temp) / "case.json"
            source.write_text(json.dumps({"question": "task", "ground_truth": "task-answer",
                "history": [{"name": "A", "role": "assistant", "content": "original"}],
                "mistake_agent": "SECRET_AGENT", "mistake_step": "0", "mistake_reason": "SECRET_EXPLANATION"}))
            case = whowhen_public(source)
            self.assertNotIn("SECRET", canonical(case.public_context()))
            self.assertNotIn("mistake", canonical(case.public_context()))
            self.assertEqual(case.reference_answer, "task-answer")
            provider = ScriptedProvider()
            Session(case, provider, Path(temp) / "session", max_calls=1, max_rounds=1).run()
            self.assertNotIn("SECRET", canonical(provider.requests))
            self.assertNotIn("mistake_agent", canonical(provider.requests))
            score = score_whowhen(source, None)
            self.assertFalse(score["joint_correct"])
            self.assertEqual(score["denominator"], 1)
            with self.assertRaises(ValueError):
                Case.from_public({"case_id": "x", "task": "t", "events": [], "mistake_agent": "gold"})

    def test_exact_original_coordinates(self):
        case = ReplayWorkflow().case("x")
        self.assertTrue(case.verify({"step": 2, "quote": "v1 is superseded"}))
        self.assertFalse(case.verify({"step": 1, "quote": "v1 is superseded"}))
        self.assertFalse(case.verify({"step": True, "quote": "v1"}))

    def test_joint_fault_requires_both_interventions(self):
        workflow = ReplayWorkflow(operation="subtract")
        revision = {"node": "consumer", "field": "revision", "value": "latest"}
        operation = {"node": "consumer", "field": "operation", "value": "add"}
        self.assertEqual(workflow.execute()["absolute_error"], 80)
        self.assertFalse(workflow.execute([revision])["success"])
        self.assertFalse(workflow.execute([operation])["success"])
        self.assertTrue(workflow.execute([revision, operation])["success"])
        self.assertEqual(workflow.execute()["output"], 60)  # branches do not mutate the task
        with self.assertRaises(ValueError):
            workflow.execute([{**revision, "value": "__import__('os')"}])

    def test_source_acquisition_is_real_and_deduplicated(self):
        workflow = ReplayWorkflow()
        ws = Workspace(workflow.case("x"))
        tools = SourceTools(ws.case)
        obs = tools.execute({"kind": "read", "step": 2, "offset": 0, "length": 25})
        self.assertEqual(objective(ws, [obs])["novel_source_characters"], 25)
        ws.evidence.append(obs)
        self.assertEqual(objective(ws, [obs])["novel_source_characters"], 0)
        self.assertEqual(len(covered_positions([obs, obs])), 25)
        with self.assertRaises(ValueError):
            tools.execute({"kind": "replay", "changes": []})


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace(ReplayWorkflow().case("x"))
        self.ws.ingest_judgement(judgement(None))

    def test_changed_shared_premise_invalidates_hypothesis_and_rule(self):
        self.ws.apply_patch(patch("D", "probe", "Probe actual consumption before attributing."))
        changed = judgement(None)
        changed["premises"][0]["status"] = "unknown"
        changed["premises"][0]["citations"] = []
        changed["explanations"] = []
        changed["decision"] = None
        self.ws.ingest_judgement(changed)
        self.assertTrue(self.ws.explanations["H1"]["needs_review"])
        self.assertNotIn("D.probe", self.ws.view()["rules"]["D"])
        self.assertEqual(self.ws.premises["P1"]["version"], 1)
        self.assertIsNone(self.ws.decision)

    def test_policy_edit_and_later_abstention_cannot_erase_supported_incumbent(self):
        incumbent = copy.deepcopy(self.ws.decision)
        self.ws.apply_patch(patch("U", "probe", "Check downstream revision before generating a D/R update."))
        self.assertEqual(self.ws.decision, incumbent)
        abstain = judgement(None)
        abstain["decision"] = None
        abstain["explanations"] = []
        self.ws.ingest_judgement(abstain)
        self.assertEqual(self.ws.decision, incumbent)
        self.assertTrue(self.ws.events[-1]["incumbent_retained"])

    def test_rejected_judgement_cannot_partially_mutate_state(self):
        before = self.ws.hash
        changed = judgement(None)
        changed["premises"][0]["statement"] = "changed"
        changed["explanations"][0]["citations"] = [{"step": 3, "quote": "invented"}]
        with self.assertRaises(ValueError):
            self.ws.ingest_judgement(changed)
        self.assertEqual(before, self.ws.hash)

    def test_unsupported_premise_blocks_final_decision(self):
        changed = judgement(None)
        changed["premises"][0]["status"] = "unknown"
        changed["premises"][0]["citations"] = []
        with self.assertRaises(ValueError):
            self.ws.ingest_judgement(changed)
        changed["decision"] = None
        self.ws.ingest_judgement(changed)
        self.assertEqual(self.ws.explanations["H1"]["status"], "unresolved")

    def test_new_execution_evidence_has_distinct_checked_coordinates(self):
        tools = SourceTools(self.ws.case, ReplayWorkflow())
        observed = tools.execute({"kind": "replay", "changes": [{"node": "consumer", "field": "revision", "value": "latest"}]})
        self.ws.evidence.append(observed)
        self.ws._citations([{"evidence_id": observed["evidence_id"], "quote": "success=True"}])
        with self.assertRaises(ValueError):
            self.ws._citations([{"step": 8, "quote": "success=True"}])
        with self.assertRaises(ValueError):
            self.ws._citations([{"evidence_id": "E_forced_success", "quote": "success=True"}])

    def test_fixed_u_and_noop_guards(self):
        with self.assertRaises(ValueError):
            self.ws.apply_patch(patch("U", "probe", "Check downstream revisions before later edits."), allow_u=False)
        candidate = patch("D", "probe", "Check downstream revisions before later edits.")
        self.ws.apply_patch(candidate)
        with self.assertRaises(ValueError):
            self.ws.apply_patch(candidate)


class RecursiveExecutionTests(unittest.TestCase):
    def test_missing_sessions_are_counted_as_failures_in_planned_denominator(self):
        result = aggregate([], 3)
        self.assertEqual(result["rsi"]["planned_natural_denominator"], 3)
        self.assertEqual(result["rsi"]["joint_correct"], 0)

    def test_schema_correction_is_bounded_charged_and_preserves_rejection(self):
        class InvalidFirstPlan(ScriptedProvider):
            invalid_sent = False

            def generate(self, request):
                value = super().generate(request)
                role = json.loads(request["messages"][1]["content"])["role"]
                if role == "reader" and not self.invalid_sent:
                    self.invalid_sent = True
                    value["actions"] = [{"kind": "arbitrary_code"}]
                return {"type": "json_object", **value}

        workflow = ReplayWorkflow()
        provider = InvalidFirstPlan()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            result = Session(workflow.case("x"), provider, Path(temp) / "run", workflow=workflow,
                             max_calls=26, max_rounds=3).run()
        self.assertEqual(result["status"], "repaired")
        rejected = [e for e in result["log"] if e["type"] == "validation_rejection"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(len(provider.requests), result["calls"])
        self.assertTrue(any("normalized_response" in e for e in result["log"]))

    def test_real_downstream_proposal_and_later_adoption_under_updated_u(self):
        workflow = ReplayWorkflow(operation="subtract")
        provider = ScriptedProvider()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            result = Session(workflow.case("x"), provider, Path(temp) / "run", workflow=workflow,
                             max_calls=40, max_rounds=3).run()
        summary = summarize(result)
        self.assertEqual(result["status"], "repaired")
        self.assertEqual(summary["u_adoptions"], 1)
        self.assertGreaterEqual(summary["modified_u_live_invocations"], 1)
        self.assertGreaterEqual(summary["recursive_revision_adoptions"], 1)
        self.assertEqual(summary["execution_qualified_u_adoptions"], 1)
        self.assertTrue(result["accepted_repair"]["success"])
        probe = next(e for e in result["log"] if e["type"] == "matched_probe")
        self.assertIsNone(probe["branches"]["old"]["descendant"]["patch"])
        self.assertIsNotNone(probe["branches"]["new"]["descendant"]["patch"])
        self.assertEqual(len(provider.requests), result["calls"])
        index=result["log"].index(probe)
        next_request=next(e for e in result["log"][index+1:] if e["type"]=="model")
        self.assertEqual(next_request["role"],"improver")
        self.assertTrue(next_request["new_u_actually_invoked"])

    def test_fixed_u_never_changes_even_if_adaptation_is_permitted_elsewhere(self):
        workflow = ReplayWorkflow()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            result = Session(workflow.case("x"), ScriptedProvider(), Path(temp) / "run", arm="fixed_u",
                             workflow=workflow, max_calls=12, max_rounds=2).run()
        self.assertEqual(summarize(result)["u_adoptions"], 0)
        self.assertEqual(result["workspace"]["rules"]["U"], Workspace(workflow.case("x")).rules["U"])

    def test_incomplete_probe_is_not_adopted_or_retried(self):
        workflow = ReplayWorkflow()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            result = Session(workflow.case("x"), ScriptedProvider(), Path(temp) / "run", workflow=workflow,
                             max_calls=5, max_rounds=2).run()
        self.assertEqual(result["status"], "call_limit")
        self.assertEqual(result["calls"], 5)
        self.assertEqual(summarize(result)["u_adoptions"], 0)

    def test_shared_initial_diagnosis_is_cloned_and_charged_to_both_arms(self):
        workflow = ReplayWorkflow()
        provider = ScriptedProvider()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            common = Session(workflow.case("x"), provider, Path(temp) / "common", workflow=workflow,
                             max_calls=6, max_rounds=1)
            self.assertTrue(common.prepare())
            before = common.workspace.hash
            results = [Session(workflow.case("x"), provider, Path(temp) / arm, workflow=workflow,
                               arm=arm, warm_start=common.workspace, warm_calls=common.calls,
                               max_calls=24, max_rounds=3).run() for arm in ("fixed_u", "rsi")]
        self.assertEqual(common.workspace.hash, before)
        for result in results:
            self.assertEqual(result["shared_logical_calls"], 4)
            self.assertEqual(result["log"][0]["hash"], before)
            self.assertEqual(result["calls"], 4 + sum(e["type"] == "model" for e in result["log"]))
            self.assertIsNotNone(result["decision"])


if __name__ == "__main__":
    unittest.main()
