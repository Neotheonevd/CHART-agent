import copy
import json
import tempfile
import unittest
from pathlib import Path

from corex_rsi.data import Case, Event
from corex_rsi.engine import Session
from corex_rsi.pro_adapter import pro_public, score_pro
from test_core import TEMP_ROOT, judgement, patch


class DiagnosisProbeProvider:
    """Scripted engineering test; not an empirical model benefit."""
    def __init__(self):
        self.requests = []

    def generate(self, req):
        body = json.loads(req["messages"][1]["content"])
        self.requests.append(body)
        role, ws = body["role"], body["workspace"]
        if role == "descendant":
            change = patch("D", "first_error", "Locate the earliest violated task constraint rather than the later reporting action.") if "U.revise_generator" in ws["rules"]["U"] else None
            return {"patch": change, "reason": "Generator rule determines the next revision", "predicted_effect": "Different causal candidate"}
        if role == "executor":
            return {"actions": [], "focus": "Original source already available"}
        if role == "judger":
            result = judgement(None)
            if "D.first_error" not in ws["rules"]["D"]:
                result["explanations"][0].update(agent="Executor", step=4, citations=[{"step": 4, "quote": "result=100"}])
                result["decision"].update(agent="Executor", step=4)
            return result
        if role == "pair_reviewer":
            candidates = body["context"]["candidates"]
            winner = next(k for k, v in candidates.items() if v["decision"]["agent"] == "Consumer")
            return {"preferred": winner, "reason": "Consumer selected the superseded value before reporting.",
                    "citations": [{"step": 3, "quote": "revision=stale"}], "concerns": {"A": "checked", "B": "checked"}}
        raise AssertionError(role)


class ExtensionTests(unittest.TestCase):
    def test_u_cannot_be_adopted_just_for_making_failed_trials_cheaper(self):
        from corex_rsi.tools import ReplayWorkflow
        class CheaperFailure:
            def generate(self,req):
                body=json.loads(req['messages'][1]['content']);ws=body['workspace']
                if body['role']=='descendant':
                    candidate=patch('D','do_less','Skip unnecessary replay actions; this test deliberately makes no repair progress.') if 'U.skip' in ws['rules']['U'] else None
                    return {'patch':candidate,'reason':'test','predicted_effect':'fewer failed tool calls'}
                if body['role']=='executor':
                    actions=[] if 'D.do_less' in ws['rules']['D'] else [{'kind':'replay','changes':[{'node':'consumer','field':'revision','value':'stale'}]}]
                    return {'actions':actions,'focus':'budget test'}
                raise AssertionError(body['role'])
        workflow=ReplayWorkflow(operation='subtract')
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            session=Session(workflow.case('x'),CheaperFailure(),Path(temp)/'run',workflow=workflow,max_calls=24)
            session.workspace.ingest_judgement(judgement(None))
            result=session.evaluate_patch({'patch':patch('U','skip','Generate a D edit that avoids repeated no-op replays.'),'reason':'test','predicted_effect':'lower cost'})
        self.assertEqual(result['branches']['new']['objective']['loss_reduction'],0)
        self.assertLess(result['branches']['new']['objective']['mutating_tool_calls'],result['branches']['old']['objective']['mutating_tool_calls'])
        self.assertFalse(result['admitted'])

    def test_fallible_reviewer_preferring_abstention_is_not_a_control_crash(self):
        from corex_rsi.tools import ReplayWorkflow
        class Abstaining(DiagnosisProbeProvider):
            def generate(self, req):
                body=json.loads(req["messages"][1]["content"])
                if body["role"]=="judger":
                    self.requests.append(body)
                    value=judgement(None)
                    value["decision"],value["explanations"]=None,[]
                    return value
                if body["role"]=="pair_reviewer":
                    self.requests.append(body)
                    return {"preferred":"A","reason":"A is more cautious", "citations":[{"step":3,"quote":"revision=stale"}],
                            "concerns":{"A":"uncertain","B":"uncertain"}}
                return super().generate(req)
        provider=Abstaining()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            session=Session(ReplayWorkflow().case("x"),provider,Path(temp)/"run",max_calls=20)
            value=judgement(None);value["decision"],value["explanations"]=None,[]
            session.workspace.ingest_judgement(value)
            result=session.evaluate_patch({"patch":patch("D","first_error","Locate a task violation rather than assuming a reporter is responsible."),
                                           "reason":"probe","predicted_effect":"a grounded decision"})
        self.assertFalse(result["admitted"])
        self.assertTrue(result["blind_review"]["unsupported_preference_ignored"])
        self.assertFalse(any(e["type"]=="validation_rejection" for e in session.log))

    def test_u_can_be_validated_for_diagnosis_without_novel_source_characters(self):
        from corex_rsi.tools import ReplayWorkflow
        provider = DiagnosisProbeProvider()
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            session = Session(ReplayWorkflow().case("diagnostic"), provider, Path(temp) / "run", max_calls=20)
            old = judgement(None)
            old["explanations"][0].update(agent="Executor", step=4, citations=[{"step": 4, "quote": "result=100"}])
            old["decision"].update(agent="Executor", step=4)
            session.workspace.ingest_judgement(old)
            proposal = {"patch": patch("U", "revise_generator", "When a proposal blames a reporter, revise the next D rule to inspect the earliest violated task constraint."),
                        "reason": "Previous generator repeated a reporter hypothesis", "predicted_effect": "Generate a causal localization rule"}
            result = session.evaluate_patch(proposal)
        self.assertTrue(result["admitted"])
        self.assertTrue(result["changed_descendant"])
        self.assertFalse(result["changed_actions"])
        self.assertTrue(result["changed_diagnosis"])
        self.assertEqual(session.workspace.decision["agent"], "Consumer")
        review = next(r for r in provider.requests if r["role"] == "pair_reviewer")
        self.assertEqual(review["workspace"]["rules"], {"D": {}, "R": {}, "U": {}})
        self.assertEqual(review["workspace"]["improvement_memory"], [])
        self.assertNotIn("old", review["context"]["candidates"])

    def test_pro_native_coordinate_is_preserved_as_string_and_scored_officially(self):
        harness = Path('C:/Users/Lenovo/Desktop/CODA-ReID/research/corex/vendor/whowhen_pro')
        if not harness.exists():
            self.skipTest("Local pinned official harness unavailable")
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp:
            root = Path(temp)
            source = root / "pro_case.json"
            source.write_text(json.dumps({"benchmark": "example", "framework": "macnet", "task": {"query": "task"},
                "blocks": [{"coord": "1.10", "text": "Step 1.10 | Agent: node_1\nWrong output", "body_text": "", "images": []}],
                "official_message": {}, "step_format_hint": "", "step_index": [["1.10", [1,10]]]}),encoding="utf-8")
            taxonomy = root / "taxonomy.yaml"
            taxonomy.write_text("R.2:\n  name: Reasoning error\n",encoding="utf-8")
            case = pro_public(source, taxonomy)
            labels = root / "labels.json"
            labels.write_text(json.dumps({"pro_case": {"framework": "macnet", "ground_truth": {"agent": "node_1", "step_coord": "1.10", "mode": "R.2"}}}),encoding="utf-8")
            scored = score_pro(case, {"agent": "node_1", "step": 0, "error_mode": "R.2"}, labels, harness)
            self.assertTrue(scored["all_correct"])
            self.assertEqual(scored["native_prediction"]["step_coord"], "1.10")
            self.assertNotIn("ground_truth", json.dumps(case.public_context()))


if __name__ == "__main__":
    unittest.main()
