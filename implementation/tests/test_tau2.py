"""Integration tests use the existing local tau2 venv; no network or LLM."""
import importlib.util
import unittest
import tempfile
from pathlib import Path

from corex_rsi.data import canonical
from corex_rsi.tau2_adapter import Tau2Recovery
from corex_rsi.engine import Session

TAU_ROOT = Path(__file__).resolve().parents[3] / "初步实验" / "tau2-bench"


@unittest.skipUnless(importlib.util.find_spec("loguru") and TAU_ROOT.is_dir(), "Use the existing tau2 Python environment")
class Tau2IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = Tau2Recovery(TAU_ROOT, "[mobile_data_issue]airplane_mode_on|bad_network_preference[PERSONA:Hard]")

    def test_actual_tools_restore_fixed_assertions_from_fresh_snapshot(self):
        a = {"requestor": "user", "name": "toggle_airplane_mode", "arguments": {}}
        b = {"requestor": "user", "name": "set_network_mode_preference", "arguments": {"mode": "4g_5g_preferred"}}
        initial = self.workflow.execute()
        self.assertFalse(initial["success"])
        self.assertFalse(self.workflow.execute([a])["success"])
        self.assertFalse(self.workflow.execute([b])["success"])
        result = self.workflow.execute([a, b])
        self.assertTrue(result["success"])
        self.assertEqual(len(result["interventions_executed"]), 2)
        self.assertNotEqual(result["public_diagnostics"], initial["public_diagnostics"])
        self.assertEqual(self.workflow.execute(), initial)

    def test_evaluator_and_solutions_are_not_in_policy_payload(self):
        case = self.workflow.case()
        payload = canonical({"case": case.public_context(), "tools": self.workflow.replay_specification()})
        for hidden in ("env_assertions", "minimal_successful_subsets", "candidate_pool", "evaluation_criteria"):
            self.assertNotIn(hidden, payload)
        with self.assertRaises(ValueError):
            self.workflow.execute([{"requestor": "assistant", "name": "eval", "arguments": {}}])
        result = self.workflow.diagnose("check_vpn_status", {})
        self.assertEqual(result["kind"], "diagnose")
        self.assertIn("VPN", result["text"])
        with self.assertRaises(ValueError):
            self.workflow.diagnose("toggle_airplane_mode", {})

    def test_documentation_metadata_is_ignored_and_cannot_expand_tool_authority(self):
        root = Path(__file__).resolve().parent / "tmp"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            session = Session(self.workflow.case(), None, Path(temp) / "run", workflow=self.workflow)
            observations = session.actions({"actions": [{"kind": "replay", "max_changes": 999,
                "tools": [{"name": "ignored"}], "changes": [
                    {"requestor": "user", "name": "toggle_airplane_mode", "arguments": {}},
                    {"requestor": "user", "name": "set_network_mode_preference", "arguments": {"mode": "4g_5g_preferred"}}]}]})
            self.assertTrue(observations[0]["success"])
            self.assertNotIn("max_changes", session.log[-1]["actions"][0])

    def test_repair_replay_may_include_public_read_only_validation(self):
        a={"requestor":"user","name":"toggle_airplane_mode","arguments":{}}
        b={"requestor":"user","name":"set_network_mode_preference","arguments":{"mode":"4g_5g_preferred"}}
        check={"requestor":"user","name":"run_speed_test","arguments":{}}
        before=dict(self.workflow.stats)
        result=self.workflow.execute([a,b,check])
        self.assertTrue(result["success"])
        self.assertFalse(result["tool_results"][-1]["mutating"])
        self.assertEqual(self.workflow.stats["mutating_tool_calls"]-before["mutating_tool_calls"],2)
        self.assertEqual(self.workflow.stats["diagnostic_tool_calls"]-before["diagnostic_tool_calls"],7)

    def test_controlled_recovery_records_observations_without_inventing_agent_attribution(self):
        class PublicPlans:
            def generate(self,req):
                import json
                role=json.loads(req['messages'][1]['content'])['role']
                if role=='relation':return {'relations':[],'actions':[],'focus':'no historical action'}
                if role in {'reader','repairer'}:return {'actions':[],'focus':'test fact-bank plumbing'}
                raise AssertionError('No attribution judging is needed for controlled recovery')
        root=Path(__file__).resolve().parent/'tmp'
        with tempfile.TemporaryDirectory(dir=root) as temp:
            session=Session(self.workflow.case(),PublicPlans(),Path(temp)/'run',workflow=self.workflow,max_calls=6)
            self.assertTrue(session.prepare())
            self.assertIsNone(session.workspace.decision)
            self.assertTrue(session.workspace.premises)
            self.assertTrue(any(e['type']=='controlled_observation_fact_bank' for e in session.log))

    def test_omitted_empty_arguments_are_normalized_and_overbudget_plan_is_a_failed_observation(self):
        from corex_rsi.tools import SourceTools
        tools=SourceTools(self.workflow.case(),self.workflow)
        result=tools.execute({'kind':'replay','changes':[{'name':'toggle_airplane_mode','requestor':'user'},
            {'name':'set_network_mode_preference','requestor':'user','arguments':{'mode':'4g_5g_preferred'}},
            {'name':'run_speed_test','requestor':'user'}]})
        self.assertTrue(result['success'])
        before=self.workflow.stats['replays']
        invalid=tools.execute({'kind':'replay','changes':[{'name':'toggle_airplane_mode','requestor':'user','arguments':{}}]*4})
        self.assertFalse(invalid['success'])
        self.assertFalse(invalid['execution_admitted'])
        self.assertEqual(invalid['interventions_executed'],[])
        self.assertEqual(self.workflow.stats['replays'],before)


if __name__ == "__main__":
    unittest.main()
