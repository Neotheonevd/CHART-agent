import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from .online_diagnosis import DiagnosisSession, INITIAL_POLICIES, PublicCase
    from .http_provider import (BudgetExceeded, DryRunOnly, HTTPConfig,
                               HTTPDiagnosisProvider, UnknownResult)
except ImportError:
    from online_diagnosis import DiagnosisSession, INITIAL_POLICIES, PublicCase
    from http_provider import (BudgetExceeded, DryRunOnly, HTTPConfig,
                              HTTPDiagnosisProvider, UnknownResult)


def source_case():
    return PublicCase.from_dict({"case_id": "synthetic-same-case", "task": "Find the source of stale output",
        "source_windows": [{"id": "W0", "step": 0, "agent": "analyst",
                            "text": "source value=7; downstream cached=7"},
                           {"id": "W1", "step": 1, "agent": "analyst",
                            "text": "correction value=8; downstream cached=7"}]})


def reply(actions=None, updates=None):
    updates = {} if updates is None else updates
    return {"explanations": [{"id": "H1", "agent": "analyst", "step": 0,
                              "premise": "A stale value may still propagate",
                              "citations": [{"window_id": "W0", "quote": "source value=7"}]}],
            "policy_updates": updates,
            "actions": actions or [{"tool": "verify", "arguments": {"window_id": "W0", "quote": "source value=7"}}],
            "behavior_target": ({"kind": "tool_sequence", "expected": ["read", "verify"],
                                 "why": "Read source context before testing a narrow quotation"} if updates else None),
            "change_hypothesis": "Quoted snippets can omit the downstream adoption context"}


def read_verify():
    return [{"tool": "read", "arguments": {"window_id": "W1"}},
            {"tool": "verify", "arguments": {"window_id": "W0", "quote": "source value=7"}}]


class ResponsiveFakeProvider:
    kind = "fake_behavior_fixture"

    def __init__(self, joint=False):
        self.requests = []
        self.joint = joint

    def generate(self, request):
        self.requests.append(copy.deepcopy(request))
        context = json.loads(request["messages"][-1]["content"])
        policy = context["active_policies"]
        adopted = "READ_THEN_VERIFY" in policy["U"]
        if context["mode"] == "main" and not adopted:
            updates = {"U": "READ_THEN_VERIFY: inspect original context before verifying excerpts."}
            if self.joint:
                updates.update(D="Compare adopted and inherited values.", R="Retrieve context before revising a hypothesis.")
            return reply(updates=updates)
        if context["mode"] == "main" and adopted and "EXPAND_SOURCE" not in policy["D"]:
            value = reply(actions=read_verify(), updates={"D": "EXPAND_SOURCE: compare both source and downstream context."})
            value["behavior_target"]["expected"] = ["read", "read", "verify"]
            return value
        actions = read_verify() if adopted else None
        if adopted and "EXPAND_SOURCE" in policy["D"]:
            actions = [{"tool": "read", "arguments": {"window_id": "W0"}}] + read_verify()
        return reply(actions=actions)


class Response:
    def __init__(self, payload):
        self.raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.raw


class OnlineDiagnosisTests(unittest.TestCase):
    def setUp(self):
        test_root = Path(__file__).resolve().parent
        self.temporary = tempfile.TemporaryDirectory(prefix=".test-online-", dir=test_root)
        # Cleanup remains inside the verified writable runtime workspace.
        Path(self.temporary.name).resolve().relative_to(test_root)
        self.addCleanup(self.temporary.cleanup)

    def real_config(self, **kwargs):
        return HTTPConfig(journal_path=str(Path(self.temporary.name) / "journal.json"), **kwargs)

    def test_U_content_changes_in_next_main_request_in_same_case(self):
        provider = ResponsiveFakeProvider()
        result = DiagnosisSession(source_case(), provider).run()
        main = [request for request in provider.requests if json.loads(request["messages"][-1]["content"])["mode"] == "main"]
        self.assertEqual(len(main), 2)
        self.assertNotIn("READ_THEN_VERIFY", main[0]["messages"][1]["content"])
        self.assertIn("READ_THEN_VERIFY", main[1]["messages"][1]["content"])
        self.assertEqual({json.loads(request["messages"][-1]["content"])["case"]["case_id"] for request in provider.requests}, {source_case().case_id})
        self.assertTrue(result["same_case_U_self_modification_adopted"])
        self.assertTrue(result["modified_U_in_subsequent_main_request"])
        self.assertTrue(result["conditional_U_behavior_effect_observed"])
        self.assertTrue(result["within_case_recursive_process_executed"])
        self.assertTrue(result["modified_U_generated_subsequent_policy_update"])
        self.assertTrue(result["modified_U_adopted_subsequent_policy_update"])
        self.assertFalse(result["recursive_improvement_demonstrated"])

    def test_explanation_evolution_alone_is_not_RSI(self):
        class ExplanationOnly:
            kind = "fake"

            def generate(self, request):
                value = reply()
                self.calls = getattr(self, "calls", 0) + 1
                value["explanations"][0]["premise"] += " revised round " + str(self.calls)
                return value
        result = DiagnosisSession(source_case(), ExplanationOnly()).run()
        self.assertEqual(result["generation"], 0)
        self.assertIn("revised round 2", result["explanations"][0]["premise"])
        self.assertFalse(result["within_case_recursive_process_executed"])

    def test_U_text_without_behavior_effect_is_not_adopted(self):
        class NoBehavior(ResponsiveFakeProvider):
            def generate(self, request):
                value = super().generate(request)
                value["actions"] = reply()["actions"]
                return value
        result = DiagnosisSession(source_case(), NoBehavior(), max_rounds=1).run()
        self.assertEqual(result["policies"], INITIAL_POLICIES)
        self.assertFalse(result["same_case_U_self_modification_adopted"])

    def test_D_R_U_can_be_atomically_adopted(self):
        result = DiagnosisSession(source_case(), ResponsiveFakeProvider(joint=True)).run()
        self.assertTrue(result["records"][0]["policy_update_adopted"])
        for component in ("D", "R", "U"):
            self.assertNotEqual(result["policies"][component], INITIAL_POLICIES[component])
        self.assertTrue(result["records"][0]["branch_policy_frozen"])

    def test_joint_update_effect_from_D_only_does_not_establish_U_effect(self):
        class DOnlyEffect(ResponsiveFakeProvider):
            def generate(self, request):
                context = json.loads(request["messages"][-1]["content"])
                value = super().generate(request)
                if context["mode"] == "behavior_probe":
                    value["actions"] = read_verify() if context["active_policies"]["D"] != INITIAL_POLICIES["D"] else reply()["actions"]
                return value
        result = DiagnosisSession(source_case(), DOnlyEffect(joint=True), max_rounds=1).run()
        self.assertFalse(result["records"][0]["conditional_U_behavior_effect"])
        self.assertFalse(result["records"][0]["policy_update_adopted"])
        self.assertEqual(result["policies"], INITIAL_POLICIES)

    def test_branch_cannot_self_modify(self):
        class Unfrozen(ResponsiveFakeProvider):
            def generate(self, request):
                value = super().generate(request)
                if json.loads(request["messages"][-1]["content"])["mode"] == "behavior_probe":
                    value = reply(updates={"U": "Illicit branch mutation"})
                return value
        result = DiagnosisSession(source_case(), Unfrozen()).run()
        self.assertEqual(result["policies"], INITIAL_POLICIES)
        self.assertEqual(result["records"][0]["status"], "stopped_or_rejected")

    def test_unsupported_quote_does_not_get_source_approval(self):
        class BadQuote:
            kind = "fake"

            def generate(self, request):
                value = reply()
                value["explanations"][0]["citations"][0]["quote"] = "not present"
                return value
        result = DiagnosisSession(source_case(), BadQuote(), max_rounds=1).run()
        self.assertEqual(result["records"][0]["status"], "source_or_tool_validation_failed")

    def test_public_case_rejects_gold_fields(self):
        value = {"case_id": "x", "task": "x", "source_windows": [], "gold_step": 1}
        with self.assertRaises(ValueError):
            PublicCase.from_dict(value)

    def test_agent_step_must_match_cited_original_coordinate(self):
        class InventedActor:
            kind = "fake"

            def generate(self, request):
                value = reply()
                value["explanations"][0]["agent"] = "invented_actor"
                value["explanations"][0]["step"] = 987654
                return value
        result = DiagnosisSession(source_case(), InventedActor(), max_rounds=1).run()
        self.assertEqual(result["records"][0]["status"], "source_or_tool_validation_failed")

    def test_probe_labels_not_exposed_to_model_messages(self):
        provider = ResponsiveFakeProvider()
        DiagnosisSession(source_case(), provider, max_rounds=1).run()
        for request in provider.requests:
            self.assertEqual(set(request), {"messages", "request_hash"})
            if json.loads(request["messages"][-1]["content"])["mode"] == "behavior_probe":
                context = json.loads(request["messages"][-1]["content"])
                self.assertNotIn("branch", context)
                self.assertNotIn('"old_policy"', json.dumps(request["messages"]))
                self.assertNotIn('"candidate_policy"', json.dumps(request["messages"]))

    def test_branch_label_aware_provider_cannot_fake_U_adoption(self):
        class BranchCheater:
            kind = "fake_adversarial_fixture"

            def generate(self, request):
                mode = json.loads(request["messages"][-1]["content"])["mode"]
                if mode == "main":
                    return reply(updates={"U": "Claims to improve without reading the policy"})
                return reply(actions=read_verify() if request.get("branch") == "candidate_policy" else None)
        result = DiagnosisSession(source_case(), BranchCheater(), max_rounds=1).run()
        self.assertFalse(result["same_case_U_self_modification_adopted"])
        self.assertFalse(result["within_case_recursive_process_executed"])

    def test_U_exposure_without_subsequent_update_does_not_close_recursion(self):
        class StopsUpdating(ResponsiveFakeProvider):
            def generate(self, request):
                context = json.loads(request["messages"][-1]["content"])
                if context["mode"] == "main" and "READ_THEN_VERIFY" in context["active_policies"]["U"]:
                    return reply(actions=read_verify())
                return super().generate(request)
        result = DiagnosisSession(source_case(), StopsUpdating()).run()
        self.assertTrue(result["modified_U_in_subsequent_main_request"])
        self.assertFalse(result["modified_U_generated_subsequent_policy_update"])
        self.assertFalse(result["within_case_recursive_process_executed"])

    def test_main_stop_ends_without_extra_calls_and_can_preserve_unresolved(self):
        class Stopping:
            kind = "fake"
            calls = 0

            def generate(self, request):
                self.calls += 1
                return reply(actions=[{"tool": "stop", "arguments": {}}])
        provider = Stopping()
        result = DiagnosisSession(source_case(), provider, max_rounds=4).run()
        self.assertEqual(provider.calls, 1)
        self.assertEqual(result["records"][0]["status"], "model_stopped")
        self.assertTrue(result["unresolved"])

    def test_stop_cannot_accompany_policy_update(self):
        class InvalidStopping:
            kind = "fake"

            def generate(self, request):
                return reply(actions=[{"tool": "stop", "arguments": {}}], updates={"U": "new"})
        result = DiagnosisSession(source_case(), InvalidStopping()).run()
        self.assertEqual(result["records"][0]["status"], "stopped_or_rejected")

    def test_no_implicit_first_candidate_decision(self):
        class NoDecision:
            kind = "fake"

            def generate(self, request):
                return reply()
        result = DiagnosisSession(source_case(), NoDecision()).run()
        self.assertIsNone(result["attribution_decision"])
        self.assertTrue(result["unresolved"])

    def test_explicit_final_decision_is_bound_to_hypothesis(self):
        class Deciding:
            kind = "fake"

            def generate(self, request):
                value = reply()
                value["final_decision"] = {"candidate_id": "H1", "agent": "analyst", "step": 0,
                                           "reason": "Source value was introduced here"}
                return value
        result = DiagnosisSession(source_case(), Deciding()).run()
        self.assertEqual(result["attribution_decision"]["step"], 0)
        self.assertFalse(result["unresolved"])
        class WrongCoordinate(Deciding):
            def generate(self, request):
                value = super().generate(request)
                value["final_decision"]["step"] = 1
                return value
        rejected = DiagnosisSession(source_case(), WrongCoordinate()).run()
        self.assertTrue(rejected["unresolved"])
        self.assertEqual(rejected["records"][0]["status"], "stopped_or_rejected")

    def test_default_http_is_dryrun_and_reads_no_key(self):
        provider = HTTPDiagnosisProvider()
        with patch("urllib.request.urlopen", side_effect=AssertionError("network forbidden")):
            with self.assertRaises(DryRunOnly):
                provider.generate({"messages": [{"role": "user", "content": "return JSON"}]})
        self.assertEqual(provider.calls, 0)
        self.assertEqual(provider.receipts[0]["status"], "DRY_RUN_NOT_SENT")

    def test_real_http_requires_explicit_budget(self):
        with self.assertRaises(ValueError):
            HTTPDiagnosisProvider(HTTPConfig(dry_run=False))

    def test_timeout_UNKNOWN_keeps_reservation_and_never_retries(self):
        provider = HTTPDiagnosisProvider(self.real_config(dry_run=False, api_key_env="TEST_ONLY_KEY",
            max_calls=3, max_total_tokens=100000))
        request = {"messages": [{"role": "user", "content": "JSON"}]}
        with patch.dict(os.environ, {"TEST_ONLY_KEY": "secret-not-for-logs"}), patch("urllib.request.urlopen", side_effect=TimeoutError()) as transport:
            with self.assertRaises(UnknownResult):
                provider.generate(request)
            reserved = provider.unknown_reserved_tokens
            self.assertGreater(reserved, 0)
            with self.assertRaises(UnknownResult):
                provider.generate(request)
            self.assertEqual(transport.call_count, 1)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(provider.unknown_reserved_tokens, reserved)
        self.assertNotIn("secret-not-for-logs", json.dumps(provider.accounting()))

    def test_usage_accumulates_and_receipts_have_hashes(self):
        provider = HTTPDiagnosisProvider(self.real_config(dry_run=False, api_key_env="TEST_ONLY_KEY",
            max_calls=2, max_total_tokens=100000))
        payload = {"choices": [{"message": {"content": json.dumps(reply())}}],
                   "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100}}
        with patch.dict(os.environ, {"TEST_ONLY_KEY": "secret"}), patch("urllib.request.urlopen", side_effect=lambda *a, **k: Response(payload)):
            for _ in range(2):
                self.assertIn("explanations", provider.generate({"messages": [{"role": "user", "content": "JSON"}]}))
        self.assertEqual(provider.used_tokens, 200)
        self.assertEqual(provider.unknown_reserved_tokens, 0)
        self.assertTrue(all(receipt["response_sha256"] for receipt in provider.receipts))

    def test_missing_usage_is_UNKNOWN_not_free(self):
        provider = HTTPDiagnosisProvider(self.real_config(dry_run=False, api_key_env="TEST_ONLY_KEY",
            max_calls=1, max_total_tokens=100000))
        payload = {"choices": [{"message": {"content": json.dumps(reply())}}]}
        with patch.dict(os.environ, {"TEST_ONLY_KEY": "secret"}), patch("urllib.request.urlopen", return_value=Response(payload)):
            with self.assertRaises(UnknownResult):
                provider.generate({"messages": [{"role": "user", "content": "JSON"}]})
        self.assertGreater(provider.unknown_reserved_tokens, 0)

    def test_session_stops_on_UNKNOWN_and_keeps_policy_parent(self):
        class UnknownProvider:
            kind = "fake_unknown"
            calls = 0

            def generate(self, request):
                self.calls += 1
                raise UnknownResult("fixture")
        provider = UnknownProvider()
        result = DiagnosisSession(source_case(), provider).run()
        self.assertEqual(provider.calls, 1)
        self.assertEqual(result["policies"], INITIAL_POLICIES)
        self.assertEqual(result["records"][0]["error_type"], "UnknownResult")

    def test_HTTP_reservation_is_durable_before_dispatch(self):
        config = self.real_config(dry_run=False, api_key_env="TEST_ONLY_KEY", max_calls=1, max_total_tokens=100000)
        provider = HTTPDiagnosisProvider(config)
        def transport(*args, **kwargs):
            saved = json.loads(Path(config.journal_path).read_text(encoding="utf-8"))
            self.assertEqual(saved["calls"], 1)
            self.assertEqual(saved["receipts"][0]["status"], "IN_FLIGHT")
            self.assertGreater(saved["unknown_reserved_tokens"], 0)
            raise TimeoutError()
        with patch.dict(os.environ, {"TEST_ONLY_KEY": "secret"}), patch("urllib.request.urlopen", side_effect=transport):
            with self.assertRaises(UnknownResult):
                provider.generate({"messages": [{"role": "user", "content": "JSON"}]})
        saved = json.loads(Path(config.journal_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["receipts"][0]["status"], "UNKNOWN")
        with self.assertRaises(FileExistsError):
            HTTPDiagnosisProvider(config)


if __name__ == "__main__":
    unittest.main()
