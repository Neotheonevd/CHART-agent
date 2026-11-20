import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import action_transfers as r


def event(role, content):
    return dict(role=role, content=content)


def dispatch(payload="Look up batch 381.", dest="WebSurfer"):
    ledger = {"is_request_satisfied": {"answer": False}, "next_speaker": {"answer": dest},
              "instruction_or_question": {"reason": payload, "answer": payload}}
    return [event(r.THOUGHT, r.LEDGER+"\n"+json.dumps(ledger)), event("Orchestrator (-> "+dest+")", payload),
            event(r.THOUGHT, "Next speaker "+dest), event(dest, "Batch 381 was returned.")]


def program(number):
    return [event("Analyst", "\x60\x60\x60python\nprint("+str(number)+")\n\x60\x60\x60"),
            event("Computer_terminal", f"exitcode: 0 (execution succeeded)\nCode output: \n{number}\n")]


class TransferTests(unittest.TestCase):
    def test_source_binds_exact_answer_field_despite_escaped_or_repeated_text(self):
        hist = dispatch('Look up the "Delta" batch.')
        chain, = r.transfers(hist)
        left, right = chain.span
        raw = hist[0]["content"]
        self.assertEqual(json.loads(raw[left:right]), hist[1]["content"])
        self.assertGreater(left, raw.rindex('"answer":'))
        self.assertEqual((chain.source, chain.delivery, chain.notice, chain.reply), (0, 1, 2, 3))

    def test_changed_instruction_recipient_and_shadow_keys_are_rejected(self):
        cases = [dispatch() for _ in range(3)]
        cases[0][1]["content"] += " Use a different source."
        cases[1][1]["role"] = "Orchestrator (-> Assistant)"
        cases[2][0]["content"] = cases[2][0]["content"].replace('"next_speaker":', '"next_speaker": {}, "next_speaker":')
        for hist in cases:
            self.assertEqual(r.transfers(hist), [])

    def test_notice_is_neither_the_directive_nor_the_reply(self):
        h = dispatch()
        for who, reason, expected in (("Orchestrator", "It instructed the worker to check batch 381.", 1),
                                      ("Orchestrator", "It decided that batch 381 was relevant.", 0),
                                      ("WebSurfer", "It returned a result for batch 381.", 3)):
            p = r.evidence(h, "", dict(agent=who, step=2, reason=reason), r.transfers(h))
            self.assertEqual(r.select(p, "full")["step"], expected)
        h[3]["role"] = "Unrelated"
        self.assertIsNone(r.transfers(h)[0].reply)
        p = r.evidence(h, "", dict(agent="WebSurfer", step=2, reason="It returned batch 381."), r.transfers(h))
        self.assertIsNone(r.select(p, "full"))

    def test_completed_requires_positive_ledger_and_real_termination(self):
        d = {"is_request_satisfied": {"answer": True, "reason": "All tasks done."}}
        h = [event(r.THOUGHT, r.LEDGER+json.dumps(d)), event(r.THOUGHT, "Request satisfied."),
             event("Orchestrator (termination condition)", "Finished.")]
        p = r.evidence(h, "", dict(agent="Orchestrator", step=2, reason="It terminated prematurely."), r.transfers(h))
        self.assertEqual(r.select(p, "full")["step"], 0)
        h[1]["content"] = "Still working."
        self.assertEqual(r.transfers(h), [])

    def test_find_writer_of_value_reappearing_in_actual_output(self):
        h = [event("Analyst", "I will estimate the amount.")] + program(381)
        s = dict(agent="Analyst", step=0, reason="It printed 381 instead of 459.")
        p = r.evidence(h, "Estimate the amount.", s, r.transfers(h))
        self.assertEqual(r.select(p, "full")["step"], 1)
        self.assertIsNone(r.select(p, "local_only"))
        self.assertIsNone(r.select(r.evidence(h, "Is the amount 381?", s, r.transfers(h)), "full"))
        h[2]["content"] = "exitcode: 0 (execution succeeded)\nCode output:\n459"
        self.assertIsNone(r.select(r.evidence(h, "", s, r.transfers(h)), "full"))

    def test_abstains_when_two_sources_emit_same_value_or_when_local_and_remote_conflict(self):
        h = program(381)+program(381)
        s = dict(agent="Analyst", step=3, reason="It supplied 381.")
        p = r.evidence(h, "", s, r.transfers(h))
        self.assertIsNone(r.select(p, "full"))
        self.assertEqual(r.select(p, "local_only")["step"], 2)
        h = program(234)+program(381)
        s["step"] = 0
        p = r.evidence(h, "", s, r.transfers(h))
        self.assertEqual(r.select(p, "state_only")["step"], 2)
        self.assertIsNone(r.select(p, "full"))

    def test_no_execution_edge_from_bare_code_or_nonadjacent_exit(self):
        h = program(381)
        self.assertFalse(r.transfers([h[0], event("Observer", "FYI"), h[1]]))
        self.assertFalse(r.transfers([h[0], event("Computer_terminal", "381")]))
        self.assertFalse(r.transfers([event("Analyst", h[0]["content"]+"\n"+h[0]["content"]), h[1]]))


if __name__ == "__main__":
    unittest.main()
