import json
import unittest

import deploy as d


class NativeCitationTests(unittest.TestCase):
    def test_escaped_quote_and_supplementary_unicode_map_to_original_ledger(self):
        value='  verify "δ" 🔭 now  '
        raw=d.x.p.rule.LEDGER+json.dumps({"next_speaker":{"answer":"Worker"},"is_request_satisfied":{"answer":False},
                                          "instruction_or_question":{"answer":value}},ensure_ascii=True)
        h=[dict(role=d.x.p.rule.THOUGHT,content=raw),dict(role="Orchestrator (-> Worker)",content=value.strip()),
           dict(role="Worker",content="Verified.")]
        chain,=d.x.p.rule.transfers(h)
        ep=d.x.rule.groups(h,[chain])["Orchestrator","delegation_author"][0]
        term='"δ" 🔭'
        a=ep.own.index(term)
        l,r=d.original_span(h,ep,0,(a,a+len(term)))
        self.assertEqual(json.loads('"'+raw[l:r]+'"'),term)
        l,r=d.original_span(h,ep,1,(a,a+len(term)))
        self.assertEqual(h[1]["content"][l:r],term)

    def test_stdout_marker_and_program_fence_are_outside_token_span(self):
        h=[dict(name="Calc",content="Draft\n\x60\x60\x60python\nprint(287)\n\x60\x60\x60"),
           dict(name="Computer_terminal",content="exitcode: 0 (execution succeeded)\nCode output:\n   287 \n")]
        groups=d.x.observed({"history":h})
        for eps in groups.values():
            ep,=eps
            a=ep.own.index("287")
            l,r=d.original_span(h,ep,ep.step,(a,a+3))
            self.assertEqual(h[ep.step]["content"][l:r],"287")


if __name__=="__main__":
    unittest.main()
