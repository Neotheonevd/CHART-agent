from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import coordinate_binding as r


def wire(text,stop="length"):
    return dict(choices=[dict(finish_reason=stop,message={"content":text})])


class CoordinateTests(unittest.TestCase):
    def test_truncation_must_follow_two_complete_fields_and_one_actual_sentence(self):
        text='{"agent":"Reviewer","step":4,"reason":"The Reviewer adopted \\"option B\\". Further cons'
        self.assertEqual(r.prefix(wire(text)),dict(agent="Reviewer",step=4,reason='The Reviewer adopted "option B".'))
        for value in (text[:26],text.split("Further")[0].replace(". ",""),text.replace('"step":4','"step":"4"'),
                      text.replace('"step":4','"step":4,"step":2'),text+'"}'):
            self.assertIsNone(r.prefix(wire(value)))
        self.assertIsNone(r.prefix(wire(text,"stop")))

    def test_accountability_uses_the_real_speaker_of_the_cited_action(self):
        history=[{"content":"The published Red Delta catalog was accepted."},{"content":"COMPLETED."}]
        cards={0:{"recorded_speaker":"Domain_Expert"},1:{"recorded_speaker":"Computer_terminal"}}
        seed=dict(agent="Computer_terminal",step=0,reason='The Domain Expert accepted the "Red Delta catalog" without checking.')
        views=r.local(history,cards,seed)
        self.assertFalse(r.bound(seed,cards))
        self.assertEqual((views["local"]["agent"],views["local"]["step"]),("Domain_Expert",0))
        self.assertIsNone(views["restored"])
        self.assertTrue(views["local"]["supported"])

    def test_missing_view_does_not_duplicate_a_vote_or_overrule_supported_disagreement(self):
        def v(s,supported=True):
            return dict(agent="Verifier",step=s,supported=supported)
        local=dict(local=v(5),restored=None,step_owner=None)
        self.assertIsNone(r.choose("require_agreement",local,[v(6)]))
        self.assertEqual(r.choose("full",local,[v(6)])["step"],5)
        self.assertEqual(r.choose("full",local,[v(6),v(6,False)])["step"],6)
        self.assertIsNone(r.choose("independent_only",local,[v(5),v(6)]))


if __name__=="__main__":
    unittest.main()
