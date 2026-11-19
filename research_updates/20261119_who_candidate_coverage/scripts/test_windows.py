import json
import unittest

import windows


class OriginalEvidenceTests(unittest.TestCase):
    def setUp(self):
        repeated = "The client requested an updated invoice containing quantity 37. " * 9
        self.history = [dict(name="first",content=repeated),dict(name="reader",content="Received invoice 37 and used quantity 73 for the actual charge."),
                        dict(name="customer",content="The invoice containing quantity 73 was declined.")]
        self.payload = dict(task="Charge quantity 37 on the invoice.",reference_task_answer="",
            incumbent={"step":0},step_catalog=[dict(step=i,speaker=e["name"]) for i,e in enumerate(self.history)],
            original_events=[dict(step=0,speaker="first",excerpts=[dict(id="0a",text=repeated[:550]),dict(id="0b",text=repeated[-550:])])],
            terminal_observations={"t2":dict(step=2,speaker="customer",text=self.history[2]["content"])})
        self.req = dict(messages=[dict(role="system",content="Fixed"),dict(role="user",content=json.dumps(self.payload,ensure_ascii=False))])

    def test_conserve_interval_and_add_missing_event(self):
        request,note=windows.extend(self.req,self.history,"linked")
        next_payload=json.loads(request["messages"][-1]["content"])
        spans=windows.visible(next_payload,self.history)
        self.assertEqual(spans[0],[(0,len(self.history[0]["content"]))])
        self.assertEqual(spans[1],[(0,len(self.history[1]["content"]))])
        self.assertEqual(next_payload["terminal_observations"],self.payload["terminal_observations"])
        self.assertLessEqual(windows.cost(request),windows.cost(self.req))
        self.assertEqual(note["after_visible_steps"]-note["before_visible_steps"],1)

    def test_fold_only_cannot_add_or_relocate_evidence(self):
        request,note=windows.extend(self.req,self.history,"fold")
        self.assertEqual(windows.visible(json.loads(request["messages"][-1]["content"]),self.history),
                         windows.visible(self.payload,self.history))
        self.assertLess(note["after_bytes"],note["before_bytes"])
        self.assertFalse(note["added"])

    def test_equal_nonoverlapping_passages_keep_two_positions(self):
        self.history[0]["content"]="abcdefghij" + "-"*600 + "abcdefghij"
        self.payload["original_events"][0]["excerpts"]=[dict(id="0a",text="abcdefghij"),dict(id="0b",text="abcdefghij")]
        self.req["messages"][-1]["content"]=json.dumps(self.payload,ensure_ascii=False)
        request,note=windows.extend(self.req,self.history,"linked")
        self.assertEqual(request,self.req)
        self.assertEqual(note["duplicate_chars"],0)


if __name__=="__main__":
    unittest.main()
