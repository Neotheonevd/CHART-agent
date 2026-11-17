from context import *
import unittest


class ContextTests(unittest.TestCase):
    def make(self, history, excerpts=None):
        payload = dict(step_catalog=[dict(step=i, speaker='agent') for i in range(len(history))],
                       original_events=excerpts or [], terminal_observations={},
                       task='task', reference_task_answer='answer', incumbent=dict(step=0, reason='hypothesis'))
        return dict(messages=[dict(role='system', content='original prompt'), dict(role='user', content=json.dumps(payload))])

    def test_adds_unseen_step_and_middle_without_changing_original_fields(self):
        history = [dict(content='HEADmiddleTAIL'), dict(content='unseen')]
        req = self.make(history, [dict(step=0, excerpts=[dict(text='HEAD'), dict(text='TAIL')])])
        changed, report = augment(req, history, lambda request: len(json.dumps(request)))
        added = json.loads(changed['messages'][1]['content'])['additional_original_windows']
        self.assertEqual(added[0]['step'], 1)
        self.assertEqual({x['text'] for x in added}, {'middle', 'unseen'})
        self.assertEqual(report['newly_visible_steps'], [1])

    def test_exactly_covered_short_trace_stays_identical(self):
        history = [dict(content='short')]
        req = self.make(history, [dict(step=0, excerpts=[dict(text='short')])])
        changed, report = augment(req, history, lambda request: len(json.dumps(request)))
        self.assertEqual(req, changed)
        self.assertFalse(report['changed'])

    def test_budget_and_per_step_distribution(self):
        history = [dict(content='a'*200000), dict(content='b'*3000), dict(content='c'*3000)]
        req = self.make(history)
        changed, report = augment(req, history, lambda request: len(json.dumps(request)))
        added = json.loads(changed['messages'][1]['content'])['additional_original_windows']
        self.assertEqual([x['step'] for x in added[:3]], [0, 1, 2])
        self.assertLessEqual(report['reservation'], RESERVATION_CAP)
        self.assertGreater(report['added_chars'], 0)

    def test_over_cap_parent_is_preserved_not_truncated(self):
        history = [dict(content='unseen')]
        req = self.make(history)
        changed, report = augment(req, history, lambda request: RESERVATION_CAP+1)
        self.assertEqual(req, changed)
        self.assertFalse(report['changed'])


if __name__ == '__main__':
    unittest.main()
