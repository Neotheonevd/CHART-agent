"""Ensure altered control/prepared requests cannot leak into paid dispatch."""
import unittest
import tempfile
from study import *


class RecordingGate:
    def __init__(self, bank):
        self.bank, self.invalid_bank, self.calls = bank, {}, []

    def generate(self, folder, request, output):
        self.calls.append((folder, request))
        return {}


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = build()

    def setUp(self):
        self.old = dict(messages=[dict(role='system', content='Return JSON.'), dict(role='user', content='Original public input')])
        self.new = copy.deepcopy(self.old)
        self.new['messages'][1]['content'] += ' Prepared extra original source.'
        self.old_key, self.new_key = request_hash(self.rt, self.old), request_hash(self.rt, self.new)
        self.manifest = dict(parent_slots={'changed/'+s: self.old_key for s in STAGES},
                             parent_bank_hashes=[self.old_key], changed_cases=['changed'], proposal_hashes={'changed': self.new_key})
        self.inner = RecordingGate({self.old_key: ({}, 10, 'original')})
        self.gate = BoundaryGate(self.rt, self.inner, self.manifest)

    def test_modified_control_has_no_live_fallback(self):
        with self.assertRaises(AssertionError):
            self.gate.generate(Path('changed/parent/before'), self.new)
        self.assertFalse(self.inner.calls)

    def test_candidate_first_input_must_match_prepared_wire(self):
        with self.assertRaises(AssertionError):
            self.gate.generate(Path('changed/context/before'), self.old)
        self.assertFalse(self.inner.calls)

    def test_candidate_downstream_still_requires_source_stage_order(self):
        with self.assertRaises(AssertionError):
            self.gate.generate(Path('changed/context/after'), self.new)
        self.assertFalse(self.inner.calls)

    def test_same_stage_cannot_be_dispatched_twice(self):
        self.gate.generate(Path('changed/context/before'), self.new)
        with self.assertRaises(AssertionError):
            self.gate.generate(Path('changed/context/before'), self.new)
        self.assertEqual(len(self.inner.calls), 1)

    def test_unchanged_candidate_requires_original_hash_at_all_stages(self):
        self.manifest['changed_cases'] = []
        with self.assertRaises(AssertionError):
            self.gate.generate(Path('changed/context/before'), self.new)
        self.assertFalse(self.inner.calls)

    def test_actual_case_budget_blocks_before_dispatch(self):
        with tempfile.TemporaryDirectory(prefix='who_context_budget_', dir=ROOT / 'runs') as tmp:
            budget = CaseBudget(self.rt, self.gate)
            budget.tokens = 199999
            with self.assertRaises(RuntimeError):
                budget.generate(Path(tmp) / 'changed/context/before', self.new)
            self.assertFalse(self.inner.calls)


if __name__ == '__main__':
    unittest.main()
