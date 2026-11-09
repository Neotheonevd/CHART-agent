import unittest

from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.ledger_program_seed import ledger_program


class RevisionAPI:
    public_methods = {'ask', 'budget'}

    def __init__(self, calls=10):
        self.calls = calls
        self.requests = []

    def budget(self):
        return {'model_calls': self.calls, 'replays': 20, 'diagnostic_queries': 4}

    def ask(self, system, payload):
        self.requests.append(payload)
        return {'edits': [], 'defect': '', 'expected_observation': ''}


def context():
    return {'phase': 'repair', 'process_summary': {
        'method_checkpoints': [
            {'best_error_before': 2, 'best_error_after': 2},
            {'best_error_before': 2, 'best_error_after': 2}],
        'revision_evidence': {'frontier_invocations': 0,
                              'frontier_attempts': 2,
                              'empty_frontier_attempts': 2,
                              'procedure_contract_failures': []}},
        'source': evidence_program().source, 'trials': [], 'task_input': {},
        'allowed_edit_scope': 'task_or_meta', 'scoped_edit_contract': ''}


class EvidenceRevisionGateTests(unittest.TestCase):
    def test_executed_empty_frontier_can_trigger_affordable_revision(self):
        api = RevisionAPI()
        evidence_program().run('revise', context(), api)
        self.assertEqual(len(api.requests), 1)
        self.assertEqual(api.requests[0]['evidence']['empty_frontier_attempts'], 2)

    def test_unexecuted_frontier_or_unaffordable_revision_still_defers(self):
        ctx = context()
        ctx['process_summary']['revision_evidence']['frontier_attempts'] = 0
        api = RevisionAPI()
        evidence_program().run('revise', ctx, api)
        self.assertEqual(api.requests, [])
        api = RevisionAPI(calls=6)
        evidence_program().run('revise', context(), api)
        self.assertEqual(api.requests, [])

    def test_legacy_gate_is_preserved(self):
        api = RevisionAPI(calls=20)
        ledger_program().run('revise', context(), api)
        self.assertEqual(api.requests, [])


if __name__ == '__main__':
    unittest.main()
