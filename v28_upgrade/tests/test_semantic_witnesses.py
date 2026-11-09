import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from audit_semantic_witnesses import (GOAL_CLAIM, ROAMING_CLAIM, SPECS, audit_data,
                                      audit_run, digest, pair_fact)


SOURCE = '''def improve(ctx, api):
    return ctx["incumbent"]["proposal"]
def revise(ctx, api):
    return {"source":None}
'''
PROGRAM_HASH = hashlib.sha256(SOURCE.encode()).hexdigest()
FUNCTION_HASH = hashlib.sha256(ast.dump(ast.parse(SOURCE).body[0], include_attributes=False).encode()).hexdigest()


def action(name):
    return {'requestor': 'user', 'name': name, 'arguments': {}}


def receipt(plan, deficit=2, *, sensor='Data Roaming Enabled: No'):
    return {'phase': 'repair', 'proposal_id': digest({'fixture': plan}),
            'proposal': {'changes': copy.deepcopy(plan)},
            'outcome': {'success': False, 'absolute_error': deficit, 'errors': [],
                        'interventions_executed': copy.deepcopy(plan),
                        'tool_results': [{'mutating': True, 'result': 'fixture real-result shape'} for _ in plan],
                        'public_diagnostics': {'check_network_status': sensor}}}


def fixture(which=0):
    spec = copy.deepcopy(SPECS[which])
    index = spec['record_index']
    records = [{'stage': 'unused_fixture'} for _ in range(index + 1)]
    if which == 0:
        plan = [action('toggle_roaming'), action('other_state_change')]
        known = receipt(plan)
        records[11] = {'stage': 'actual_evaluation', 'program_hash': PROGRAM_HASH,
                       'mode': 'live_improvement', 'receipt': copy.deepcopy(known)}
        payload = {'task_input': {'initial_diagnostics': {'check_network_status': 'Data Roaming Enabled: Yes'}},
                   'incumbent': receipt([]), 'trials': [copy.deepcopy(known)]}
        reason = ROAMING_CLAIM
        invocation = 23
    else:
        plan = [action('state_change')]
        base, known = receipt([]), receipt(plan)
        records[7] = {'stage': 'actual_evaluation', 'program_hash': PROGRAM_HASH,
                      'mode': 'live_improvement', 'receipt': copy.deepcopy(base)}
        records[8] = {'stage': 'actual_evaluation', 'program_hash': PROGRAM_HASH,
                      'mode': 'live_improvement', 'receipt': copy.deepcopy(known)}
        payload = {'task_input': {}, 'incumbent': copy.deepcopy(base),
                   'trials': [copy.deepcopy(base), copy.deepcopy(known)],
                   'matched_action_effects': [pair_fact(base, known, 0)], 'new_action_test': {}}
        reason = GOAL_CLAIM
        invocation = 171
    records[invocation] = {'stage': 'program_execution', 'function': 'improve',
                           'function_hash': FUNCTION_HASH, 'program_hash': PROGRAM_HASH,
                           'mode': 'live_improvement'}
    candidates = [{} for _ in range(spec['candidate_index'] + 1)]
    candidates[spec['candidate_index']] = {'changes': copy.deepcopy(plan), 'reason': reason}
    records[index] = {'stage': 'live_improvement:ask', 'program_hash': PROGRAM_HASH,
                      'request': {'messages': [{'role': 'system', 'content': 'Act as the Repairer. Fixture request'},
                                               {'role': 'user', 'content': json.dumps(payload)}]},
                      'response': {'candidates': candidates}}
    return {'arm': 'strong_fixed', 'programs': {PROGRAM_HASH: SOURCE}, 'records': records}, spec


def change_payload(data, spec, update):
    record = data['records'][spec['record_index']]
    payload = json.loads(record['request']['messages'][1]['content'])
    update(payload)
    record['request']['messages'][1]['content'] = json.dumps(payload)


class SemanticWitnessTests(unittest.TestCase):
    def test_actual_known_opposite_state_is_bound_to_same_request_and_active_source(self):
        data, spec = fixture()
        before = copy.deepcopy(data)
        row = audit_data(data, spec)
        self.assertEqual((row['status'], row['kind']), ('verified', 'known_evidence_contradiction'))
        self.assertEqual(row['active_improve_function_hash'], FUNCTION_HASH)
        self.assertEqual(row['invocation_record_index'], 23)
        self.assertEqual(row['evidence']['known_receipt_source']['record_index'], 11)
        self.assertEqual(row['evidence']['known_sensor_quote'], 'Data Roaming Enabled: No')
        self.assertEqual(row['evidence']['initial_sensor_quote'], 'Data Roaming Enabled: Yes')
        self.assertEqual(data, before)

    def test_same_plan_receipt_must_be_visible_in_that_exact_request(self):
        data, spec = fixture()
        change_payload(data, spec, lambda p: p.update(trials=[]))
        self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')

    def test_action_order_or_incomplete_dirty_replay_blocks_credit(self):
        data, spec = fixture()
        data['records'][spec['record_index']]['response']['candidates'][2]['changes'].reverse()
        self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')
        for dirty_field in ('errors', 'interventions_executed', 'tool_results'):
            data, spec = fixture()
            def dirty(p):
                p['trials'][0]['outcome'][dirty_field] = ['bad'] if dirty_field == 'errors' else []
            change_payload(data, spec, dirty)
            self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')

    def test_archived_receipt_and_same_request_receipt_must_match(self):
        data, spec = fixture()
        data['records'][11]['receipt']['outcome']['public_diagnostics']['check_network_status'] = 'different raw value'
        self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')

    def test_wrong_actual_method_hash_is_integrity_failure(self):
        data, spec = fixture()
        data['records'][23]['function_hash'] = 'old-or-candidate-function'
        self.assertEqual(audit_data(data, spec)['status'], 'integrity_failure')

    def test_successful_plan_is_not_exported_as_a_failure_witness(self):
        data, spec = fixture()
        data['records'][11]['receipt']['outcome']['success'] = True
        change_payload(data, spec, lambda p: p['trials'][0]['outcome'].update(success=True))
        row = audit_data(data, spec)
        self.assertEqual(row['status'], 'inconclusive')
        self.assertNotIn('evidence', row)

    def test_zero_visible_pairs_only_support_a_bounded_credit_critique(self):
        data, spec = fixture(1)
        row = audit_data(data, spec)
        self.assertEqual((row['status'], row['kind']), ('verified', 'unsupported_goal_credit'))
        self.assertEqual(row['evidence']['verified_visible_pair_count'], 1)
        self.assertFalse(row['evidence']['visible_positive_witness_found'])
        self.assertIn('does not show that every action is ineffective', row['evidence']['interpretation'])

    def test_positive_visible_witness_or_ambiguous_claim_stays_inconclusive(self):
        data, spec = fixture(1)
        data['records'][8]['receipt']['outcome']['absolute_error'] = 1
        def positive(p):
            p['trials'][1]['outcome']['absolute_error'] = 1
            p['matched_action_effects'][0].update(goal_deficit_with=1, goal_deficit_reduction=1)
        change_payload(data, spec, positive)
        self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')
        data, spec = fixture(1)
        data['records'][spec['record_index']]['response']['candidates'][0]['reason'] = 'It is only a hypothesis that ' + GOAL_CLAIM
        self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')

    def test_effect_aggregate_needs_exact_clean_archived_pair(self):
        data, spec = fixture(1)
        data['records'][8]['receipt']['outcome']['interventions_executed'] = []
        self.assertEqual(audit_data(data, spec)['status'], 'inconclusive')

    def test_manifest_membership_and_hash_are_checked_and_failures_retained(self):
        scratch_root = (Path(__file__).resolve().parents[1] / 'studies').resolve()
        with tempfile.TemporaryDirectory(prefix='semantic_audit_test_', dir=scratch_root) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(scratch_root))
            manifest = {}
            for which in (0, 1):
                data, spec = fixture(which)
                relative = 'repair/' + spec['case_id'] + '/strong_fixed.json'
                path = root / relative
                path.parent.mkdir(parents=True)
                raw = json.dumps(data).encode()
                path.write_bytes(raw)
                manifest[relative.replace('/', '\\')] = hashlib.sha256(raw).hexdigest()
            (root / 'PREDICTIONS_FROZEN.json').write_text(json.dumps(manifest))
            result = audit_run(root)
            self.assertEqual(result['summary']['verified'], 2)
            path = root / ('repair/' + SPECS[0]['case_id'] + '/strong_fixed.json')
            path.write_bytes(path.read_bytes() + b' ')
            result = audit_run(root)
            self.assertEqual(len(result['witnesses']), 2)
            self.assertEqual(result['summary']['integrity_failures'], 1)
            self.assertEqual(result['summary']['verified'], 1)


if __name__ == '__main__':
    unittest.main()
