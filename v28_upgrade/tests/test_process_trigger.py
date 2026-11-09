import copy
import unittest

from v28_rsi.process_trigger import eligible_process_defects


ACTIVE = 'actual-improve-function-hash'
REVISER = 'actual-revise-function-hash'


def checkpoint(**changes):
    result = {'stage': 'method_checkpoint', 'mode': 'live_improvement',
              'improve_function_hash': ACTIVE, 'model_calls': 2,
              'fresh_task_evaluations': 0, 'new_diagnostic_queries': 0,
              'new_public_observations': 0, 'budget_exhausted': False,
              'best_error_before': 2, 'best_error_after': 2, 'actual_success': False}
    result.update(changes)
    return result


def execution_error(**changes):
    result = {'stage': 'program_execution', 'mode': 'live_improvement',
              'function': 'improve', 'function_hash': ACTIVE,
              'error_type': 'ValueError', 'error': 'Premise status is outside the schema enum'}
    result.update(changes)
    return result


class ProcessTriggerTests(unittest.TestCase):
    def test_healthy_33_observations_and_flat_goal_do_not_trigger(self):
        for observations in ([7, 5, 6], [4, 8, 5], [3, 8, 1], [4, 8, 8]):
            records = [checkpoint(new_public_observations=value, fresh_task_evaluations=3)
                       for value in observations]
            self.assertEqual(eligible_process_defects(records, ACTIVE), [])

    def test_real_current_schema_error_is_indexed_without_causal_answer(self):
        source = [checkpoint(), execution_error()]
        before = copy.deepcopy(source)
        result = eligible_process_defects(source, ACTIVE)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['record_indices'], [1])
        self.assertEqual(result[0]['function_hash'], ACTIVE)
        self.assertEqual(result[0]['evidence'][0]['error'], source[1]['error'])
        self.assertIn('not a causal conclusion', result[0]['scope'])
        self.assertNotIn('cause', result[0])
        self.assertEqual(source, before)
        result[0]['evidence'][0]['error'] = 'mutated returned copy'
        self.assertEqual(source, before)

    def test_validation_error_requires_actual_improve_hash(self):
        row = {'stage': 'proposal_validation_failure', 'improve_function_hash': ACTIVE,
               'failure_boundary': 'append_explanation', 'error_type': 'ValueError',
               'error': 'Unknown card_id', 'proposal': {'patch': {'card_id': 'not-existing'}}}
        self.assertEqual(len(eligible_process_defects([row], ACTIVE)), 1)
        self.assertEqual(eligible_process_defects([dict(row, improve_function_hash='candidate')], ACTIVE), [])
        row.pop('improve_function_hash')
        row['program_hash'] = ACTIVE
        self.assertEqual(eligible_process_defects([row], ACTIVE), [])

    def test_old_candidate_and_transport_or_resource_errors_do_not_trigger(self):
        rows = [execution_error(function_hash='candidate-function'),
                execution_error(error_type='ResourceLimit', error='Instruction ceiling'),
                execution_error(error_type='TimeoutError', error='request timed out'),
                execution_error(error_type='ValueError', error='HTTP 503'),
                execution_error(error_type='ValueError', error='Request previously UNKNOWN'),
                execution_error(error_type='ValueError', error='Normal budget stop'),
                execution_error(error_type='ConnectionError', error='connection reset')]
        self.assertEqual(eligible_process_defects(rows, ACTIVE), [])

    def test_reviser_errors_only_match_the_explicit_active_reviser(self):
        row = execution_error(function='revise', function_hash=REVISER, error_type='TypeError')
        self.assertEqual(eligible_process_defects([row], ACTIVE), [])
        self.assertEqual(len(eligible_process_defects([row], ACTIVE, REVISER)), 1)

    def test_current_reviser_generated_program_compiler_error_is_a_fact(self):
        row = execution_error(stage='program_contract_failure', function='revise',
                              function_hash=REVISER, error_type='ProgramError',
                              meta_executor_hash='actual-generator-program',
                              error='Import is outside the supported program syntax')
        result = eligible_process_defects([row], ACTIVE, REVISER)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['kind'], 'actual_current_generated_program_contract_error')
        self.assertEqual(result[0]['function_hash'], REVISER)
        self.assertEqual(result[0]['evidence'][0]['meta_executor_hash'], 'actual-generator-program')
        self.assertEqual(result[0]['record_indices'], [0])
        self.assertEqual(eligible_process_defects([dict(row, function_hash='old-candidate')], ACTIVE, REVISER), [])
        self.assertEqual(eligible_process_defects([row], ACTIVE), [])

    def test_complete_output_contract_failure_matches_actual_function(self):
        for function, function_hash in [('improve', ACTIVE), ('revise', REVISER)]:
            row = execution_error(stage='program_output_contract_failure', function=function,
                                  function_hash=function_hash, error_type='JSONDecodeError',
                                  error='Expecting property name enclosed in double quotes')
            result = eligible_process_defects([row], ACTIVE, REVISER)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['kind'], 'actual_current_output_contract_error')
            self.assertEqual(result[0]['function'], function)
            self.assertEqual(result[0]['function_hash'], function_hash)
            self.assertEqual(eligible_process_defects([dict(row, function_hash='old-candidate')], ACTIVE, REVISER), [])

    def test_new_contract_stages_do_not_relabel_transport_or_normal_stops(self):
        for stage in ('program_contract_failure', 'program_output_contract_failure'):
            for error_type, message in [('ValueError', 'HTTP 429'),
                                        ('ValueError', 'Prior UNKNOWN model request'),
                                        ('TimeoutError', 'request timed out'),
                                        ('ResourceLimit', 'Invocation limit'),
                                        ('ValueError', 'Normal budget stop')]:
                row = execution_error(stage=stage, function='revise', function_hash=REVISER,
                                      error_type=error_type, error=message)
                self.assertEqual(eligible_process_defects([row], ACTIVE, REVISER), [])

    def test_two_paid_zero_observation_turns_trigger_only_fact_packet(self):
        rows = [checkpoint(), {'stage': 'other'}, checkpoint()]
        result = eligible_process_defects(rows, ACTIVE)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['kind'], 'paid_zero_observation_pair')
        self.assertEqual(result[0]['record_indices'], [0, 2])
        self.assertEqual([r['model_calls'] for r in result[0]['evidence']], [2, 2])

    def test_any_new_execution_query_or_state_blocks_zero_observation_rule(self):
        for field in ('fresh_task_evaluations', 'new_diagnostic_queries', 'new_public_observations'):
            for index in (0, 1):
                rows = [checkpoint(), checkpoint()]
                rows[index][field] = 1
                self.assertEqual(eligible_process_defects(rows, ACTIVE), [])

    def test_missing_malformed_budget_exhausted_or_zero_cost_fails_closed(self):
        fields = ('model_calls', 'fresh_task_evaluations', 'new_diagnostic_queries',
                  'new_public_observations', 'budget_exhausted')
        for field in fields:
            missing = checkpoint()
            missing.pop(field)
            self.assertEqual(eligible_process_defects([checkpoint(), missing], ACTIVE), [])
            self.assertEqual(eligible_process_defects([checkpoint(), checkpoint(**{field: None})], ACTIVE), [])
        for values in ({'budget_exhausted': True}, {'budget_exhausted': 0},
                       {'model_calls': 0}, {'model_calls': True},
                       {'fresh_task_evaluations': False}, {'new_public_observations': '0'}):
            self.assertEqual(eligible_process_defects([checkpoint(), checkpoint(**values)], ACTIVE), [])

    def test_paired_candidate_and_unidentified_checkpoints_are_not_live_evidence(self):
        rows = [checkpoint(), checkpoint(mode='new_U_probe'), checkpoint(improve_function_hash='candidate')]
        self.assertEqual(eligible_process_defects(rows, ACTIVE), [])
        row = checkpoint()
        row.pop('improve_function_hash')
        row['program_hash'] = ACTIVE
        self.assertEqual(eligible_process_defects([checkpoint(), row], ACTIVE), [])
        self.assertEqual(eligible_process_defects([checkpoint(), checkpoint(mode='other', is_live=True)], ACTIVE)[0]
                         ['record_indices'], [0, 1])

    def test_latest_same_method_observations_replace_older_stale_pair(self):
        rows = [checkpoint(), checkpoint(), checkpoint(new_public_observations=1)]
        self.assertEqual(eligible_process_defects(rows, ACTIVE), [])


if __name__ == '__main__':
    unittest.main()
