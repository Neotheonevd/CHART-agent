"""Complete public ordered evidence contracts; no labels, environment or API."""
import copy
import json

import pytest

from v28_rsi.complete_process_feedback import (
    FeedbackBudgetError, FeedbackStructureError, build_complete_process_feedback,
    validate_complete_feedback,
)
from v28_rsi.core import digest


def actions(n=10):
    names = ['documented_' + str(index) for index in range(n)]
    if n >= 10:
        names[7:10] = ['enable_data_saver', 'disable_data_saver', 'toggle_wifi_calling']
    return [{'requestor': 'user', 'name': name, 'arguments': {'index': index}}
            for index, name in enumerate(names)]


def evaluation(n=10, *, result_text='Observed tool result', executed=None, errors=None):
    plan = actions(n)
    executed = plan if executed is None else plan[:executed]
    return {'stage': 'actual_evaluation', 'mode': 'live_improvement', 'program_hash': 'fixed-task',
            'receipt': {'phase': 'repair', 'proposal_id': digest(plan), 'proposal': {'changes': plan},
                'outcome': {'success': False, 'absolute_error': 1, 'errors': errors or [],
                    'interventions_executed': copy.deepcopy(executed),
                    'tool_results': [{'requestor': value['requestor'], 'actor': 'public_tool',
                                     'name': value['name'], 'mutating': True, 'arguments': value['arguments'],
                                     'result': result_text} for value in executed],
                    'public_diagnostics': {'data_saver': 'OFF', 'network': 'Connected',
                                           'enabled': True, 'remaining': 2, 'unknown': None}}}}


def packet(records, **kwargs):
    return build_complete_process_feedback({'training': records}, **kwargs)


def observed(value, stage='actual_evaluation'):
    return next(event for event in value['events'] if event['observed_event']['stage'] == stage)


def test_ten_action_tail_all_results_and_final_scalars_are_not_an_eight_item_prefix():
    raw = evaluation()
    sources = {'training': [raw]}
    value = build_complete_process_feedback(sources, required_record_hashes=[digest(raw)],
                                            source_report_hashes={'training': 'full-report-hash'})
    event = observed(value)
    receipt = event['observed_event']['receipt']
    assert event['record_index'] == 0 and event['record_hash'] == digest(raw)
    assert event['source_report_hash'] == 'full-report-hash'
    assert receipt['proposal']['changes'] == raw['receipt']['proposal']['changes']
    assert receipt['proposal']['changes'][-1]['name'] == 'toggle_wifi_calling'
    assert receipt['outcome']['interventions_executed'] == raw['receipt']['outcome']['interventions_executed']
    assert receipt['outcome']['tool_results'] == raw['receipt']['outcome']['tool_results']
    assert receipt['outcome']['public_diagnostics'] == raw['receipt']['outcome']['public_diagnostics']
    meta = receipt['ordered_execution']
    assert meta['original_action_count'] == meta['retained_action_count'] == 10
    assert meta['original_executed_count'] == meta['retained_executed_count'] == 10
    assert meta['original_tool_result_count'] == meta['retained_tool_result_count'] == 10
    assert meta['plan_complete'] and meta['tool_results_complete'] and meta['tool_result_text_complete']
    assert validate_complete_feedback(value, source_records=sources)['valid']
    assert value['feedback_integrity']['serialized_utf8_bytes'] == len(json.dumps(value, ensure_ascii=False).encode('utf-8'))


def test_partial_execution_and_contract_error_are_explicit_without_invented_results():
    raw = evaluation(executed=9, errors=[{'name': 'documented_9', 'error': 'The documented contract failed'}])
    value = packet([raw])
    receipt = observed(value)['observed_event']['receipt']
    meta = receipt['ordered_execution']
    assert len(receipt['proposal']['changes']) == 10 and len(receipt['outcome']['tool_results']) == 9
    assert meta['original_executed_count'] == 9 and meta['contract_error']
    assert meta['executed_count_matches_plan'] is False and meta['tool_result_count_matches_executed'] is True
    assert meta['explicit_outcome_error_count'] == 1


def test_frontier_model_candidate_and_unknown_producers_are_only_exact_evidence_matches():
    raw = evaluation()
    frontier = {'stage': 'public_action_frontier', 'hypotheses': [
        {'new_tool': 'toggle_wifi_calling', 'proposal_hash': digest(raw['receipt']['proposal']['changes'])}]}
    host = observed(packet([frontier, raw]))['observed_event']['producer']
    assert host['actor'] == 'host_public_frontier'
    assert host['matching_frontier_records'][0]['record_hash'] == digest(frontier)
    proposal = {'stage': 'live_improvement:ask', 'request': {'messages': []},
                'response': {'candidates': [{'changes': raw['receipt']['proposal']['changes']}]}}
    model = observed(packet([proposal, raw]))['observed_event']['producer']
    assert model['actor'] == 'model_candidate'
    assert model['matching_model_candidates'][0]['record_hash'] == digest(proposal)
    unknown = observed(packet([raw]))['observed_event']['producer']
    assert unknown['actor'] == 'fixed_executor_or_unknown'


def test_invocation_summary_is_bound_to_the_later_actual_frontier_receipt():
    raw = evaluation()
    invocation = {'stage': 'capability_execution', 'role': 'repairer', 'result': raw['receipt']}
    frontier = {'stage': 'public_action_frontier', 'hypotheses': [
        {'proposal_hash': digest(raw['receipt']['proposal']['changes'])}]}
    value = packet([invocation, frontier, raw], required_record_hashes=[digest(invocation)])
    event = observed(value, 'capability_execution')['observed_event']
    assert event['result']['proposal']['changes'] == raw['receipt']['proposal']['changes']
    assert event['producer']['actor'] == 'host_public_frontier'
    assert event['producer']['via_actual_evaluation_record_hash'] == digest(raw)


def test_all_model_candidates_and_query_parameters_are_preserved():
    queries = [{'requestor': 'user', 'name': 'inspect', 'arguments': {'index': index, 'value': 'v' * 1800}}
               for index in range(12)]
    candidates = [{'changes': actions(10)}, {'changes': list(reversed(actions(10)))}, {'changes': actions(16)}]
    raw = {'stage': 'live_improvement:ask', 'request': {'messages': []},
           'response': {'queries': queries, 'candidates': candidates, 'reason': 'Long reasoning ' * 500}}
    value = packet([raw])
    response = observed(value, 'actual_model_proposal')['observed_event']['response']
    assert response['queries'] == queries
    assert response['candidates'] == candidates
    assert len(response['queries']) == 12
    assert observed(value, 'actual_model_proposal')['truncated']


def test_result_text_truncation_is_explicit_but_order_and_diagnostics_stay_complete():
    raw = evaluation(result_text='Public bill data ' * 500)
    value = packet([raw], result_text_limit=100)
    event = observed(value)['observed_event']
    meta = event['receipt']['ordered_execution']
    assert len(event['receipt']['outcome']['tool_results']) == 10
    assert meta['tool_results_complete'] and not meta['tool_result_text_complete']
    assert meta['final_diagnostic_text_complete']
    assert event['receipt']['outcome']['public_diagnostics'] == raw['receipt']['outcome']['public_diagnostics']
    assert event['text_truncation']['fields'][0]['full_text_hash'] == digest(raw['receipt']['outcome']['tool_results'][0]['result'])
    assert all(not item['path'].endswith('arguments') for item in event['text_truncation']['fields'])


def test_whole_optional_events_are_omitted_instead_of_truncating_their_action_lists():
    records = [evaluation() for _ in range(4)]
    for index, record in enumerate(records):
        record['receipt']['proposal']['changes'][0]['arguments']['large_parameter'] = 'x' * (2000 + index)
    value = packet(records, maximum_bytes=5000)
    assert value['feedback_integrity']['omitted_event_count'] > 0
    assert len(json.dumps(value, ensure_ascii=False).encode('utf-8')) <= 5000
    for event in value['events']:
        assert len(event['observed_event']['receipt']['proposal']['changes']) == 10


def test_required_atomic_event_that_cannot_fit_defers_without_clipping_arguments():
    raw = evaluation()
    raw['receipt']['proposal']['changes'][-1]['arguments']['large_parameter'] = 'x' * 20000
    with pytest.raises(FeedbackBudgetError) as caught:
        packet([raw], maximum_bytes=8192, required_record_hashes=[digest(raw)])
    assert caught.value.deferred


def test_absent_required_hash_and_required_seventeen_action_record_are_rejected():
    with pytest.raises(FeedbackStructureError, match='absent'):
        packet([evaluation()], required_record_hashes=['not-an-original-record'])
    raw = evaluation(17)
    with pytest.raises(FeedbackStructureError, match='native maximum'):
        packet([raw], required_record_hashes=[digest(raw)])


def test_prior_model_claims_and_mechanical_disclosures_remain_distinct():
    records = [evaluation()]
    prior = [{'label': 'old_updater', 'raw_output': {'updates': {'append_guidance': {'content': 'Unvalidated old claim'}}}},
             {'stage': 'legacy_visibility_comparison', 'mechanical_data_facts': True,
              'not_execution_evidence': True, 'disclosures': [{'visible_actions': 8, 'full_actions': 10}]}]
    value = packet(records, prior_outputs=prior)
    events = [event for event in value['events'] if event['source_kind'] == 'prior_output']
    assert len(events) == 2 and all(event['observed_event']['not_execution_evidence'] for event in events)
    assert events[0]['observed_event']['stage'] == 'untrusted_prior_learner_output'
    assert events[1]['observed_event']['stage'] == 'legacy_visibility_comparison'
    assert events[1]['observed_event']['mechanical_data_facts'] is True
    assert validate_complete_feedback(value, source_records={'training': records}, prior_outputs=prior)['valid']


@pytest.mark.parametrize('kind', ['diagnostic', 'result_text', 'producer', 'action_order', 'query_argument', 'prior'])
def test_validator_rejects_changed_values_text_producer_order_and_prior_claims(kind):
    raw = evaluation()
    query = {'stage': 'live_improvement:ask', 'request': {'messages': []},
             'response': {'queries': [{'requestor': 'user', 'name': 'inspect', 'arguments': {'index': 1}}]}}
    sources = {'training': [query, raw]}
    prior = [{'label': 'old', 'raw_output': {'reason': 'Untrusted original claim'}}]
    value = build_complete_process_feedback(sources, prior_outputs=prior)
    event = observed(value)['observed_event']
    if kind == 'diagnostic':
        event['receipt']['outcome']['public_diagnostics']['data_saver'] = 'ON'
    elif kind == 'result_text':
        event['receipt']['outcome']['tool_results'][0]['result'] = 'Invented result'
    elif kind == 'producer':
        event['producer']['actor'] = 'model_candidate'
    elif kind == 'action_order':
        event['receipt']['proposal']['changes'].reverse()
    elif kind == 'query_argument':
        observed(value, 'actual_model_proposal')['observed_event']['response']['queries'][0]['arguments']['index'] = 99
    else:
        next(e for e in value['events'] if e['source_kind'] == 'prior_output')['observed_event']['payload']['raw_output']['reason'] = 'Changed claim'
    with pytest.raises(FeedbackStructureError):
        validate_complete_feedback(value, source_records=sources, prior_outputs=prior)


def test_build_is_deterministic_and_does_not_mutate_full_raw_evidence():
    sources = {'training': [evaluation()]}
    original = copy.deepcopy(sources)
    first = build_complete_process_feedback(sources)
    assert first == build_complete_process_feedback(sources)
    assert sources == original
    first['events'][0]['observed_event']['receipt']['proposal']['changes'][0]['name'] = 'External mutation'
    assert sources == original
