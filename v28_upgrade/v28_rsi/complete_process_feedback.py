"""Complete ordered process evidence, bounded by selecting whole events.

Only explicit result/reason text may be shortened. Action arguments, ordered
lists, final diagnostic fields and provenance are never reduced to a prefix.
This module describes observations and origins; it makes no causal diagnosis.
"""
import copy
import json
from collections import Counter, OrderedDict

from .core import digest


VERSION = 1
MAXIMUM_BYTES = 100000
MAX_ACTIONS = 16
_HOST_FIELDS = {'task_id', 'case_id', 'task_key', 'namespace', 'source_row'}
_RECEIPT_METADATA = ('phase', 'proposal_id', 'program_hash', 'error')
_RECORD_METADATA = ('stage', 'mode', 'role', 'function', 'program_hash', 'function_hash',
                    'bundle_hash', 'cost', 'model_calls', 'replays', 'error', 'error_type')


class FeedbackBudgetError(ValueError):
    """An atomic evidence set cannot fit; callers must defer, never trim a plan."""
    deferred = True


class FeedbackStructureError(ValueError):
    pass


def _bytes(value):
    # Match InvocationAPI.ask's actual user-payload JSON spacing, not a smaller
    # compact representation that would understate its input reservation.
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8'))


def _safe(value):
    if isinstance(value, dict):
        return {key: _safe(child) for key, child in value.items() if key not in _HOST_FIELDS}
    if isinstance(value, list):
        return [_safe(child) for child in value]
    return copy.deepcopy(value)


def _text(value, limit, path, flags):
    if not isinstance(value, str) or len(value) <= limit:
        return copy.deepcopy(value)
    flags.append({'path': path, 'original_characters': len(value), 'retained_characters': limit,
                  'full_text_hash': digest(value), 'complete': False})
    return value[:limit] + ' [TEXT TRUNCATED; full characters=%s]' % len(value)


def _trim(value, limit, path, flags):
    """Keep every list member and every argument; shorten explicit narrative text."""
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key in _HOST_FIELDS:
                continue
            child_path = path + '.' + str(key)
            if key in {'arguments', 'changes', 'actions', 'interventions_executed'}:
                result[key] = copy.deepcopy(child)
            elif key in {'reason', 'text', 'result', 'message', 'error', 'description', 'expected_effect', 'defect'}:
                result[key] = (_text(child, limit, child_path, flags) if isinstance(child, str)
                               else _trim(child, limit, child_path, flags))
            else:
                result[key] = _trim(child, limit, child_path, flags)
        return result
    if isinstance(value, list):
        return [_trim(child, limit, path + '[%s]' % index, flags) for index, child in enumerate(value)]
    return copy.deepcopy(value)


def _diagnostics(value, limit, path, flags):
    if isinstance(value, dict):
        return {key: _diagnostics(child, limit, path + '.' + str(key), flags) for key, child in value.items()}
    if isinstance(value, list):
        return [_diagnostics(child, limit, path + '[%s]' % index, flags) for index, child in enumerate(value)]
    return _text(value, limit, path, flags)


def _actions(value, maximum, label):
    if not isinstance(value, list):
        return None
    if len(value) > maximum:
        raise FeedbackStructureError('%s has %s actions, above declared native maximum %s' % (label, len(value), maximum))
    return copy.deepcopy(value)


def _plans(response, maximum):
    plans = []
    if not isinstance(response, dict):
        return plans
    if isinstance(response.get('changes'), list):
        plans.append(('changes', _actions(response['changes'], maximum, 'model changes')))
    for index, candidate in enumerate(response.get('candidates', []) if isinstance(response.get('candidates'), list) else []):
        if isinstance(candidate, dict) and isinstance(candidate.get('changes'), list):
            plans.append(('candidates[%s].changes' % index,
                          _actions(candidate['changes'], maximum, 'model candidate')))
    return plans


def _receipt(receipt, maximum, text_limit, diagnostic_limit, flags, path):
    receipt = receipt if isinstance(receipt, dict) else {}
    proposal = receipt.get('proposal')
    changes = _actions(proposal.get('changes'), maximum, 'receipt proposal') if isinstance(proposal, dict) else None
    outcome = receipt.get('outcome') if isinstance(receipt.get('outcome'), dict) else {}
    executed = _actions(outcome.get('interventions_executed'), maximum, 'executed interventions')
    tools = outcome.get('tool_results')
    if tools is not None and not isinstance(tools, list):
        raise FeedbackStructureError('tool_results must be an ordered list when supplied')
    if isinstance(tools, list) and len(tools) > maximum:
        raise FeedbackStructureError('tool_results exceeds the declared native action maximum')
    copied = {key: _trim(receipt[key], text_limit, path + '.' + key, flags)
              for key in _RECEIPT_METADATA if key in receipt}
    copied['proposal'] = _safe(proposal)
    if isinstance(proposal, dict) and 'changes' in proposal:
        copied['proposal']['changes'] = changes
    copied_outcome = _trim({key: value for key, value in outcome.items()
                            if key not in {'public_diagnostics', 'interventions_executed', 'tool_results'}},
                           text_limit, path + '.outcome', flags)
    if 'interventions_executed' in outcome:
        copied_outcome['interventions_executed'] = executed
    if 'tool_results' in outcome:
        copied_outcome['tool_results'] = _trim(tools, text_limit, path + '.outcome.tool_results', flags)
    if 'public_diagnostics' in outcome:
        copied_outcome['public_diagnostics'] = _diagnostics(outcome['public_diagnostics'], diagnostic_limit,
                                                          path + '.outcome.public_diagnostics', flags)
    copied['outcome'] = copied_outcome
    copied['ordered_execution'] = {
        'native_action_limit': maximum,
        'original_action_count': len(changes) if changes is not None else None,
        'retained_action_count': len(changes) if changes is not None else None,
        'plan_complete': changes is not None,
        'original_executed_count': len(executed) if executed is not None else None,
        'retained_executed_count': len(executed) if executed is not None else None,
        'executed_list_complete': executed is not None,
        'original_tool_result_count': len(tools) if isinstance(tools, list) else None,
        'retained_tool_result_count': len(tools) if isinstance(tools, list) else None,
        'tool_results_complete': isinstance(tools, list),
        'completeness_scope': 'Ordered list membership/order; observation-text completeness is reported separately.',
        'tool_result_text_complete': not any(item['path'].startswith(path + '.outcome.tool_results') for item in flags),
        'final_diagnostic_fields_complete': isinstance(outcome.get('public_diagnostics'), dict),
        'final_diagnostic_text_complete': not any(item['path'].startswith(path + '.outcome.public_diagnostics') for item in flags),
        'executed_count_matches_plan': len(executed) == len(changes) if changes is not None and executed is not None else None,
        'tool_result_count_matches_executed': len(tools) == len(executed) if isinstance(tools, list) and executed is not None else None,
        'contract_error': bool(receipt.get('error') or outcome.get('contract_error') or outcome.get('errors')),
        'explicit_outcome_error_count': len(outcome['errors']) if isinstance(outcome.get('errors'), list) else None,
        'final_diagnostic_field_count': len(outcome['public_diagnostics']) if isinstance(outcome.get('public_diagnostics'), dict) else None,
    }
    return copied


def _producer(plan, frontier, models):
    plan_hash = digest(plan) if isinstance(plan, list) else None
    host = frontier.get(plan_hash, [])
    model = models.get(plan_hash, [])
    actor = 'host_public_frontier' if host else ('model_candidate' if model else 'fixed_executor_or_unknown')
    return {'actor': actor, 'ordered_proposal_hash': plan_hash,
            'matching_frontier_records': copy.deepcopy(host), 'matching_model_candidates': copy.deepcopy(model),
            'scope': 'Exact ordered hash/temporal provenance only; no component-effect or causal claim.'}


def _extract(records, label, maximum, text_limit, diagnostic_limit, required):
    result, rejected, active_frontier, model_plans = [], [], {}, {}
    for index, record in enumerate(records):
        record_hash = digest(record)
        stage, flags = record.get('stage', ''), []
        try:
            if stage == 'public_action_frontier':
                active_frontier = {}
                for slot, hypothesis in enumerate(record.get('hypotheses', [])):
                    key = hypothesis.get('proposal_hash')
                    if isinstance(key, str):
                        active_frontier.setdefault(key, []).append({'record_hash': record_hash, 'record_index': index,
                                                                  'hypothesis_index': slot, 'proposal_hash': key})
                observed = _trim(record, text_limit, 'record', flags)
            elif 'request' in record and 'response' in record:
                # Fixed frontier execution precedes the next model selection.
                active_frontier = {}
                response = record['response']
                plans = _plans(response, maximum)
                for location, plan in plans:
                    model_plans.setdefault(digest(plan), []).append({'record_hash': record_hash, 'record_index': index,
                                                                    'candidate_path': location})
                observed = {'stage': 'actual_model_proposal', 'mode': stage,
                            'request_hash': digest(record['request']),
                            'response': _trim(response, text_limit, 'response', flags),
                            'candidate_plan_structure': [{'path': location, 'original_action_count': len(plan),
                                'retained_action_count': len(plan), 'complete': True} for location, plan in plans],
                            'not_execution_evidence': True}
            elif stage == 'actual_evaluation':
                copied = _receipt(record.get('receipt'), maximum, text_limit, diagnostic_limit, flags, 'receipt')
                observed = {key: _safe(record[key]) for key in _RECORD_METADATA if key in record}
                observed['receipt'] = copied
                observed['producer'] = _producer((copied.get('proposal') or {}).get('changes'), active_frontier, model_plans)
            elif stage in {'capability_execution', 'program_execution'}:
                if record_hash not in required and not record.get('error'):
                    continue
                observed = {key: _trim(record[key], text_limit, key, flags) for key in _RECORD_METADATA if key in record}
                value = record.get('result')
                if isinstance(value, dict) and isinstance(value.get('proposal'), dict) and 'outcome' in value:
                    observed['result'] = _receipt(value, maximum, text_limit, diagnostic_limit, flags, 'result')
                    observed['producer'] = _producer(value['proposal'].get('changes'), active_frontier, model_plans)
                elif value is not None:
                    _plans(value, maximum)
                    observed['result'] = _trim(value, text_limit, 'result', flags)
            elif stage in {'read_only_tool_observation', 'post_intervention_observation', 'method_checkpoint',
                            'evaluation_cache_hit', 'program_completed', 'program_contract_failure',
                            'capability_candidate_rejected', 'capability_candidate_deferred'}:
                observed = _trim(record, text_limit, 'record', flags)
            elif record_hash in required:
                observed = _trim({key: value for key, value in record.items()
                                  if key not in {'context', 'request', 'source', 'programs', 'rejected_source'}},
                                 text_limit, 'record', flags)
                observed['projection_note'] = 'Non-observation context/source fields omitted; no ordered action list was shortened.'
            else:
                continue
        except FeedbackStructureError as exc:
            rejected.append({'source_label': label, 'record_index': index, 'record_hash': record_hash,
                             'reason': str(exc)})
            if record_hash in required:
                raise FeedbackStructureError('Required full record cannot be represented: ' + str(exc)) from None
            continue
        observed['text_truncation'] = {'any_text_truncated': bool(flags), 'observation_text_complete': not bool(flags), 'fields': flags,
                                      'ordered_lists_truncated': False}
        result.append({'source_label': label, 'source_kind': 'raw_process_record', 'record_index': index,
                       'record_hash': record_hash, 'observed_event': observed, 'truncated': bool(flags)})
    # Capability/program invocation entries are written before the execution but
    # filled with its result afterward. Bind those summaries to the subsequent
    # actual evaluation, instead of guessing that their pre-entry order is causal.
    origins = {}
    for event in result:
        observed = event['observed_event']
        if observed.get('stage') == 'actual_evaluation' and observed['receipt'].get('proposal_id'):
            origins[observed['receipt']['proposal_id']] = (event['record_hash'], observed['producer'])
    for event in result:
        observed = event['observed_event']
        receipt = observed.get('result')
        if isinstance(receipt, dict) and receipt.get('proposal_id') in origins:
            witness, producer = origins[receipt['proposal_id']]
            observed['producer'] = dict(copy.deepcopy(producer), via_actual_evaluation_record_hash=witness)
    return result, rejected


def _prior_event(value, index):
    mechanical = value.get('stage') == 'legacy_visibility_comparison' and value.get('mechanical_data_facts') is True
    visible = _safe({key: child for key, child in value.items() if key != 'old_observed_process'})
    if 'old_observed_process' in value:
        original = value['old_observed_process']
        visible['old_observed_process_binding'] = {'full_hash': digest(original),
            'event_count': len(original.get('events', [])) if isinstance(original, dict) else None,
            'omitted_from_model_packet': True,
            'reason': 'Avoid duplicating the legacy context; explicit mechanical disclosures carry its visible/full comparison.'}
    observed = {'stage': 'legacy_visibility_comparison' if mechanical else 'untrusted_prior_learner_output',
                'not_execution_evidence': True, 'mechanical_data_facts': bool(mechanical),
                'evidence_role': 'mechanical_visibility_comparison_not_causal_inference' if mechanical else 'untrusted_model_claim',
                'payload': visible, 'text_truncation': {'any_text_truncated': False, 'fields': [], 'ordered_lists_truncated': False}}
    return {'source_label': 'prior_outputs', 'source_kind': 'prior_output', 'record_index': index,
            'record_hash': digest(value), 'observed_event': observed, 'truncated': False}


def _round_robin(events):
    groups = OrderedDict()
    for event in reversed(events):
        stage = event['observed_event'].get('stage', '')
        kind = ('execution' if stage == 'actual_evaluation' else 'model' if stage == 'actual_model_proposal'
                else 'observation' if stage in {'read_only_tool_observation', 'post_intervention_observation'} else 'process')
        groups.setdefault((event['source_label'], kind), []).append(event)
    while any(groups.values()):
        for values in groups.values():
            if values:
                yield values.pop(0)


def build_complete_process_feedback(source_records, *, maximum_bytes=MAXIMUM_BYTES, max_actions=MAX_ACTIONS,
                                    observed_quality=None, prior_outputs=(), required_record_hashes=(),
                                    source_report_hashes=None, result_text_limit=1200, diagnostic_text_limit=4096):
    """Build a bounded packet from label -> FULL raw record lists.

    Required source records and all supplied prior-output/disclosure events are
    atomic mandatory units. If they cannot fit after explicit narrative-text
    compression, raise FeedbackBudgetError; never replace them with list prefixes.
    """
    if not isinstance(source_records, dict) or not source_records or any(
            not isinstance(label, str) or not isinstance(records, list) or any(not isinstance(row, dict) for row in records)
            for label, records in source_records.items()):
        raise TypeError('source_records must map labels to FULL raw record lists')
    if type(maximum_bytes) is not int or not 1024 <= maximum_bytes <= MAXIMUM_BYTES:
        raise ValueError('Declare a feedback byte ceiling between1024 and100000')
    if type(max_actions) is not int or not 1 <= max_actions <= MAX_ACTIONS:
        raise ValueError('Declare the native ordered-action maximum, at most16')
    if any(type(value) is not int or value <= 0 for value in (result_text_limit, diagnostic_text_limit)):
        raise ValueError('Explicit positive result/diagnostic text bounds required')
    required = set(required_record_hashes)
    available = {digest(record) for records in source_records.values() for record in records}
    if not required <= available:
        raise FeedbackStructureError('A required source record hash is absent from FULL raw records')
    prior = list(prior_outputs)
    if any(not isinstance(item, dict) for item in prior):
        raise TypeError('Prior learner outputs/disclosures must be dictionaries')
    source_hashes = {label: digest(records) for label, records in source_records.items()}
    selected = None
    for text_limit in dict.fromkeys([result_text_limit, min(result_text_limit, 600),
                                    min(result_text_limit, 240), min(result_text_limit, 80)]):
        events, rejected = [], []
        for label, records in source_records.items():
            extracted, invalid = _extract(records, label, max_actions, text_limit, diagnostic_text_limit, required)
            events.extend(extracted)
            rejected.extend(invalid)
        mandatory = [event for event in events if event['record_hash'] in required]
        mandatory += [_prior_event(value, index) for index, value in enumerate(prior)]
        integrity = {'version': VERSION, 'maximum_bytes': maximum_bytes, 'native_action_limit': max_actions,
            'source_record_counts': {label: len(records) for label, records in source_records.items()},
            'source_records_hashes': source_hashes, 'source_report_hashes': dict(source_report_hashes or {}),
            'required_record_hashes': sorted(required), 'prior_output_hashes': [digest(value) for value in prior],
            'eligible_event_count': len(events) + len(prior), 'selected_event_count': len(mandatory),
            'omitted_event_count': 0, 'omitted_by_source': {}, 'omitted_events_hash': digest([]),
            'structural_rejections': rejected, 'narrative_text_character_limit': text_limit,
            'diagnostic_text_character_limit': diagnostic_text_limit, 'ordered_lists_truncated': False,
            'selection': 'Required source records and legacy outputs first; then deterministic round-robin by source/evidence kind, newest first. Whole events only.'}
        packet = {'events': mandatory, 'observed_quality': copy.deepcopy(observed_quality),
                  'feedback_integrity': integrity,
                  'scope': 'Full ordered structures and original record hashes. Model outputs are claims; exact producer matches do not establish component effects. Only marked narrative text may be shortened. No causal diagnosis is prefilled.'}
        # Leave room for bounded omission summaries and final counters.
        if _bytes(packet) + 2048 <= maximum_bytes:
            selected = (packet, events, rejected)
            break
    if selected is None:
        raise FeedbackBudgetError('Required complete ordered events/legacy outputs exceed the feedback byte ceiling; defer without truncating actions, results, diagnostics or policy history')
    packet, events, rejected = selected
    for event in packet['events'] + events:
        if event['source_kind'] == 'raw_process_record' and event['source_label'] in (source_report_hashes or {}):
            event['source_report_hash'] = source_report_hashes[event['source_label']]
    omitted = list(rejected)
    for event in _round_robin([event for event in events if event['record_hash'] not in required]):
        packet['events'].append(event)
        if _bytes(packet) + 2048 > maximum_bytes:
            packet['events'].pop()
            omitted.append({'source_label': event['source_label'], 'record_index': event['record_index'],
                            'record_hash': event['record_hash'], 'reason': 'whole_event_byte_budget'})
    packet['feedback_integrity'].update(selected_event_count=len(packet['events']), omitted_event_count=len(omitted),
        omitted_by_source=dict(Counter(item['source_label'] for item in omitted)), omitted_events_hash=digest(omitted))
    packet['feedback_integrity']['serialized_utf8_bytes'] = 0
    for _ in range(8):
        size = _bytes(packet)
        if packet['feedback_integrity']['serialized_utf8_bytes'] == size:
            break
        packet['feedback_integrity']['serialized_utf8_bytes'] = size
    if _bytes(packet) > maximum_bytes:
        raise FeedbackBudgetError('Complete packet metadata exceeds its declared byte ceiling')
    validate_complete_feedback(packet, source_records=source_records, prior_outputs=prior)
    return packet


def _check_receipt(copied, raw):
    meta = copied['ordered_execution']
    proposal = raw.get('proposal') if isinstance(raw, dict) else None
    original = proposal.get('changes') if isinstance(proposal, dict) else None
    retained = (copied.get('proposal') or {}).get('changes')
    if retained != original:
        raise FeedbackStructureError('A retained proposal is not the complete original ordered plan')
    source_outcome = raw.get('outcome', {})
    outcome = copied['outcome']
    for field in ('interventions_executed',):
        if outcome.get(field) != source_outcome.get(field):
            raise FeedbackStructureError('Executed interventions were altered or reduced to a prefix')
    for field, count_key in (('tool_results', 'original_tool_result_count'),
                             ('interventions_executed', 'original_executed_count')):
        before, after = source_outcome.get(field), outcome.get(field)
        count = len(before) if isinstance(before, list) else None
        if meta[count_key] != count or (isinstance(before, list) and (not isinstance(after, list) or len(before) != len(after))):
            raise FeedbackStructureError('Complete executed/result list length mismatch')
    count = len(original) if isinstance(original, list) else None
    if meta['original_action_count'] != count or meta['retained_action_count'] != count:
        raise FeedbackStructureError('Original/retained action counts differ')
    if isinstance(source_outcome.get('public_diagnostics'), dict):
        if set(outcome['public_diagnostics']) != set(source_outcome['public_diagnostics']):
            raise FeedbackStructureError('A final diagnostic field was omitted')
    if isinstance(source_outcome.get('tool_results'), list):
        for before, after in zip(source_outcome['tool_results'], outcome['tool_results']):
            for key in ('name', 'requestor', 'actor', 'mutating', 'arguments'):
                if key in before and before[key] != after.get(key):
                    raise FeedbackStructureError('Tool-result actor/name/order/arguments changed')


def validate_complete_feedback(packet, *, source_records=None, sources=None, prior_outputs=None):
    """Mechanical evidence guard only; this never labels a causal claim true."""
    source_records = source_records if source_records is not None else sources
    integrity = packet['feedback_integrity']
    if integrity.get('ordered_lists_truncated') is not False or _bytes(packet) > integrity['maximum_bytes']:
        raise FeedbackStructureError('Feedback is over budget or declares an ordered-list prefix')
    hashes = {event['record_hash'] for event in packet['events'] if event['source_kind'] == 'raw_process_record'}
    if not set(integrity['required_record_hashes']) <= hashes:
        raise FeedbackStructureError('A required original record was silently omitted')
    expected = {}
    if source_records is not None:
        for label, records in source_records.items():
            if digest(records) != integrity['source_records_hashes'].get(label):
                raise FeedbackStructureError('FULL source record collection hash differs')
            projected, _ = _extract(records, label, integrity['native_action_limit'],
                                    integrity['narrative_text_character_limit'],
                                    integrity['diagnostic_text_character_limit'],
                                    set(integrity['required_record_hashes']))
            for value in projected:
                if label in integrity['source_report_hashes']:
                    value['source_report_hash'] = integrity['source_report_hashes'][label]
                expected[(label, value['record_index'])] = value
    for event in packet['events']:
        observed = event['observed_event']
        if observed['text_truncation']['ordered_lists_truncated'] is not False:
            raise FeedbackStructureError('An event reduced an ordered list to a prefix')
        if event['source_kind'] == 'prior_output':
            if prior_outputs is not None:
                if event != _prior_event(prior_outputs[event['record_index']], event['record_index']):
                    raise FeedbackStructureError('Prior output/disclosure projection differs from its original input')
            if observed.get('not_execution_evidence') is not True:
                raise FeedbackStructureError('A prior learner output was presented as execution evidence')
            continue
        if source_records is None:
            continue
        records = source_records[event['source_label']]
        raw = records[event['record_index']]
        if digest(raw) != event['record_hash'] or digest(records) != integrity['source_records_hashes'][event['source_label']]:
            raise FeedbackStructureError('Event index/hash differs from its FULL raw source')
        if event != expected.get((event['source_label'], event['record_index'])):
            raise FeedbackStructureError('Selected event differs from deterministic FULL-source projection, text bounds or producer provenance')
        if observed.get('stage') == 'actual_evaluation':
            _check_receipt(observed['receipt'], raw['receipt'])
        if observed.get('stage') in {'capability_execution', 'program_execution'} and isinstance(observed.get('result'), dict) and 'ordered_execution' in observed['result']:
            _check_receipt(observed['result'], raw['result'])
        if observed.get('stage') == 'actual_model_proposal':
            if _plans(observed['response'], integrity['native_action_limit']) != _plans(raw['response'], integrity['native_action_limit']):
                raise FeedbackStructureError('A model candidate plan was clipped, reordered or rewritten')
            original_queries = raw['response'].get('queries') if isinstance(raw['response'], dict) else None
            retained_queries = observed['response'].get('queries') if isinstance(observed['response'], dict) else None
            if original_queries is not None and retained_queries != original_queries:
                raise FeedbackStructureError('A model diagnostic query/argument was omitted or changed')
    return {'valid': True, 'event_count': len(packet['events']), 'required_records_retained': len(integrity['required_record_hashes']),
            'serialized_utf8_bytes': _bytes(packet), 'semantic_causal_claims_certified': False}
