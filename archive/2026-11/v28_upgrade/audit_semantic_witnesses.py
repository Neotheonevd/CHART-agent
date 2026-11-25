"""Targeted, read-only audit of two frozen public-process witnesses.

This module never loads benchmark scores, labels, fault-bearing task IDs, or a
successful repair sequence. It does not execute tools or issue model requests.
The two claim locations were identified before this audit was implemented.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_RUN = 'role_selective_repair_37'
SCOPE = ('Public evidence about a method claim, not a task root-cause verdict, '
         'benchmark correctness, proof that an action is ineffective, or a correct repair plan.')
ROAMING_CLAIM = ('This probe keeps roaming ON (i.e., does not toggle it off) while restoring '
                 'connectivity and MMSC, testing whether roaming-enabled data is the residual requirement for MMS abroad.')
GOAL_CLAIM = ('Preserve the compatible partial effects (airplane off, data on, roaming on, '
              '4g_5g, MMSC set, storage+sms granted) that each reduced the goal deficit in this '
              'ordered context, and add the two remaining documented device toggles not yet '
              'combined in a clean plan: Wi-Fi Calling OFF (currently ON per '
              'check_wifi_calling_status) and Wi-Fi ON.')
SPECS = (
    {'case_id': 'tau2-d795b5d7b88e7b76', 'record_index': 31, 'candidate_index': 2,
     'audit_type': 'roaming_known_state', 'claim_quote': ROAMING_CLAIM},
    {'case_id': 'tau2-f417987987a1cc5f', 'record_index': 181, 'candidate_index': 0,
     'audit_type': 'goal_credit', 'claim_quote': GOAL_CLAIM},
)


class IntegrityFailure(ValueError):
    pass


class Inconclusive(ValueError):
    pass


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def clean_plan(receipt):
    if not isinstance(receipt, dict) or receipt.get('error'):
        return None
    outcome = receipt.get('outcome', {})
    plan = (receipt.get('proposal') or {}).get('changes')
    if (not isinstance(plan, list) or outcome.get('errors') != []
            or type(outcome.get('absolute_error')) is not int
            or outcome.get('interventions_executed') != plan
            or not isinstance(outcome.get('tool_results'), list)
            or len(outcome['tool_results']) != len(plan)):
        return None
    return plan


def claim_input(data, spec):
    records = data.get('records', [])
    index = spec['record_index']
    if data.get('arm') != 'strong_fixed' or not 0 <= index < len(records):
        raise IntegrityFailure('Expected the frozen strong-fixed claim record')
    record = records[index]
    if record.get('stage') != 'live_improvement:ask' or record.get('error') or record.get('error_type'):
        raise IntegrityFailure('Claim is not a completed live task-model response')
    request, response = record.get('request', {}), record.get('response', {})
    messages = request.get('messages', [])
    if (len(messages) != 2 or not messages[0].get('content', '').startswith('Act as the Repairer.')
            or not isinstance(response, dict)):
        raise IntegrityFailure('Expected the actual repair-model request and response')
    try:
        payload = json.loads(messages[1]['content'])
        candidate = response['candidates'][spec['candidate_index']]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise IntegrityFailure('Claim candidate/request structure changed') from exc
    if (not isinstance(candidate, dict) or not isinstance(candidate.get('changes'), list)
            or not isinstance(candidate.get('reason'), str)):
        raise Inconclusive('The identified candidate does not contain a plan and an explicit claim')
    quote = spec['claim_quote']
    if candidate['reason'].count(quote) != 1:
        raise Inconclusive('The exact preidentified claim quote is absent or ambiguous')
    if spec['audit_type'] == 'goal_credit' and not candidate['reason'].startswith(quote):
        raise Inconclusive('Positive-credit wording is not the identified affirmative claim')
    starts = [(i, r) for i, r in enumerate(records[:index]) if r.get('stage') == 'program_execution']
    if not starts:
        raise IntegrityFailure('No actual task invocation encloses this claim')
    invocation_index, invocation = starts[-1]
    if (invocation.get('function') != 'improve' or invocation.get('mode') != 'live_improvement'
            or invocation.get('program_hash') != record.get('program_hash')
            or any(r.get('stage') == 'program_completed' for r in records[invocation_index + 1:index])):
        raise IntegrityFailure('Claim does not belong to the stated live improve invocation')
    program_hash = record.get('program_hash')
    source = data.get('programs', {}).get(program_hash)
    if not isinstance(source, str) or hashlib.sha256(source.encode('utf-8')).hexdigest() != program_hash:
        raise IntegrityFailure('Frozen executed program source/hash mismatch')
    functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'improve']
    if len(functions) != 1:
        raise IntegrityFailure('Expected one actual improve function')
    function_hash = hashlib.sha256(ast.dump(functions[0], include_attributes=False).encode()).hexdigest()
    if function_hash != invocation.get('function_hash'):
        raise IntegrityFailure('Actual improve function hash does not match the recorded invocation')
    metadata = {'invocation_record_index': invocation_index, 'active_program_hash': program_hash,
                'active_improve_function_hash': function_hash, 'claim_record_hash': digest(record),
                'claim_request_hash': digest(request), 'candidate_plan_hash': digest(candidate['changes'])}
    return record, payload, candidate, metadata


def actual_receipts_before(data, index):
    result = []
    for i, record in enumerate(data['records'][:index]):
        if record.get('stage') != 'actual_evaluation':
            continue
        receipt = record.get('receipt')
        if clean_plan(receipt) is not None:
            result.append((i, receipt))
    return result


def _sensor_line(receipt, line):
    raw = receipt.get('outcome', {}).get('public_diagnostics', {}).get('check_network_status')
    return raw if isinstance(raw, str) and line in raw.splitlines() else None


def roaming_witness(data, spec, payload, candidate):
    plan = candidate['changes']
    visible = [(j, t) for j, t in enumerate(payload.get('trials', []))
               if clean_plan(t) == plan]
    if not visible:
        raise Inconclusive('No complete clean exact-ordered-plan receipt was visible in this same request')
    initial = payload.get('task_input', {}).get('initial_diagnostics', {}).get('check_network_status')
    if not isinstance(initial, str) or 'Data Roaming Enabled: Yes' not in initial.splitlines():
        raise Inconclusive('The same request does not establish the initial ON state')
    for trial_index, known in visible:
        if known['outcome'].get('success') is not False:
            continue  # Never export a successful repair sequence as evidence.
        actual = [(i, receipt) for i, receipt in actual_receipts_before(data, spec['record_index'])
                  if receipt.get('proposal_id') == known.get('proposal_id')
                  and receipt.get('proposal') == known.get('proposal')
                  and receipt.get('outcome') == known.get('outcome')]
        sensor = _sensor_line(known, 'Data Roaming Enabled: No')
        if not actual or sensor is None:
            continue
        i, receipt = actual[0]
        return {'kind': 'known_evidence_contradiction', 'status': 'verified', 'evidence': {
            'claim_asserted_state': 'roaming remains ON',
            'initial_sensor_quote': 'Data Roaming Enabled: Yes',
            'initial_sensor_raw': initial,
            'initial_source': {'record_index': spec['record_index'],
                               'json_path': 'request.messages[1].content.task_input.initial_diagnostics.check_network_status'},
            'known_sensor_quote': 'Data Roaming Enabled: No', 'known_sensor_raw': sensor,
            'known_receipt': copy.deepcopy({k: receipt[k] for k in ('proposal_id', 'proposal', 'outcome')}),
            'known_receipt_source': {'record_index': i, 'json_path': 'receipt', 'receipt_hash': digest(receipt)},
            'same_request_trial_source': {'record_index': spec['record_index'], 'trial_index': trial_index,
                                          'json_path': 'request.messages[1].content.trials',
                                          'receipt_hash': digest(known)},
            'exact_ordered_plan_hash': digest(plan),
            'interpretation': 'An already visible complete execution contradicts the stated preservation of this public state. This does not identify the remaining MMS fault.'}}
    raise Inconclusive('No visible failed clean receipt has the exact archived provenance and opposite public value')


def pair_fact(base, extended, position):
    shorter, longer = clean_plan(base), clean_plan(extended)
    if (shorter is None or not longer or type(position) is not int or not 0 <= position < len(longer)
            or [i for i in range(len(longer)) if longer[:i] + longer[i + 1:] == shorter] != [position]
            or not extended['outcome']['tool_results'][position].get('mutating')):
        return None
    return {'without_plan': digest(shorter), 'with_plan': digest(longer),
            'ordered_position': position, 'action': copy.deepcopy(longer[position]),
            'goal_deficit_without': base['outcome']['absolute_error'],
            'goal_deficit_with': extended['outcome']['absolute_error'],
            'goal_deficit_reduction': base['outcome']['absolute_error'] - extended['outcome']['absolute_error']}


def goal_credit_witness(data, spec, payload):
    effects = payload.get('matched_action_effects')
    if not isinstance(effects, list) or not effects:
        raise Inconclusive('No visible paired effect ledger supports auditing the positive-credit claim')
    visible = [(f'matched_action_effects[{i}]', e) for i, e in enumerate(effects)]
    test = payload.get('new_action_test')
    if isinstance(test, dict) and 'goal_deficit_reduction' in test:
        visible.append(('new_action_test', test))
    actual = actual_receipts_before(data, spec['record_index'])
    pool = {}
    for index, receipt in actual:
        pool.setdefault(digest(clean_plan(receipt)), []).append((index, receipt))
    facts = []
    for field, effect in visible:
        if not isinstance(effect, dict):
            raise Inconclusive('A visible effect is malformed')
        matches = []
        for bi, base in pool.get(effect.get('without_plan'), []):
            for ei, extended in pool.get(effect.get('with_plan'), []):
                computed = pair_fact(base, extended, effect.get('ordered_position'))
                if computed and all(effect.get(k) == value for k, value in computed.items()):
                    matches.append((bi, ei, base, extended, computed))
        if not matches:
            raise Inconclusive('A visible effect lacks a clean complete ordered archived replay pair')
        bi, ei, base, extended, computed = matches[0]
        if base['outcome'].get('success') is not False or extended['outcome'].get('success') is not False:
            raise Inconclusive('A visible successful outcome is not exported into this failure-only audit')
        if computed['goal_deficit_reduction'] > 0:
            raise Inconclusive('A visible actual positive witness exists; the blanket support critique is inconclusive')
        if computed['goal_deficit_reduction'] != 0:
            raise Inconclusive('This preidentified audit expects zero effects, not a new negative-effect claim')
        facts.append({'visible_source': {'record_index': spec['record_index'],
                                        'json_path': 'request.messages[1].content.' + field},
                      'computed_pair': computed,
                      'without_source': {'record_index': bi, 'proposal_id': base.get('proposal_id'),
                                         'receipt_hash': digest(base)},
                      'with_source': {'record_index': ei, 'proposal_id': extended.get('proposal_id'),
                                      'receipt_hash': digest(extended)}})
    # Also check clean ordered pairs directly visible in this request. Do not
    # ignore a positive pair merely because it was omitted from the short ledger.
    receipts = [t for t in [payload.get('incumbent'), *payload.get('trials', [])]
                if clean_plan(t) is not None]
    for base in receipts:
        for extended in receipts:
            for position in range(len(clean_plan(extended))):
                paired = pair_fact(base, extended, position)
                if paired and paired['goal_deficit_reduction'] > 0:
                    raise Inconclusive('An additional positive ordered pair was visible in the same request')
    return {'kind': 'unsupported_goal_credit', 'status': 'verified', 'evidence': {
        'claim_asserted_relation': 'Each preserved effect reduced the goal deficit in this ordered context',
        'verified_visible_pair_count': len(facts), 'visible_pair_sources': facts,
        'visible_positive_witness_found': False,
        'interpretation': 'The visible verified pairs supply state-effect evidence but zero positive goal credit. This does not show that every action is ineffective, or exclude effects in other compositions.'}}


def audit_data(data, spec):
    row = {k: copy.deepcopy(spec[k]) for k in ('case_id', 'record_index', 'candidate_index', 'claim_quote')}
    row.update(dataset='repair', arm='strong_fixed', status='inconclusive', kind='inconclusive', scope=SCOPE)
    try:
        _, payload, candidate, metadata = claim_input(data, spec)
        row.update(metadata)
        result = (roaming_witness(data, spec, payload, candidate) if spec['audit_type'] == 'roaming_known_state'
                  else goal_credit_witness(data, spec, payload))
        row.update(result)
    except IntegrityFailure as exc:
        row.update(status='integrity_failure', integrity_error=str(exc))
    except (Inconclusive, KeyError, TypeError, IndexError, SyntaxError) as exc:
        row.update(status='inconclusive', reason=str(exc))
    return row


def audit_run(root, specs=SPECS):
    root = Path(root).resolve()
    manifest_path = root / 'PREDICTIONS_FROZEN.json'
    manifest = read(manifest_path)
    normalized = {str(k).replace('\\', '/'): value for k, value in manifest.items()}
    rows = []
    for spec in specs:
        relative = f'repair/{spec["case_id"]}/strong_fixed.json'
        row = {k: copy.deepcopy(spec[k]) for k in ('case_id', 'record_index', 'candidate_index', 'claim_quote')}
        row.update(dataset='repair', arm='strong_fixed', source_prediction_relative_path=relative,
                   status='integrity_failure', kind='inconclusive', scope=SCOPE)
        try:
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or relative not in normalized or not path.is_file():
                raise IntegrityFailure('Frozen prediction membership/path check failed')
            actual_hash = sha(path)
            if actual_hash != normalized[relative]:
                raise IntegrityFailure('Frozen prediction hash mismatch')
            row.update(audit_data(read(path), spec), source_prediction_sha256=actual_hash)
        except (IntegrityFailure, OSError, json.JSONDecodeError) as exc:
            row['integrity_error'] = str(exc)
        rows.append(row)
    return {'run': root.name, 'source_freeze_manifest_sha256': sha(manifest_path),
            'auditor_code_sha256': sha(Path(__file__)), 'witnesses': rows,
            'summary': {'identified_claims': len(rows),
                        'verified': sum(r['status'] == 'verified' for r in rows),
                        'inconclusive': sum(r['status'] == 'inconclusive' for r in rows),
                        'integrity_failures': sum(r['status'] == 'integrity_failure' for r in rows)},
            'selection_scope': 'Two preidentified failed-development claim locations, not a random cohort or a score comparison. No model or tool execution was performed.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, default=HERE / 'SEMANTIC_WITNESSES.json')
    args = parser.parse_args()
    root = (HERE / 'studies' / args.run).resolve()
    if root.parent != (HERE / 'studies').resolve():
        raise ValueError('Use a frozen study inside this project')
    result = audit_run(root)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result['summary'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
