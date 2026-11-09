"""Post-freeze, offline audit of the conditional meta-utility pilot.

This module uses only the standard library. It neither imports the experiment
runner nor opens a model provider. Existing predictions and metrics stay intact.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath


HERE = Path(__file__).resolve().parent
OUTPUT = 'POSTFREEZE_META_UTILITY_AUDIT.json'
COST_FIELDS = ('logical_calls', 'logical_tokens', 'new_replays', 'new_queries',
               'physical_calls', 'physical_tokens', 'unknown_reserved_tokens')


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def member(folder, relative):
    """Interpret frozen Windows paths without permitting escape from a study."""
    if not isinstance(relative, str) or PureWindowsPath(relative).is_absolute():
        raise ValueError('Invalid frozen relative path')
    path = (folder / relative.replace('\\', '/')).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError('Frozen path leaves its study')
    return path


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def usable(receipt):
    return (isinstance(receipt, dict) and not receipt.get('error')
            and isinstance(receipt.get('outcome'), dict)
            and finite_number(receipt['outcome'].get('absolute_error')))


def success(receipt):
    return bool(usable(receipt) and receipt['outcome'].get('success') is True)


def goal_deficit(receipt):
    if not usable(receipt) or not isinstance(receipt['outcome'].get('errors'), list):
        return None
    error, failures = receipt['outcome']['absolute_error'], receipt['outcome']['errors']
    if type(error) is not int or error < len(failures):
        return None
    return error - len(failures)


def rank(receipt):
    if not usable(receipt):
        return (2, float('inf'))
    return (int(not success(receipt)), receipt['outcome']['absolute_error'])


def best(receipts):
    valid = [receipt for receipt in receipts if usable(receipt)]
    return min(valid, key=rank) if valid else None


def receipt_summary(receipt):
    if not usable(receipt):
        return {'usable': False, 'success': False,
                'error': receipt.get('error') if isinstance(receipt, dict) else 'No valid receipt'}
    outcome = receipt['outcome']
    return {'usable': True, 'success': success(receipt),
            'absolute_error': outcome['absolute_error'], 'goal_deficit': goal_deficit(receipt),
            'tool_error_count': len(outcome['errors']) if isinstance(outcome.get('errors'), list) else None,
            'proposal_id': receipt.get('proposal_id'), 'proposal_hash': digest(receipt.get('proposal'))}


def function_hash(source, name):
    if not isinstance(source, str):
        raise ValueError('Missing program source')
    functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        raise ValueError('Missing or duplicate program function')
    return hashlib.sha256(ast.dump(functions[0], include_attributes=False).encode('utf-8')).hexdigest()


def behavior(records):
    result = []
    for row in records:
        stage = row.get('stage')
        if stage == 'actual_evaluation':
            receipt = row.get('receipt', {})
            result.append({'kind': 'replay', 'proposal': receipt.get('proposal'), 'outcome': receipt.get('outcome')})
        elif stage in {'read_only_tool_observation', 'post_intervention_observation'}:
            result.append({'kind': stage, 'query': row.get('query'), 'observation': row.get('observation')})
        elif 'request' in row:
            result.append({'kind': 'request', 'request_hash': digest(row['request'])})
    return result


def phases(result):
    """Separate evidence obtained by revise from subsequent child execution."""
    records = result.get('records', [])
    boundary = next((i for i, row in enumerate(records)
                     if row.get('stage') == 'program_execution' and row.get('function') == 'improve'
                     and row.get('mode') == 'pilot_task'), None)
    revision = records if boundary is None else records[:boundary]
    task = [] if boundary is None else records[boundary:]
    revision_receipts = [row.get('receipt') for row in revision if row.get('stage') == 'actual_evaluation']
    task_receipts = [row.get('receipt') for row in task if row.get('stage') == 'actual_evaluation']
    if result.get('child_invoked') and boundary is not None:
        task_receipts.append(result.get('child_receipt'))
    before = best([result.get('best_after_revision'), *revision_receipts])
    total = best([result.get('best_total'), before, *revision_receipts, *task_receipts])
    return {'boundary': boundary, 'revision': revision_receipts, 'task': task_receipts,
            'task_records': task, 'before': before, 'task_best': best(task_receipts), 'total': total,
            'behavior': behavior(task)}


def minimum_observed_goal(receipts, known=None):
    values = [goal_deficit(receipt) for receipt in receipts]
    values = [value for value in values if value is not None]
    if type(known) is int and known >= 0:
        values.append(known)
    return min(values) if values else None


def candidate_valid(candidate, anchor_source):
    if not candidate.get('candidate_accepted'):
        return False
    source = candidate.get('candidate_source')
    try:
        return (hashlib.sha256(source.encode('utf-8')).hexdigest() == candidate.get('candidate_source_hash')
                and hashlib.sha256(anchor_source.encode('utf-8')).hexdigest() == candidate.get('anchor_source_hash')
                and function_hash(source, 'improve') == function_hash(anchor_source, 'improve')
                and function_hash(source, 'revise') != function_hash(anchor_source, 'revise'))
    except (AttributeError, SyntaxError, ValueError):
        return False


def branch_summary(result, parts):
    known = result.get('known_goal_deficit')
    revision_best = best(parts['revision'])
    revision_goal = goal_deficit(revision_best)
    task_goal = goal_deficit(parts['task_best'])
    before_goal = goal_deficit(parts['before'])
    return {'child_invoked': bool(result.get('child_invoked')),
            'stopped_before_start': bool(result.get('stopped_before_start')),
            'child_receipt': receipt_summary(result.get('child_receipt')),
            'revision_evaluation_count': len(parts['revision']),
            'task_evaluation_count': sum(row.get('stage') == 'actual_evaluation' for row in parts['task_records']),
            'revision_best_discovery': receipt_summary(revision_best),
            'best_after_revision': receipt_summary(parts['before']),
            'task_phase_best': receipt_summary(parts['task_best']),
            'actual_best_total': receipt_summary(parts['total']),
            'minimum_revision_observed_goal_deficit': minimum_observed_goal([parts['before'], *parts['revision']], known),
            'minimum_task_observed_goal_deficit': minimum_observed_goal(parts['task']),
            'minimum_total_observed_goal_deficit': minimum_observed_goal(
                [parts['before'], parts['total'], *parts['revision'], *parts['task']], known),
            'revision_terminal_discovery_beyond_known': bool(success(revision_best) and not result.get('known_success')),
            'revision_goal_discovery_beyond_known': bool(revision_goal is not None and finite_number(known) and revision_goal < known),
            'task_terminal_discovery_beyond_revision': bool(success(parts['task_best']) and not success(parts['before'])),
            'task_goal_discovery_beyond_revision': bool(task_goal is not None and before_goal is not None and task_goal < before_goal),
            'task_behavior_hash': digest(parts['behavior']), 'cost': result.get('cost', {})}


def audit_pair(old, new, candidate, anchor_source, integrity_errors=()):
    errors = list(integrity_errors)
    old_parts, new_parts = phases(old), phases(new)
    valid_candidate = candidate_valid(candidate, anchor_source)
    if candidate.get('candidate_accepted') and not valid_candidate:
        errors.append('Accepted candidate fails the frozen revise-only source/hash contract')
    task_changed = False
    child_source = new.get('child_source')
    if child_source is not None:
        try:
            if hashlib.sha256(child_source.encode('utf-8')).hexdigest() != new.get('child_source_hash'):
                errors.append('New child source hash mismatch')
            else:
                task_changed = function_hash(child_source, 'improve') != function_hash(anchor_source, 'improve')
        except (AttributeError, SyntaxError, ValueError):
            errors.append('New child source cannot be independently parsed')
    for label, result, parts in (('old', old, old_parts), ('new', new, new_parts)):
        if result.get('child_invoked') and parts['boundary'] is None:
            errors.append(label + ' child invocation has no pilot_task record boundary')
        if result.get('task_behavior_hash') and result['task_behavior_hash'] != digest(parts['behavior']):
            errors.append(label + ' task behavior hash disagrees with frozen execution records')
    if old.get('source_checkpoint_hash') != new.get('source_checkpoint_hash'):
        errors.append('Old/new branches used different checkpoint hashes')
    behavior_changed = old_parts['behavior'] != new_parts['behavior']
    task_best, old_total, before = new_parts['task_best'], old_parts['total'], new_parts['before']
    # The comparison must beat every result retained by the fixed system and
    # results already available before the child's invocation. In particular,
    # a success found inside revise and merely returned again is not utility.
    terminal = bool(success(task_best) and usable(old_total) and usable(before)
                    and not success(old_total) and not success(before)
                    and not old.get('known_success') and not new.get('known_success'))
    # Absolute-error ranking includes tool failures. It can prefer a cleaner
    # plan with a worse task deficit and thereby hide a stronger goal already
    # observed in another replay. Partial credit must beat ALL observed goals.
    old_goal_bound = minimum_observed_goal(
        [old_total, old_parts['before'], *old_parts['revision'], *old_parts['task']], old.get('known_goal_deficit'))
    prechild_goal_bound = minimum_observed_goal(
        [before, *new_parts['revision']], new.get('known_goal_deficit'))
    new_goal = goal_deficit(task_best)
    partial = bool(new_goal is not None and old_goal_bound is not None and prechild_goal_bound is not None
                   and new_goal < old_goal_bound and new_goal < prechild_goal_bound)
    eligible = bool(not errors and valid_candidate and task_changed and behavior_changed)
    return {'integrity_valid': not errors, 'integrity_errors': errors,
            'candidate_valid': valid_candidate, 'actual_task_function_changed': task_changed,
            'actual_task_behavior_changed': behavior_changed,
            'old': branch_summary(old, old_parts), 'new': branch_summary(new, new_parts),
            'old_minimum_observed_goal_bound': old_goal_bound,
            'prechild_minimum_observed_goal_bound': prechild_goal_bound,
            'terminal_gain_beyond_old_total_and_prechild': terminal,
            'goal_gain_beyond_old_total_and_prechild': partial,
            'primary_terminal_gain': bool(eligible and terminal),
            'primary_goal_deficit_gain': bool(eligible and partial),
            'primary_meta_utility_gain': bool(eligible and (terminal or partial))}


def verify_file(path, expected, errors, label):
    if not path.is_file() or sha(path) != expected:
        errors.append(label + ': frozen file missing or hash mismatch')
        return False
    return True


def verify_manifest(folder, manifest, errors, label):
    verified = {}
    for relative, expected in manifest.items():
        try:
            path = member(folder, relative)
            local = []
            valid = verify_file(path, expected, local, label + '/' + relative)
            errors.extend(local)
            verified[relative.replace('\\', '/')] = valid
        except ValueError as exc:
            errors.append(label + ': ' + str(exc))
    return verified


def total_cost(costs):
    return {field: sum(cost.get(field, 0) for cost in costs) for field in COST_FIELDS}


def audit(study):
    study = study.resolve()
    protocol = read(study / 'protocol.json')
    selection = read(study / 'FROZEN_CASE_SELECTION.json')
    predictions = read(study / 'PREDICTIONS_FROZEN.json')
    candidates = read(study / 'CANDIDATES_FROZEN.json')
    global_errors = []
    prediction_errors, candidate_errors = [], []
    verified = verify_manifest(study, predictions, prediction_errors, 'predictions')
    candidate_verified = verify_manifest(study, candidates, candidate_errors, 'candidates')
    for relative, expected in protocol.get('code', {}).items():
        verify_file(member(study / 'code_snapshot', relative), expected, global_errors, 'code_snapshot/' + relative)
    source_name = protocol['args']['source']
    source = member(study.parent, source_name)
    if source.parent != study.parent:
        raise ValueError('Source must be one sibling checkpoint study')
    source_ok = verify_file(source / 'META_CHECKPOINTS.json', protocol['source_index_sha256'], global_errors, 'source index')
    manifest_ok = verify_file(source / 'CHECKPOINTS_FROZEN.json', protocol['source_manifest_sha256'], global_errors, 'source manifest')
    if manifest_ok:
        verify_manifest(source, read(source / 'CHECKPOINTS_FROZEN.json'), global_errors, 'source checkpoint')
    if source_ok:
        index = read(source / 'META_CHECKPOINTS.json')
        expected_selection = index['cases'][:protocol['selected_cases']]
        if digest(expected_selection) != digest(selection):
            global_errors.append('Case selection does not match the frozen source order')
    selected_ids = [row['case_id'] for row in selection]
    if selected_ids != protocol['selected_case_ids'] or len(selected_ids) != protocol['selected_cases']:
        global_errors.append('Selected case IDs/count do not match the pilot protocol')
    anchor = protocol['anchor_source']
    if hashlib.sha256(anchor.encode('utf-8')).hexdigest() != protocol['anchor_source_hash']:
        global_errors.append('Anchor source hash mismatch')
    original_path = study / 'META_UTILITY_RESULTS.json'
    original = read(original_path) if original_path.is_file() else {}
    legacy = {(row['case_id'], row['checkpoint']): row for row in original.get('rows', [])}
    rows, generation_costs, branch_costs, unavailable_costs = [], {}, [], []
    for case in selection:
        cid = case['case_id']
        candidate_key = cid + '/candidate.json'
        candidate_path = member(study, candidate_key)
        frozen_candidate = verified.get(candidate_key) and candidate_verified.get(candidate_key)
        if frozen_candidate:
            candidate = read(candidate_path)
            generation_costs[cid] = candidate.get('cost', {})
        else:
            candidate = {'candidate_accepted': False}
            generation_costs[cid] = {}
            unavailable_costs.append(candidate_key)
        generation_issues = []
        generation_limits = protocol.get('generation_budget', protocol['branch_budget'])
        generation_cost = generation_costs[cid]
        for field, limit in (('logical_calls', 'calls'), ('new_replays', 'replays'), ('new_queries', 'queries')):
            if generation_cost.get(field, 0) > generation_limits[limit]:
                generation_issues.append('Generation exceeded the frozen ' + limit + ' allowance')
        if generation_cost.get('logical_tokens', 0) + generation_cost.get('unknown_reserved_tokens', 0) > generation_limits['tokens']:
            generation_issues.append('Generation exceeded the frozen token allowance including UNKNOWN reservations')
        for checkpoint in ('support_2', 'held_out'):
            issues = [*global_errors, *generation_issues]
            if not frozen_candidate:
                issues.append('Candidate is missing or fails one of the two frozen manifests')
            old_new = {}
            for label in ('old', 'new'):
                key = '/'.join((cid, checkpoint, label + '.json'))
                if not verified.get(key):
                    issues.append(label + ' prediction is missing or fails its frozen hash')
                    old_new[label] = {}
                    unavailable_costs.append(key)
                else:
                    old_new[label] = read(member(study, key))
                    branch_costs.append(old_new[label].get('cost', {}))
            row = audit_pair(old_new['old'], old_new['new'], candidate, anchor, issues)
            row.update(case_id=cid, checkpoint=checkpoint,
                       source_checkpoint_hash=old_new['old'].get('source_checkpoint_hash'),
                       original_reported_meta_utility_gain=legacy.get((cid, checkpoint), {}).get('measured_meta_utility_gain'))
            for label in ('old', 'new'):
                limits = protocol['branch_budget']
                cost = row[label]['cost']
                for field, limit in (('logical_calls', 'calls'), ('new_replays', 'replays'), ('new_queries', 'queries')):
                    if cost.get(field, 0) > limits[limit]:
                        row['integrity_errors'].append(label + ' exceeded the frozen ' + limit + ' allowance')
                if cost.get('logical_tokens', 0) + cost.get('unknown_reserved_tokens', 0) > limits['tokens']:
                    row['integrity_errors'].append(label + ' exceeded the frozen token allowance including UNKNOWN reservations')
            if row['integrity_errors']:
                row.update(integrity_valid=False, primary_terminal_gain=False,
                           primary_goal_deficit_gain=False, primary_meta_utility_gain=False)
            rows.append(row)
    return {'audit_version': 2, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'audit_code_sha256': sha(Path(__file__)), 'study': study.name,
            'input_hashes': {name: sha(study / name) for name in
                             ('protocol.json', 'FROZEN_CASE_SELECTION.json', 'PREDICTIONS_FROZEN.json', 'CANDIDATES_FROZEN.json')},
            'integrity_errors': global_errors + prediction_errors + candidate_errors,
            'rows': rows, 'selected_case_denominator': len(selection),
            'selected_assay_denominator': 2 * len(selection),
            'candidate_generation_cost': generation_costs,
            'total_generation_cost_once': total_cost(generation_costs.values()),
            'total_continuation_cost': total_cost(branch_costs),
            'total_cost_including_generation_once': total_cost([*generation_costs.values(), *branch_costs]),
            'cost_totals_complete': not unavailable_costs,
            'unavailable_cost_artifacts': unavailable_costs,
            'cost_notice': 'Totals use verified frozen artifacts only. If cost_totals_complete is false, missing or corrupt artifacts have unknown cost, never assumed zero cost.',
            'summary': {'integrity_valid_pairs': sum(row['integrity_valid'] for row in rows),
                        'actual_task_changes': sum(row['actual_task_function_changed'] for row in rows),
                        'primary_terminal_gains': sum(row['primary_terminal_gain'] for row in rows),
                        'primary_goal_deficit_gains': sum(row['primary_goal_deficit_gain'] for row in rows),
                        'support_gains': sum(row['primary_meta_utility_gain'] for row in rows if row['checkpoint'] == 'support_2'),
                        'held_out_gains': sum(row['primary_meta_utility_gain'] for row in rows if row['checkpoint'] == 'held_out'),
                        'original_reported_gains_rejected': sum(row['original_reported_meta_utility_gain'] is True
                                                               and not row['primary_meta_utility_gain'] for row in rows)},
            'primary_contract': 'A verified revise-only candidate must change the actual descendant improve AST and its executed task behavior. A child task success must exceed all successes already discovered by the old system or the new reviser. Partial goal credit must beat the minimum valid goal deficit among EVERY old revision/task observation and EVERY new pre-child revision observation, as well as the known incumbent; absolute-error-based plan selection must not hide previously achieved goals. Revision discoveries, cached repetition of them, and fewer tool errors without goal progress are not next-child utility. Missing, invalid and failed pairs stay in the denominator.',
            'budget_interpretation': 'Continuation allowances are matched. Generation costs are counted once per selected case and are not granted to the old arm; full end-to-end matched-budget superiority remains untested.',
            'scope': 'Independent post-freeze conditional within-case development audit. No model calls, benchmark labels, PDF changes, or modifications to frozen predictions or original metrics.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    study = member(HERE / 'studies', args.run)
    if study.parent != (HERE / 'studies').resolve():
        raise ValueError('Use a single study directory name')
    result = audit(study)
    target = study / OUTPUT
    temporary = target.with_suffix('.json.pending')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, target)
    print('META_UTILITY_POSTFREEZE_AUDIT', args.run, json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
