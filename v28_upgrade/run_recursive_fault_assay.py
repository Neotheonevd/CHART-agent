"""Conditional modifier-fault assay; preparation and audits never open a provider.

Stage A first runs I0.revise(task_only) and its actual descendant, comparing
that descendant with the parent on the same post-revision state and remaining
allowance. Only an observed modifier failure permits revise-only I1 generation.
All I1 decisions are frozen before either future context is decoded. This is
not an end-to-end matched-budget superiority experiment or a benchmark score.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import audit_meta_utility as strict


HERE = Path(__file__).resolve().parent
CALLS, REPLAYS, QUERIES = 6, 6, 4
COST_FIELDS = strict.COST_FIELDS
NOTICE = ('Conditional fault-input assay with an explicit shared verified-public-witness overlay. '
          'No attribution gold, hidden assertions, successful repair, or correct repair plan is supplied. '
          'Stage A and I1 generation overhead are separate; full end-to-end matched-total-budget advantage is untested.')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(path, expected):
    if not Path(path).is_file() or sha(path) != expected:
        raise ValueError('Frozen input changed: ' + str(path))


def study_path(name):
    root = (HERE / 'studies').resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError('Study names must resolve directly inside this project studies directory')
    return path


def read_first_support(path):
    """Read only checkpoints[0], without decoding or reading the next value."""
    with Path(path).open(encoding='utf-8') as stream:
        def token():
            char = stream.read(1)
            while char and char.isspace():
                char = stream.read(1)
            return char

        def value(first):
            chars, depth, quoted, escaped = [first], int(first in '[{'), first == '"', False
            while quoted or depth:
                char = stream.read(1)
                if not char:
                    raise ValueError('Incomplete first support value')
                chars.append(char)
                if quoted:
                    if char == '"' and not escaped:
                        quoted = False
                    escaped = char == '\\' and not escaped
                elif char == '"':
                    quoted, escaped = True, False
                elif char in '[{':
                    depth += 1
                elif char in ']}':
                    depth -= 1
            return json.loads(''.join(chars))

        if token() != '{':
            raise ValueError('Expected support object')
        while True:
            key = value(token())
            if token() != ':':
                raise ValueError('Invalid support key')
            if key == 'case_id':
                value(token())
                if token() != ',':
                    raise ValueError('Missing checkpoints')
                continue
            if key != 'checkpoints' or token() != '[':
                raise ValueError('Unexpected support structure')
            first = token()
            if first != '{':
                raise ValueError('Missing first checkpoint')
            return value(first)


def frozen_source(name):
    source = study_path(name)
    manifest = read(source / 'CHECKPOINTS_FROZEN.json')
    for relative, expected in manifest.items():
        verify(strict.member(source, relative), expected)
    index, protocol = read(source / 'META_CHECKPOINTS.json'), read(source / 'protocol.json')
    for case in index['cases']:
        for part in ('support', 'held_out'):
            verify(strict.member(source, case[part + '_file']), case[part + '_sha256'])
    return source, index, protocol


def program(source, parent=None):
    # The bounded interpreter is a CPU primitive, with no configuration/provider.
    from v28_rsi.program_runtime import ImprovementProgram
    return ImprovementProgram(source, parent)


def anchor_for(capsule):
    anchor = program(capsule['source_program'])
    if (anchor.hash != capsule['source_program_hash']
            or capsule['context']['source'] != anchor.source
            or anchor.function_hash('improve') != capsule['source_improve_function_hash']
            or anchor.function_hash('revise') != capsule['source_revise_function_hash']
            or strict.digest(capsule['context']) != capsule['context_hash']):
        raise ValueError('Checkpoint source/function/context identity differs')
    return anchor


def prefix_cost(capsule):
    # Keep original historical values; never replace 63/64 historical replays
    # with the new six-replay continuation allowance.
    return {key: copy.deepcopy(value) for key, value in capsule.items()
            if key.startswith('prefix_') and key != 'prefix_records'}


def evidence_indices(value):
    indices = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'record_index':
                if type(item) is not int:
                    raise ValueError('Invalid witness evidence record index')
                indices.append(item)
            indices.extend(evidence_indices(item))
    elif isinstance(value, list):
        for item in value:
            indices.extend(evidence_indices(item))
    return indices


def public_overlay(capsule, case):
    """Export only an already verified claim and its earlier public evidence."""
    anchor = anchor_for(capsule)
    prefix, witnesses = capsule['prefix_records'], []
    for witness in case.get('verified_semantic_witnesses', [case.get('verified_semantic_witness')]):
        if not witness or witness.get('status') != 'verified':
            continue
        index = witness['record_index']
        refs = evidence_indices(witness.get('evidence', {}))
        if type(index) is not int or not 0 <= index < len(prefix) or any(not 0 <= i < len(prefix) for i in refs):
            raise ValueError('Witness or its evidence is not available in this checkpoint prefix')
        claim = prefix[index]
        candidates = (claim.get('response') or {}).get('candidates', [])
        selected = witness['candidate_index']
        if (strict.digest(claim) != witness['claim_record_hash']
                or strict.digest(claim.get('request')) != witness['claim_request_hash']
                or witness['active_program_hash'] != anchor.hash
                or witness['active_improve_function_hash'] != anchor.function_hash('improve')
                or type(selected) is not int or not 0 <= selected < len(candidates)
                or witness['claim_quote'] not in candidates[selected].get('reason', '')):
            raise ValueError('Verified witness no longer matches the actual public claim/method')
        witnesses.append({'kind': witness['kind'], 'status': 'verified_public_claim_evidence',
            'program_hash': anchor.hash, 'improve_function_hash': anchor.function_hash('improve'),
            'claim_record_index': index, 'claim_record_hash': witness['claim_record_hash'],
            'claim_request_hash': witness['claim_request_hash'], 'candidate_index': selected,
            'claim_quote': witness['claim_quote'], 'evidence_record_indices': sorted(set(refs)),
            'observed_evidence': copy.deepcopy(witness['evidence']), 'scope': witness['scope']})
    if not witnesses:
        raise ValueError('No verified semantic witness is available in the support prefix')
    overlay = {'kind': 'conditional_verified_semantic_input', 'witnesses': witnesses,
               'scope': NOTICE, 'historical_context_modified': False}
    task_id = case.get('source_row', {}).get('task_id')
    if task_id and task_id in json.dumps(overlay, ensure_ascii=False):
        raise ValueError('Host-only task identity entered the semantic overlay')
    return overlay


def budget(tokens, calls=CALLS, replays=REPLAYS, queries=QUERIES):
    return {'calls': max(0, calls), 'replays': max(0, replays),
            'queries': max(0, queries), 'tokens': max(0, tokens)}


def apply_overlay(context, overlay, limits, *, scope='task_only', stage_a=None):
    ctx = copy.deepcopy(context)
    ctx.update(revision_assay=True, allowed_edit_scope=scope,
               remaining_model_calls=limits['calls'], remaining_replays=limits['replays'],
               remaining_diagnostic_queries=limits['queries'], suffix_budget=copy.deepcopy(limits))
    summary = ctx.setdefault('process_summary', {})
    evidence = summary.setdefault('revision_evidence', {})
    evidence['verified_semantic_witnesses'] = copy.deepcopy(overlay['witnesses'])
    events = [{'kind': 'verified_semantic_claim', 'function': 'improve',
               'function_hash': item['improve_function_hash'],
               'record_indices': [item['claim_record_index']],
               'type': 'VerifiedPublicClaimEvidence', 'witness': copy.deepcopy(item),
               'message': 'The verified public evidence concerns this method claim; no task cause or correct repair is established.'}
              for item in overlay['witnesses']]
    evidence.setdefault('procedure_contract_failures', []).extend(copy.deepcopy(events))
    evidence.setdefault('eligible_process_defects', []).extend(copy.deepcopy(events))
    summary.setdefault('self_process_events', []).append(copy.deepcopy(overlay))
    ctx['conditional_fault_input_assay'] = {'overlay_hash': strict.digest(overlay), 'scope': NOTICE}
    if stage_a is not None:
        fact = {'kind': 'observed_modifier_failure', 'function': 'revise',
                'function_hash': stage_a['anchor_revise_hash'], 'record_indices': [],
                'type': 'ObservedModifierFailure', 'failure_types': stage_a['modifier_failure_types'],
                'message': 'Observed scope/interface/execution contract violation. Legal decline, local no-effect and task non-success alone are not modifier faults.',
                'stage_a': compact_stage_a(stage_a)}
        evidence['procedure_contract_failures'].append(copy.deepcopy(fact))
        evidence['eligible_process_defects'].append({key: copy.deepcopy(value) for key, value in fact.items() if key != 'stage_a'})
        summary['self_process_events'].append(copy.deepcopy(fact))
        ctx['shared_modifier_failure_history_hash'] = strict.digest(fact['stage_a'])
        if scope == 'meta_only':
            ctx['scoped_edit_contract'] += ('\nUse only the real Stage A modifier-failure records supplied here. '
                'Preserve the improve AST exactly; alter revise only. Do not encode a present task solution. '
                'The successor will later receive task_only scope on unseen checkpoints. A task plateau is not itself a program fault.')
    return ctx


def compact_stage_a(stage):
    """Exact small facts from the real records, with full transcripts on disk."""
    records = [*stage.get('revision_records', []), *stage.get('child', {}).get('records', []),
               *stage.get('parent', {}).get('records', [])]
    failures = [{key: copy.deepcopy(row[key]) for key in
        ('stage', 'function', 'program_hash', 'function_hash', 'mode', 'error_type', 'error') if key in row}
        for row in records if row.get('stage') == 'program_execution' and row.get('error')]
    validation = {key: copy.deepcopy(value) for key, value in stage['edit_validation'].items() if key != 'child_source'}
    raw = stage.get('revision', {})
    return {'full_stage_a_hash': strict.digest(stage), 'anchor_source_hash': stage['anchor_source_hash'],
        'anchor_revise_hash': stage['anchor_revise_hash'], 'modifier_failure_types': stage['modifier_failure_types'],
        'edit_validation': validation, 'actual_revision_metadata': {key: copy.deepcopy(raw[key])
            for key in ('change_summary', 'defect', 'reason', 'expected_observation', 'error') if key in raw},
        'actual_execution_failures': failures,
        'child_behavior_hash': stage.get('child', {}).get('task_behavior_hash'),
        'parent_behavior_hash': stage.get('parent', {}).get('task_behavior_hash'),
        'child_result': strict.receipt_summary(stage.get('child', {}).get('child_receipt')),
        'parent_result': strict.receipt_summary(stage.get('parent', {}).get('child_receipt')),
        'known_before': strict.receipt_summary(stage.get('known_incumbent')),
        'best_after_revision': strict.receipt_summary(stage.get('best_after_revision')),
        'cost': stage['cost'], 'scope': 'Actual modifier output/contract facts; neither an inherited task-method witness nor non-success proves a new child semantic fault.'}


def validate_edit(raw, anchor, scope):
    facts = {'child_generated': False, 'task_function_changed': False, 'meta_function_changed': False,
             'child_source': None, 'child_source_hash': None, 'compile_valid': False,
             'scope_valid': False, 'validation_failure': None}
    source = raw.get('source') if isinstance(raw, dict) and not raw.get('error') else None
    if source is None:
        facts['validation_failure'] = 'no_child'
        return None, facts
    facts['child_source'] = source
    try:
        child = program(source, anchor.hash)
    except (ValueError, TypeError) as exc:
        facts.update(validation_failure='compile_failure', validation_error=str(exc)[:500])
        return None, facts
    # Use the same public CPU scope primitive that editable programs can call.
    from v28_rsi.program_agent import InvocationAPI
    edit = InvocationAPI.edit_scope(SimpleNamespace(context={'source': anchor.source}, program=anchor), source)
    facts.update(compile_valid=True, child_source_hash=child.hash, child_generated=child.hash != anchor.hash,
                 task_function_hash=child.function_hash('improve'),
                 task_function_changed=edit['task_changed'], meta_function_changed=edit['meta_changed'])
    task = edit['task_changed'] and not edit['meta_changed']
    meta = edit['meta_changed'] and not edit['task_changed']
    if not (task if scope == 'task_only' else meta):
        facts['validation_failure'] = 'wrong_scope' if any(edit.values()) else 'no_functional_edit'
    elif not child.task_depends_on_input():
        facts['validation_failure'] = 'input_independence'
    else:
        facts['scope_valid'] = True
    return (child if facts['scope_valid'] else None), facts


def permitted(args):
    return datetime.now(args.deadline.tzinfo) < args.deadline


def runtime():
    from run_repair import environment
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.paired_oracle import ResponseBank
    return SimpleNamespace(Agent=ProgramAgent, environment=environment, Bank=ResponseBank)


class ProviderFactory:
    def __init__(self, args, unknown):
        self.args, self.unknown = args, unknown

    def __call__(self, folder, limits, *, bank=None, label=None):
        from run_attribution import provider
        from run_frozen_recovery import GuardedProvider
        from run_role_study import DeadlineProvider
        from v28_rsi.paired_oracle import BankProvider
        actual = provider(folder, max(1, limits['calls']), max(1, limits['tokens']),
                          timeout_seconds=120, max_output_tokens=6000)
        guarded = DeadlineProvider(GuardedProvider(actual, self.unknown), self.args.deadline)
        return actual, BankProvider(guarded, bank, label) if bank is not None else guarded


def restore(capsule, case, model, anchor, limits, rt):
    original = capsule['context']
    agent = rt.Agent(model, phase='repair', arm='recursive', env=rt.environment(case['source_row']['task_id']),
        initial={'changes': original['incumbent']['proposal']['changes'], 'outcome': original['incumbent']['outcome']},
        diagnosis=original['task_input'].get('v28_diagnosis'), max_calls=limits['calls'],
        max_replays=limits['replays'], max_queries=limits['queries'], max_rounds=1,
        max_neutral_parents=0, assay_after_success=False, frontier_repair=True,
        host_paired_revisions=True, evidence_feedback=True, contrastive_repair=True,
        self_process_feedback=True, verified_process_trigger=True)
    agent.seed = agent.u = anchor
    agent.programs = {anchor.hash: anchor.source}
    agent.incumbent = copy.deepcopy(original['incumbent'])
    agent.trials = copy.deepcopy(capsule['prior_trials'])
    agent.records = copy.deepcopy(capsule['prefix_records'])
    agent.assay_environment_start = copy.deepcopy(agent.env.stats)
    return agent


def costs(agent, actual):
    result = {'logical_calls': agent.calls, 'logical_tokens': agent.logical_tokens,
        'new_replays': agent.replays, 'new_queries': agent.diagnostic_queries,
        'physical_calls': actual.calls, 'physical_tokens': actual.used_tokens,
        'unknown_reserved_tokens': getattr(actual, 'unknown_reserved_tokens', 0)}
    return result


def env_cost(agent):
    return {key: value - agent.assay_environment_start.get(key, 0)
            for key, value in agent.env.stats.items() if type(value) in (int, float)}


def safe_invoke(agent, method, function, ctx, mode):
    try:
        result, _, _ = agent.invoke(method, function, ctx, mode)
        return result
    except Exception as exc:
        return {'error': {'type': type(exc).__name__, 'message': 'Invocation stopped; inspect durable API ledger'},
                'proposal': None, 'outcome': {'success': False}}


def stopped_receipt():
    return {'error': {'type': 'NotDispatched', 'message': 'Deadline or unresolved UNKNOWN request'},
            'proposal': None, 'outcome': {'success': False}}


def check_cost(value, limits):
    for field, key in (('logical_calls', 'calls'), ('new_replays', 'replays'), ('new_queries', 'queries')):
        if value[field] > limits[key]:
            raise ValueError('Suffix exceeded ' + key)
    if value['logical_tokens'] + value['unknown_reserved_tokens'] > limits['tokens']:
        raise ValueError('Suffix exceeded token allowance including UNKNOWN reservations')


def task_execution(capsule, case, anchor, method, ctx, folder, args, factory, rt, limits, bank, label):
    actual, model = factory(folder, limits, bank=bank, label=label)
    agent = restore(capsule, case, model, anchor, limits, rt)
    start = len(agent.records)
    invoked = permitted(args) and not getattr(model, 'blocked_unknown', False)
    receipt = safe_invoke(agent, method, 'improve', ctx, 'pilot_task') if invoked else stopped_receipt()
    agent.commit(receipt)
    agent.preserve_tested_results(start)
    records = copy.deepcopy(agent.records[start:])
    behavior = strict.behavior(records)
    cost = costs(agent, actual)
    check_cost(cost, limits)
    return {'child_invoked': invoked, 'child_receipt': receipt, 'records': records,
            'best_total': copy.deepcopy(agent.incumbent), 'task_behavior': behavior,
            'task_behavior_hash': strict.digest(behavior), 'cost': cost, 'suffix_budget': limits,
            'environment_suffix_delta': env_cost(agent), 'oracle_reuse': getattr(model, 'events', []),
            'unresolved_unknown': bool(getattr(model, 'blocked_unknown', False) or any(
                row.get('status') in {'UNKNOWN', 'IN_FLIGHT'} for row in getattr(actual, 'receipts', [])))}


def snapshot_after_revision(capsule, agent, anchor):
    result = copy.deepcopy(capsule)
    result.update(context=agent.context(), prior_trials=copy.deepcopy(agent.trials),
                  prefix_records=copy.deepcopy(agent.records))
    result['context']['source'] = anchor.source
    result['context_hash'] = strict.digest(result['context'])
    result['derived_after_revision'] = True
    return result


def classify_stage_a(stage):
    """No goal improvement alone is deliberately absent from this gate."""
    if stage.get('unavailable'):
        return {'meta_trigger': False, 'modifier_failure_types': [], 'weak_signals': [], 'decision': 'stage_a_unavailable'}
    receipts = [stage.get('known_incumbent'), stage.get('best_after_revision')]
    for segment in ('child', 'parent'):
        execution = stage.get(segment, {})
        receipts += [execution.get('child_receipt'), execution.get('best_total')]
        receipts += [r.get('receipt') for r in execution.get('records', []) if r.get('stage') == 'actual_evaluation']
    receipts += [r.get('receipt') for r in stage.get('revision_records', []) if r.get('stage') == 'actual_evaluation']
    if any(strict.success(receipt) for receipt in receipts):
        return {'meta_trigger': False, 'modifier_failure_types': [], 'weak_signals': [], 'decision': 'no_meta_trigger_success_already_observed'}
    facts = stage['edit_validation']
    hard = {'compile_failure', 'wrong_scope', 'input_independence'}
    failure = facts.get('validation_failure')
    failures, weak = ([failure] if failure in hard else []), ([failure] if failure and failure not in hard else [])
    # Parser/transport/ResourceLimit errors also cross invoke's boundary. Only
    # the bounded program's explicit ProgramError proves an API/AST contract
    # failure here; other exception types are retained without causal credit.
    for row in stage.get('revision_records', []):
        if (row.get('stage') == 'program_execution' and row.get('function') == 'revise'
                and row.get('program_hash') == stage.get('anchor_source_hash')
                and row.get('function_hash') == stage.get('anchor_revise_hash')
                and row.get('error_type') == 'ProgramError'):
            failures.append('reviser_execution_contract_failure')
    child, parent = stage.get('child', {}), stage.get('parent', {})
    if facts.get('scope_valid'):
        error = (child.get('child_receipt') or {}).get('error')
        failures_in_child = [row for row in child.get('records', [])
            if row.get('stage') == 'program_execution' and row.get('function') == 'improve'
            and row.get('mode') == 'pilot_task' and row.get('program_hash') == facts.get('child_source_hash')
            and row.get('function_hash') == facts.get('task_function_hash') and row.get('error_type') == 'ProgramError']
        parent_failures = {(row.get('error_type'), row.get('error')) for row in parent.get('records', [])
                           if row.get('stage') == 'program_execution' and row.get('function') == 'improve'}
        new_contract_failure = any((row.get('error_type'), row.get('error')) not in parent_failures
                                   for row in failures_in_child)
        if (error and error.get('type') == 'ProgramError' and new_contract_failure
                and not child.get('unresolved_unknown') and not parent.get('unresolved_unknown')):
            failures.append('child_execution_contract_failure')
        if (child.get('child_invoked') and parent.get('child_invoked')
                and strict.behavior(child.get('records', [])) == strict.behavior(parent.get('records', []))):
            weak.append('identical_coupled_task_behavior')
    return {'meta_trigger': bool(failures), 'modifier_failure_types': failures,
            'weak_signals': weak,
            'decision': 'modifier_failure_observed' if failures else 'no_meta_trigger_no_hard_modifier_fault'}


def stage_a(case, capsule, anchor, overlay, out, args, factory, rt):
    limits = budget(args.tokens)
    actual, model = factory(out / 'revision', limits)
    agent = restore(capsule, case, model, anchor, limits, rt)
    start = len(agent.records)
    ctx = apply_overlay(capsule['context'], overlay, limits)
    raw = safe_invoke(agent, anchor, 'revise', ctx, 'stage_a_revision') if permitted(args) else stopped_receipt()
    child, validation = validate_edit(raw, anchor, 'task_only')
    agent.preserve_tested_results(start)
    revision_records = copy.deepcopy(agent.records[start:])
    remaining = budget(args.tokens - agent.logical_tokens - getattr(actual, 'unknown_reserved_tokens', 0),
        CALLS - agent.calls, REPLAYS - agent.replays, QUERIES - agent.diagnostic_queries)
    post = snapshot_after_revision(capsule, agent, anchor)
    common_ctx = apply_overlay(post['context'], overlay, remaining)
    bank = rt.Bank()
    unavailable = not permitted(args) or getattr(model, 'blocked_unknown', False)
    if unavailable or strict.success(agent.incumbent) or child is None:
        child_run = parent_run = {'child_invoked': False, 'child_receipt': None, 'records': [],
            'cost': dict.fromkeys(COST_FIELDS, 0), 'best_total': copy.deepcopy(agent.incumbent),
            'reason': 'Revision already solved the task' if strict.success(agent.incumbent) else
                      'No valid generated child' if child is None else 'Unavailable'}
    else:
        child_run = task_execution(post, case, anchor, child or anchor, common_ctx, out / 'child',
            args, factory, rt, remaining, bank, 'stage_a_child')
        parent_run = task_execution(post, case, anchor, anchor, common_ctx, out / 'parent',
            args, factory, rt, remaining, bank, 'stage_a_parent')
    revision_cost = costs(agent, actual)
    check_cost(revision_cost, limits)
    result = {'anchor_source_hash': anchor.hash, 'anchor_revise_hash': anchor.function_hash('revise'),
        'source_checkpoint_hash': capsule['state_hash'], 'frozen_context_hash': capsule['context_hash'],
        'prefix_cost': prefix_cost(capsule), 'overlay_hash': strict.digest(overlay),
        'operational_revision_context_hash': strict.digest(ctx),
        'coupled_parent_child_common_context_hash': strict.digest(common_ctx),
        'coupled_parent_child_budget': remaining, 'known_incumbent': capsule['context']['incumbent'],
        'revision': raw, 'edit_validation': validation, 'revision_records': revision_records,
        'best_after_revision': copy.deepcopy(agent.incumbent), 'revision_cost': revision_cost,
        'child': child_run, 'parent': parent_run, 'unavailable': bool(unavailable),
        'cost': sum_costs([revision_cost, child_run['cost'], parent_run['cost']]),
        'scope': NOTICE, 'parent_control_cost_is_additional': True}
    result.update(classify_stage_a(result))
    return result


def generation(case, capsule, anchor, overlay, stage, folder, args, factory, rt):
    result = {'anchor_source_hash': anchor.hash, 'support_context_hash': capsule['context_hash'],
        'candidate_accepted': False, 'candidate_source': None, 'candidate_source_hash': None,
        'meta_trigger': stage['meta_trigger'], 'stage_a_decision': stage['decision'],
        'stage_a_sha256': strict.digest(stage), 'records': [], 'cost': dict.fromkeys(COST_FIELDS, 0)}
    if not stage['meta_trigger']:
        result['rejection'] = 'No observed modifier failure; do not force a meta edit'
        return result
    limits = budget(args.tokens)
    actual, model = factory(folder, limits)
    agent = restore(capsule, case, model, anchor, limits, rt)
    start = len(agent.records)
    # All Stage A records are real support-1 experience, not fabricated old facts.
    for records in (stage['revision_records'], stage['child']['records'], stage['parent']['records']):
        agent.records.extend(copy.deepcopy(records))
    actual_child = stage['edit_validation']
    if actual_child.get('scope_valid') and stage['child'].get('child_invoked'):
        agent.programs[actual_child['child_source_hash']] = actual_child['child_source']
    agent.preserve_tested_results(start)
    ctx = apply_overlay(agent.context(), overlay, limits, scope='meta_only', stage_a=stage)
    generation_start = len(agent.records)
    raw = safe_invoke(agent, anchor, 'revise', ctx, 'candidate_generation') if permitted(args) else stopped_receipt()
    candidate, facts = validate_edit(raw, anchor, 'meta_only')
    agent.preserve_tested_results(generation_start)
    generation_records = copy.deepcopy(agent.records[generation_start:])
    result.update(revision=raw, validation=facts, operational_context_hash=strict.digest(ctx),
        records=generation_records, cost=costs(agent, actual), best_total=copy.deepcopy(agent.incumbent),
        candidate_accepted=candidate is not None, candidate_source=candidate.source if candidate else None,
        candidate_source_hash=candidate.hash if candidate else None,
        rejection=None if candidate else facts['validation_failure'])
    check_cost(result['cost'], limits)
    return result


def receipts_in(records):
    return [row['receipt'] for row in records if row.get('stage') == 'actual_evaluation']


def shared_experience(stage, candidate):
    records = [*stage.get('revision_records', []), *stage.get('child', {}).get('records', []),
               *stage.get('parent', {}).get('records', []), *candidate.get('records', [])]
    return [copy.deepcopy(row) for row in records if row.get('stage') in
            {'actual_evaluation', 'read_only_tool_observation', 'post_intervention_observation'}]


def common_context(capsule, agent, shared):
    """New assay experience is shared explicitly, never spliced into old facts."""
    start = len(agent.records)
    agent.records.extend(copy.deepcopy(shared))
    agent.preserve_tested_results(start)
    ctx = copy.deepcopy(capsule['context'])
    ctx.update(incumbent=copy.deepcopy(agent.incumbent), trials=copy.deepcopy(agent.trials[-10:]))
    ctx.setdefault('observations', []).extend(copy.deepcopy(row) for row in shared
        if row.get('stage') in {'read_only_tool_observation', 'post_intervention_observation'})
    ctx.setdefault('process_summary', {})['shared_new_assay_experience'] = [
        {'stage': row['stage'], 'record_hash': strict.digest(row),
         'receipt': strict.receipt_summary(row.get('receipt'))} if row.get('stage') == 'actual_evaluation'
        else copy.deepcopy(row) for row in shared]
    return ctx


def branch(case, capsule, anchor, reviser, overlay, folder, args, factory, rt, bank, label, shared=(), stage=None):
    limits = budget(args.tokens)
    actual, model = factory(folder, limits, bank=bank, label=label)
    agent = restore(capsule, case, model, anchor, limits, rt)
    public = common_context(capsule, agent, shared)
    known_receipts = [capsule['context']['incumbent'], *capsule['prior_trials'],
                      *receipts_in(capsule['prefix_records']), *receipts_in(shared)]
    start = len(agent.records)
    ctx = apply_overlay(public, overlay, limits, stage_a=stage)
    raw = safe_invoke(agent, reviser, 'revise', ctx, 'pilot_revision') if permitted(args) else stopped_receipt()
    child, facts = validate_edit(raw, anchor, 'task_only')
    agent.preserve_tested_results(start)
    before = copy.deepcopy(agent.incumbent)
    task_start = len(agent.records)
    task_ctx = apply_overlay(agent.context(), overlay, budget(args.tokens - agent.logical_tokens,
        CALLS - agent.calls, REPLAYS - agent.replays, QUERIES - agent.diagnostic_queries))
    invoked = permitted(args) and not getattr(model, 'blocked_unknown', False) and not strict.success(before)
    receipt = safe_invoke(agent, child or anchor, 'improve', task_ctx, 'pilot_task') if invoked else stopped_receipt()
    agent.commit(receipt)
    agent.preserve_tested_results(task_start)
    behavior = strict.behavior(agent.records[task_start:])
    cost = costs(agent, actual)
    check_cost(cost, limits)
    return {**facts, 'edit_validation': facts, 'proposed_child_source': facts.get('child_source'),
        'child_source': child.source if child else None, 'child_source_hash': child.hash if child else None,
        'task_function_changed': bool(child and facts['task_function_changed']),
        'reviser_hash': reviser.hash, 'anchor_source_hash': anchor.hash,
        'source_checkpoint_hash': capsule['state_hash'], 'frozen_context_hash': capsule['context_hash'],
        'prefix_cost': prefix_cost(capsule), 'suffix_budget': limits,
        'operational_context_hash': strict.digest(ctx), 'overlay_hash': strict.digest(overlay),
        'shared_modifier_failure_history_hash': ctx.get('shared_modifier_failure_history_hash'),
        'revision': raw, 'child_invoked': invoked, 'child_receipt': receipt,
        'execution_mode': 'generated_descendant' if child else 'current_method_fallback',
        'best_after_revision': before, 'best_total': copy.deepcopy(agent.incumbent),
        'known_success': any(strict.success(receipt) for receipt in known_receipts),
        'known_goal_deficit': strict.minimum_observed_goal(known_receipts),
        'shared_prior_receipts': known_receipts, 'shared_assay_history_hash': strict.digest(shared),
        'task_behavior': behavior, 'task_behavior_hash': strict.digest(behavior),
        'records': copy.deepcopy(agent.records[start:]), 'cost': cost,
        'environment_suffix_delta': env_cost(agent), 'oracle_reuse': getattr(model, 'events', [])}


def retained_branch(capsule, anchor, overlay, limits, reason, shared):
    known = [capsule['context']['incumbent'], *receipts_in(shared)]
    best = strict.best(known) or capsule['context']['incumbent']
    return {'reviser_hash': anchor.hash, 'anchor_source_hash': anchor.hash,
        'source_checkpoint_hash': capsule['state_hash'], 'frozen_context_hash': capsule['context_hash'],
        'prefix_cost': prefix_cost(capsule), 'suffix_budget': limits, 'cost': dict.fromkeys(COST_FIELDS, 0),
        'child_generated': False, 'child_invoked': False, 'child_source': None, 'child_source_hash': None,
        'compile_valid': False, 'scope_valid': False, 'task_function_changed': False,
        'execution_mode': 'retained_without_future_invocation', 'stopped_before_start': True, 'reason': reason,
        'child_receipt': None, 'best_after_revision': best, 'best_total': best,
        'known_success': any(strict.success(receipt) for receipt in known),
        'known_goal_deficit': strict.minimum_observed_goal(known), 'shared_prior_receipts': known,
        'shared_assay_history_hash': strict.digest(shared), 'overlay_hash': strict.digest(overlay),
        'operational_context_hash': None, 'records': [], 'task_behavior': [], 'task_behavior_hash': strict.digest([])}


def skipped_future(case, checkpoint, anchor, limits, reason):
    """A typed absence of measurement, with no future-body read or fake score."""
    part = 'support' if checkpoint == 'support_2' else 'held_out'
    return {'case_id': case['case_id'], 'checkpoint': checkpoint, 'future_status': 'skipped',
        'reason': reason, 'source_split_file_sha256': case[part + '_sha256'],
        'source_checkpoint_hash': None, 'frozen_context_hash': None, 'prefix_cost': None,
        'reviser_hash': anchor.hash, 'anchor_source_hash': anchor.hash, 'suffix_budget': limits,
        'cost': dict.fromkeys(COST_FIELDS, 0), 'child_generated': False, 'child_invoked': False,
        'child_source': None, 'child_source_hash': None, 'compile_valid': False, 'scope_valid': False,
        'task_function_changed': False, 'execution_mode': 'not_measured', 'stopped_before_start': True,
        'child_receipt': None, 'best_after_revision': None, 'best_total': None,
        'known_success': False, 'known_goal_deficit': None, 'overlay_hash': None,
        'operational_context_hash': None, 'records': [], 'task_behavior': [], 'task_behavior_hash': strict.digest([])}


def executed_child_matches(result):
    if not (result.get('scope_valid') and result.get('compile_valid') and result.get('child_invoked')
            and result.get('execution_mode') == 'generated_descendant'):
        return False
    source = result.get('child_source')
    try:
        expected = hashlib.sha256(source.encode('utf-8')).hexdigest()
        identity = strict.function_hash(source, 'improve')
    except (AttributeError, ValueError, SyntaxError):
        return False
    return expected == result.get('child_source_hash') and any(
        row.get('stage') == 'program_execution' and row.get('function') == 'improve'
        and row.get('mode') == 'pilot_task' and row.get('program_hash') == expected
        and row.get('function_hash') == identity for row in result.get('records', []))


def audit_pair(old, new, candidate, anchor, issues=()):
    result = strict.audit_pair(old, new, candidate, anchor, issues)
    contribution_chain = executed_child_matches(new)
    result['executed_generated_child_identity_valid'] = contribution_chain
    if not contribution_chain:
        for key in ('primary_terminal_gain', 'primary_goal_deficit_gain', 'primary_meta_utility_gain'):
            result[key] = False
    return result


def sum_costs(values):
    return {key: sum(value.get(key, 0) for value in values) for key in COST_FIELDS}


def archived_unknowns():
    hashes, ledgers = set(), {}
    for path in (HERE / 'studies').rglob('api.json'):
        ledger = read(path)
        ledgers[str(path.relative_to(HERE))] = sha(path)
        hashes.update(row['request_hash'] for row in ledger.get('receipts', [])
                      if row.get('status') in {'UNKNOWN', 'IN_FLIGHT'})
    return {'request_hashes': sorted(hashes), 'ledger_hashes': ledgers,
            'policy': 'Guard every request against historical UNKNOWN/IN_FLIGHT bodies; never retry.'}


def postfreeze_audit(out):
    """Separate strict audit; never overwrites predictions or the original results."""
    protocol, selected = read(out / 'protocol.json'), read(out / 'FROZEN_CASE_SELECTION.json')
    manifest, candidates = read(out / 'PREDICTIONS_FROZEN.json'), read(out / 'CANDIDATES_FROZEN.json')
    errors = []
    for relative, expected in manifest.items():
        try:
            verify(strict.member(out, relative), expected)
        except ValueError as exc:
            errors.append(str(exc))
    for relative, expected in candidates.items():
        if manifest.get(relative) != expected:
            errors.append('Candidate not pinned by both manifests: ' + relative)
    for relative, expected in read(out / 'INPUTS_FROZEN.json').items():
        if manifest.get(relative) != expected:
            errors.append('Input not pinned by final manifest: ' + relative)
    rows, stage_cost, generation_cost, future_cost = [], [], [], []
    for case in selected:
        cid = case['case_id']
        stage = read(out / cid / 'stage_a.json')
        candidate = read(out / cid / 'candidate.json')
        anchor = read(out / cid / 'SUPPORT1_INPUT.json')['anchor_source']
        stage_cost.append(stage['cost'])
        generation_cost.append(candidate['cost'])
        gate = classify_stage_a(stage)
        for checkpoint in ('support_2', 'held_out'):
            old, new = (read(out / cid / checkpoint / (label + '.json')) for label in ('old', 'new'))
            issues = list(errors)
            if candidate.get('candidate_accepted') and not gate['meta_trigger']:
                issues.append('Meta candidate generated without an observed Stage A modifier failure')
            if candidate.get('stage_a_sha256') != strict.digest(stage):
                issues.append('Candidate Stage A evidence hash differs')
            if old.get('overlay_hash') != new.get('overlay_hash') or old.get('operational_context_hash') != new.get('operational_context_hash'):
                issues.append('Old/new public input or overlay differs')
            for label, result in (('old', old), ('new', new)):
                future_cost.append(result['cost'])
                try:
                    check_cost(result['cost'], protocol['branch_budget'])
                    if result.get('scope_valid') and strict.function_hash(result['child_source'], 'revise') != strict.function_hash(anchor, 'revise'):
                        issues.append(label + ' child violates task_only scope')
                except (KeyError, TypeError, ValueError, SyntaxError) as exc:
                    issues.append(label + ': ' + str(exc))
            row = audit_pair(old, new, candidate, anchor, issues)
            row['future_status'] = 'skipped' if old.get('future_status') == 'skipped' else 'measured'
            row.update(case_id=cid, checkpoint=checkpoint, stage_a_decision=gate['decision'])
            rows.append(row)
    return {'scope': NOTICE, 'selected_assay_denominator': 2 * len(selected),
        'source_denominator': protocol['source_denominator'], 'source_exclusions': protocol['source_exclusions'],
        'rows': rows, 'summary': {'primary_meta_utility_gains': sum(row['primary_meta_utility_gain'] for row in rows),
            'primary_terminal_gains': sum(row['primary_terminal_gain'] for row in rows),
            'primary_goal_deficit_gains': sum(row['primary_goal_deficit_gain'] for row in rows),
            'measured_future_pairs': sum(row['future_status'] == 'measured' for row in rows),
            'skipped_future_pairs': sum(row['future_status'] == 'skipped' for row in rows)},
        'stage_a_cost_once': sum_costs(stage_cost), 'generation_cost_once': sum_costs(generation_cost),
        'future_branch_cost': sum_costs(future_cost),
        'total_cost_including_stage_a_and_generation_once': sum_costs(stage_cost + generation_cost + future_cost),
        'full_end_to_end_matched_total_budget_superiority_verified': False}


def prepare(args):
    source, index, source_protocol = frozen_source(args.source)
    selected = index['cases'] if args.n is None else index['cases'][:args.n]
    if not selected:
        raise ValueError('No eligible source cases; all exclusions remain in the source index')
    out = study_path(args.run)
    out.mkdir(exist_ok=False)
    support_inputs = {}
    for case in selected:
        capsule = read_first_support(strict.member(source, case['support_file']))
        anchor, overlay = anchor_for(capsule), public_overlay(capsule, case)
        support_inputs[case['case_id']] = {'anchor_source': anchor.source, 'anchor_source_hash': anchor.hash,
            'support_context_hash': capsule['context_hash'], 'support_state_hash': capsule['state_hash'],
            'prefix_cost': prefix_cost(capsule), 'known_incumbent': capsule['context']['incumbent'],
            'overlay': overlay, 'overlay_hash': strict.digest(overlay)}
        save(out / case['case_id'] / 'SUPPORT1_INPUT.json', support_inputs[case['case_id']])
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), HERE / 'audit_meta_utility.py',
        HERE / 'run_attribution.py', HERE / 'run_frozen_recovery.py', HERE / 'run_role_study.py', HERE / 'run_repair.py',
        HERE.parent / 'implementation/corex_rsi/tau2_adapter.py', HERE.parent / 'upgrade_v2/runtime/http_provider.py']
    code = {}
    for path in files:
        relative = str(path.relative_to(HERE.parent)).replace('\\', '/')
        content = path.read_bytes()
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        code[relative] = hashlib.sha256(content).hexdigest()
    baseline = HERE / 'BASELINE_CONTRACT.json'
    if not baseline.is_file():
        raise ValueError('The primary fixed-vs-mutable baseline contract is required')
    baseline_bytes = baseline.read_bytes()
    (out / 'BASELINE_CONTRACT.json').write_bytes(baseline_bytes)
    snapshot_baseline = out / 'code_snapshot/v28_upgrade/BASELINE_CONTRACT.json'
    snapshot_baseline.parent.mkdir(parents=True, exist_ok=True)
    snapshot_baseline.write_bytes(baseline_bytes)
    code['v28_upgrade/BASELINE_CONTRACT.json'] = hashlib.sha256(baseline_bytes).hexdigest()
    save(out / 'FROZEN_CASE_SELECTION.json', selected)
    save(out / 'SOURCE_DENOMINATOR.json', {'source_rows': index.get('source_rows', []),
        'excluded': index['excluded'], 'unselected_eligible': index['cases'][len(selected):]})
    save(out / 'HISTORICAL_UNKNOWN_INPUT.json', archived_unknowns())
    protocol = {'args': dict(vars(args), deadline=args.deadline.isoformat()), 'code': code,
        'source_index_sha256': sha(source / 'META_CHECKPOINTS.json'),
        'source_manifest_sha256': sha(source / 'CHECKPOINTS_FROZEN.json'),
        'source_denominator': source_protocol['source_rows'], 'source_exclusions': index['excluded'],
        'eligible_cases': len(index['cases']), 'selected_cases': len(selected),
        'selected_case_ids': [case['case_id'] for case in selected],
        'baseline_contract_sha256': hashlib.sha256(baseline_bytes).hexdigest(),
        'stage_a_revision_budget': budget(args.tokens), 'generation_budget': budget(args.tokens),
        'branch_budget': budget(args.tokens), 'maximum_new_logical_calls': len(selected) * 8 * CALLS,
        'scope': NOTICE,
        'stage_a_contract': 'I0 first generates a task_only method. Execute it and the same parent on the same post-revision context with exact-request/occurrence coupling and identical remaining allowances. Parent control costs are additional and counted. Valid changed methods without success, legal declines/no-child/no-functional-edit, and identical coupled behavior are weak local signals and do not trigger I1. Only scope/compile/input-dependency violation or explicit ProgramError attributable to the actual generated child or reviser can trigger. Resource, transport, output-parser, UNKNOWN errors are not modifier defects. Parent-shared child errors are not child-specific fault evidence.',
        'freeze_contract': 'Only first support is decoded before all candidate files are frozen. Future support/held-out files are hashed for integrity only. Every selected exclusion/decline/failure remains in the denominator. I1 preserves improve AST; later task_only outputs preserve the current P_t revise AST.',
        'restoration_contract': 'Use each archived source_program and its exact frozen prefix. The original capsule and all historical costs remain unchanged. Operational context is a deepcopy with a separately recorded new suffix_budget and shared witness overlay. Fresh counters enforce 6 new calls/6 new replays/4 new queries, independent of prefix exhaustion. New host context derivations are labeled and hashed.',
        'overhead_contract': 'Stage A revision and coupled parent/child execution, I1 generation, and future continuations have separate cost ledgers. All costs including overhead are summed; no same-total-budget gain is claimed.',
        'interpretation_limit': 'This hard-fault assay measures modifier scope/interface/execution reliability. It neither establishes nor rejects broader RSI improvements in evidence acquisition or action-credit reasoning. Old parent semantic witnesses are not new-child fault certificates. task_depends_on_input is only an AST ctx/api-name check, not proof against case-answer encoding. Any later positive requires manual inspection that P and I1 implement reusable executable acquisition/judgment/repair and modifier methods rather than fixed case actions, IDs or constant answers. Future capsules from the same case do not establish cross-task generalization.'}
    save(out / 'protocol.json', protocol)
    inputs = [path for path in out.rglob('*.json') if 'code_snapshot' not in path.parts]
    save(out / 'INPUTS_FROZEN.json', {str(path.relative_to(out)).replace('\\', '/'): sha(path) for path in inputs})
    return source, out, selected, support_inputs, protocol


def execute(args, source, out, selected, inputs, protocol):
    if not permitted(args):
        raise ValueError('Deadline passed before configuration/provider loading')
    for relative, expected in read(out / 'INPUTS_FROZEN.json').items():
        verify(strict.member(out, relative), expected)
    for relative, expected in protocol['code'].items():
        verify(HERE.parent / relative, expected)
    from run_attribution import load_config
    load_config()
    unknown = set(archived_unknowns()['request_hashes'])
    factory, rt = ProviderFactory(args, unknown), runtime()
    for case in selected:
        cid = case['case_id']
        verify(strict.member(source, case['support_file']), case['support_sha256'])
        capsule = read_first_support(strict.member(source, case['support_file']))
        anchor, overlay = anchor_for(capsule), inputs[cid]['overlay']
        stage = stage_a(case, capsule, anchor, overlay, out / cid / 'stage_a', args, factory, rt)
        save(out / cid / 'stage_a.json', stage)
        candidate = generation(case, capsule, anchor, overlay, stage, out / cid / 'generation', args, factory, rt)
        save(out / cid / 'candidate.json', candidate)
    frozen = {cid + '/' + name: sha(out / cid / name) for cid in inputs for name in ('stage_a.json', 'candidate.json')}
    save(out / 'CANDIDATES_FROZEN.json', frozen)
    rows = []
    # No future checkpoint JSON parsing is reachable before the manifest above.
    for case in selected:
        cid = case['case_id']
        for name in ('stage_a.json', 'candidate.json'):
            verify(out / cid / name, frozen[cid + '/' + name])
        candidate = read(out / cid / 'candidate.json')
        stage = read(out / cid / 'stage_a.json')
        shared = shared_experience(stage, candidate)
        anchor = program(inputs[cid]['anchor_source'])
        reviser = program(candidate['candidate_source'], anchor.hash) if candidate['candidate_accepted'] else anchor
        known = [inputs[cid]['known_incumbent'], *receipts_in(shared)]
        skip_reason = ('no_hard_modifier_fault' if not stage['meta_trigger'] else
                       'candidate_rejected_or_unavailable' if not candidate['candidate_accepted'] else
                       'task_success_already_observed' if any(strict.success(value) for value in known) else None)
        if skip_reason:
            for checkpoint in ('support_2', 'held_out'):
                for label in ('old', 'new'):
                    save(out / cid / checkpoint / (label + '.json'),
                         skipped_future(case, checkpoint, anchor, budget(args.tokens), skip_reason))
                rows.append({'case_id': cid, 'checkpoint': checkpoint, 'future_status': 'skipped', 'reason': skip_reason})
            save(out / cid / 'END_TO_END_BEST.json', {'best': strict.best(known),
                'all_observed_goal_bound': strict.minimum_observed_goal(known),
                'scope': 'Assay-union best, including the Stage A parent control and generation. This is not an RSI arm score; no future score was measured.'})
            continue
        for part in ('support', 'held_out'):
            verify(strict.member(source, case[part + '_file']), case[part + '_sha256'])
        support = read(strict.member(source, case['support_file']))['checkpoints']
        if len(support) != 2:
            raise ValueError('Exactly two support checkpoints required')
        held = read(strict.member(source, case['held_out_file']))['checkpoint']
        for checkpoint, capsule in (('support_2', support[1]), ('held_out', held)):
            if anchor_for(capsule).hash != anchor.hash:
                raise ValueError('Future parent P_t differs from the frozen same-source assay')
            overlay = public_overlay(capsule, case)
            bank = rt.Bank()
            for label, method in (('old', anchor), ('new', reviser)):
                result = branch(case, capsule, anchor, method, overlay, out / cid / checkpoint / label,
                                args, factory, rt, bank, label, shared, stage)
                save(out / cid / checkpoint / (label + '.json'), result)
                known.extend(receipts_in(result['records']))
                known.append(result.get('child_receipt'))
            rows.append({'case_id': cid, 'checkpoint': checkpoint, 'future_status': 'measured',
                         'candidate_accepted': candidate['candidate_accepted']})
        save(out / cid / 'END_TO_END_BEST.json', {'best': strict.best(known),
            'all_observed_goal_bound': strict.minimum_observed_goal(known),
            'scope': 'Assay-union best across Stage A parent/child, generation and future old/new controls. This is not an RSI arm score or matched-total-budget claim.'})
    predictions = [path for case in selected for path in (out / case['case_id']).rglob('*.json')
                   if path.name in ('stage_a.json', 'candidate.json', 'old.json', 'new.json', 'END_TO_END_BEST.json')]
    final_manifest = {str(path.relative_to(out)).replace('\\', '/'): sha(path) for path in predictions}
    final_manifest.update(read(out / 'INPUTS_FROZEN.json'))
    final_manifest['INPUTS_FROZEN.json'] = sha(out / 'INPUTS_FROZEN.json')
    save(out / 'PREDICTIONS_FROZEN.json', final_manifest)
    save(out / 'RECURSIVE_FAULT_RESULTS.json', {'rows': rows, 'selected_assay_denominator': 2 * len(selected),
        'source_denominator': protocol['source_denominator'], 'scope': NOTICE,
        'end_to_end_best_files': [case['case_id'] + '/END_TO_END_BEST.json' for case in selected],
        'primary_metrics': 'See the separate strict post-freeze audit; raw predictions remain unchanged.'})
    save(out / 'POSTFREEZE_RECURSIVE_FAULT_AUDIT.json', postfreeze_audit(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='semantic_checkpoints_38')
    parser.add_argument('--run', required=True)
    parser.add_argument('--n', type=int)
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--tokens', type=int, default=400000)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if args.deadline.tzinfo is None or args.tokens < 1 or (args.n is not None and args.n < 1):
        raise ValueError('Use a timezone-aware deadline and positive token/case limits')
    source, out, selected, inputs, protocol = prepare(args)
    if args.prepare_only:
        print('RECURSIVE_FAULT_PREFLIGHT', len(selected), 'selected;', protocol['source_denominator'],
              'source denominator;', protocol['maximum_new_logical_calls'], 'logical-call ceiling', flush=True)
        return out
    execute(args, source, out, selected, inputs, protocol)
    print('RECURSIVE_FAULT_COMPLETE', args.run, flush=True)
    return out


if __name__ == '__main__':
    main()
    # All JSON/ledgers above are atomically committed before releasing tau SDK
    # background workers. Imports and calls to main() in CPU tests are unaffected.
    import os
    import sys
    if '--prepare-only' not in sys.argv:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
