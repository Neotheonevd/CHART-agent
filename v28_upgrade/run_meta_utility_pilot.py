"""A small paired repair meta-utility assay using frozen real checkpoints.

Generate a revise-only candidate from support 1, freeze it, then compare the
fixed and modified revisers on support 2 and a separately stored held-out state.
Every branch has the same 3-call, 4-replay and 4-query allowance. No benchmark
labels are loaded. Importing this file or using --prepare-only makes no API call.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from run_attribution import HERE, load_config, provider, save
from run_frozen_recovery import GuardedProvider
from run_repair import environment
from run_role_study import DeadlineProvider
from v28_rsi.core import digest
from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.ledger_program_seed import ledger_program
from v28_rsi.paired_oracle import BankProvider, ResponseBank
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


CALLS = 3
REPLAYS = 4
QUERIES = 4


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_first_support(path):
    """Parse just the first capsule, stopping before the second JSON value.

    The frozen builder emits only case_id and checkpoints. Hashing the whole
    file is permissible integrity verification; no second context is decoded
    or provided to the candidate-generation process.
    """
    with path.open(encoding='utf-8') as stream:
        def token():
            char = stream.read(1)
            while char and char.isspace():
                char = stream.read(1)
            return char

        def quoted(first):
            if first != '"':
                raise ValueError('Expected the frozen support JSON string')
            value, escaped = ['"'], False
            while True:
                char = stream.read(1)
                if not char:
                    raise ValueError('Incomplete support JSON string')
                value.append(char)
                if char == '"' and not escaped:
                    return json.loads(''.join(value))
                escaped = char == '\\' and not escaped

        if token() != '{':
            raise ValueError('Expected the frozen support JSON object')
        while True:
            key = quoted(token())
            if token() != ':':
                raise ValueError('Invalid frozen support key')
            if key == 'case_id':
                quoted(token())
                if token() != ',':
                    raise ValueError('Frozen support checkpoints are absent')
                continue
            if key != 'checkpoints' or token() != '[' or token() != '{':
                raise ValueError('Unexpected frozen support structure')
            value, depth, in_string, escaped = ['{'], 1, False, False
            while depth:
                char = stream.read(1)
                if not char:
                    raise ValueError('Incomplete first support capsule')
                value.append(char)
                if in_string:
                    if char == '"' and not escaped:
                        in_string = False
                    escaped = char == '\\' and not escaped
                elif char == '"':
                    in_string, escaped = True, False
                elif char in '[{':
                    depth += 1
                elif char in ']}':
                    depth -= 1
            return json.loads(''.join(value))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f'Frozen input changed: {path}')


def frozen_source(name):
    source = (HERE / 'studies' / name).resolve()
    if source.parent != (HERE / 'studies').resolve():
        raise ValueError('Use a checkpoint study inside this project')
    manifest = read(source / 'CHECKPOINTS_FROZEN.json')
    for relative, expected in manifest.items():
        path = (source / relative).resolve()
        if not path.is_relative_to(source):
            raise ValueError('Frozen checkpoint path leaves the source study')
        verify(path, expected)
    index = read(source / 'META_CHECKPOINTS.json')
    protocol = read(source / 'protocol.json')
    for case in index['cases']:
        verify(source / case['support_file'], case['support_sha256'])
        verify(source / case['held_out_file'], case['held_out_sha256'])
    return source, index, protocol


def archived_unknowns():
    hashes = set()
    for path in (HERE / 'studies').rglob('api.json'):
        for row in read(path).get('receipts', []):
            if row['status'] in {'UNKNOWN', 'IN_FLIGHT'}:
                hashes.add(row['request_hash'])
    return hashes


def allowed(args):
    return datetime.now(args.deadline.tzinfo) < args.deadline


def make_provider(folder, args, unknown, *, bank=None, label=None):
    actual = provider(folder, CALLS, args.tokens, timeout_seconds=120, max_output_tokens=6000)
    guarded = DeadlineProvider(GuardedProvider(actual, unknown), args.deadline)
    return actual, BankProvider(guarded, bank, label) if bank is not None else guarded


def restore(capsule, case, model, anchor, args):
    original = capsule['context']
    agent = ProgramAgent(model, phase='repair', arm='recursive', env=environment(case['source_row']['task_id']),
        initial={'changes':original['incumbent']['proposal']['changes'],
                 'outcome':original['incumbent']['outcome']},
        diagnosis=original['task_input'].get('v28_diagnosis'),
        max_calls=CALLS, max_replays=REPLAYS, max_queries=QUERIES, max_rounds=1,
        max_neutral_parents=0, assay_after_success=False, frontier_repair=True,
        host_paired_revisions=True, evidence_feedback=args.seed == 'evidence',
        contrastive_repair=args.seed == 'evidence')
    agent.seed = agent.u = anchor
    agent.programs = {anchor.hash: anchor.source}
    agent.incumbent = copy.deepcopy(original['incumbent'])
    agent.trials = copy.deepcopy(capsule['prior_trials'])
    agent.records = copy.deepcopy(capsule['prefix_records'])
    return agent


def costs(agent, actual):
    return {'logical_calls':agent.calls, 'logical_tokens':agent.logical_tokens,
            'new_replays':agent.replays, 'new_queries':agent.diagnostic_queries,
            'physical_calls':actual.calls, 'physical_tokens':actual.used_tokens,
            'unknown_reserved_tokens':actual.unknown_reserved_tokens}


def safe_invoke(agent, program, function, context, stage):
    """Retain a blocked transport result as a failed assay, without retrying."""
    try:
        result, _, _ = agent.invoke(program, function, context, stage)
        return result
    except Exception as exc:
        # Exceptions from UNKNOWN must escape ProgramAgent's normal program
        # failure conversion, but must not remove a selected pair here.
        return {'error':{'type':type(exc).__name__, 'message':'Invocation stopped; inspect the durable API ledger'},
                'proposal':None, 'outcome':{'success':False}}


def goal_error(receipt):
    if not isinstance(receipt, dict) or receipt.get('error'):
        return None
    outcome = receipt.get('outcome', {})
    if 'absolute_error' not in outcome or 'errors' not in outcome:
        return None
    return outcome['absolute_error'] - len(outcome['errors'])


def rank(receipt):
    if not receipt or receipt.get('error') or 'absolute_error' not in receipt.get('outcome', {}):
        return (2, float('inf'))
    outcome = receipt['outcome']
    return (int(not outcome.get('success')), outcome['absolute_error'])


def task_behavior(records):
    observations = []
    for row in records:
        if row.get('stage') == 'actual_evaluation':
            observations.append({'kind':'replay', 'proposal':row['receipt'].get('proposal'),
                                 'outcome':row['receipt'].get('outcome')})
        elif row.get('stage') in {'read_only_tool_observation', 'post_intervention_observation'}:
            observations.append({'kind':row['stage'], 'query':row.get('query'),
                                 'observation':row.get('observation')})
        elif 'request' in row:
            observations.append({'kind':'request', 'request_hash':digest(row['request'])})
    return observations


def generation(case, capsule, anchor, out, args, unknown):
    actual, model = make_provider(out / case['case_id'] / 'generation', args, unknown)
    agent = restore(capsule, case, model, anchor, args)
    ctx = agent.context()
    ctx['source'] = anchor.source
    ctx['revision_assay'] = True
    ctx['allowed_edit_scope'] = 'meta_only'
    ctx['scoped_edit_contract'] += ('\nThis assay requires a revise-only candidate: preserve the improve function AST exactly. '
        'Improve how a later reviser identifies a real process defect, selects and validates a task-method edit, '
        'or allocates its bounded resources. Do not solve or encode the present task in source. '
        'Only this support checkpoint is observed; later checkpoints are unavailable.')
    start = len(agent.records)
    raw = safe_invoke(agent, anchor, 'revise', ctx, 'candidate_generation')
    result = {'anchor_source_hash':anchor.hash, 'support_context_hash':capsule['context_hash'],
              'revision':raw, 'candidate_accepted':False, 'candidate_source':None,
              'candidate_source_hash':None, 'records':agent.records[start:]}
    source = raw.get('source') if not raw.get('error') else None
    if source is not None:
        try:
            candidate = ImprovementProgram(source, anchor.hash)
            if candidate.function_hash('improve') != anchor.function_hash('improve'):
                result['rejection'] = 'Candidate changed improve; a revise-only candidate is required'
            elif candidate.function_hash('revise') == anchor.function_hash('revise'):
                result['rejection'] = 'No functional revise change'
            else:
                result.update(candidate_accepted=True, candidate_source=source,
                              candidate_source_hash=candidate.hash)
        except ValueError as exc:
            result['rejection'] = str(exc)[:500]
    else:
        result['rejection'] = raw.get('reason', raw.get('change_summary', 'No candidate emitted'))
    result['cost'] = costs(agent, actual)
    save(out / case['case_id'] / 'candidate.json', result)
    return result


def branch(case, capsule, anchor, reviser, out, args, unknown, bank, label):
    actual, model = make_provider(out, args, unknown, bank=bank, label=label)
    agent = restore(capsule, case, model, anchor, args)
    start = len(agent.records)
    result = {'reviser_hash':reviser.hash, 'anchor_source_hash':anchor.hash,
              'source_checkpoint_hash':capsule['state_hash'], 'child_generated':False,
              'task_function_changed':False, 'child_invoked':False, 'child_source':None,
              'child_source_hash':None, 'child_receipt':None,
              'known_success':bool(capsule['context']['incumbent']['outcome'].get('success'))}
    if not allowed(args):
        result.update(stopped_before_start=True, reason='Batch deadline')
        result['cost'] = costs(agent, actual)
        return result
    ctx = agent.context()
    ctx.update(source=anchor.source, revision_assay=True, allowed_edit_scope='task_only')
    raw = safe_invoke(agent, reviser, 'revise', ctx, 'pilot_revision')
    result['revision'] = raw
    child = anchor
    source = raw.get('source') if not raw.get('error') else None
    if source is not None:
        try:
            child = ImprovementProgram(source, anchor.hash)
            if not child.task_depends_on_input():
                raise ValueError('Descendant must depend on the public input')
            result.update(child_generated=child.hash != anchor.hash,
                          task_function_changed=child.function_hash('improve') != anchor.function_hash('improve'),
                          child_source=source, child_source_hash=child.hash)
            agent.programs[child.hash] = child.source
        except ValueError as exc:
            result['child_error'] = str(exc)[:500]
            child = anchor
    result['execution_mode'] = 'generated_descendant' if child.hash != anchor.hash else 'current_method_fallback'
    # Facts gathered while revising remain chargeable branch experience. Task
    # performance and immediate solving inside revise are reported separately.
    agent.preserve_tested_results(start)
    result['best_after_revision'] = copy.deepcopy(agent.incumbent)
    task_start = len(agent.records)
    if getattr(model, 'blocked_unknown', False):
        receipt = {'error':{'type':'PriorUnknown', 'message':'No task invocation after an UNKNOWN model request'},
                   'proposal':None, 'outcome':{'success':False}}
    else:
        result['child_invoked'] = True
        receipt = safe_invoke(agent, child, 'improve', agent.context(), 'pilot_task')
    result['child_receipt'] = receipt
    agent.commit(receipt)
    agent.preserve_tested_results(task_start)
    behavior = task_behavior(agent.records[task_start:])
    result.update(best_total=agent.incumbent, task_behavior=behavior,
                  task_behavior_hash=digest(behavior), cost=costs(agent, actual),
                  records=agent.records[start:], oracle_reuse=model.events)
    baseline = capsule['context']['incumbent']
    deficit, known = goal_error(receipt), goal_error(baseline)
    result.update(known_goal_deficit=known, child_goal_deficit=deficit,
                  child_better_than_known=rank(receipt) < rank(baseline),
                  child_goal_better_than_known=bool(deficit is not None and known is not None and deficit < known),
                  child_goal_deficit_reduction=None if deficit is None or known is None else known - deficit,
                  best_total_better_than_known=rank(agent.incumbent) < rank(baseline),
                  verified_child_success=bool(not receipt.get('error') and receipt.get('outcome', {}).get('success')))
    if result['cost']['logical_calls'] > CALLS or agent.replays > REPLAYS or agent.diagnostic_queries > QUERIES:
        raise ValueError('A branch exceeded its frozen logical allowance')
    return result


def compare(old, new, candidate):
    task_changed = bool(new['task_function_changed'])
    behavior_changed = bool(old.get('task_behavior_hash') and new.get('task_behavior_hash')
                            and old['task_behavior_hash'] != new['task_behavior_hash'])
    superior = rank(new.get('child_receipt')) < rank(old.get('child_receipt'))
    better_known = bool(new.get('child_better_than_known'))
    old_deficit, new_deficit = old.get('child_goal_deficit'), new.get('child_goal_deficit')
    deficit_superior = bool(new_deficit is not None and (old_deficit is None or new_deficit < old_deficit))
    terminal_gain = bool(new.get('verified_child_success') and not old.get('verified_child_success')
                         and not new.get('known_success'))
    partial_gain = bool(deficit_superior and new.get('child_goal_better_than_known'))
    def actions(result):
        return [row['proposal'] for row in result.get('task_behavior', []) if row['kind'] == 'replay']
    def requests(result):
        return [row['request_hash'] for row in result.get('task_behavior', []) if row['kind'] == 'request']
    return {'candidate_exists':candidate['candidate_accepted'], 'actual_task_function_changed':task_changed,
            'actual_task_behavior_changed':behavior_changed,
            'task_request_sequences_differ':requests(old) != requests(new),
            'executed_action_sequences_differ':actions(old) != actions(new),
            'old_task_behavior_hash':old.get('task_behavior_hash'),
            'new_task_behavior_hash':new.get('task_behavior_hash'),
            'new_child_superior_to_old':superior, 'new_child_improved_known_incumbent':better_known,
            'new_child_goal_deficit_superior_to_old':deficit_superior,
            'new_child_goal_deficit_reduction':new.get('child_goal_deficit_reduction'),
            'new_terminal_gain_beyond_known_and_old':terminal_gain,
            'new_goal_deficit_gain_beyond_known_and_old':partial_gain,
            'verified_task_success_difference':int(new.get('verified_child_success', False))
                                                - int(old.get('verified_child_success', False)),
            'measured_meta_utility_gain':bool(candidate['candidate_accepted'] and task_changed
                                             and behavior_changed and (terminal_gain or partial_gain)),
            'notice':'This is one conditional checkpoint assay; source variation, shared discoveries, or fewer tool errors without goal progress/terminal success are not measured gains.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--n', type=int, default=2)
    parser.add_argument('--seed', choices=('ledger', 'evidence'), default='evidence')
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--tokens', type=int, default=300000)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.deadline.tzinfo is None or args.n < 1 or args.tokens < 1:
        raise ValueError('Use a positive case/token limit and a timezone-aware deadline')
    source, index, source_protocol = frozen_source(args.source)
    selected = index['cases'][:args.n]
    if not selected:
        raise ValueError('The frozen source contains no eligible cases')
    out = (HERE / 'studies' / args.run).resolve()
    if out.parent != (HERE / 'studies').resolve():
        raise ValueError('Use an output study inside this project')
    out.mkdir(exist_ok=False)
    anchor = evidence_program() if args.seed == 'evidence' else ledger_program()
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), HERE / 'run_attribution.py',
            HERE / 'run_frozen_recovery.py', HERE / 'run_role_study.py', HERE / 'run_repair.py',
            HERE.parent / 'implementation/corex_rsi/tau2_adapter.py',
            HERE.parent / 'upgrade_v2/runtime/http_provider.py']
    code = {}
    for path in files:
        relative = path.relative_to(HERE.parent)
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = path.read_bytes()
        target.write_bytes(content)
        code[str(relative)] = hashlib.sha256(content).hexdigest()
    save(out / 'protocol.json', {'args':dict(vars(args), deadline=args.deadline.isoformat()),
        'code':code, 'anchor_source':anchor.source, 'anchor_source_hash':anchor.hash,
        'source_index_sha256':sha(source / 'META_CHECKPOINTS.json'),
        'source_manifest_sha256':sha(source / 'CHECKPOINTS_FROZEN.json'),
        'source_cases':source_protocol['source_rows'], 'eligible_cases':len(index['cases']),
        'selected_cases':len(selected), 'requested_cases':args.n, 'source_exclusions':index['excluded'],
        'generation_budget':{'calls':CALLS, 'replays':REPLAYS, 'queries':QUERIES, 'tokens':args.tokens},
        'branch_budget':{'calls':CALLS, 'replays':REPLAYS, 'queries':QUERIES, 'tokens':args.tokens},
        'total_logical_call_ceiling':len(selected) * (CALLS + 2 * 2 * CALLS),
        'selected_case_ids':[case['case_id'] for case in selected],
        'candidate_contract':'Generate from first support only, with revision_assay=True. A streaming parser stops after its JSON value, before decoding support 2. Input hashes cover full files for integrity. Reject any improve change. Freeze all candidate files before decoding support 2 or held-out context.',
        'assay_contract':'Same anchor task source and restored public state per old/new pair. Equal branches use a common exact-request/occurrence response bank, with logical and physical costs separate. Null/invalid edits fall back to the same anchor; failures remain in the selected assay denominator.',
        'budget_interpretation':'Full end-to-end matched-budget superiority is untested. Generation overhead is included in total cost and is not allocated to the old branch. This measures frozen-reviser utility under matched continuation budgets.',
        'scope':'Small conditional repair meta-utility development pilot, not a full task or held-out benchmark score.'})
    save(out / 'FROZEN_CASE_SELECTION.json', selected)
    if args.prepare_only:
        print('META_UTILITY_PREFLIGHT', len(selected), 'cases',
              len(selected) * (CALLS + 2 * 2 * CALLS), 'maximum logical calls', flush=True)
        return
    if not allowed(args):
        raise ValueError('Deadline already passed before model loading')
    for relative, expected in code.items():
        verify(HERE.parent / relative, expected)
    load_config()
    unknown = archived_unknowns()
    candidates = {}
    for case in selected:
        verify(source / case['support_file'], case['support_sha256'])
        first_support = read_first_support(source / case['support_file'])
        candidates[case['case_id']] = generation(case, first_support, anchor, out, args, unknown)
    candidate_manifest = {str((out / case['case_id'] / 'candidate.json').relative_to(out)):
                          sha(out / case['case_id'] / 'candidate.json') for case in selected}
    save(out / 'CANDIDATES_FROZEN.json', candidate_manifest)
    rows = []
    for case in selected:
        cid = case['case_id']
        verify(out / cid / 'candidate.json', candidate_manifest[str(Path(cid) / 'candidate.json')])
        candidate = candidates[cid]
        reviser = ImprovementProgram(candidate['candidate_source'], anchor.hash) if candidate['candidate_accepted'] else anchor
        verify(source / case['support_file'], case['support_sha256'])
        support = read(source / case['support_file'])['checkpoints']
        if len(support) != 2:
            raise ValueError('Two exact support contexts are required')
        # This is the first held-out JSON parse after the candidate manifest is
        # atomically frozen. Hash verification during prepare never exposes it.
        verify(source / case['held_out_file'], case['held_out_sha256'])
        held_out = read(source / case['held_out_file'])['checkpoint']
        for name, capsule in (('support_2', support[1]), ('held_out', held_out)):
            bank = ResponseBank()
            results = {}
            for label, meta in (('old', anchor), ('new', reviser)):
                result = branch(case, capsule, anchor, meta, out / cid / name / label,
                                args, unknown, bank, label)
                save(out / cid / name / (label + '.json'), result)
                results[label] = result
            rows.append({'case_id':cid, 'checkpoint':name, 'checkpoint_hash':capsule['state_hash'],
                         **compare(results['old'], results['new'], candidate),
                         'old_cost':results['old']['cost'], 'new_cost':results['new']['cost']})
    predictions = [path for case in selected for path in (out / case['case_id']).rglob('*.json')
                   if path.name in ('candidate.json','old.json','new.json')]
    save(out / 'PREDICTIONS_FROZEN.json', {str(path.relative_to(out)):sha(path) for path in predictions})
    all_costs = [c['cost'] for c in candidates.values()]
    all_costs += [r[label + '_cost'] for r in rows for label in ('old', 'new')]
    totals = {name:sum(cost[name] for cost in all_costs) for name in all_costs[0]}
    save(out / 'META_UTILITY_RESULTS.json', {'rows':rows, 'selected_assay_denominator':len(selected) * 2,
        'total_cost_including_generation_once':totals,
        'budget_interpretation':'Full end-to-end matched-budget superiority is untested. Generation overhead is included and not allocated to the old branch. Only the frozen-reviser continuation budgets are matched.',
        'candidate_generation_cost':{case['case_id']:candidates[case['case_id']]['cost'] for case in selected},
        'summary':{'candidates':sum(c['candidate_accepted'] for c in candidates.values()),
                   'support_gains':sum(r['measured_meta_utility_gain'] for r in rows if r['checkpoint']=='support_2'),
                   'held_out_gains':sum(r['measured_meta_utility_gain'] for r in rows if r['checkpoint']=='held_out')},
        'scope':'All selected checkpoint pairs retained. Generation cost counted once per case; each pair reports equal logical allowances and separate actual API cost. No attribution gold or successful audit intervention is loaded.'})
    print('META_UTILITY_COMPLETE', args.run, flush=True)


if __name__ == '__main__':
    main()
    os._exit(0)
