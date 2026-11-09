"""Draft an outside competitor without seeing the current attribution."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

from run_attribution import HERE, load_config, load_public, provider, save, score_frozen
from run_frozen_recovery import GuardedProvider
from run_role_study import DeadlineProvider
from v28_rsi.core import V28Checkpoint, digest
from v28_rsi.program_agent import InvocationAPI, ProgramAgent
from v28_rsi.witness_packets import draft_request


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def freeze(source, original_source):
    hashes = read(source / 'PREDICTIONS_FROZEN.json')
    cases = []
    for row in read(source / 'cohort.json')['rows']:
        case, dataset = row['case_id'], row['dataset']
        path = source / dataset / case / 'strong_fixed.json'
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path.relative_to(source))]:
            raise ValueError('Frozen source prediction mismatch')
        result = read(path)
        public, metadata = load_public(row)
        if digest(public) != row['public_sha256']:
            raise ValueError('Frozen public source mismatch')
        original_folder = original_source / dataset / case
        checkpoint = read(original_folder / 'checkpoint.json')
        original_decision = read(original_folder / 'legacy.json')['decision']
        record = next((r for r in result['records'] if r.get('stage') == 'live_improvement:ask'
                       and 'overlooked ORIGINAL events' in r['request']['messages'][0]['content']), None)
        case_data = {'row': row, 'metadata': metadata, 'history': public['history'], 'checkpoint': checkpoint,
                     'source_prediction_sha256': hashes[str(path.relative_to(source))],
                     'initial_decision': original_decision}
        if record:
            payload = json.loads(record['request']['messages'][1]['content'])
            current = payload['incumbent']['outcome']['decision']
            if current != original_decision:
                raise ValueError('Use only a proposal from the unchanged original checkpoint')
            prospects = payload['prospects']
            request = draft_request(payload['task_input']['v28_checkpoint'], prospects)
            case_data.update(old_request=record['request'], old_response=record.get('response'),
                             draft_request=request, allowed_card_ids=[x['card']['id'] for x in prospects])
        cases.append(case_data)
    return cases


def evaluate(case, ap):
    row = case['row']
    decision = case['initial_decision']
    state = V28Checkpoint(row['case_id'], case['checkpoint'])
    state.register_history(case['history'])
    agent = ProgramAgent(ap, phase='diagnosis', checkpoint=state, decision=decision, history=case['history'],
                         host_paired_revisions=True, max_calls=3)
    evidence = agent.context()['process_summary']['revision_evidence']
    result = {'decision': decision, 'targeted': 'draft_request' in case, 'proposal_submitted': False,
              'comparison_valid': False, 'point_changed': False, 'blind_review_admitted': False}
    if not result['targeted']:
        return result
    try:
        raw = agent.model(case['draft_request'], 'blind_witness_draft', agent.u.hash)
        patch = raw.get('patch')
        result['draft'] = raw
        if isinstance(patch, dict) and patch.get('card_id') in case['allowed_card_ids']:
            result['proposal_submitted'] = True
            proposal = {'patch': patch}
            if evidence['missing_terminal_cards']:
                proposal['judger_lens'] = 'terminal_sources'
            api = InvocationAPI(agent, agent.u, 'blind_witness_comparison', context=agent.context())
            receipt = api.evaluate(proposal)
            result.update(receipt=receipt, comparison_valid=True,
                          point_changed=receipt['outcome']['point_changed'],
                          blind_review_admitted=agent.commit(receipt), decision=agent.decision)
    except Exception as exc:
        result['error_type'] = type(exc).__name__
        if isinstance(exc, (TypeError, ValueError, KeyError)):
            result['error'] = str(exc)[:500]
    result['records'] = agent.records
    result['logical_calls'] = agent.calls
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--original-source', default='v28_dev_02')
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    cases = freeze(HERE / 'studies' / args.source, HERE / 'studies' / args.original_source)
    out = HERE / 'studies' / args.run
    out.mkdir(exist_ok=False)
    code = {}
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), HERE / 'run_attribution.py',
            HERE / 'run_frozen_recovery.py', HERE / 'run_role_study.py',
            HERE.parent / 'upgrade_v2/runtime/http_provider.py']
    for path in files:
        relative = path.relative_to(HERE.parent)
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        code[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    max_calls = 3 * sum('draft_request' in case for case in cases)
    save(out / 'protocol.json', {'source': args.source, 'original_source': args.original_source,
         'deadline': args.deadline.isoformat(), 'physical_call_ceiling': max_calls, 'token_ceiling_per_case': 350000,
         'code': code, 'selection': 'First recorded targeted proposal per trace, regardless of its output. The case with no targeted packet remains in the denominator.',
         'comparison': 'Reuse recorded incumbent-visible draft. Withhold previous inference outputs for independent drafting. The original checkpoint comparator and blind source review judge the new grounded proposal. Development mechanism probe only.'})
    save(out / 'FROZEN_INPUTS.json', cases)
    if args.prepare_only:
        print('BLIND_WITNESS_PREFLIGHT', len(cases), 'cases', max_calls, 'maximum calls', flush=True)
        return
    load_config()
    unknown = {r['request_hash'] for p in (HERE / 'studies').rglob('api.json')
               for r in read(p).get('receipts', []) if r['status'] in {'UNKNOWN', 'IN_FLIGHT'}}
    frozen = {}
    predictions = []
    for case in cases:
        cid = case['row']['case_id']
        inner = provider(out / cid, 3, 350000, timeout_seconds=120, max_output_tokens=6000)
        ap = DeadlineProvider(GuardedProvider(inner, unknown), args.deadline)
        result = evaluate(case, ap)
        result.update(actual_calls=inner.calls, known_tokens=inner.used_tokens,
                      reserved_tokens=inner.unknown_reserved_tokens)
        path = out / (cid + '.json')
        save(path, result)
        frozen[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        predictions.append(result)
    save(out / 'PREDICTIONS_FROZEN.json', frozen)
    fields = {'agent', 'step', 'joint', 'primary_span_hit'}
    scores = []
    for case, result in zip(cases, predictions):
        row, meta = case['row'], case['metadata']
        before = score_frozen(row, {'decision': case['initial_decision']}, meta)
        after = score_frozen(row, result, meta)
        scores.append({'case_id': row['case_id'], 'dataset': row['dataset'],
                       'targeted': result['targeted'], 'proposal_submitted': result['proposal_submitted'],
                       'comparison_valid': result['comparison_valid'], 'point_changed': result['point_changed'],
                       'blind_review_admitted': result['blind_review_admitted'],
                       'before': {k: v for k, v in before.items() if k in fields},
                       'after': {k: v for k, v in after.items() if k in fields}})
    save(out / 'WITNESS_PROBE_RESULTS.json', scores)
    print('BLIND_WITNESS_COMPLETE', args.run, flush=True)


if __name__ == '__main__':
    main()
