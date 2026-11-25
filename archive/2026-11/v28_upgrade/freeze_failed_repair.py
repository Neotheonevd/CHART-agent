"""Freeze every unsuccessful strong-fixed execution as a development continuation."""
import argparse
import hashlib
import json

from run_attribution import HERE, save


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checkpoint_history(records, initial_error):
    best = initial_error
    before = None
    checkpoints = []
    for record in records:
        if record.get('mode') != 'live_improvement':
            continue
        stage = record['stage']
        if stage == 'program_execution' and record.get('function') == 'improve':
            before = best
        if stage == 'actual_evaluation':
            outcome = record['receipt']['outcome']
            best = min(best, outcome['absolute_error'])
        if stage == 'program_completed' and before is not None:
            checkpoints.append({'stage': 'method_checkpoint', 'best_error_before': before,
                                'best_error_after': best, 'model_calls': record.get('model_calls'),
                                'replays': record.get('replays'), 'source': 'reconstructed from frozen receipts'})
            before = None
    return checkpoints, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    source = HERE / 'studies' / args.source
    out = HERE / 'studies' / args.run
    hashes = read(source / 'PREDICTIONS_FROZEN.json')
    rows = []
    snapshots = {}
    for row in read(source / 'cohort.json')['rows']:
        case = row['case_id']
        folder = source / 'repair' / case
        path = folder / 'strong_fixed.json'
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != hashes[str(path.relative_to(source))]:
            raise ValueError('Frozen strong control changed')
        data = json.loads(raw)
        if data['best']['outcome']['success']:
            continue
        ctx = read(folder / 'COMMON_CONTEXT.json')['context']
        initial = read(folder / 'COMMON_FIRST_RESULT.json')['best']['outcome']['absolute_error']
        checkpoints, best = checkpoint_history(data['records'], initial)
        if best != data['best']['outcome']['absolute_error']:
            raise ValueError('Best frozen score disagrees with the actual replay sequence')
        ctx.update(incumbent=data['best'], trials=data['trials'], trajectory=checkpoints,
                   observations=[r for r in data['records'] if r['stage']=='read_only_tool_observation'])
        rows.append(row)
        snapshots[case] = (ctx, sha, data)
    if not rows:
        raise ValueError('No unsuccessful cases in frozen strong control')
    out.mkdir(exist_ok=False)
    for case, (context, sha, data) in snapshots.items():
        folder = out / 'repair' / case
        save(folder / 'INITIAL_CONTEXT.json', context)
        save(folder / 'CONTEXT_PROVENANCE.json', {'source': args.source, 'source_prediction_sha256': sha,
             'original_logical_stage_calls': data.get('logical_stage_calls',data.get('total_stage_calls')),
             'original_logical_stage_tokens': data.get('logical_stage_tokens',data.get('total_stage_tokens')),
             'original_continuation_replays': data['replays']})
    save(out / 'cohort.json', {'rows': rows, 'selection': 'All failed strong-fixed cases from the frozen source run, in source order. No audit interventions are read.', 'not_unseen_test': True})
    save(out / 'protocol.json', {'source_run': args.source, 'scope': 'Outcome-conditioned development continuation, shared paid prefix; new budget charged equally. No held-out performance claim.'})
    save(out / 'SNAPSHOTS_FROZEN.json', {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in out.rglob('INITIAL_CONTEXT.json')})
    print('FAILED_REPAIR_CONTEXTS_FROZEN', len(rows), flush=True)


if __name__ == '__main__':
    main()
