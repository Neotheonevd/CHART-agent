"""Freeze the first qualifying partial-plan plateau in each existing trace."""
import argparse
import hashlib
import json

from run_attribution import HERE, save
from v28_rsi.core import digest


def first_stall(records):
    for record in records:
        if record.get('stage') != 'program_execution' or record.get('mode') != 'live_self_revision':
            continue
        ctx = record['context']
        incumbent = ctx['incumbent']
        outcome = incumbent['outcome']
        attempts = ctx['process_summary']['method_checkpoints'][-2:]
        if (outcome.get('success') or outcome.get('errors') != [] or not incumbent['proposal']['changes']
                or len(attempts) != 2 or any(a['best_error_after'] != a['best_error_before'] for a in attempts)
                or ctx['remaining_replays'] < 20 or ctx['remaining_model_calls'] < 20):
            continue
        if digest(ctx) != record['context_hash']:
            raise ValueError('Recorded context hash mismatch')
        return record
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    source = HERE / 'studies' / args.source
    out = HERE / 'studies' / args.run
    cohort = json.loads((source / 'cohort.json').read_text(encoding='utf-8'))
    frozen = json.loads((source / 'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
    accepted = []
    rejected = []
    snapshots = {}
    for row in cohort['rows']:
        case = row['case_id']
        path = source / 'repair' / case / 'recursive.json'
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if frozen[str(path.relative_to(source))] != sha:
            raise ValueError(f'Source prediction changed: {case}')
        record = first_stall(json.loads(raw)['records'])
        if record is None:
            rejected.append(case)
            continue
        accepted.append(row)
        snapshots[case] = (record['context'], sha)
    if not accepted:
        raise ValueError('No qualifying stalled checkpoints')
    out.mkdir(exist_ok=False)
    for case, (context, sha) in snapshots.items():
        folder = out / 'repair' / case
        save(folder / 'INITIAL_CONTEXT.json', context)
        save(folder / 'CONTEXT_PROVENANCE.json', {'source_run': args.source, 'source_prediction_sha256': sha,
             'frozen_context_hash': digest(context), 'remaining_source_model_calls': context['remaining_model_calls'],
             'remaining_source_replays': context['remaining_replays']})
    save(out / 'cohort.json', {'rows': accepted, 'not_unseen_test': True,
         'selection': 'In frozen source order, take the first context per case with a completed nonempty partial plan, two consecutive flat observed method checkpoints and at least 20 calls and replays remaining. No final outcomes, hidden fault IDs or scores drive selection.'})
    save(out / 'protocol.json', {'source_run': args.source, 'excluded_without_eligible_checkpoint': rejected,
         'scope': 'Development conditional continuation. All arms share the same already executed prefix and its costs; new logical ceilings apply to continuation. No test or independent end-to-end claim.'})
    save(out / 'SNAPSHOTS_FROZEN.json', {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in out.rglob('INITIAL_CONTEXT.json')})
    print('STALLED_CHECKPOINTS_FROZEN', len(accepted), 'model_calls 0', flush=True)


if __name__ == '__main__':
    main()
