"""Verify overnight snapshots, receipts and the dispatch deadline without API calls."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json

from run_attribution import HERE, save


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_hash(path, expected):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected


def audit():
    queue = read(HERE / 'OVERNIGHT_QUEUE.json')
    deadline = datetime.fromisoformat(queue['stop_new_experiments_at'])
    issues = []
    jobs = []
    requests = defaultdict(list)
    for job in queue['jobs']:
        root = HERE / 'studies' / job['run']
        if not (root / 'protocol.json').is_file():
            continue
        protocol = read(root / 'protocol.json')
        cutoff = protocol.get('deadline') or protocol.get('args', {}).get('deadline')
        cutoff = min(deadline, datetime.fromisoformat(cutoff)) if cutoff else deadline
        code = protocol['code']
        for relative, expected in code.items():
            if not check_hash(root / 'code_snapshot' / relative, expected):
                issues.append({'run': job['run'], 'type': 'code_snapshot_mismatch', 'file': relative})
        frozen = read(root / 'PREDICTIONS_FROZEN.json') if (root / 'PREDICTIONS_FROZEN.json').exists() else {}
        for relative, expected in frozen.items():
            path = root / relative
            if not path.is_file() and not path.suffix:
                path = path.with_suffix('.json')
            if not check_hash(path, expected):
                issues.append({'run': job['run'], 'type': 'prediction_hash_mismatch', 'file': relative})
        receipt_status = Counter()
        known_tokens = reserved = ledgers = 0
        for path in root.rglob('api.json'):
            ledger = read(path)
            ledgers += 1
            count = len(ledger['receipts'])
            known = sum(r.get('usage', {}).get('total_tokens', 0) for r in ledger['receipts'])
            reserve = sum(r['reserved_tokens'] for r in ledger['receipts'] if r['status'] in {'UNKNOWN','IN_FLIGHT'})
            if (count, known, reserve) != (ledger['calls'], ledger['used_tokens'], ledger['unknown_reserved_tokens']):
                issues.append({'run': job['run'], 'type': 'ledger_total_mismatch', 'file': str(path.relative_to(root))})
            known_tokens += known
            reserved += reserve
            for r in ledger['receipts']:
                receipt_status[r['status']] += 1
                if r['started_unix'] >= cutoff.timestamp() or r.get('automatic_retry') or r.get('dry_run'):
                    issues.append({'run': job['run'], 'type': 'dispatch_contract_mismatch',
                                   'request_hash': r['request_hash'], 'call_index': r['call_index']})
                requests[r['request_hash']].append((r['started_unix'], r.get('finished_unix'), r['status'], job['run']))
        jobs.append({'run': job['run'], 'status': job['status'], 'code_files': len(code),
                     'frozen_predictions': len(frozen), 'ledgers': ledgers,
                     'receipt_status': dict(receipt_status), 'known_tokens': known_tokens,
                     'unknown_reserved_tokens': reserved})
    earlier_unknown = {}
    studies = HERE / 'studies'
    queued = {job['run'] for job in queue['jobs']}
    for path in studies.rglob('api.json'):
        if path.relative_to(studies).parts[0] in queued:
            continue
        for receipt in read(path).get('receipts', []):
            end = receipt.get('finished_unix')
            if receipt.get('status')=='UNKNOWN' and end is not None:
                key = receipt['request_hash']
                earlier_unknown[key] = min(end, earlier_unknown.get(key, end))
    for request_hash, history in requests.items():
        prior = [earlier_unknown[request_hash]] if request_hash in earlier_unknown else []
        unknown_end = min(prior+[end for _,end,status,_ in history if status=='UNKNOWN' and end is not None],default=None)
        if unknown_end is not None:
            for start, _, _, run in history:
                if start >= unknown_end:
                    issues.append({'run': run, 'type': 'request_reused_after_unknown', 'request_hash': request_hash})
    result = {'generated_local': datetime.now().astimezone().isoformat(), 'deadline': deadline.isoformat(),
              'runs': jobs, 'issues': issues, 'model_API_calls': 0,
              'earlier_unknown_bodies_checked': len(earlier_unknown),
              'scope': 'Durable receipts for the overnight supervised queue and preexisting UNKNOWN bodies within this project. Request hashes identify exact provider request bodies. Reuse before an UNKNOWN outcome is known is distinct from a resend after failure.'}
    save(HERE / 'OVERNIGHT_ARTIFACT_AUDIT.json', result)
    return result


if __name__ == '__main__':
    result = audit()
    print(json.dumps({'jobs':len(result['runs']),
          'archived_code_files':sum(j['code_files'] for j in result['runs']),
          'frozen_predictions':sum(j['frozen_predictions'] for j in result['runs']),
          'ledgers':sum(j['ledgers'] for j in result['runs']),
          'issues':result['issues']}, ensure_ascii=False))
