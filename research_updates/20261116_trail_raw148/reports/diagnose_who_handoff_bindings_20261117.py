"""Post-seal source-binding diagnosis, without reranking or changing predictions."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/who_proposer_context184_20261117_01'
UPSTREAM = ROOT / 'src/upstream_3166604/v28_upgrade'
sys.path.insert(0, str(UPSTREAM))
import who_state_flow as F


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prior = load(ROOT / 'reports/WHO_PROPOSER_CONTEXT184_DIAGNOSIS_20261117.json')
    assert prior['audit_sha256'] == sha(RUN / 'OFFLINE_AUDIT.json')
    assert prior['predictions_sha256'] == sha(RUN / 'PREDICTIONS.json')
    labels = {x['case']: x for x in prior['per_case']}
    records = []
    for case, diagnostic in labels.items():
        for arm in ('parent', 'context'):
            folder = RUN / 'cases' / case / arm / 'judge'
            if not (folder / 'REQUEST.json').exists() or not (folder / 'RESULT.json').exists():
                continue
            payload = json.loads(load(folder / 'REQUEST.json')['messages'][-1]['content'])
            raw = load(folder / 'RESULT.json')
            pair, common = payload['candidate_steps'], payload['common_sources']
            for group_id, directed in payload['read_groups'].items():
                group = raw.get(group_id)
                if not isinstance(group, dict):
                    continue
                receipt, status = F.verify_receipt(group, pair, common, directed)
                if not receipt or receipt.get('handoff'):
                    continue
                handoff = group.get('handoff')
                record = dict(case=case, arm=arm, group=group_id,
                              final_status=diagnostic['variants'][arm]['status'],
                              alternative_correct_posthoc=diagnostic['variants'][arm]['alternative_joint'],
                              seed_correct_posthoc=diagnostic['seed_joint'], same_step_basis_alias_recoverable=False)
                if not isinstance(handoff, dict) or handoff.get('status') not in F.DISPLACES | {'preserved'}:
                    record.update(reason='no_supported_handoff_status', raw_status=handoff.get('status') if isinstance(handoff, dict) else None)
                else:
                    sources = {**common, **directed}
                    allowed = {
                        'prior': {key for key, source in sources.items() if source['step'] == pair['incumbent']},
                        'choice': {key for key, source in sources.items() if source['step'] == pair['alternative']},
                        'basis': {receipt['consumer']},
                    }
                    resolved = {role: F.bound_span(handoff, role, sources, ids) for role, ids in allowed.items()}
                    failures = [role for role, bound in resolved.items() if bound is None]
                    same_step = {key for key, source in sources.items()
                                 if source['step'] == sources[receipt['consumer']]['step']}
                    expanded_basis = F.bound_span(handoff, 'basis', sources, same_step)
                    temporal_ok = (handoff['status'] not in F.DISPLACES or
                                   (receipt['direction'] == 'alternative' and sources[receipt['consumer']]['step'] >= pair['alternative']))
                    expanded = {**resolved, 'basis': expanded_basis}
                    recovered = all(expanded.values()) and any(value in directed for value in expanded.values()) and temporal_ok
                    record.update(reason='unbound_' + '_'.join(failures) if failures else 'direction_or_directed_requirement',
                                  raw_status=handoff['status'], failed_roles=failures,
                                  basis_step=sources[receipt['consumer']]['step'], same_step_basis_alias_recoverable=bool(recovered))
                records.append(record)
    result = dict(n=184, new_model_calls=0, source_audit_sha256=sha(RUN / 'OFFLINE_AUDIT.json'),
                  source_validator_sha256=sha(UPSTREAM / 'who_state_flow.py'),
                  summary={arm: dict(missing_handoff_count=sum(x['arm'] == arm for x in records),
                      reasons=dict(Counter(x['reason'] for x in records if x['arm'] == arm)),
                      same_step_alias_recoverable=sum(x['arm'] == arm and x['same_step_basis_alias_recoverable'] for x in records),
                      recovered_correct_alternatives_posthoc=sum(x['arm'] == arm and x['same_step_basis_alias_recoverable'] and x['alternative_correct_posthoc'] for x in records),
                      recovered_correct_seeds_posthoc=sum(x['arm'] == arm and x['same_step_basis_alias_recoverable'] and x['seed_correct_posthoc'] for x in records))
                           for arm in ('parent', 'context')},
                  per_case=records, limitations='Diagnosis after all scores were sealed. No policy changes or new accuracy. '
                  'A second window at the same consumer step is an address-equivalence hypothesis only; it does not prove a handoff or decisive responsibility. '
                  'Posthoc correctness counts must never select runtime cases or answers.')
    output = ROOT / 'reports/WHO_HANDOFF_BINDING_DIAGNOSIS_20261117.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}))


if __name__ == '__main__':
    main()
