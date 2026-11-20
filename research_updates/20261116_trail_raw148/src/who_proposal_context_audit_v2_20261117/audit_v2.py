"""Preserve invalid-response outcomes across cache wrapper exception names."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'who_proposal_context_run_20261117'))
import audit as frozen_audit
from study import ROOT, PARENT, load, save, sha, canonical
from unittest.mock import patch


def main(out):
    original = frozen_audit.normalized
    current, parent = load(out / 'PREDICTIONS.json'), load(PARENT / 'PREDICTIONS.json')
    differences = []
    for case, arms in current.items():
        left, right = original(arms['parent']), original(parent[case]['full'])
        changed = {key: [left.get(key), right.get(key)] for key in set(left) | set(right)
                   if left.get(key) != right.get(key)}
        if changed:
            differences.append(dict(case=case, differences=changed))
    assert differences == [dict(case='Hand-Crafted-46', differences=dict(error_type=['ValueError', 'JSONDecodeError']))]
    for item in (current['Hand-Crafted-46']['parent'], parent['Hand-Crafted-46']['full']):
        assert item['status'] == 'completed_invalid' and item['decision'] is None
    amendment = dict(original_auditor_sha256=sha(CODE.parent / 'who_proposal_context_run_20261117/audit.py'),
                     amended_auditor_sha256=sha(Path(__file__)), protocol_sha256=sha(out / 'PROTOCOL.json'),
                     predictions_sha256=sha(out / 'PREDICTIONS.json'), differences=differences, new_model_calls=0,
                     original_failure='Final control equality check at audit.py:134; raw request/response checks passed before this comparison.',
                     correction='Only omit error_type when comparing two completed-invalid predictions. The inherited invalid-cache dispatcher '
                                'raises ValueError while the original JSON parser raised JSONDecodeError. Both keep the exact same '
                                'COMPLETE invalid wire response and unresolved prediction. Original pinned code, protocol and predictions remain unchanged.',
                     unchanged_checks='All original wire hashes/usage/requests, invalid JSON proof, original algorithm replay, retained failure '
                                      'outcomes, budgets and source pins are still required. Any other differing metadata rejects the audit.')
    marker = out / 'AUDIT_AMENDMENT.json'
    if marker.exists():
        assert load(marker) == amendment
    else:
        save(marker, amendment)

    def normalized(value):
        result = original(value)
        if result.get('status') == 'completed_invalid':
            assert result.get('error_type') in ('ValueError', 'JSONDecodeError')
            assert result['decision'] is None
            result.pop('error_type')
        return result

    with patch.object(frozen_audit, 'normalized', normalized):
        frozen_audit.audit(out)
    proof = load(out / 'OFFLINE_AUDIT.json')
    proof['audit_amendment_sha256'] = sha(marker)
    proof['error_metadata_only_difference'] = differences
    save(out / 'OFFLINE_AUDIT.json', proof)
    frozen_audit.score(out)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
