"""Verify that a recorded changed reviser actually generated and ran a child."""
import hashlib
import json
from pathlib import Path

from run_attribution import HERE, save
from v28_rsi.program_runtime import ImprovementProgram


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_probe(probe, records, programs):
    branches = probe['branches']
    old, new = branches['old'], branches['new']
    old_meta, new_meta = programs.get(old.get('meta_hash')), programs.get(new.get('meta_hash'))
    anchor, child = programs.get(probe.get('anchor_program')), programs.get(new.get('child_hash'))
    changed_reviser = bool(old_meta and new_meta and old_meta.function_hash('revise') != new_meta.function_hash('revise'))
    changed_child = bool(anchor and child and any(anchor.function_hash(f) != child.function_hash(f)
                                                for f in ('improve', 'revise')))
    revision = new.get('revision') or {}
    revision_source = revision.get('source')
    emitted_child = isinstance(revision_source, str) and bool(child and child.source == revision_source)
    revise_invoked = any(r.get('function') == 'revise' and r.get('mode') == 'continuation_new_meta'
                         and r.get('program_hash') == new.get('meta_hash') for r in records)
    actual_child = any(r.get('function') == 'improve'
                       and r.get('mode') in {'continuation_new_descendant', 'continuation_new_meta:program_self_test'}
                       and r.get('program_hash') == new.get('child_hash') for r in records)
    receipt = new.get('descendant') or {}
    execution_verified = changed_reviser and changed_child and emitted_child and revise_invoked and actual_child
    return {'changed_reviser': changed_reviser, 'changed_child': changed_child, 'source_emitted': emitted_child,
            'reviser_invoked': revise_invoked, 'child_invoked': actual_child,
            'generation_and_execution_verified': execution_verified,
            'child_returned_valid_receipt': bool(execution_verified and receipt.get('outcome') and not receipt.get('error')),
            'recorded_measured_gain': bool(probe.get('new_meta_measured_gain')),
            'recorded_allocation_gain': bool(probe.get('new_meta_policy_gain')),
            'new_meta_hash': new.get('meta_hash'), 'new_child_hash': new.get('child_hash'),
            'equal_call_allowance': probe.get('equal_call_allowance'),
            'calls': [old.get('model_calls'), new.get('model_calls')],
            'replays': [old.get('replays'), new.get('replays')]}


def audit():
    queue = read(HERE / 'OVERNIGHT_QUEUE.json')
    findings = []
    for job in queue['jobs']:
        root = HERE / 'studies' / job['run']
        frozen = root / 'PREDICTIONS_FROZEN.json'
        if not frozen.exists():
            continue
        for relative, expected in read(frozen).items():
            path = root / relative
            if path.stem != 'recursive' or not path.is_file():
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f'Frozen prediction changed: {path}')
            data = json.loads(raw)
            probes = data.get('meta_continuation_probes', [])
            if not probes:
                continue
            programs = {key: ImprovementProgram(code) for key, code in data.get('programs', {}).items()}
            if any(key != program.hash for key, program in programs.items()):
                raise ValueError(f'Program source hash mismatch: {path}')
            records = [r for r in data.get('records', []) if r.get('stage') == 'program_execution']
            for probe in probes:
                finding = audit_probe(probe, records, programs)
                findings.append({'run': job['run'], 'prediction': str(path.relative_to(HERE)), **finding})
    result = {'findings': findings, 'model_API_calls': 0,
              'scope': 'Proof of changed procedure generation and invocation is separate from task benefit. A recorded per-probe gain still needs a valid receipt, uncertainty controls and matched cohort scores.'}
    save(HERE / 'RSI_LINEAGE_AUDIT.json', result)
    return result


if __name__ == '__main__':
    findings = audit()['findings']
    print(json.dumps({'probes': len(findings),
                      'changed_reviser_generated_executed_child': sum(r['generation_and_execution_verified'] for r in findings),
                      'child_returned_valid_receipt': sum(r['child_returned_valid_receipt'] for r in findings),
                      'recorded_measured_gain': sum(r['recorded_measured_gain'] for r in findings)}, ensure_ascii=False))
