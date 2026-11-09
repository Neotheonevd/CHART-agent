"""Offline post-freeze integrity/transfer audit. No provider, gold, or new calls."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def member(root,name):
    path = (root/name.replace('\\','/')).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Frozen member escapes study')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    args = parser.parse_args()
    root = (HERE/'studies').resolve()
    out = (root/args.run).resolve()
    if out.parent != root:
        raise ValueError('Invalid study path')
    protocol,manifest = read(out/'protocol.json'),read(out/'PREDICTIONS_FROZEN.json')
    errors = []
    for name,expected in manifest.items():
        if sha(member(out,name)) != expected:
            errors.append('Frozen prediction changed: '+name)
    for name,expected in protocol['code'].items():
        if sha(member(out/'code_snapshot',name)) != expected:
            errors.append('Frozen startup code changed: '+name)
    # Audit with the actual startup implementation, rather than a later fix.
    sys.path.insert(0,str(out/'code_snapshot/v28_upgrade'))
    from v28_rsi.capability_agent import CapabilityBundle, compare_reports
    from v28_rsi.core import digest
    from v28_rsi.program_runtime import ImprovementProgram
    seed = CapabilityBundle(**read(out/'SEED_BUNDLE.json'))
    frozen_candidate = read(out/'CANDIDATE_FROZEN.json')
    if sha(out/'CANDIDATE.json') != frozen_candidate['CANDIDATE.json']:
        errors.append('Candidate differs from its pre-validation freeze')
    candidate = read(out/'CANDIDATE.json')
    source_audit = None
    if candidate['candidate'] is not None:
        child = CapabilityBundle(**candidate['candidate'])
        changed = [r for r in ('reader','relations','judger','repairer')
                   if getattr(seed,r) != getattr(child,r)]
        literals = []
        for role in changed:
            old,new = ImprovementProgram(getattr(seed,role)),ImprovementProgram(getattr(child,role))
            before = {n.value for n in ast.walk(old.tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
            literals.extend(n.value for n in ast.walk(new.tree) if isinstance(n,ast.Constant)
                            and isinstance(n.value,str) and n.value not in before)
        source_audit = {'changed_roles':changed,'modifier_unchanged':seed.modifier==child.modifier,
            'candidate_hash_valid':child.hash==candidate['hash'],'new_string_literals':literals,
            'manual_review_required':'Inspect literals and executable source for case-specific answers. An AST ctx/api-name check is not a generality guarantee.'}
    pairs = []
    for phase in ('validation','future'):
        for path in sorted((out/phase).glob('*/trial.json')):
            trial = read(path)
            left,right = read(path.parent/'old/result.json'),read(path.parent/'new/result.json')
            for report in (left,right):
                report.pop('execution_error',None)
                if trial.get('availability') == 'unknown_request':
                    report['availability'] = 'unknown_request'
            reproduced = compare_reports(left,right,seed,child)
            equal = digest(reproduced)==digest(trial)
            if not equal:
                errors.append('Paired task utility did not reproduce: '+str(path.relative_to(out)))
            pairs.append({'phase':phase,'task_key':trial['task_key'],'audit_reproduced':equal,
                          'accepted':trial['accepted'],'old_quality':trial['old_quality'],
                          'new_quality':trial['new_quality'],'actual_executed_roles':trial['changed_executed_roles']})
    local = read(out/'LOCAL_TRIAL.json') if (out/'LOCAL_TRIAL.json').exists() else None
    result = {'run':args.run,'integrity_valid':not errors,'errors':errors,'source_audit':source_audit,
        'pairs':pairs,'local_trial_reported':local,
        'local_trace_limit':'Pilot43 retains local model/tool receipts and trial hashes but not complete final paired episode reports. A local quality claim needs strict replay or a later batch with full local reports. Cross-task pair reports are independently reproduced here.',
        'recursive_modifier_gain_demonstrated':False,'network_calls':0,
        'scope':'Development conditional task-method learning/transfer only. No official benchmark or full-total-budget superiority claim.'}
    path = out/'POSTFREEZE_CAPABILITY_AUDIT.json'
    if path.exists():
        raise ValueError('Do not overwrite a completed independent audit')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'run':args.run,'integrity_valid':not errors,'paired_comparisons':len(pairs),
                      'cross_task_gains':sum(x['accepted'] for x in pairs),'errors':errors},ensure_ascii=False))


if __name__=='__main__':
    main()
