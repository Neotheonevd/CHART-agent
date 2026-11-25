"""Mine/replay distinct historical DEVELOPMENT successes without model calls.

This prepares candidate training material only. It never feeds an answer to the
current held-out solver, edits a policy or adds scores to a current experiment.
"""
from pathlib import Path
import json

from run_attribution import save
from run_capability_pilot import read, study, sha
from run_repair import environment
from v28_rsi.core import digest
from v28_rsi.repair_prompt_trial import public


def signature(task):
    return digest({k: task.get(k) for k in ('public_requirements', 'initial_diagnostics')})


if __name__ == '__main__':
    target = study('repair_archive_69')
    target_rows = read(target / 'COHORT.json')['repair']
    excluded_ids = {r['task_id'] for r in target_rows}
    excluded_signatures = {signature(read(target / 'native_contexts' / (str(r['ordinal']) + '.json'))['task_input']) for r in target_rows}
    source = study('role_sealed_repair_24')
    rows = read(source / 'cohort.json')['rows']
    seal = {k.replace('\\','/'):v for k,v in read(source / 'PREDICTIONS_FROZEN.json').items()}
    candidates = []
    for row in rows:
        if row['task_id'] in excluded_ids: continue
        folder = source / 'repair' / row['case_id']
        context = read(folder / 'COMMON_CONTEXT.json')['context']['task_input']
        if signature(context) in excluded_signatures: continue
        for arm in ('fixed_meta','strong_fixed'):
            path = folder / (arm + '.json')
            rel = path.relative_to(source).as_posix()
            if sha(path) != seal.get(rel): raise ValueError('Historical prediction seal changed')
            result = read(path)
            if result.get('best',{}).get('outcome',{}).get('success'):
                candidates.append((digest({'source_case':row['case_id'],'arm':arm}),row,path,context))
    candidates.sort(key=lambda x:x[0])
    out = target.parent.parent / 'REPAIR_SUCCESS_MEMORY_CANDIDATES'
    out.mkdir(exist_ok=True)
    retained, used = [], set()
    for _,row,path,task in candidates:
        if row['task_id'] in used: continue
        result = read(path)
        best = result['best']
        changes = best['proposal']['changes']
        native = environment(row['task_id'])
        outcome = native.execute(changes)
        if not outcome.get('success'): continue
        used.add(row['task_id'])
        events = []
        for event in result['records']:
            if event.get('stage') in {'read_only_tool_observation','post_intervention_observation','actual_evaluation'}:
                events.append(event)
                if event.get('stage') == 'actual_evaluation' and event['receipt'].get('outcome',{}).get('success'):
                    break
        episode = public({'public_requirements':task['public_requirements'],
            'initial_diagnostics':task['initial_diagnostics'], 'observed_events':events,
            'recorded_successful_receipt':best, 'native_revalidation':outcome},
            (row['task_id'],row['case_id']))
        ref = digest(episode)
        save(out / (ref + '.json'), episode)
        retained.append({'episode_hash':ref,'source':str(path.relative_to(source)),
            'source_sha256':sha(path),'native_revalidated_success':True,
            'separate_from_all_current_task_ids':True,'separate_public_input_signature':True})
        print('VERIFIED_HISTORICAL_TRAINING_SUCCESS',len(retained),flush=True)
        if len(retained) == 3: break
    save(out / 'MANIFEST.json',{'records':retained,'new_model_requests':0,
        'current_cohort':'repair_archive_69','source':'role_sealed_repair_24',
        'use_contract':'Training candidates only, not used by68/69/70/71. If used later, freeze beforehand and give comparison arms equal access. Abstract reusable methods; do not copy entity IDs or a case-specific successful answer. Not three new benchmark successes.'})
    print('SUCCESS_MEMORY_PREPARED',len(retained),flush=True)
