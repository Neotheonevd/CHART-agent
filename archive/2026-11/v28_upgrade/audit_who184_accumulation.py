"""Read-only process audit; score summaries only once the whole run is sealed."""
import argparse
from collections import Counter
from pathlib import Path

import run_who184_accumulation as m
from v28_rsi.capability_agent import clean_learning_input


def audit(name):
    out=m.study(name)
    protocol=m.read(out/'PROTOCOL.json')
    rows=m.read(out/'COHORT.json')
    errors=[]
    for rel,value in protocol['code'].items():
        if m.sha(out/'code_snapshot'/rel)!=value:
            errors.append('Code snapshot mismatch: '+rel)
    for rel,value in m.read(out/'INPUTS_FROZEN.json').items():
        if m.sha(out/rel)!=value:
            errors.append('Input mismatch: '+rel)
    seed=m.ImprovementProgram(m.CorrectablePolicy.seed().compile().modifier).function_hash('improve')
    updates={a:Counter() for a in m.ARMS}
    costs={a:Counter() for a in m.ARMS}
    lineage=[]
    for p in sorted(out.glob('blocks/*/learning/*/UPDATE.json')):
        r=m.read(p)
        arm='fixed' if p.parent.name.startswith('fixed') else 'recursive'
        updates[arm]['attempts']+=1
        updates[arm]['changed']+=r['changed']
        updates[arm]['rejected']+=bool(r.get('error'))
        updates[arm]['meta_attempts']+=r['function']=='revise'
        updates[arm]['meta_changed']+=r['function']=='revise' and r['changed']
        clean_learning_input(r['actual_input'])
        parent=m.CorrectablePolicy.from_dict(r['parent'])
        program=m.ImprovementProgram(parent.compile().modifier)
        if program.function_hash(r['function'])!=r['executed_function_hash']:
            errors.append('Invocation hash mismatch: '+str(p.relative_to(out)))
        if arm=='fixed' and program.function_hash('improve')!=seed:
            errors.append('Fixed updater changed: '+str(p.relative_to(out)))
        if arm=='recursive' and p.parent.name=='child' and int(p.parents[2].name)>0:
            meta=m.read(p.parent.parent/'meta'/'UPDATE.json')
            child_parent=m.CorrectablePolicy.from_dict(meta['child'])
            if child_parent.policy_hash!=parent.policy_hash:
                errors.append('Successor not inherited: '+str(p.relative_to(out)))
            active=program.function_hash('improve')!=seed
            updates[arm]['successor_used_attempts']+=active
            updates[arm]['successor_generated_adopted_task_rules']+=active and r['changed']
            lineage.append({'block':int(p.parents[2].name),'updater_changed_this_block':meta['changed'],
                'executed_improve_function_hash':program.function_hash('improve'),
                'differs_from_initial':active,'task_rule_adopted':r['changed']})
        cache=p.parent/'CACHE.json';journal=p.parent/'api.json'
        if cache.exists():
            costs[arm]['learning_logical_tokens']+=m.read(cache)['logical_tokens']
        elif journal.exists():
            j=m.read(journal)
            costs[arm]['learning_logical_tokens']+=j['used_tokens']
            costs[arm]['unknown_reserved_tokens']+=j['unknown_reserved_tokens']
    found=Counter()
    for row in rows:
        start=(rows.index(row)//m.BLOCK)*m.BLOCK
        before=out/'blocks'/str(start)/'POLICIES_BEFORE.json'
        if not before.exists():
            continue
        policies=m.read(before)
        for arm in m.ARMS:
            p=out/'cases'/row['case']/arm/'PREDICTION.json'
            if not p.exists():
                continue
            found[arm]+=1
            r=m.read(p)
            policy=m.CorrectablePolicy.from_dict(policies[arm])
            expected=m.comparison_request(row,policy)
            if r['request']!=expected or r['policy_hash']!=policy.policy_hash:
                errors.append('Prediction did not execute inherited policy: '+row['case']+'/'+arm)
            costs[arm]['comparison_logical_tokens']+=r.get('logical_tokens',0)
            if 'logical_tokens' not in r and (p.parent/'api.json').exists():
                costs[arm]['comparison_logical_tokens']+=m.read(p.parent/'api.json')['used_tokens']
            if (p.parent/'api.json').exists():
                costs[arm]['unknown_reserved_tokens']+=m.read(p.parent/'api.json')['unknown_reserved_tokens']
            costs[arm]['prediction_failures']+=r.get('decision') is None
    physical=Counter()
    prior_unknown=set()
    prefix=m.read(out/'RECOVERY_PREFIX.json') if (out/'RECOVERY_PREFIX.json').exists() else {}
    for cache_name,manifest in prefix.get('cache_sources',{}).items():
        for rel in manifest:
            if rel.endswith('/api.json'):
                for receipt in m.read(m.study(cache_name)/rel).get('receipts',[]):
                    if receipt['status'] in ('UNKNOWN','IN_FLIGHT'):
                        prior_unknown.add(receipt['request_hash'])
    for p in out.rglob('api.json'):
        j=m.read(p)
        physical['calls']+=j['calls'];physical['known_tokens']+=j['used_tokens']
        physical['unknown_reserved_tokens']+=j['unknown_reserved_tokens']
        for receipt in j.get('receipts',[]):
            physical[receipt['status']]+=1
            if receipt['request_hash'] in prior_unknown:
                errors.append('Historical UNKNOWN body was resent: '+receipt['request_hash'])
    series={'calls':physical['calls']+prefix.get('physical_calls',0),
        'known_tokens':physical['known_tokens']+prefix.get('known_tokens',0),
        'reserved_tokens':physical['unknown_reserved_tokens']+prefix.get('reserved_tokens',0)}
    if series['calls']>protocol['max_new_calls'] or series['known_tokens']+series['reserved_tokens']>protocol['max_new_tokens']:
        errors.append('Frozen series budget exceeded')
    result={'run':name,'predictions':dict(found),'process_checks_passed':not errors,
        'errors':errors,'updates':{a:dict(v) for a,v in updates.items()},
        'costs':{a:dict(v) for a,v in costs.items()},'physical':dict(physical),'lineage':lineage,
        'series_total_including_interrupted_runs':series,
        'historical_unknown_bodies_not_resent':not any('UNKNOWN body was resent' in e for e in errors),
        'matched_call_ceilings':{'comparison_per_arm':184,'learning_per_arm':22,'max_output_tokens_each':4096},
        'interpretation':'Equal call/output ceilings, same stream order and initial state. Token consumption may differ. Historical development stream; no fresh-test or SOTA claim.'}
    if (out/'PREDICTIONS_FROZEN.json').exists():
        manifest=m.read(out/'PREDICTIONS_FROZEN.json')
        if len(manifest)!=368 or any(m.sha(out/p)!=h for p,h in manifest.items()):
            result['errors'].append('Final prediction seal mismatch')
        if (out/'SCORES.json').exists():
            s=m.read(out/'SCORES.json')
            result['scores']={a:{k:{'count':v,'percent':round(100*v/184,2)} for k,v in counts.items()}
                              for a,counts in s['counts'].items()}
            details={(x['case'],x['arm']):x for x in s['details']}
            pairs={}
            for a,b in [('recursive','fixed'),('recursive','original'),('fixed','original')]:
                pairs[a+'_vs_'+b]={key:{
                    'wins':sum(details[(r['case'],a)][key] and not details[(r['case'],b)][key] for r in rows),
                    'losses':sum(details[(r['case'],b)][key] and not details[(r['case'],a)][key] for r in rows)}
                    for key in ('agent','step','joint')}
            result['paired_changes']=pairs
            result['all_inference_completed']=s['all_inference_completed']
        result['process_checks_passed']=not result['errors']
        m.save(out/'PROCESS_AUDIT.json',result)
    result['process_checks_passed']=not result['errors']
    return result


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    r=audit(p.parse_args().run)
    print(json.dumps({k:v for k,v in r.items() if k not in {'lineage','scores','paired_changes'}},ensure_ascii=False))
    if 'scores' in r:
        print(json.dumps({'scores':r['scores'],'paired_changes':r['paired_changes']},ensure_ascii=False))
