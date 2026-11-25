"""Process and cost audit; no evaluation labels are accessed here."""
import argparse
from collections import Counter
import json

from run_attribution import save
from run_who184_accumulation import read,sha,study
from v28_rsi.capability_agent import clean_learning_input
from v28_rsi.core import digest


def audit(name):
    out=study(name);protocol=read(out/'PROTOCOL.json');errors=[]
    for rel,value in read(out/'INPUTS_FROZEN.json').items():
        if sha(out/rel)!=value:errors.append('Frozen input mismatch '+rel)
    for rel,value in protocol['code'].items():
        if sha(out/'code_snapshot'/rel)!=value:errors.append('Snapshot mismatch '+rel)
    split=read(out/'SPLIT.json')
    if len(set(sum(split.values(),[])))!=184:errors.append('Overlapping/omitted split')
    physical=Counter();logical={a:Counter() for a in ('fresh_v28','fixed','recursive')}
    for p in out.rglob('api.json'):
        value=read(p);physical['calls']+=value['calls'];physical['known_tokens']+=value['used_tokens']
        physical['reserved_or_inflight_tokens']+=value['unknown_reserved_tokens']
        for receipt in value.get('receipts',[]):physical[receipt['status']]+=1
        rel=p.relative_to(out).parts
        arm='fresh_v28' if rel[0]=='fresh_v28' else next((a for a in ('fixed','recursive') if a in rel),None)
        if arm:
            cache=p.parent/'CACHE.json'
            logical[arm]['known_logical_tokens']+=read(cache)['logical_tokens'] if cache.exists() else value['used_tokens']
            logical[arm]['requests_or_cache_lookups']+=int(bool(value['calls']) or cache.exists())
            logical[arm]['unresolved_reserved_tokens']+=value['unknown_reserved_tokens']
    prefix=read(out/'CONTINUATION.json') if (out/'CONTINUATION.json').exists() else {}
    series={'calls':physical['calls']+prefix.get('physical_calls',0),
        'known_tokens':physical['known_tokens']+prefix.get('known_tokens',0),
        'reserved_or_inflight_tokens':physical['reserved_or_inflight_tokens']+prefix.get('reserved_tokens',0)}
    if series['calls']>protocol['max_new_physical_calls']:errors.append('Physical call budget exceeded')
    if series['known_tokens']+series['reserved_or_inflight_tokens']>protocol['max_new_known_plus_reserved_tokens']:
        errors.append('Known+reserved token cap exceeded')
    attempts={a:Counter() for a in ('fixed','recursive')}
    for p in out.glob('rounds/*/*/*/ATTEMPT.json'):
        arm=p.parents[1].name;r=read(p)
        attempts[arm]['attempts']+=1;attempts[arm]['draft_changed']+=r['changed'];attempts[arm]['errors']+=bool(r['error'])
        attempts[arm]['meta_attempts']+=r['phase']=='meta'
        for request in r['model_requests']:
            payload=json.loads(request['messages'][1]['content']);clean_learning_input(payload)
            targets=set(payload['editable_schema'])
            if targets!=({'updater'} if r['phase']=='meta' else {'judger','relations'}):
                errors.append('Wrong active target schema '+str(p.relative_to(out)))
        for receipt in r['read_receipts']:
            if digest(receipt['witnesses'])!=receipt['receipt_hash']:errors.append('Read receipt mismatch')
            for witness in receipt['witnesses']:
                if not witness['complete'] or digest(witness['value'])!=witness['witness_ref']:
                    errors.append('Incomplete/rewritten witness')
    statuses=[]
    for p in out.glob('rounds/*/*/STATUS.json'):
        r=read(p);statuses.append(r)
        attempts[r['arm']]['promotions']+=r['promoted']
        attempts[r['arm']]['successors_used']+=r['actual_successor_used']
        attempts[r['arm']]['successor_task_rules_promoted']+=r['successor_task_rule_promoted']
        if r['arm']=='fixed' and (r['active_updater_rules'] or r['actual_successor_used']):
            errors.append('Fixed updater changed')
        if r['actual_successor_used']:
            p2=p.parent/'second/ATTEMPT.json';attempt=read(p2)
            if not attempt['updater_ids_used']:errors.append('Successor was not selected in actual task generation')
    coverage=[]
    for p in out.glob('rounds/*/*/EXPERIENCE_INDEX.json'):
        r=read(p);coverage.append(r['coverage'])
        if r['coverage']['input_trajectories']!=r['coverage']['indexed_trajectories'] or r['coverage']['omitted_trajectories']:
            errors.append('Omitted discovery experience')
    result={'run':name,'physical':dict(physical),'series_including_prior_cost':series,'logical':{a:dict(c) for a,c in logical.items()},
        'learning':{a:dict(c) for a,c in attempts.items()},'coverage':coverage,'statuses':statuses,
        'fresh_baseline_prediction_files':len(list((out/'fresh_v28').glob('*/PREDICTION.json'))),
        'evaluation_prediction_files':len(list((out/'evaluation').rglob('PREDICTION.json'))),
        'process_checks_passed':not errors,'errors':errors}
    if (out/'PREDICTIONS_FROZEN.json').exists():
        seal=read(out/'PREDICTIONS_FROZEN.json')
        if sha(out/'PRIMARY_PREDICTIONS.json')!=seal['primary_sha256']:errors.append('Primary prediction seal changed')
        if sha(out/'FINAL_POLICIES_FROZEN.json')!=seal['policy_sha256']:errors.append('Final policy seal changed')
        for rel,value in seal['all_prediction_files'].items():
            if sha(out/rel)!=value:errors.append('Prediction file changed '+rel)
        primary=read(out/'PRIMARY_PREDICTIONS.json')
        for arm,records in primary.items():
            if len(records)!=184:errors.append('Missing primary rows '+arm)
        if (out/'SCORES.json').exists():
            scores=read(out/'SCORES.json');result['counts']=scores['counts']
            result['all_inference_completed']=scores['all_inference_completed']
            details={(r['case'],r['arm']):r for r in scores['details']}
            pairs={}
            for scope,ids in [('full184',sum(split.values(),[])),('evaluation152',split['evaluation'])]:
                pairs[scope]={}
                for a,b in [('recursive','fixed'),('recursive','fresh_v28'),('fixed','fresh_v28')]:
                    pairs[scope][a+'_vs_'+b]={
                        'joint_wins':sum(details[(k,a)]['joint'] and not details[(k,b)]['joint'] for k in ids),
                        'joint_losses':sum(details[(k,b)]['joint'] and not details[(k,a)]['joint'] for k in ids)}
            result['paired_changes']=pairs
        result['process_checks_passed']=not errors
        save(out/'PROCESS_AUDIT.json',result)
    else:save(out/'PROCESS_PROGRESS.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'coverage','statuses'}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);audit(p.parse_args().run)
