"""Post-score activation and resource diagnosis, no new model calls."""
from collections import Counter
from analyze import *


def main(out):
    scores=load(out/'SCORES.json');predictions=load(out/'PREDICTIONS.json');rows=load(out/'COHORT.json');details=[]
    totals={leaf:Counter() for leaf in ('shared_draft','shared_local','full','local_control')}
    for row in rows:
        case=row['case'];result=predictions.get(case)
        if result is None:continue
        detail=dict(case=case)
        for leaf in totals:
            folder=out/'cases'/case/leaf;counter=Counter(cases=1)
            cost=load(folder/'MODEL_COST.json') if (folder/'MODEL_COST.json').exists() else dict(calls=0,tokens=0,reserved=0)
            counter.update(logical_calls=cost['calls'],known_tokens=cost['tokens'],unknown_reserved_tokens=cost['reserved'])
            process=load(folder/'PROCESS.json') if (folder/'PROCESS.json').exists() else None
            if process is not None:
                counter.update(relations=len(process['relations']),comparisons=len(process['comparisons']),reads=len(process['reads']),
                    novel_reads=sum(r['novel'] for r in process['reads']),paired_endpoint_reads=sum('paired_with' in r for r in process['reads']),
                    accepted_edits=len(process['edits']),cases_with_relations=bool(process['relations']),cases_with_reads=bool(process['reads']),
                    cases_with_accepted_edits=bool(process['edits']))
                for edit in process['edits']:counter['accepted_'+edit['op']]+=1
                raw=folder/'call_02/RESULT.json'
                if raw.exists():
                    proposal=load(raw).get('edits',[]);counter['proposed_edits']+=len(proposal) if isinstance(proposal,list) else 0
                    counter['cases_with_proposed_edits']+=bool(proposal)
            totals[leaf].update(counter);detail[leaf]=dict(counter)
        details.append(detail)
    frozen={r['case']:r for r in scores['per_case']}
    changed={}
    for arm in ('full','local_control'):
        rowscore=list(frozen.values());delta=[r[arm]['joint']-r['local_floor']['joint'] for r in rowscore]
        changed[arm]=dict(joint_improved=sum(d>1e-12 for d in delta),joint_worsened=sum(d<-1e-12 for d in delta),joint_unchanged=sum(abs(d)<=1e-12 for d in delta),
            report_changed=sum(predictions[c][arm]['prediction']!=predictions[c]['local_floor']['prediction'] for c in predictions),
            error_list_changed=sum(predictions[c][arm]['prediction'].get('errors',[])!=predictions[c]['local_floor']['prediction'].get('errors',[]) for c in predictions))
    prefix_calls=totals['shared_draft']['logical_calls']+totals['shared_local']['logical_calls']
    prefix_tokens=totals['shared_draft']['known_tokens']+totals['shared_local']['known_tokens']
    savings={a:dict(prefix_calls=prefix_calls,complete_arm_calls=prefix_calls+totals[a]['logical_calls'],
        prefix_known_tokens=prefix_tokens,complete_arm_known_tokens=prefix_tokens+totals[a]['known_tokens'],
        calls_reduction_if_stopping_at_prefix=totals[a]['logical_calls']/(prefix_calls+totals[a]['logical_calls']),
        token_reduction_if_stopping_at_prefix=totals[a]['known_tokens']/(prefix_tokens+totals[a]['known_tokens'])) for a in ('full','local_control')}
    result=dict(stage_activity={k:dict(v) for k,v in totals.items()},changes_vs_local_floor=changed,prefix_resource_comparison=savings,
        total_new_calls=0,per_case=details,
        scope='Posthoc analysis of actual recorded sharedprefix and extensions. Prefix calls were actually run; counterfactual saved future calls were not saved in this completed study. A lower-cost deployment proposal still requires predeclared fresh evaluation. No claim allrelationship reasoning is useless.')
    save(out/'ACTIVITY_AND_PREFIX_COST.json',result);print(build().canonical({k:v for k,v in result.items() if k!='per_case'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();main(args.out)
