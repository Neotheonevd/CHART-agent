"""Explain genuine final decisions and source-contract rejections after scoring."""
from analyze_bound import *


def main(out):
    assert load(out/'OFFLINE_AUDIT.json')['passed'] and load(out/'OFFLINE_REPLAY_AUDIT.json')['passed']
    rt=build_bound();rows=load(out/'COHORT.json');scores=load(out/'SCORES.json');counts=Counter();details=[]
    for row in rows:
        case=row['case'];folder=out/'cases'/case/'full';old=PARENT/'cases'/case/'full'
        raw=load(folder/'call_02/RESULT.json');oldraw=load(old/'call_02/RESULT.json')
        p=load(folder/'PROCESS.json');oldp=load(old/'PROCESS.json');newreq=load(folder/'call_02/REQUEST.json');oldreq=load(old/'call_02/REQUEST.json')
        identical=newreq['messages'][1]==oldreq['messages'][1];counts['same_final_user_payload']+=identical
        counts['same_reader_records']+=p['reads']==oldp['reads'];counts['same_raw_final_output']+=raw==oldraw
        counts['empty_final_proposals']+=not raw.get('edits')
        payload=json.loads(newreq['messages'][1]['content']);lookup={r['id']:r for r in p['reads']};bound=bind_final(raw,lookup);working=payload['draft']
        reasons=[]
        for index,edit in enumerate(bound.get('edits',[])):
            _,accepted=rt.update_draft(working,dict(edits=[edit]),lookup,additions_only=True)
            if accepted:reason='accepted'
            elif any(e['location']==edit['location'] and e['category']==edit['category'] for e in working):reason='duplicate_location_category'
            elif edit['category'] not in rt.CATEGORIES:reason='unknown_category'
            elif not isinstance(edit.get('reason'),str) or not edit['reason'].strip():reason='missing_reason'
            elif len(working)>=rt.MAX_RECORDS:reason='record_cap'
            else:raise AssertionError('Unexpected bound edit rejection')
            counts['edit_'+reason]+=1;reasons.append(reason)
            working,_=rt.update_draft(payload['draft'],dict(edits=bound['edits'][:index+1]),lookup,additions_only=True)
        details.append(dict(case=case,final_user_payload_identical=identical,reader_records_identical=p['reads']==oldp['reads'],
            old_proposed=len(oldraw.get('edits',[])),new_proposed=len(raw.get('edits',[])),old_accepted=len(oldp['edits']),new_accepted=len(p['edits']),edit_outcomes=reasons))
    worsened=set(scores['paired_bound_minus_schema']['worsened_cases']);improved=set(scores['paired_bound_minus_schema']['improved_cases'])
    result=dict(counts=dict(counts),score_changed_cases=[r for r in details if r['case'] in worsened|improved],per_case=details,
        decision='Do not promote. Joint regressed vs schema-fixed parent; syntactic binding worked but model omitted sole prior gained pair.',
        new_model_calls=0,limits='Single stochastic API realization per changed contract, not proof that a particular prompt word caused the regression. Source binding is not semantic correctness.')
    save(out/'DECISION_DIAGNOSIS.json',result);print(rt.canonical({k:v for k,v in result.items() if k!='per_case'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();main(args.out)
