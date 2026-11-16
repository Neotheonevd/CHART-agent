"""Score/audit sealed representation pilot against its exact raw12 controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'trail_full148_20261116'))
import argparse
from common import *
from run_reference import OfficialProvider,parse_prediction
from score_reference import aggregate
from pack import pack,unpack,compact


def score(out,reference):
    frozen=load(out/'PREDICTIONS_FROZEN.json');assert digest(frozen['predictions'])==frozen['sha256']
    protocol=load(out/'PROTOCOL.json');assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(out/'COHORT.json')==protocol['cohort_sha256']
    for path,pin in protocol['code'].items():assert sha(path)==pin
    assert load(reference/'INDEPENDENT_AUDIT.json')['passed']
    ref=load(reference/'PREDICTIONS_FROZEN.json');assert digest(ref['predictions'])==ref['sha256']
    records={r['case']:r for r in frozen['predictions']};controls={r['case']:r for r in ref['predictions']}
    labels={r['case']:r for r in load(reference/'scoring_labels/ACQUISITION_COMPLETE.json')['files']}
    metrics=official_functions(['normalize_category','calculate_metrics']);categories=official_categories();prompt=prompt_function()
    allmetrics={'raw':[],'packed':[]};detail=[];usage_totals={arm:dict(prompt_tokens=0,completion_tokens=0,total_tokens=0) for arm in allmetrics}
    for row in load(out/'COHORT.json'):
        source=DATA/row['path'];assert sha(source)==row['input_sha256']
        original=load(source);factored=pack(original);assert unpack(factored)==original
        text=compact(factored) if row['representation']=='factored' else compact(original)
        request=load(out/row['case']/'REQUEST.json');assert sha(out/row['case']/'REQUEST.json')==row['packed_request_sha256']
        assert request==dict(messages=[dict(role='user',content=prompt(text))])
        labelpath=reference/'scoring_labels'/(row['case']+'.json');assert sha(labelpath)==labels[row['case']]['sha256']
        truth=load(labelpath);case=dict(case=row['case'],domain=row['domain'],representation=row['representation'],exact_value_roundtrip=True)
        for arm,record,folder in [('raw',controls.get(row['case']),reference/row['case']),('packed',records.get(row['case']),out/row['case'])]:
            prediction=(record or {}).get('prediction');m=metrics['calculate_metrics'](truth,prediction or {'errors':[]},categories)
            m.update(case=row['case'],domain=row['domain']);allmetrics[arm].append(m)
            case[arm]=dict(status=record['status'] if record else 'unattempted',joint=m['joint_accuracy'],location=m['location_accuracy'],predicted_errors=len((prediction or {}).get('errors',[])))
            if record and (folder/'api.json').exists():
                ledger=load(folder/'api.json');assert ledger['calls']==1 and len(ledger['receipts'])==1
                receipt=ledger['receipts'][0]
                if arm=='packed':
                    body,reserve=OfficialProvider(HTTPConfig(response_mode='plain_text',max_output_tokens=8000)).prepare(request)
                    assert receipt['request_hash']==digest(body) and receipt['reserved_tokens']==reserve==row['packed_reservation_tokens']
                if receipt['status']=='COMPLETE':
                    wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256'];response=load(wire)
                    assert response['usage']['total_tokens']==ledger['used_tokens']==record['known_tokens'] and not receipt['usage_detail_issues']
                    if record['status']=='parsed':assert parse_prediction(response['choices'][0]['message']['content'])==prediction
                    for name in usage_totals[arm]:usage_totals[arm][name]+=response['usage'][name]
                    case[arm]['usage']=response['usage'];case[arm]['response_id']=response['id'];case[arm]['response_model']=response['model']
                elif receipt['status']=='REJECTED_INPUT_LIMIT':
                    assert sha(folder/receipt['rejection_file'])==receipt['rejection_sha256'] and receipt['usage'] is None
                    assert ledger['rejected_unmetered_reserved_tokens']==receipt['reserved_tokens']
                else:assert receipt['status'] in ('UNKNOWN','IN_FLIGHT') and ledger['unknown_reserved_tokens']==receipt['reserved_tokens']
        case['joint_delta']=case['packed']['joint']-case['raw']['joint'];detail.append(case)
    totals={domain:{arm:aggregate([m for m in allmetrics[arm] if domain=='ALL' or m['domain']==domain]) for arm in allmetrics} for domain in ('GAIA','SWE Bench','ALL')}
    reduction=1-usage_totals['packed']['prompt_tokens']/usage_totals['raw']['prompt_tokens'] if usage_totals['raw']['prompt_tokens'] else None
    complete_metering=all('usage' in row[arm] for row in detail for arm in ('raw','packed'))
    eligible=(complete_metering and reduction>=0.2 and all(totals[d]['packed']['location_category_joint']>=totals[d]['raw']['location_category_joint'] for d in ('GAIA','SWE Bench'))
        and sum(r['packed']['status']!='parsed' for r in detail)<=sum(r['raw']['status']!='parsed' for r in detail))
    result=dict(n=12,scores=totals,usage=usage_totals,all_cases_metered_in_both_arms=complete_metering,prompt_token_reduction=reduction,
        paired_joint_cases=dict(improved=sum(r['joint_delta']>0 for r in detail),worsened=sum(r['joint_delta']<0 for r in detail),unchanged=sum(r['joint_delta']==0 for r in detail)),
        advance_to_prospective_comparison=bool(eligible),deployed=False,decision_protocol=protocol['decision'],per_case=detail,
        independent_wire_and_input_checks=True,actual_cost_cny=None,limitation='12 selected development cases, single trial, no statistical/SOTA/graph/RSI claim. Token reduction is not measured currency saving. Do not use remaining130 labels to revise method.')
    save(out/'SCORES_AND_AUDIT.json',result);save(ROOT/'reports/TRAIL_LOSSLESS_PILOT12_SCORES_20261116.json',result)
    print(canonical({k:v for k,v in result.items() if k not in ('scores','per_case','decision_protocol')}))
    print(canonical({d:{arm:{k:v for k,v in val.items() if k!='per_category'} for arm,val in arms.items()} for d,arms in totals.items()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--reference',type=Path,required=True);args=parser.parse_args();score(args.out,args.reference)
