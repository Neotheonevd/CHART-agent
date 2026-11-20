"""Official post-seal scoring of bound-source vs schema-fixed and original."""
import math
from audit_bound import *
from common import official_functions,official_categories
from score_reference import aggregate
from study import PARENT as LABEL_PARENT

ARMS=('draft','local_floor','full','local_control','schema_fixed_full','original_full')


def paired(rows,right):
    delta=[r['full']['joint']-r[right]['joint'] for r in rows]
    won=[r['case'] for r,d in zip(rows,delta) if d>1e-12];lost=[r['case'] for r,d in zip(rows,delta) if d<-1e-12];n=len(won)+len(lost)
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(len(won),len(lost))+1))/2**n) if n else 1.
    return dict(n=len(rows),improved=len(won),worsened=len(lost),unchanged=len(rows)-n,mean_delta=sum(delta)/len(rows),
        descriptive_unadjusted_sign_p=p,improved_cases=won,worsened_cases=lost)


def score(out):
    checked=audit(out);rt=build_bound();rows=load(out/'COHORT.json');predictions=load(out/'PREDICTIONS.json')
    prior=load(PARENT/'PREDICTIONS.json');original_base=load(BASELINE/'PREDICTIONS.json')
    labeldir=LABEL_PARENT/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json')
    original=(labeldir/(normal['case']+'.json')).read_bytes();effective=(labeldir/normal['effective_relative_path']).read_bytes();at=normal['deleted_byte_index']
    assert original[at:at+1]==b',' and original[:at]+original[at+1:]==effective
    pins={r['case']:r for r in load(labeldir/'ACQUISITION_COMPLETE.json')['files']}
    calculate=official_functions(['normalize_category','calculate_metrics'])['calculate_metrics'];categories=official_categories()
    native={a:[] for a in ARMS};official={a:[] for a in ARMS};details=[]
    for row in rows:
        case=row['case'];label_case=row['reference_case'];source=labeldir/(label_case+'.json');pin=pins[label_case]
        assert sha(source)==pin['sha256'] and blob(source.read_bytes())==pin['git_blob_sha']
        truth=load(labeldir/normal['effective_relative_path'] if label_case==normal['case'] else source)
        detail=dict(case=case,processed=case in predictions,syntax_normalized=label_case==normal['case'])
        for arm in ARMS:
            value=prior[case]['full'] if arm=='schema_fixed_full' else original_base[case]['full'] if arm=='original_full' else predictions.get(case,{}).get(arm,{})
            prediction=value.get('prediction') or dict(errors=[]);m=calculate(truth,prediction,categories);official[arm].append(m)
            n=rt.native_metrics(truth,prediction);native[arm].append(n)
            assert m['joint_accuracy']==n['location_category_joint'] and m['location_accuracy']==n['location_accuracy']
            detail[arm]=dict(joint=m['joint_accuracy'],location=m['location_accuracy'],predicted_errors=len(prediction.get('errors',[])),
                error=value.get('error'),logical_calls=value.get('logical_calls'),logical_tokens=value.get('tokens'))
        details.append(detail)
    totals={a:aggregate(official[a]) for a in ARMS}
    for arm in ARMS:
        n=rt.summarize_native(native[arm]);assert abs(n['weighted_category_f1']-totals[arm]['weighted_category_f1'])<1e-12
        totals[arm]['pair_precision_supplementary']=n['pair_precision']
    result=dict(n=117,scores=totals,paired_bound_minus_schema=paired(details,'schema_fixed_full'),paired_bound_minus_original=paired(details,'original_full'),
        original_gold_valid116={a:aggregate([m for m,row in zip(official[a],rows) if row['reference_case']!=normal['case']]) for a in ARMS},
        all117_denominator=True,upstream_metric_functions_agree=True,attribution_labels_used_in_inference=False,
        actual_new_usage=checked['usage'],charged_prefix_calls=1053,charged_prefix_tokens=checked['charged_prefix_tokens'],
        equivalent_calls=checked['equivalent_calls'],equivalent_known_plus_reserved_tokens=checked['equivalent_known_plus_reserved_tokens'],
        binding_counts=checked['binding_counts'],per_case=details,protocol_sha256=sha(out/'PROTOCOL.json'),prediction_sha256=sha(out/'PREDICTIONS.json'),
        parent_prediction_sha256=sha(PARENT/'PREDICTIONS.json'),audit_sha256=sha(out/'OFFLINE_AUDIT.json'),analysis_code_sha256=sha(__file__),
        limits='Same-response coupled development comparison.1053unchanged responses reused; only117fullfinal requests are new. Originalblock8fullpolicy can diverge. Not independentfreshbaseline, unseen, historicalexactreplication orSOTA. Samealias not proofsameweights. Allfailures retained; CNYunknown.')
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_BOUND_SOURCE117_SCORES_20261117.json',result)
    print(rt.canonical({k:v for k,v in result.items() if k in ('n','paired_bound_minus_schema','paired_bound_minus_original','actual_new_usage','binding_counts','equivalent_calls','equivalent_known_plus_reserved_tokens')}))
    print(rt.canonical({a:{k:v for k,v in s.items() if k!='per_category'} for a,s in totals.items()}))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();score(args.out)
