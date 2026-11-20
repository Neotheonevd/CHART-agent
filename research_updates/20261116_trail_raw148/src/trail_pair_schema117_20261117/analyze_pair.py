"""Score sealed schema repair, then measure actual endpoint and edit activation."""
import math
from collections import Counter
from audit_pair import *
from common import official_functions,official_categories
from score_reference import aggregate
from study import PARENT

ARMS=('draft','local_floor','full','local_control','frozen_full')


def paired(rows,left='full',right='frozen_full'):
    delta=[r[left]['joint']-r[right]['joint'] for r in rows]
    won=[r['case'] for r,d in zip(rows,delta) if d>1e-12];lost=[r['case'] for r,d in zip(rows,delta) if d<-1e-12]
    n=len(won)+len(lost);p=min(1.,2*sum(math.comb(n,k) for k in range(min(len(won),len(lost))+1))/2**n) if n else 1.
    return dict(n=len(rows),improved=len(won),worsened=len(lost),unchanged=len(rows)-n,
        mean_delta=sum(delta)/len(rows),descriptive_unadjusted_sign_p=p,improved_cases=won,worsened_cases=lost)


def score(out):
    checked=audit(out);rt=build_fixed();rows=load(out/'COHORT.json');predictions=load(out/'PREDICTIONS.json');base=load(BASELINE/'PREDICTIONS.json')
    labeldir=PARENT/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json')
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
            value=base[case]['full'] if arm=='frozen_full' else predictions.get(case,{}).get(arm,{})
            prediction=value.get('prediction') or dict(errors=[]);m=calculate(truth,prediction,categories);official[arm].append(m)
            n=rt.native_metrics(truth,prediction);native[arm].append(n)
            assert m['joint_accuracy']==n['location_category_joint'] and m['location_accuracy']==n['location_accuracy']
            detail[arm]=dict(joint=m['joint_accuracy'],location=m['location_accuracy'],predicted_errors=len(prediction.get('errors',[])),
                error=value.get('error'),logical_calls=value.get('logical_calls'),logical_tokens=value.get('tokens'))
        details.append(detail)
    totals={a:aggregate(official[a]) for a in ARMS}
    for a in ARMS:
        n=rt.summarize_native(native[a]);assert abs(n['weighted_category_f1']-totals[a]['weighted_category_f1'])<1e-12
        totals[a]['pair_precision_supplementary']=n['pair_precision']
    result=dict(n=117,scores=totals,paired_fixed_minus_frozen=paired(details),paired_full_minus_local=paired(details,'full','local_control'),
        original_gold_valid116={a:aggregate([m for m,row in zip(official[a],rows) if row['reference_case']!=normal['case']]) for a in ARMS},
        all117_denominator=True,upstream_metric_functions_agree=True,attribution_labels_used_in_inference=False,
        actual_new_usage=checked['usage'],charged_prefix_calls=936,charged_prefix_tokens=checked['charged_prefix_tokens'],
        equivalent_calls=checked['equivalent_calls'],equivalent_known_plus_reserved_tokens=checked['equivalent_known_plus_reserved_tokens'],
        per_case=details,protocol_sha256=sha(out/'PROTOCOL.json'),prediction_sha256=sha(out/'PREDICTIONS.json'),
        parent_prediction_sha256=sha(BASELINE/'PREDICTIONS.json'),audit_sha256=sha(out/'OFFLINE_AUDIT.json'),
        analysis_code_sha256=sha(__file__),limits='Conditional response-coupled development comparison. Same frozen shared/expert/control outputs; only full comparison/final requests fresh. Not independent fresh baseline, unseen test, historical exact reproduction or SOTA evidence. Same alias not proof identical server weights. All failures stay in117 denominator. CNYunknown.')
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_PAIR_SCHEMA117_SCORES_20261117.json',result)
    print(rt.canonical({k:v for k,v in result.items() if k in ('n','paired_fixed_minus_frozen','actual_new_usage','equivalent_calls','equivalent_known_plus_reserved_tokens')}))
    print(rt.canonical({a:{k:v for k,v in s.items() if k!='per_category'} for a,s in totals.items()}))
    return result


def activation(out):
    rows=load(out/'COHORT.json');details=[];totals=Counter();fields=Counter()
    for row in rows:
        folder=out/'cases'/row['case']/'full';path=folder/'PROCESS.json'
        if not path.exists():continue
        process=load(path);rawfile=folder/'call_01/RESULT.json';raw=load(rawfile) if rawfile.exists() else {}
        compared=raw.get('comparisons',[]);compared=compared if isinstance(compared,list) else []
        c=Counter(cases=1,relations=len(process['relations']),raw_comparisons=len(compared),
            raw_missing_relation_id=sum('relation_id' not in r for r in compared if isinstance(r,dict)),
            raw_nonnull_relation_id=sum(bool(r.get('relation_id')) for r in compared if isinstance(r,dict)),
            accepted_comparisons=len(process['comparisons']),accepted_relation_comparisons=sum(bool(r.get('relation_id')) for r in process['comparisons']),
            reads=len(process['reads']),novel_reads=sum(bool(r['novel']) for r in process['reads']),
            paired_endpoint_reads=sum('paired_with' in r for r in process['reads']),accepted_edits=len(process['edits']))
        for r in compared:
            if isinstance(r,dict):fields.update(r.keys())
        for e in process['edits']:c['accepted_'+e['op']]+=1
        c['cases_with_paired_reads']=int(c['paired_endpoint_reads']>0);totals.update(c)
        details.append(dict(case=row['case'],counts=dict(c),error=process['error']))
    result=dict(counts=dict(totals),comparison_field_frequencies=dict(fields),per_case=details,new_model_calls=0,
        scope='Recorded model output and executed Reader records. Activation is separate from source validity, semantic discrimination and accuracy.')
    save(out/'PAIR_ACTIVATION.json',result);print(build_fixed().canonical({k:v for k,v in result.items() if k!='per_case'}));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['score','activation']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    (score if args.phase=='score' else activation)(args.out)
