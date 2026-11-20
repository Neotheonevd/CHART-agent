"""Freeze all incremental predictions before scoring the collaborator run."""
from collections import Counter
import argparse
from source_owner import *
from study import PARENT
from common import official_functions,official_categories
from score_reference import aggregate

ARMS=('full','full_owner','local_control','local_control_owner')


def prepare(out):
    rt=build();frozen=load(out/'SOURCE_OWNER_PROTOCOL_FROZEN.json');protocol=frozen['protocol']
    assert rt.digest(protocol)==frozen['sha256'] and sha(LOCAL/'source_owner.py')==protocol['code_sha256']
    assert sha(LOCAL/'test_source_owner.py')==protocol['tests_sha256'] and sha(V28/'v28_rsi/benchmarks.py')==protocol['public_adapter_sha256']
    assert sha(out/'PROTOCOL.json')==protocol['baseline_protocol_sha256']
    assert not (out/'SCORES.json').exists() and not (out/'OWNER_PREDICTIONS_FROZEN.json').exists()
    seal=load(out/'FROZEN.json');assert all(sha(out/name)==pin for name,pin in seal.items())
    assert (out/'FROZEN.json').stat().st_mtime>=protocol['frozen_unix']
    baseline=load(out/'PREDICTIONS.json');rows=load(out/'COHORT.json');predictions=[];changed=Counter();abstain=Counter()
    for row in rows:
        assert sha(DATA/row['path'])==row['input_sha256'];events=load(out/row['file']);trace=load(DATA/row['path'])
        record=dict(case=row['case'],reference_case=row['reference_case'],processed=row['case'] in baseline)
        for arm in ('full','local_control'):
            identity=baseline.get(row['case'],{}).get(arm,{}).get('prediction') or dict(errors=[])
            owner,changes,abstentions=resolve(trace,events,identity)
            restored=deepcopy(owner)
            for change in changes:
                index=change['error_index'];restored['errors'][index]['location']=identity['errors'][index]['location'];restored['errors'][index]['evidence']=identity['errors'][index]['evidence']
                assert change['witness']==owner['errors'][index]['evidence']
            assert restored==identity
            visible={e['span_id']:e['content'] for e in events}
            for error in owner.get('errors',[]):assert error['location'] in visible and error['evidence'] in visible[error['location']]
            record[arm]=identity;record[arm+'_owner']=owner;record[arm+'_changes']=changes;record[arm+'_abstentions']=abstentions
            changed[arm+'_errors']+=len(changes);changed[arm+'_cases']+=bool(changes)
            abstain.update(r['reason'] for r in abstentions)
        predictions.append(record)
    save(out/'OWNER_PREDICTIONS_FROZEN.json',dict(sha256=rt.digest(predictions),predictions=predictions,
        baseline_prediction_sha256=sha(out/'PREDICTIONS.json'),source_owner_protocol_sha256=sha(out/'SOURCE_OWNER_PROTOCOL_FROZEN.json')))
    save(out/'OWNER_ACTIVATION.json',dict(changes=dict(changed),abstentions=dict(abstain),new_model_calls=0,all_source_quotes_verified=True))
    print(rt.canonical(dict(changes=dict(changed),abstentions=dict(abstain),new_model_calls=0)))


def score(out):
    rt=build();frozen=load(out/'OWNER_PREDICTIONS_FROZEN.json');assert rt.digest(frozen['predictions'])==frozen['sha256']
    assert sha(out/'PREDICTIONS.json')==frozen['baseline_prediction_sha256']
    assert sha(out/'SOURCE_OWNER_PROTOCOL_FROZEN.json')==frozen['source_owner_protocol_sha256']
    labeldir=PARENT/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json');pins={r['case']:r for r in load(labeldir/'ACQUISITION_COMPLETE.json')['files']}
    original=(labeldir/(normal['case']+'.json')).read_bytes();fixed=(labeldir/normal['effective_relative_path']).read_bytes();at=normal['deleted_byte_index']
    assert original[at:at+1]==b',' and original[:at]+original[at+1:]==fixed
    calc=official_functions(['calculate_metrics','normalize_category'])['calculate_metrics'];categories=official_categories()
    metrics={a:[] for a in ARMS};detail=[]
    for row in frozen['predictions']:
        case=row['reference_case'];source=labeldir/(case+'.json');assert sha(source)==pins[case]['sha256'] and blob(source.read_bytes())==pins[case]['git_blob_sha']
        truth=load(labeldir/normal['effective_relative_path'] if case==normal['case'] else source);record=dict(case=row['case'],syntax_normalized=case==normal['case'])
        for arm in ARMS:
            m=calc(truth,row[arm],categories);metrics[arm].append(m);record[arm]=dict(joint=m['joint_accuracy'],location=m['location_accuracy'])
        for arm in ('full','local_control'):record[arm+'_changed_errors']=len(row[arm+'_changes'])
        detail.append(record)
    totals={a:aggregate(m) for a,m in metrics.items()};baseline=load(out/'SCORES.json')
    for arm in ('full','local_control'):
        for key in ('location_category_joint','location_accuracy','weighted_category_f1'):assert abs(totals[arm][key]-baseline['scores'][arm][key])<1e-12
        assert totals[arm]['weighted_category_f1']==totals[arm+'_owner']['weighted_category_f1']
    paired={}
    for arm in ('full','local_control'):
        delta=[r[arm+'_owner']['joint']-r[arm]['joint'] for r in detail]
        paired[arm]=dict(improved=sum(d>1e-12 for d in delta),worsened=sum(d<-1e-12 for d in delta),unchanged=sum(abs(d)<=1e-12 for d in delta),mean_delta=sum(delta)/117)
    result=dict(n=117,scores=totals,paired=paired,activation=load(out/'OWNER_ACTIVATION.json'),new_model_calls=0,per_case=detail,
        deployed=False,primary='full_owner minus full on exact same frozen model outputs and all117 denominator',
        limits='Own-output quotation supports provenance, not category entailment or terminal causality. Postprocessing does not alter upstream policy updates. All117 previouslydevelopment-exposed, no newholdout orSOTA claim.',
        candidate_protocol_sha256=sha(out/'SOURCE_OWNER_PROTOCOL_FROZEN.json'),candidate_predictions_sha256=sha(out/'OWNER_PREDICTIONS_FROZEN.json'))
    save(out/'OWNER_SCORES.json',result);save(ROOT/'reports/TRAIL_COLLABORATOR117_OWNER_SCORES_20261117.json',result)
    print(rt.canonical({k:v for k,v in result.items() if k not in ('scores','per_case')}));print(rt.canonical({a:{k:v for k,v in s.items() if k!='per_category'} for a,s in totals.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','score']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:score(args.out)
