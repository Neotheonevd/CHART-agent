"""Offline audit and scoring of the frozen 2x2 study, never an API caller.

The controls phase seals raw-owner outputs without loading labels. The score
phase requires a completed inference seal, reconstructs both representations
and every wire receipt, then applies the pinned official scorer to all128.
"""
from collections import Counter
from copy import deepcopy
import argparse
import math
import numpy as np
from study import *
from score_reference import aggregate

ARMS=('raw_identity','raw_owner','packed_identity','packed_owner')
CONTRASTS={'representation':('raw_identity','packed_identity'),
    'ownership_raw':('raw_identity','raw_owner'),
    'ownership_packed':('packed_identity','packed_owner'),
    'combined':('raw_identity','packed_owner')}


def transform(trace,prediction):
    if prediction is None:return None,[],None
    try:
        result,changes=owner_function()(trace,prediction)
        return result,changes,None
    except Exception as exc:return deepcopy(prediction),[],type(exc).__name__


def controls(out):
    target=out/'RAW_OWNER_FROZEN.json';assert not target.exists()
    protocol=load(out/'PROTOCOL.json');assert sha(OWNER_SOURCE)==protocol['owner_rule_sha256']
    assert sha(REFERENCE/'PREDICTIONS_FROZEN.json')==protocol['reference_predictions_sha256']
    reference={r['case']:r for r in load(REFERENCE/'PREDICTIONS_FROZEN.json')['predictions']}
    results=[]
    for row in load(out/'COHORT.json'):
        pred=reference.get(row['case'],{}).get('prediction')
        assert sha(DATA/row['path'])==row['input_sha256']
        owner,changes,error=transform(load(DATA/row['path']),pred)
        results.append(dict(case=row['case'],prediction=owner,changes=changes,error_type=error))
    save(target,dict(sha256=digest(results),predictions=results,inference_labels_read=False,new_model_calls=0))
    print(canonical(dict(raw_owner_controls_sealed=len(results),new_model_calls=0)))


def validate_ledger(folder,record,request,reservation):
    if record is None:
        if (folder/'api.json').exists():assert load(folder/'api.json')['calls']==0
        return dict(status='unattempted',physical_calls=0,known_tokens=0,unknown_reserved_tokens=0,rejected_unmetered_reserved_tokens=0)
    assert load(folder/'CASE_SUMMARY.json')==record
    ledger=load(folder/'api.json');assert ledger['calls']==1 and len(ledger['receipts'])==1
    receipt=ledger['receipts'][0]
    body,reserve=OfficialProvider(HTTPConfig(response_mode='plain_text',max_output_tokens=8000)).prepare(request)
    assert reserve==reservation==receipt['reserved_tokens'] and digest(body)==receipt['request_hash']
    assert receipt['requested_model']=='deepseek-flash' and not receipt['dry_run'] and not receipt['automatic_retry']
    for key in ('known_tokens','unknown_reserved_tokens','rejected_unmetered_reserved_tokens'):
        assert ledger['used_tokens' if key=='known_tokens' else key]==record[key]
    result=dict(status=record['status'],physical_calls=ledger['calls'],known_tokens=ledger['used_tokens'],
        unknown_reserved_tokens=ledger['unknown_reserved_tokens'],rejected_unmetered_reserved_tokens=ledger['rejected_unmetered_reserved_tokens'],
        receipt_status=receipt['status'],started_unix=receipt['started_unix'],finished_unix=receipt.get('finished_unix'))
    if receipt['status']=='COMPLETE':
        wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256'];response=load(wire)
        assert response['usage']['total_tokens']==ledger['used_tokens']
        assert response['usage']['prompt_tokens']+response['usage']['completion_tokens']==ledger['used_tokens']
        assert not receipt['usage_detail_issues']
        for key,value in receipt['usage'].items():assert response['usage'][key]==value
        assert response['id']==receipt['response_id'] and response['model']==receipt['response_model']
        assert receipt['finish_reason']==response['choices'][0]['finish_reason']
        assert not ledger['unknown_reserved_tokens'] and not ledger['rejected_unmetered_reserved_tokens']
        text=response['choices'][0]['message']['content'];raw=folder/'RAW_MODEL_OUTPUT.txt'
        if raw.exists():assert raw.read_text(encoding='utf-8')==text.strip()
        if record['status']=='parsed':assert parse_prediction(text)==record['prediction']==load(folder/'PREDICTION.json')
        elif not record.get('recovered_accounting_only'):
            assert record['status']=='complete_invalid' and record['prediction'] is None
            try:parse_prediction(text)
            except (ValueError,TypeError):pass
            else:raise AssertionError('Parseable completed result classified invalid')
        result.update(response_id=response['id'],response_model=response['model'],usage=response['usage'],finish_reason=receipt['finish_reason'])
    elif receipt['status']=='REJECTED_INPUT_LIMIT':
        assert record['status']=='input_limit_rejected' and receipt['usage'] is None
        file=folder/receipt['rejection_file'];assert sha(file)==receipt['rejection_sha256']
        message=load(file).get('error',{}).get('message','').lower()
        assert receipt['http_status']==413 or (receipt['http_status']==400 and 'context' in message and any(w in message for w in ('exceed','maximum','too long','length')))
        assert ledger['rejected_unmetered_reserved_tokens']==reserve and not ledger['used_tokens'] and not ledger['unknown_reserved_tokens']
    else:
        assert receipt['status'] in ('UNKNOWN','IN_FLIGHT') and record['status']=='stopped'
        assert ledger['unknown_reserved_tokens']==reserve
    return result


def audit(out):
    protocol=load(out/'PROTOCOL.json');assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    rows=load(out/'COHORT.json');assert len(rows)==128 and sha(out/'COHORT.json')==protocol['cohort_sha256']
    assert sha(out/'EXCLUDED_DEVELOPMENT.json')==protocol['exclusions_sha256']
    for path,pin in protocol['code'].items():
        path=Path(path);assert sha(path)==pin==sha(out/'code_snapshot'/path.parent.name/path.name)
    assert sha(REFERENCE/'PREDICTIONS_FROZEN.json')==protocol['reference_predictions_sha256']
    stores={name:load(folder/'PREDICTIONS_FROZEN.json') for name,folder in (('raw',REFERENCE),('packed',out))}
    for value in stores.values():assert digest(value['predictions'])==value['sha256']
    records={name:{r['case']:r for r in value['predictions']} for name,value in stores.items()}
    raw_owner=load(out/'RAW_OWNER_FROZEN.json');assert digest(raw_owner['predictions'])==raw_owner['sha256']
    raw_owners={r['case']:r for r in raw_owner['predictions']};assert len(raw_owners)==128
    prompt=prompt_function();allpredictions={};details=[];response_ids=[];events=[]
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        trace=load(source);factored=pack(trace);assert unpack(factored)==trace
        options={'factored':compact(factored),'compact':compact(trace)}
        assert row['representation']==min(options,key=lambda key:len(options[key].encode('utf-8')))
        raw_request=load(REFERENCE/row['case']/'REQUEST.json');packed_request=load(out/row['case']/'REQUEST.json')
        assert sha(REFERENCE/row['case']/'REQUEST.json')==row['request_sha256']
        assert sha(out/row['case']/'REQUEST.json')==row['new_request_sha256']
        assert raw_request==dict(messages=[dict(role='user',content=prompt(source.read_bytes().decode('utf-8').replace('\r\n','\n')))])
        assert packed_request==dict(messages=[dict(role='user',content=prompt(options[row['representation']]))])
        detail=dict(case=row['case'],domain=row['domain'],representation=row['representation']);predictions={}
        for name,folder,request,reserve in (('raw',REFERENCE,raw_request,row['reservation_tokens']),('packed',out,packed_request,row['new_reservation'])):
            record=records[name].get(row['case']);prediction=(record or {}).get('prediction')
            receipt=validate_ledger(folder/row['case'],record,request,reserve);detail[name]=receipt
            if receipt.get('response_id'):response_ids.append(receipt['response_id'])
            if name=='packed' and receipt.get('started_unix'):
                events.append((receipt['started_unix'],1));events.append((receipt.get('finished_unix') or float('inf'),-1))
            owner,changes,error=transform(trace,prediction)
            if name=='raw':assert raw_owners[row['case']]==dict(case=row['case'],prediction=owner,changes=changes,error_type=error)
            elif record and record['status']=='parsed':
                assert owner==record['owner_prediction'] and changes==record['owner_changes']
                assert error==record.get('owner_error_type')
            # All non-location values, original ordering and error multiplicity
            # must remain identical, including descriptions and category text.
            restored=deepcopy(owner)
            if prediction is not None:
                assert len(restored.get('errors',[]))==len(prediction.get('errors',[]))
                for change in changes:restored['errors'][change['error_index']]['location']=change['from_span']
                assert restored==prediction
            detail[name].update(owner_changed_errors=len(changes),owner_transform_error=error)
            predictions[name+'_identity']=prediction;predictions[name+'_owner']=owner
        source_ids={s['span_id'] for s in owner_function().__globals__['spans'](trace)}
        detail['source_validity']={}
        for arm,prediction in predictions.items():
            locations=[e.get('location') for e in (prediction or {}).get('errors',[])]
            detail['source_validity'][arm]=dict(predicted_locations=len(locations),
                found_in_source=sum(isinstance(v,str) and v in source_ids for v in locations),
                absent_or_malformed=sum(not isinstance(v,str) or v not in source_ids for v in locations))
        allpredictions[row['case']]=predictions;details.append(detail)
    assert len(response_ids)==len(set(response_ids))
    concurrent=maximum=0
    for _,delta in sorted(events):concurrent+=delta;maximum=max(maximum,concurrent)
    assert maximum<=2
    summary=load(out/'SUMMARY.json');statuses=Counter(r['packed']['status'] for r in details)
    for state in ('parsed','complete_invalid','input_limit_rejected','stopped','unattempted'):assert summary[state]==statuses[state]
    metering={name:{key:sum(r[name][key] for r in details) for key in ('physical_calls','known_tokens','unknown_reserved_tokens','rejected_unmetered_reserved_tokens')} for name in ('raw','packed')}
    for key,value in metering['packed'].items():assert summary[key]==value
    # No new group may start after a stopped result. An already-dispatched
    # sibling in that same deterministic pair is allowed to finish.
    if (out/'MERGE_PROVENANCE.json').exists():
        provenance=load(out/'MERGE_PROVENANCE.json');parent=Path(provenance['parent']);shard=Path(provenance['shard'])
        amendment=load(shard/'AMENDMENT_FROZEN.json');assert digest(amendment['amendment'])==amendment['sha256']
        assert protocol['transport_recovery_amendment']==amendment['amendment']
        assert sha(parent/'PREDICTIONS_FROZEN.json')==provenance['first_seal_sha256']==amendment['amendment']['parent_seal_sha256']
        assert sha(shard/'PREDICTIONS_FROZEN.json')==provenance['second_seal_sha256']
        assert sha(shard/'AMENDMENT_FROZEN.json')==provenance['amendment_sha256']
        assert sha(out/'RAW_OWNER_FROZEN.json')==amendment['amendment']['raw_owner_seal_sha256']
        assert sha(out/'code_snapshot/recover_unattempted.py')==amendment['amendment']['code_sha256']
        assert provenance['health_probe']==load(shard/'HEALTH_PROBE.json') and provenance['health_probe']['http_status']==200
        second_cases={r['case'] for r in load(shard/'COHORT.json')};assert len(second_cases)==48
        assert amendment['amendment']['unknown_case_excluded'] not in second_cases
        for row in rows:
            source=(shard if row['case'] in second_cases else parent)/row['case']
            if row['case'] in second_cases:assert not (parent/row['case']/'api.json').exists()
            for name in ('REQUEST.json','CASE_SUMMARY.json','api.json','WIRE_RESPONSE_1.json','REJECTED_RESPONSE_1.json'):
                if (source/name).exists():assert sha(source/name)==sha(out/row['case']/name)
        segments=([r for r in details if r['case'] not in second_cases],[r for r in details if r['case'] in second_cases])
    else:segments=(details,)
    for segment in segments:
        stopped=[i for i,r in enumerate(segment) if r['packed']['status']=='stopped']
        if stopped:assert all(r['packed']['physical_calls']==0 for r in segment[(min(stopped)//2+1)*2:])
    evidence=dict(passed=True,n=128,maximum_observed_inflight=maximum,statuses=dict(statuses),usage=metering,
        all_source_values_roundtrip=True,requests_exact=True,wire_and_accounting_verified=True,
        only_owner_locations_changed=True,no_new_calls_for_owner=True,unique_response_ids=len(response_ids),
        actual_cost_cny=None,method='Separate offline reconstruction; not an independent human/agent review.',per_case=details,
        prediction_seal_sha256=sha(out/'PREDICTIONS_FROZEN.json'),raw_owner_seal_sha256=sha(out/'RAW_OWNER_FROZEN.json'))
    save(out/'OFFLINE_AUDIT.json',evidence)
    return rows,allpredictions,evidence


def paired(before,after):
    delta=np.array(after)-np.array(before);nonzero=delta[np.abs(delta)>1e-12];wins=int(np.sum(nonzero>0));losses=len(nonzero)-wins
    sign_p=min(1.,2*sum(math.comb(len(nonzero),k) for k in range(min(wins,losses)+1))/2**len(nonzero)) if len(nonzero) else 1.
    # Descriptive paired percentile bootstrap. Public, already familiar data;
    # single stochastic run and multiple contrasts, no confirmatory claim.
    rng=np.random.default_rng(20261116)
    draws=np.mean(delta[rng.integers(0,len(delta),size=(10000,len(delta)))],axis=1)
    return dict(n=len(delta),mean_delta=float(delta.mean()),improved=wins,worsened=int(losses),unchanged=int(len(delta)-len(nonzero)),
        descriptive_paired_bootstrap95=[float(v) for v in np.quantile(draws,[.025,.975])],
        unadjusted_exact_two_sided_sign_p=sign_p)


def score(out):
    rows,predictions,audit_result=audit(out)
    labeldir=REFERENCE/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json')
    original=(labeldir/(normal['case']+'.json')).read_bytes();effective=(labeldir/normal['effective_relative_path']).read_bytes();at=normal['deleted_byte_index']
    assert original[at:at+1]==b',' and original[:at]+original[at+1:]==effective
    assert hashlib.sha256(effective).hexdigest()==normal['effective_sha256']
    acquisition=load(labeldir/'ACQUISITION_COMPLETE.json');labelpins={r['case']:r for r in acquisition['files']}
    calculate=official_functions(['calculate_metrics','normalize_category'])['calculate_metrics'];categories=official_categories()
    metrics={arm:[] for arm in ARMS};details=[]
    audit_cases={r['case']:r for r in audit_result['per_case']}
    for row in rows:
        original_path=labeldir/(row['case']+'.json');pin=labelpins[row['case']]
        assert sha(original_path)==pin['sha256'] and blob(original_path.read_bytes())==pin['git_blob_sha']
        truth=load(labeldir/normal['effective_relative_path'] if row['case']==normal['case'] else original_path)
        detail=dict(case=row['case'],domain=row['domain'],gold_syntax_normalized=row['case']==normal['case'])
        for arm in ARMS:
            pred=predictions[row['case']][arm];error=None
            try:m=calculate(truth,pred or dict(errors=[]),categories)
            except Exception as exc:error=type(exc).__name__;m=calculate(truth,dict(errors=[]),categories)
            m.update(case=row['case'],domain=row['domain']);metrics[arm].append(m)
            detail[arm]=dict(joint=m['joint_accuracy'],location=m['location_accuracy'],scoring_error=error,
                predicted_errors=len((pred or {}).get('errors',[])))
        details.append(detail)
    totals={};comparisons={};common_valid={};original_gold_scores={}
    for domain in ('GAIA','SWE Bench','ALL'):
        subset=[r for r in details if domain=='ALL' or r['domain']==domain];ids={r['case'] for r in subset}
        totals[domain]={arm:aggregate([r for r in metrics[arm] if r['case'] in ids]) for arm in ARMS}
        comparisons[domain]={name:paired([r[a]['joint'] for r in subset],[r[b]['joint'] for r in subset]) for name,(a,b) in CONTRASTS.items()}
        valid={case for case in ids if all(audit_cases[case][name]['status']=='parsed' for name in ('raw','packed')) and all(not next(r for r in subset if r['case']==case)[arm]['scoring_error'] for arm in ARMS)}
        common_valid[domain]={arm:aggregate([r for r in metrics[arm] if r['case'] in valid]) if valid else None for arm in ARMS}
        original_gold_scores[domain]={arm:aggregate([r for r in metrics[arm] if r['case'] in ids and r['case']!=normal['case']]) for arm in ARMS}
        for name in ('raw','packed'):
            assert abs(totals[domain][name+'_identity']['weighted_category_f1']-totals[domain][name+'_owner']['weighted_category_f1'])<1e-12
    metered=[r for r in audit_result['per_case'] if all('usage' in r[name] for name in ('raw','packed'))]
    usage={name:{field:sum(r[name]['usage'][field] for r in metered) for field in ('prompt_tokens','completion_tokens','total_tokens')} for name in ('raw','packed')}
    reduction=1-usage['packed']['prompt_tokens']/usage['raw']['prompt_tokens'] if usage['raw']['prompt_tokens'] else None
    result=dict(n=128,scores=totals,paired_joint=comparisons,common_parsed_sensitivity=common_valid,
        original_valid_gold_only=original_gold_scores,syntax_normalization_case=normal['case'],
        matched_metered_n=len(metered),matched_metered_usage=usage,matched_prompt_token_reduction=reduction,
        all_scheduled_usage=audit_result['usage'],owner_changed_errors={name:sum(r[name]['owner_changed_errors'] for r in audit_result['per_case']) for name in ('raw','packed')},
        owner_changed_cases={name:sum(r[name]['owner_changed_errors']>0 for r in audit_result['per_case']) for name in ('raw','packed')},
        owner_transform_failures={name:sum(r[name]['owner_transform_error'] is not None for r in audit_result['per_case']) for name in ('raw','packed')},
        source_validity={arm:{key:sum(r['source_validity'][arm][key] for r in audit_result['per_case']) for key in ('predicted_locations','found_in_source','absent_or_malformed')} for arm in ARMS},
        new_calls=audit_result['usage']['packed']['physical_calls'],additional_owner_calls=0,actual_cost_cny=None,
        deployed=False,per_case=details,
        limits='All128 primary includes failures/missing. Commonparsed sensitivity changes denominator and is not primary. Originalraw andnewpacked runs occurredatdifferenttimes; exactrepeatsnotavailable. Publicfamiliarbenchmark, singletrial, fourrelatedcontrasts, unadjustedsignp/descriptiveCIonly. Sourceowner isstructuralnotcausal. Not SOTA orfullCERI.',
        offline_audit_sha256=sha(out/'OFFLINE_AUDIT.json'),analysis_code_sha256=sha(Path(__file__)))
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_PROSPECTIVE128_SCORES_20261116.json',result)
    print(canonical({k:v for k,v in result.items() if k not in ('scores','per_case','common_parsed_sensitivity','original_valid_gold_only','paired_joint')}))
    print(canonical({d:{a:{k:v for k,v in m.items() if k!='per_category'} for a,m in arms.items()} for d,arms in totals.items()}))
    print(canonical(dict(paired_joint=comparisons)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['controls','score']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='controls':controls(args.out)
    else:score(args.out)
