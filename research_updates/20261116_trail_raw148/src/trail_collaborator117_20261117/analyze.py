"""No network: verify raw requests, accounting and original native scoring."""
from collections import Counter
from copy import deepcopy
import argparse
import math
from study import *
from common import official_functions,official_categories
from score_reference import aggregate

ARMS=('draft','local_floor','full','local_control')


def audit(out):
    rt=build();protocol=load(out/'PROTOCOL.json');seal=load(out/'FROZEN.json')
    assert rt.digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for name,pin in seal.items():assert sha(out/name)==pin
    rows=load(out/'COHORT.json');assert len(rows)==117 and sha(out/'COHORT.json')==protocol['cohort_sha256']
    for rel,pin in protocol['source_pins'].items():
        assert sha(UPSTREAM/rel)==pin['sha256']==sha(out/'code_snapshot/upstream'/rel)
    for name,pin in protocol['local_pins'].items():assert sha(LOCAL/name)==pin==sha(out/'code_snapshot/local'/name)
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        public,metadata=rt.trail_public(source);events=rt.native_events(public,metadata)
        structure=rt.trace_structure(load(source),{e['span_id'] for e in events})
        for event in events:event['structure']=structure[event['span_id']]
        assert sha(out/row['file'])==row['sha256'] and load(out/row['file'])==events
    statuses=Counter();models=Counter();finish=Counter();ids=[];events=[];call_details=[];logical={}
    for request_file in sorted((out/'cases').rglob('REQUEST.json')):
        folder=request_file.parent;request=load(request_file);rt.reject_gold(json.loads(request['messages'][1]['content']))
        body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(request)
        cache=folder/'CACHE.json';journal=folder/'api.json';logical_tokens=unknown=0
        if cache.exists():
            value=load(cache);assert value['request_hash']==rt.digest(body)
            origin=(out/value['reused_from']).resolve();assert origin.is_relative_to(out.resolve())
            origin_receipt=load(origin/'api.json')['receipts'][0]
            assert origin_receipt['status']=='COMPLETE' and origin_receipt['request_hash']==rt.digest(body)
            assert value['logical_tokens']==origin_receipt['usage']['total_tokens'];logical_tokens=value['logical_tokens']
            if not value.get('known_invalid_complete_output'):assert load(folder/'RESULT.json')==load(origin/'RESULT.json')
            if journal.exists():assert load(journal)['calls']==0
            statuses['CACHE']+=1
        elif journal.exists() and load(journal)['calls']:
            ledger=load(journal);assert ledger['calls']==1 and len(ledger['receipts'])==1
            receipt=ledger['receipts'][0];assert receipt['request_hash']==rt.digest(body) and receipt['reserved_tokens']==reserve
            assert not receipt['automatic_retry'];statuses[receipt['status']]+=1
            logical_tokens=ledger['used_tokens'];unknown=ledger['unknown_reserved_tokens']
            events.extend([(receipt['started_unix'],1),(receipt.get('finished_unix') or float('inf'),-1)])
            detail=dict(path=folder.relative_to(out).as_posix(),status=receipt['status'],request_hash=receipt['request_hash'])
            if receipt['status']=='COMPLETE':
                wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256'];response=load(wire)
                assert response['usage']['total_tokens']==logical_tokens and response['usage']['prompt_tokens']+response['usage']['completion_tokens']==logical_tokens
                assert not receipt['usage_detail_issues'];assert response['id']==receipt['response_id'] and response['model']==receipt['response_model']
                ids.append(response['id']);models[response['model']]+=1;finish[response['choices'][0]['finish_reason']]+=1
                if (folder/'RESULT.json').exists():
                    value=json.loads(response['choices'][0]['message']['content']);assert value==load(folder/'RESULT.json') and rt.digest(value)==receipt['parsed_response_hash']
                else:assert receipt.get('output_valid') is False
                detail.update(known_tokens=logical_tokens,response_hash_verified=True)
            elif receipt['status'] in ('UNKNOWN','IN_FLIGHT'):assert unknown==reserve
            elif receipt['status']=='REJECTED_INPUT_LIMIT':
                assert ledger['rejected_unmetered_reserved_tokens']==reserve and sha(folder/receipt['rejection_file'])==receipt['rejection_sha256']
            else:raise AssertionError('Unexpected receipt state')
            call_details.append(detail)
        else:
            # A model may prepare a logical call after a global stop but it
            # must never masquerade as a physical request or successful result.
            assert not (folder/'RESULT.json').exists();statuses['BLOCKED_BEFORE_SEND']+=1
        model_folder=folder.parent.relative_to(out).as_posix();totals=logical.setdefault(model_folder,dict(calls=0,tokens=0,reserved=0))
        totals['calls']+=1;totals['tokens']+=logical_tokens;totals['reserved']+=unknown
    assert len(ids)==len(set(ids))
    inflight=maximum=0
    for _,delta in sorted(events):inflight+=delta;maximum=max(maximum,inflight)
    assert maximum<=8
    for folder,cost in logical.items():assert load(out/folder/'MODEL_COST.json')==cost
    predictions=load(out/'PREDICTIONS.json');locs=0
    for row in rows:
        case=row['case'];result=predictions.get(case)
        if result is None:continue
        assert result==load(out/'cases'/case/'PREDICTION.json')
        events=load(out/row['file']);lookup={r['span_id']:r['content'] for r in events}
        for arm in ARMS:
            prediction=result[arm]['prediction']
            for error in prediction.get('errors',[]):
                assert error['location'] in lookup and error['evidence'] in lookup[error['location']] and error['category'] in rt.CATEGORIES
                locs+=1
        shared=[logical.get(f'cases/{case}/{leaf}',dict(calls=0,tokens=0,reserved=0)) for leaf in ('shared_draft','shared_local')]
        for arm in rt.ARMS:
            if 'logical_calls' not in result[arm]:continue
            cost=logical.get(f'cases/{case}/{arm}',dict(calls=0,tokens=0,reserved=0))
            assert result[arm]['logical_calls']==cost['calls']+sum(v['calls'] for v in shared)<=7
            assert result[arm]['tokens']==cost['tokens']+sum(v['tokens'] for v in shared)
            assert result[arm]['reserved']==cost['reserved']+sum(v['reserved'] for v in shared)
            assert result[arm]['reader_slots']<=32
    measured=usage(out);summary=load(out/'SUMMARY.json')
    for key,value in measured.items():assert summary[key]==value
    result=dict(passed=True,scheduled=117,processed=len(predictions),statuses=dict(statuses),models=dict(models),finish_reasons=dict(finish),
        unique_response_ids=len(ids),maximum_inflight=maximum,source_bound_error_records=locs,
        exact_upstream_request_body_and_reservation=True,shared_logical_costs_verified=True,public_adapter_exact=True,
        usage=measured,prediction_sha256=sha(out/'PREDICTIONS.json'),per_call=call_details)
    save(out/'OFFLINE_AUDIT.json',result);return result


def paired(rows):
    delta=[r['full']['joint']-r['local_control']['joint'] for r in rows]
    win=sum(d>1e-12 for d in delta);lose=sum(d<-1e-12 for d in delta);n=win+lose
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(win,lose)+1))/2**n) if n else 1.
    return dict(n=len(rows),improved=win,worsened=lose,unchanged=len(rows)-n,mean_delta=sum(delta)/len(rows),
        descriptive_unadjusted_sign_p=p,single_run_public_development_benchmark=True)


def score(out):
    rt=build();audited=audit(out);rows=load(out/'COHORT.json');predictions=load(out/'PREDICTIONS.json')
    labeldir=PARENT/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json')
    original=(labeldir/(normal['case']+'.json')).read_bytes();effective=(labeldir/normal['effective_relative_path']).read_bytes();at=normal['deleted_byte_index']
    assert original[at:at+1]==b',' and original[:at]+original[at+1:]==effective
    labels={r['case']:r for r in load(labeldir/'ACQUISITION_COMPLETE.json')['files']}
    calculate=official_functions(['normalize_category','calculate_metrics'])['calculate_metrics'];categories=official_categories()
    native={a:[] for a in ARMS};official={a:[] for a in ARMS};details=[]
    for row in rows:
        case=row['case'];label_case=row['reference_case'];source=labeldir/(label_case+'.json');pin=labels[label_case]
        assert sha(source)==pin['sha256'] and blob(source.read_bytes())==pin['git_blob_sha']
        truth=load(labeldir/normal['effective_relative_path'] if label_case==normal['case'] else source)
        detail=dict(case=case,processed=case in predictions,syntax_normalized=label_case==normal['case'])
        for arm in ARMS:
            result=predictions.get(case,{}).get(arm,{})
            prediction=result.get('prediction') or dict(errors=[])
            m=calculate(truth,prediction,categories);official[arm].append(m)
            n=rt.native_metrics(truth,prediction);native[arm].append(n)
            assert m['joint_accuracy']==n['location_category_joint'] and m['location_accuracy']==n['location_accuracy']
            detail[arm]=dict(joint=m['joint_accuracy'],location=m['location_accuracy'],predicted_errors=len(prediction.get('errors',[])),
                error=result.get('error'),logical_calls=result.get('logical_calls'),logical_tokens=result.get('tokens'))
        details.append(detail)
    totals={a:aggregate(official[a]) for a in ARMS}
    for arm in ARMS:
        check=rt.summarize_native(native[arm]);assert abs(check['weighted_category_f1']-totals[arm]['weighted_category_f1'])<1e-12
        totals[arm]['pair_precision_supplementary']=check['pair_precision']
    result=dict(n=117,scores=totals,paired_full_minus_local=paired(details),
        original_gold_valid116={a:aggregate([m for m,row in zip(official[a],rows) if row['reference_case']!=normal['case']]) for a in ARMS},
        usage=audited['usage'],all117_denominator=True,upstream_metric_functions_agree=True,attribution_labels_used_in_inference=False,
        per_case=details,protocol_sha256=sha(out/'PROTOCOL.json'),prediction_sha256=sha(out/'PREDICTIONS.json'),audit_sha256=sha(out/'OFFLINE_AUDIT.json'),
        limits='Fresh same-source implementation run, not identical historical responses. Fixed117 allscheduled; anyblocked cases remain misses. Samealias not proofsameweights. Publicbenchmark alreadydevelopment-exposed. No SOTA or newmethod superiority claim.')
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_COLLABORATOR117_SCORES_20261117.json',result)
    print(rt.canonical({k:v for k,v in result.items() if k not in ('scores','per_case','original_gold_valid116')}))
    print(rt.canonical({a:{k:v for k,v in s.items() if k!='per_category'} for a,s in totals.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['audit','score']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='score':score(args.out)
    else:print(build().canonical({k:v for k,v in audit(args.out).items() if k!='per_call'}))
