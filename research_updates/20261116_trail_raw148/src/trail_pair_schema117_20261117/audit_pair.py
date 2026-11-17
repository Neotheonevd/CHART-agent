"""Offline provenance, real-cost and unchanged-control audit for schema repair."""
from collections import Counter
from study_pair import *


def preflight(out):
    rt=build_fixed();p=load(out/'PROTOCOL.json');m=load(out/'CACHE_MANIFEST.json');rows=load(out/'COHORT.json')
    assert rt.digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for path,pin in p['code'].items():assert sha(path)==pin
    snapshots={sha(path) for path in (out/'code_snapshot').glob('*.py')}
    assert set(p['code'].values())<=snapshots
    assert sha(out/'COHORT.json')==p['cohort_sha256'] and len(rows)==len({r['case'] for r in rows})==117
    assert sha(out/'CACHE_MANIFEST.json')==p['cache_manifest_sha256']
    assert sha(out/'HISTORICAL_UNKNOWN_HASHES.json')==p['historical_unknown_hashes_sha256']
    parent=Path(m['parent']).resolve();assert parent==BASELINE.resolve()
    assert sha(parent/'FROZEN.json')==p['parent_seal_sha256']
    assert sha(parent/'PROTOCOL.json')==m['parent_protocol_sha256']==p['parent_protocol_sha256']
    assert sha(parent/'PREDICTIONS.json')==m['parent_prediction_sha256']
    for name,pin in load(parent/'FROZEN.json').items():assert sha(parent/name)==pin
    expected={f'cases/{r["case"]}/{leaf}/call_{i:02d}' for r in rows for leaf,i in ELIGIBLE}
    assert set(m['entries'])==expected and len(expected)==936
    total=0;keys=set()
    for rel,item in m['entries'].items():
        folder=parent/rel
        for name,pin in item['files'].items():assert sha(folder/name)==pin
        ledger=load(folder/'api.json');receipt=ledger['receipts'][0]
        assert ledger['calls']==len(ledger['receipts'])==1 and receipt['status']=='COMPLETE'
        body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(load(folder/'REQUEST.json'))
        assert item['request_hash']==rt.digest(body)==receipt['request_hash']
        assert receipt['reserved_tokens']==reserve and not ledger['unknown_reserved_tokens']
        assert rt.digest(load(folder/'RESULT.json'))==receipt['parsed_response_hash']
        assert item['logical_tokens']==ledger['used_tokens']==load(folder/receipt['wire_response_file'])['usage']['total_tokens']
        total+=item['logical_tokens'];keys.add(item['request_hash'])
    assert len(keys)==936 and total==m['known_prefix_tokens']==p['charged_prefix_tokens']
    assert m['physical_equivalent_prefix']==p['charged_prefix_calls']==936
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        public,metadata=rt.trail_public(source);events=rt.native_events(public,metadata)
        structure=rt.trace_structure(load(source),{e['span_id'] for e in events})
        for event in events:event['structure']=structure[event['span_id']]
        assert load(out/row['file'])==events and sha(out/row['file'])==row['sha256']
    result=dict(passed=True,scheduled=117,source_cache_responses=936,charged_prefix_tokens=total,
        all_public_inputs_exact=True,all_cached_request_wire_result_hashes_verified=True,new_calls=0,
        protocol_sha256=sha(out/'PROTOCOL.json'),cache_manifest_sha256=sha(out/'CACHE_MANIFEST.json'))
    save(out/'PREFLIGHT_AUDIT.json',result);return result


def audit(out):
    preflight(out);rt=build_fixed();p=load(out/'PROTOCOL.json');m=load(out/'CACHE_MANIFEST.json')
    for name,pin in load(out/'FROZEN.json').items():assert sha(out/name)==pin
    parent=Path(m['parent']);rows=load(out/'COHORT.json');cases={r['case'] for r in rows}
    statuses=Counter();models=Counter();finish=Counter();ids=[];times=[];details=[];logical={};cached=set()
    for reqfile in sorted((out/'cases').rglob('REQUEST.json')):
        folder=reqfile.parent;rel=folder.relative_to(out).as_posix();req=load(reqfile)
        rt.reject_gold(json.loads(req['messages'][1]['content']))
        body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(req);key=rt.digest(body)
        mode=check_slot(rel,key,m['entries'],cases,body)
        tokens=unknown=0;cache=folder/'CACHE.json';journal=folder/'api.json'
        if cache.exists():
            v=load(cache);assert v['request_hash']==key and not v.get('known_invalid_complete_output')
            source=Path(v['reused_from']);source=(source if source.is_absolute() else out/source).resolve()
            if mode=='cache':
                assert source==(parent/rel).resolve();cached.add(rel)
                assert v['logical_tokens']==m['entries'][rel]['logical_tokens']
            else:
                assert source.is_relative_to((out/'cases').resolve()) and source!=folder.resolve()
            source_body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(load(source/'REQUEST.json'))
            receipt=load(source/'api.json')['receipts'][0]
            assert receipt['status']=='COMPLETE' and receipt['request_hash']==key==rt.digest(source_body)
            assert v['logical_tokens']==receipt['usage']['total_tokens']
            assert load(folder/'RESULT.json')==load(source/'RESULT.json')
            assert load(journal)['calls']==0
            tokens=v['logical_tokens'];statuses['CACHE_EXTERNAL' if mode=='cache' else 'CACHE_INTERNAL']+=1
        elif journal.exists() and load(journal)['calls']:
            assert mode=='new','An unchanged slot performed a forbidden paid request'
            j=load(journal);assert j['calls']==len(j['receipts'])==1
            r=j['receipts'][0];assert r['request_hash']==key and r['reserved_tokens']==reserve and not r['automatic_retry']
            tokens=j['used_tokens'];unknown=j['unknown_reserved_tokens'];statuses[r['status']]+=1
            times.extend([(r['started_unix'],1),(r.get('finished_unix') or float('inf'),-1)])
            detail=dict(path=rel,status=r['status'],request_hash=key,known_tokens=tokens)
            if r['status']=='COMPLETE':
                wire=folder/r['wire_response_file'];assert sha(wire)==r['response_sha256'];v=load(wire)
                assert v['usage']['total_tokens']==tokens==v['usage']['prompt_tokens']+v['usage']['completion_tokens']
                assert not r['usage_detail_issues'] and v['id']==r['response_id'] and v['model']==r['response_model']
                ids.append(v['id']);models[v['model']]+=1;finish[v['choices'][0]['finish_reason']]+=1
                if (folder/'RESULT.json').exists():
                    result=load(folder/'RESULT.json');assert result==json.loads(v['choices'][0]['message']['content'])
                    assert rt.digest(result)==r['parsed_response_hash']
                else:assert r.get('output_valid') is False
            elif r['status'] in ('UNKNOWN','IN_FLIGHT'):assert unknown==reserve
            elif r['status']=='REJECTED_INPUT_LIMIT':
                assert j['rejected_unmetered_reserved_tokens']==reserve and sha(folder/r['rejection_file'])==r['rejection_sha256']
            else:raise AssertionError('Unexpected receipt state')
            details.append(detail)
        else:
            assert not (folder/'RESULT.json').exists();statuses['BLOCKED_BEFORE_SEND']+=1
        cost=logical.setdefault(folder.parent.relative_to(out).as_posix(),dict(calls=0,tokens=0,reserved=0))
        cost['calls']+=1;cost['tokens']+=tokens;cost['reserved']+=unknown
    assert len(ids)==len(set(ids));active=maximum=0
    for _,delta in sorted(times):active+=delta;maximum=max(maximum,active)
    assert maximum<=8
    for rel,cost in logical.items():assert load(out/rel/'MODEL_COST.json')==cost
    predictions=load(out/'PREDICTIONS.json');baseline=load(parent/'PREDICTIONS.json');bound=0;controls=0
    for row in rows:
        case=row['case'];value=predictions.get(case)
        if value is None:continue
        assert value==load(out/'cases'/case/'PREDICTION.json')
        lookup={r['span_id']:r['content'] for r in load(out/row['file'])}
        for arm in ('draft','local_floor','full','local_control'):
            for error in value[arm]['prediction'].get('errors',[]):
                assert error['location'] in lookup and error['evidence'] in lookup[error['location']] and error['category'] in rt.CATEGORIES
                bound+=1
        for arm in ('draft','local_floor','local_control'):assert value[arm]==baseline[case][arm]
        controls+=1
        shared=[logical.get(f'cases/{case}/{leaf}',dict(calls=0,tokens=0,reserved=0)) for leaf in ('shared_draft','shared_local')]
        for arm in rt.ARMS:
            if 'logical_calls' not in value[arm]:continue
            c=logical.get(f'cases/{case}/{arm}',dict(calls=0,tokens=0,reserved=0))
            assert value[arm]['logical_calls']==c['calls']+sum(v['calls'] for v in shared)<=7
            assert value[arm]['tokens']==c['tokens']+sum(v['tokens'] for v in shared)
            assert value[arm]['reserved']==c['reserved']+sum(v['reserved'] for v in shared)
            assert value[arm]['tokens']+value[arm]['reserved']<=360000 and value[arm]['reader_slots']<=32
    measured=usage(out);summary=load(out/'SUMMARY.json')
    for key,value in measured.items():assert summary[key]==value
    assert measured['physical_calls']<=234 and measured['physical_calls']+936<=1170
    equivalent=measured['known_tokens']+measured['unknown_reserved_tokens']+m['known_prefix_tokens']
    assert equivalent<=30000000
    if len(predictions)==117 and not summary['stopped']:
        assert len(cached)==936
        assert load(out/'POLICIES_FINAL.json')['local_control']==load(parent/'POLICIES_FINAL.json')['local_control']
        assert [r for r in load(out/'LINEAGE.json') if r['arm']=='local_control']==[r for r in load(parent/'LINEAGE.json') if r['arm']=='local_control']
    result=dict(passed=True,scheduled=117,processed=len(predictions),statuses=dict(statuses),models=dict(models),finish_reasons=dict(finish),
        external_cache_requests_verified=len(cached),unchanged_control_cases=controls,unique_new_response_ids=len(ids),maximum_inflight=maximum,
        source_bound_error_records=bound,shared_logical_costs_verified=True,public_adapter_exact=True,usage=measured,
        charged_prefix_calls=936,charged_prefix_tokens=m['known_prefix_tokens'],equivalent_calls=936+measured['physical_calls'],
        equivalent_known_plus_reserved_tokens=equivalent,prediction_sha256=sha(out/'PREDICTIONS.json'),per_call=details)
    save(out/'OFFLINE_AUDIT.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','audit']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    result=(preflight if args.phase=='preflight' else audit)(args.out)
    print(build_fixed().canonical({k:v for k,v in result.items() if k!='per_call'}))
