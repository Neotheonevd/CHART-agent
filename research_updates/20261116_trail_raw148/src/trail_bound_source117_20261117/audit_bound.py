"""Offline audit of mixed-origin cache, new requests and fixed controls."""
from collections import Counter
from study_bound import *


def audit(out):
    preflight(out,write=False);rt=build_bound();m=load(out/'CACHE_MANIFEST.json');rows=load(out/'COHORT.json');cases={r['case'] for r in rows}
    for name,pin in load(out/'FROZEN.json').items():assert sha(out/name)==pin
    statuses=Counter();models=Counter();ids=[];times=[];details=[];logical={};cached=set()
    for reqfile in sorted((out/'cases').rglob('REQUEST.json')):
        folder=reqfile.parent;rel=folder.relative_to(out).as_posix();req=load(reqfile)
        rt.reject_gold(json.loads(req['messages'][1]['content']))
        body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(req);key=rt.digest(body)
        mode=slot(rel,key,m,cases,body);tokens=unknown=0;cache=folder/'CACHE.json';journal=folder/'api.json'
        if cache.exists():
            v=load(cache);assert v['request_hash']==key and not v.get('known_invalid_complete_output')
            origin=Path(v['reused_from']);origin=(origin if origin.is_absolute() else out/origin).resolve()
            if mode=='cache':assert origin==origin_folder(m,rel);cached.add(rel)
            else:assert origin.is_relative_to((out/'cases').resolve()) and origin!=folder.resolve()
            source_body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(load(origin/'REQUEST.json'))
            r=load(origin/'api.json')['receipts'][0]
            assert r['status']=='COMPLETE' and r['request_hash']==key==rt.digest(source_body)
            assert v['logical_tokens']==r['usage']['total_tokens'] and load(folder/'RESULT.json')==load(origin/'RESULT.json')
            assert load(journal)['calls']==0
            tokens=v['logical_tokens'];statuses['CACHE_EXTERNAL' if mode=='cache' else 'CACHE_INTERNAL']+=1
        elif journal.exists() and load(journal)['calls']:
            assert mode=='new';j=load(journal);assert j['calls']==len(j['receipts'])==1
            r=j['receipts'][0];assert r['request_hash']==key and r['reserved_tokens']==reserve and not r['automatic_retry']
            tokens=j['used_tokens'];unknown=j['unknown_reserved_tokens'];statuses[r['status']]+=1
            times.extend([(r['started_unix'],1),(r.get('finished_unix') or float('inf'),-1)])
            details.append(dict(path=rel,status=r['status'],request_hash=key,known_tokens=tokens))
            if r['status']=='COMPLETE':
                v=load(folder/r['wire_response_file']);assert sha(folder/r['wire_response_file'])==r['response_sha256']
                assert v['usage']['total_tokens']==tokens==v['usage']['prompt_tokens']+v['usage']['completion_tokens']
                assert not r['usage_detail_issues'] and v['id']==r['response_id'] and v['model']==r['response_model']
                ids.append(v['id']);models[v['model']]+=1
                if (folder/'RESULT.json').exists():
                    value=load(folder/'RESULT.json');assert value==json.loads(v['choices'][0]['message']['content']) and rt.digest(value)==r['parsed_response_hash']
                else:assert r.get('output_valid') is False
            elif r['status'] in ('UNKNOWN','IN_FLIGHT'):assert unknown==reserve
            elif r['status']=='REJECTED_INPUT_LIMIT':
                assert j['rejected_unmetered_reserved_tokens']==reserve and sha(folder/r['rejection_file'])==r['rejection_sha256']
            else:raise AssertionError('Unexpected receipt state')
        else:assert not (folder/'RESULT.json').exists();statuses['BLOCKED_BEFORE_SEND']+=1
        cost=logical.setdefault(folder.parent.relative_to(out).as_posix(),dict(calls=0,tokens=0,reserved=0))
        cost['calls']+=1;cost['tokens']+=tokens;cost['reserved']+=unknown
    assert len(ids)==len(set(ids));active=maximum=0
    for _,delta in sorted(times):active+=delta;maximum=max(maximum,active)
    assert maximum<=8
    for rel,cost in logical.items():assert load(out/rel/'MODEL_COST.json')==cost
    predictions=load(out/'PREDICTIONS.json');parent=load(PARENT/'PREDICTIONS.json');bound=0;controls=0;binding=Counter();case_bindings=[]
    for row in rows:
        case=row['case'];value=predictions.get(case)
        if value is None:continue
        assert value==load(out/'cases'/case/'PREDICTION.json')
        lookup={e['span_id']:e['content'] for e in load(out/row['file'])}
        for arm in ('draft','local_floor','full','local_control'):
            for error in value[arm]['prediction'].get('errors',[]):
                assert error['location'] in lookup and error['evidence'] in lookup[error['location']] and error['category'] in rt.CATEGORIES;bound+=1
        for arm in ('draft','local_floor','local_control'):assert value[arm]==parent[case][arm]
        controls+=1
        shared=[logical.get(f'cases/{case}/{leaf}',dict(calls=0,tokens=0,reserved=0)) for leaf in ('shared_draft','shared_local')]
        for arm in rt.ARMS:
            if 'logical_calls' not in value[arm]:continue
            c=logical.get(f'cases/{case}/{arm}',dict(calls=0,tokens=0,reserved=0))
            assert value[arm]['logical_calls']==c['calls']+sum(v['calls'] for v in shared)<=7
            assert value[arm]['tokens']==c['tokens']+sum(v['tokens'] for v in shared)
            assert value[arm]['reserved']==c['reserved']+sum(v['reserved'] for v in shared)
            assert value[arm]['tokens']+value[arm]['reserved']<=360000 and value[arm]['reader_slots']<=32
        folder=out/'cases'/case/'full';resultfile=folder/'call_02/RESULT.json'
        if resultfile.exists():
            raw=load(resultfile);process=load(folder/'PROCESS.json');payload=json.loads(load(folder/'call_02/REQUEST.json')['messages'][1]['content'])
            reads={r['id']:r for r in process['reads']};compiled=bind_final(raw,reads)
            _,edits=rt.update_draft(payload['draft'],compiled,reads,additions_only=True);assert edits==process['edits']
            proposals=raw.get('edits',[]);proposals=proposals if isinstance(proposals,list) else []
            c=Counter(cases=1,proposed=len(proposals),source_bound=len(compiled.get('edits',[])),accepted=len(edits),
                paired_bound=sum(bool(e.get('relation_witness')) for e in compiled.get('edits',[])),paired_accepted=sum(bool(e.get('relation_witness')) for e in edits),
                legacy_fields=sum(bool(set(e)&{'location','relation_witness'}) for e in proposals if isinstance(e,dict)))
            binding.update(c);case_bindings.append(dict(case=case,counts=dict(c)))
    measured=usage(out);summary=load(out/'SUMMARY.json')
    for key,value in measured.items():assert summary[key]==value
    assert measured['physical_calls']<=117 and measured['physical_calls']+1053<=1170
    equivalent=measured['known_tokens']+measured['unknown_reserved_tokens']+m['known_prefix_tokens'];assert equivalent<=30000000
    if len(predictions)==117 and not summary['stopped']:
        assert len(cached)==1053
        assert load(out/'POLICIES_FINAL.json')['local_control']==load(PARENT/'POLICIES_FINAL.json')['local_control']
        assert [r for r in load(out/'LINEAGE.json') if r['arm']=='local_control']==[r for r in load(PARENT/'LINEAGE.json') if r['arm']=='local_control']
    result=dict(passed=True,scheduled=117,processed=len(predictions),statuses=dict(statuses),models=dict(models),
        external_cache_requests_verified=len(cached),unchanged_control_cases=controls,unique_new_response_ids=len(ids),maximum_inflight=maximum,
        source_bound_error_records=bound,shared_logical_costs_verified=True,public_adapter_exact=True,usage=measured,
        charged_prefix_calls=1053,charged_prefix_tokens=m['known_prefix_tokens'],equivalent_calls=1053+measured['physical_calls'],
        equivalent_known_plus_reserved_tokens=equivalent,binding_counts=dict(binding),binding_per_case=case_bindings,
        prediction_sha256=sha(out/'PREDICTIONS.json'),per_call=details)
    save(out/'OFFLINE_AUDIT.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    print(build_bound().canonical({k:v for k,v in audit(args.out).items() if k not in ('per_call','binding_per_case')}))
