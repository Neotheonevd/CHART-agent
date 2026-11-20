"""Post-seal raw receipt audit and original official16-case paired scoring."""
from collections import Counter
import math
from study_region import *
from common import official_functions,official_categories
from score_reference import aggregate
from study import PARENT as LABEL_PARENT


def audit(out):
    verify(out);rt=build_fixed();rows=load(out/'COHORT.json');m=load(out/'CACHE_MANIFEST.json')
    for name,pin in load(out/'FROZEN.json').items():assert sha(out/name)==pin
    statuses=Counter();logical={};ids=[];timing=[];detail=[];cached=set()
    for reqfile in sorted((out/'cases').rglob('REQUEST.json')):
        folder=reqfile.parent;rel=folder.relative_to(out).as_posix();req=load(reqfile)
        rt.reject_gold(json.loads(req['messages'][1]['content']));body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(req)
        mode=slot(rel,rt.digest(body),m);tokens=unknown=0
        if (folder/'CACHE.json').exists():
            v=load(folder/'CACHE.json');assert mode=='cache' and v['request_hash']==rt.digest(body)
            item=m['entries'][rel];origin=source_folder(item,rel);assert Path(v['reused_from']).resolve()==origin
            assert v['logical_tokens']==item['logical_tokens'] and load(folder/'RESULT.json')==load(origin/'RESULT.json')
            assert load(folder/'api.json')['calls']==0;tokens=v['logical_tokens'];statuses['CACHE']+=1;cached.add(rel)
        elif (folder/'api.json').exists() and load(folder/'api.json')['calls']:
            assert mode=='new';j=load(folder/'api.json');assert j['calls']==len(j['receipts'])==1
            r=j['receipts'][0];assert r['request_hash']==rt.digest(body) and r['reserved_tokens']==reserve and not r['automatic_retry']
            statuses[r['status']]+=1;tokens=j['used_tokens'];unknown=j['unknown_reserved_tokens']
            timing.extend([(r['started_unix'],1),(r.get('finished_unix') or float('inf'),-1)])
            if r['status']=='COMPLETE':
                wire=folder/r['wire_response_file'];assert sha(wire)==r['response_sha256'];v=load(wire)
                assert v['usage']['total_tokens']==tokens==v['usage']['prompt_tokens']+v['usage']['completion_tokens']
                assert v['id']==r['response_id'] and v['model']==r['response_model']=='deepseek-flash' and not r['usage_detail_issues']
                ids.append(v['id'])
                if (folder/'RESULT.json').exists():assert json.loads(v['choices'][0]['message']['content'])==load(folder/'RESULT.json') and rt.digest(load(folder/'RESULT.json'))==r['parsed_response_hash']
                else:assert r.get('output_valid') is False
            elif r['status'] in ('UNKNOWN','IN_FLIGHT'):assert unknown==reserve
            elif r['status']=='REJECTED_INPUT_LIMIT':assert sha(folder/r['rejection_file'])==r['rejection_sha256'] and j['rejected_unmetered_reserved_tokens']==reserve
            else:raise AssertionError('Unexpected receipt status')
            detail.append(dict(path=rel,status=r['status'],known_tokens=tokens,request_hash=r['request_hash']))
        else:assert not (folder/'RESULT.json').exists();statuses['BLOCKED_BEFORE_SEND']+=1
        cost=logical.setdefault(folder.parent.relative_to(out).as_posix(),dict(calls=0,tokens=0,reserved=0))
        cost['calls']+=1;cost['tokens']+=tokens;cost['reserved']+=unknown
    assert len(ids)==len(set(ids));active=maximum=0
    for _,delta in sorted(timing):active+=delta;maximum=max(maximum,active)
    assert maximum<=4
    for rel,cost in logical.items():assert load(out/rel/'MODEL_COST.json')==cost
    predictions=load(out/'PREDICTIONS.json');parent=load(PARENT/'PREDICTIONS.json');controls=0;source_bound=0
    activity=Counter()
    for row in rows:
        case=row['case'];v=predictions.get(case)
        if not v:continue
        assert v==load(out/'cases'/case/'PREDICTION.json');lookup={e['span_id']:e['content'] for e in load(out/row['file'])}
        for arm in ('draft','local_floor','local_control'):assert rt.digest(v[arm])==rt.digest(parent[case][arm])
        controls+=1
        for arm in ('draft','local_floor','full','local_control'):
            for e in v[arm]['prediction'].get('errors',[]):
                assert e['location'] in lookup and e['evidence'] in lookup[e['location']] and e['category'] in rt.CATEGORIES;source_bound+=1
        shared=[logical.get(f'cases/{case}/{leaf}',dict(calls=0,tokens=0,reserved=0)) for leaf in ('shared_draft','shared_local')]
        for arm in rt.ARMS:
            if 'logical_calls' not in v[arm]:continue
            c=logical.get(f'cases/{case}/{arm}',dict(calls=0,tokens=0,reserved=0))
            assert v[arm]['logical_calls']==c['calls']+sum(r['calls'] for r in shared)<=7
            assert v[arm]['tokens']==c['tokens']+sum(r['tokens'] for r in shared)
            assert v[arm]['reserved']==c['reserved']+sum(r['reserved'] for r in shared)
            assert v[arm]['tokens']+v[arm]['reserved']<=360000 and v[arm]['reader_slots']<=32
        process=load(out/'cases'/case/'full/PROCESS.json');oldprocess=load(PARENT/'cases'/case/'full/PROCESS.json')
        for field in ('relations','comparisons','reads'):assert process[field]==oldprocess[field]
        activity['cases']+=1;activity['accepted_edits']+=len(process['edits'])
        rawfile=out/'cases'/case/'full/call_02/RESULT.json'
        if rawfile.exists():
            raw=load(rawfile);edits=raw.get('edits',[]);activity['proposed_edits']+=len(edits) if isinstance(edits,list) else 0
            activity['empty_proposals']+=not edits
    measured=usage(out);summary=load(out/'SUMMARY.json')
    for key,v in measured.items():assert summary[key]==v
    assert measured['physical_calls']<=16
    if len(predictions)==16 and not summary['stopped']:assert len(cached)==144
    result=dict(passed=True,scheduled=16,processed=len(predictions),statuses=dict(statuses),maximum_inflight=maximum,
        exact_cached_requests=len(cached),unchanged_control_cases=controls,source_bound_error_records=source_bound,
        original_reader_evidence_unchanged=True,fixed_policy_snapshot=True,usage=measured,activity=dict(activity),
        charged_prefix_calls=144,charged_prefix_tokens=m['known_prefix_tokens'],equivalent_calls=144+measured['physical_calls'],
        equivalent_known_plus_reserved_tokens=m['known_prefix_tokens']+measured['known_tokens']+measured['unknown_reserved_tokens'],per_call=detail)
    assert result['equivalent_known_plus_reserved_tokens']<=TOKEN_CAP
    save(out/'OFFLINE_AUDIT.json',result);return result


def score(out):
    checked=audit(out);assert load(out/'OFFLINE_REPLAY_AUDIT.json')['passed'];rt=build_fixed();rows=load(out/'COHORT.json')
    predictions=load(out/'PREDICTIONS.json');parent=load(PARENT/'PREDICTIONS.json');labels=LABEL_PARENT/'scoring_labels'
    normal=load(labels/'SYNTAX_NORMALIZATION.json');pins={r['case']:r for r in load(labels/'ACQUISITION_COMPLETE.json')['files']}
    calculate=official_functions(['normalize_category','calculate_metrics'])['calculate_metrics'];categories=official_categories()
    official={a:[] for a in ('annotated','parent')};native={a:[] for a in official};detail=[]
    for row in rows:
        case=row['case'];lc=row['reference_case'];file=labels/(lc+'.json');assert sha(file)==pins[lc]['sha256'] and blob(file.read_bytes())==pins[lc]['git_blob_sha']
        truth=load(labels/normal['effective_relative_path'] if lc==normal['case'] else file)
        item=dict(case=case,processed=case in predictions)
        for arm in official:
            result=parent[case]['full'] if arm=='parent' else predictions.get(case,{}).get('full',{})
            pred=result.get('prediction') or dict(errors=[]);metric=calculate(truth,pred,categories);official[arm].append(metric)
            nm=rt.native_metrics(truth,pred);native[arm].append(nm)
            assert nm['location_category_joint']==metric['joint_accuracy'] and nm['location_accuracy']==metric['location_accuracy']
            item[arm]=dict(joint=metric['joint_accuracy'],location=metric['location_accuracy'],predicted_errors=len(pred.get('errors',[])))
            loc=[e.get('location','') for e in pred.get('errors',[])];cats=[rt._normalize(e['category']) for e in pred.get('errors',[]) if e.get('category')]
            item[arm]['pairs']=set(zip(loc,cats))
        goldloc=[e.get('location','') for e in truth.get('errors',[])];goldcats=[rt._normalize(e['category']) for e in truth.get('errors',[]) if e.get('category')];gold=set(zip(goldloc,goldcats))
        item['lost_correct_pairs']=sorted((item['parent']['pairs']&gold)-item['annotated']['pairs'])
        for arm in official:item[arm].pop('pairs')
        detail.append(item)
    totals={a:aggregate(official[a]) for a in official}
    for arm in totals:
        n=rt.summarize_native(native[arm]);assert abs(n['weighted_category_f1']-totals[arm]['weighted_category_f1'])<1e-12
        totals[arm]['pair_precision_supplementary']=n['pair_precision']
    delta=[r['annotated']['joint']-r['parent']['joint'] for r in detail];wins=sum(d>1e-12 for d in delta);losses=sum(d<-1e-12 for d in delta)
    lost=sum(len(r['lost_correct_pairs']) for r in detail)
    expand=sum(delta)>1e-12 and lost==0 and totals['annotated']['weighted_category_f1']>=totals['parent']['weighted_category_f1'] and totals['annotated']['pair_precision_supplementary']>=totals['parent']['pair_precision_supplementary']
    result=dict(n=16,scores=totals,paired=dict(improved=wins,worsened=losses,unchanged=16-wins-losses,mean_delta=sum(delta)/16,lost_correct_pairs=lost),
        expand=expand,decision='eligible_for_predeclared_expansion' if expand else 'do_not_expand',per_case=detail,
        actual_new_usage=checked['usage'],charged_prefix_calls=144,charged_prefix_tokens=checked['charged_prefix_tokens'],
        equivalent_calls=checked['equivalent_calls'],equivalent_known_plus_reserved_tokens=checked['equivalent_known_plus_reserved_tokens'],activity=checked['activity'],
        protocol_sha256=sha(out/'PROTOCOL.json'),prediction_sha256=sha(out/'PREDICTIONS.json'),audit_sha256=sha(out/'OFFLINE_AUDIT.json'),
        scope='Fixed16previouslydevelopment-exposed cases. One-step sameevidence/currentpolicy comparison; no newRSI, whole117score, unseen generalization orSOTAclaim. All16 retained; CNYunknown.')
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_SOURCE_REGION16_SCORES_20261117.json',result)
    print(rt.canonical({k:v for k,v in result.items() if k not in ('scores','per_case')}))
    print(rt.canonical({a:{k:v for k,v in s.items() if k!='per_category'} for a,s in totals.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();score(a.out)
