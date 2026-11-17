"""Post-seal error funnel; gold used only for diagnostic categorization."""
from analyze_pair import *


def main(out):
    assert load(out/'OFFLINE_AUDIT.json')['passed'];seal=load(out/'FROZEN.json')
    assert all(sha(out/name)==pin for name,pin in seal.items())
    rt=build_fixed();predictions=load(out/'PREDICTIONS.json');rows=load(out/'COHORT.json');scores=load(out/'SCORES.json')
    labeldir=PARENT/'scoring_labels';normal=load(labeldir/'SYNTAX_NORMALIZATION.json')
    normalize=official_functions(['normalize_category'])['normalize_category'];categories=official_categories()
    def pairs(value):
        errors=value.get('errors',[]);locations=[e.get('location','') for e in errors]
        cats=[normalize(e.get('category',''),categories) for e in errors if e.get('category')]
        return {(locations[i],cats[i]) for i in range(min(len(locations),len(cats)))}
    buckets=Counter();macro=Counter();confusion=Counter();details=[];edit_audit=[];rejects=Counter()
    for row in rows:
        case=row['case'];label_case=row['reference_case']
        truth=load(labeldir/normal['effective_relative_path'] if label_case==normal['case'] else labeldir/(label_case+'.json'))
        gold=pairs(truth);pred=pairs(predictions.get(case,{}).get('full',{}).get('prediction',{}));predloc={s for s,c in pred}
        events=load(out/row['file']);visible={e['span_id'] for e in events};readspans=set()
        for leaf in ('shared_local','full'):
            process=out/'cases'/case/leaf/'PROCESS.json'
            if process.exists():readspans.update(r['span'] for r in load(process)['reads'])
        local=Counter();missing=[]
        for span,cat in sorted(gold):
            if (span,cat) in pred:bucket='joint_hit'
            elif span not in visible:bucket='gold_span_not_publicly_visible'
            elif span in predloc:bucket='reported_location_category_mismatch'
            elif span in readspans:bucket='source_read_but_location_unreported'
            else:bucket='visible_location_not_read_or_reported'
            buckets[bucket]+=1;local[bucket]+=1
            if bucket!='joint_hit':missing.append(dict(location=span,category=cat,bucket=bucket))
            if bucket=='reported_location_category_mismatch':
                confusion[(cat,' | '.join(sorted(c for s,c in pred if s==span)))]+=1
        for key,n in local.items():macro[key]+=n/len(gold)/117 if gold else 0
        details.append(dict(case=case,gold_pairs=len(gold),predicted_pairs=len(pred),counts=dict(local),missing=missing))
        folder=out/'cases'/case/'full';rawfile=folder/'call_02/RESULT.json'
        if not rawfile.exists():continue
        process=load(folder/'PROCESS.json');raw=load(rawfile);payload=json.loads(load(folder/'call_02/REQUEST.json')['messages'][1]['content'])
        lookup={r['id']:r for r in process['reads']};records=payload['draft']
        initial={q['id']:(s['span'],q['text']) for s in rt.catalog_for(events) for q in s['evidence']}
        # local_floor renumbers inherited sources deterministically as l0.. .
        for i,error in enumerate(predictions[case]['local_floor']['prediction'].get('errors',[])):
            initial[f'l{i}']=(error['location'],error['evidence'])
        rebuilt=[]
        for e in raw.get('edits',[])[:rt.MAX_RECORDS]:
            if not isinstance(e,dict):continue
            h=e.get('evidence_handle');old=initial.get(h) if isinstance(h,str) else None
            replacement=next((r['id'] for r in process['reads'] if old and old[0]==r['span'] and old[1] in r['quote']),None)
            rebuilt.append(dict(e,evidence_handle=replacement or h))
        final,accepted=rt.update_draft(records,dict(raw,edits=rebuilt),lookup,additions_only=True)
        assert accepted==process['edits'],'Diagnostic handle reconstruction differs from real execution'
        working=list(records)
        for index,e in enumerate(rebuilt):
            one,a=rt.update_draft(working,dict(edits=[e]),lookup,additions_only=True)
            q=lookup.get(e.get('evidence_handle')) if isinstance(e.get('evidence_handle'),str) else None
            if e.get('op')!='add':why='not_add'
            elif not q:why='missing_reader_handle'
            elif e.get('category') not in rt.CATEGORIES:why='unknown_category'
            elif not isinstance(e.get('reason'),str) or not e['reason'].strip():why='missing_reason'
            elif q.get('paired_with') and e.get('relation_witness')!=q['paired_with']:why='paired_witness_mismatch'
            elif q['span']!=e.get('location'):why='source_location_mismatch'
            elif len(working)>=rt.MAX_RECORDS:why='record_cap'
            elif any(r['location']==q['span'] and r['category']==e['category'] for r in working):why='duplicate_location_category'
            else:why='accepted'
            assert bool(a)==(why=='accepted');rejects[why]+=1
            edit_audit.append(dict(case=case,index=index,outcome=why,location=e.get('location'),category=e.get('category'),
                evidence_handle=e.get('evidence_handle'),relation_witness=e.get('relation_witness'),
                expected_relation_witness=q.get('paired_with') if q else None,source_location=q.get('span') if q else None))
            if a:
                # Reconstruct the real prefix so accumulated add ids cannot collide.
                working,_=rt.update_draft(records,dict(edits=rebuilt[:index+1]),lookup,additions_only=True)
    joint=scores['scores']['full']['location_category_joint'];assert abs(macro['joint_hit']-joint)<1e-12
    result=dict(gold_pair_buckets=dict(buckets),macro_joint_mass=dict(macro),edit_outcomes=dict(rejects),
        cases_with_nonempty_gold=sum(r['gold_pairs']>0 for r in details),cases_with_empty_gold=sum(r['gold_pairs']==0 for r in details),
        category_confusions=[dict(gold=k[0],predicted=k[1],count=n) for k,n in confusion.most_common()],
        cases=details,proposed_edit_audit=edit_audit,new_model_calls=0,labels_only_after_prediction_seal=True,
        limit='Posthoc development diagnostic, not proof of attainable accuracy or a label-driven inference rule. Matched source location is not itself semantic or causal correctness.')
    save(out/'FAILURE_FUNNEL.json',result)
    print(rt.canonical({k:v for k,v in result.items() if k not in ('cases','proposed_edit_audit','category_confusions')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();main(args.out)
