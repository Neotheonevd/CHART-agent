"""Input-only source-region diagnostic of recorded best Reader quotations."""
import argparse
from collections import Counter
from source_regions import *


def main(out,report):
    assert load(out/'OFFLINE_AUDIT.json')['passed'] and load(out/'OFFLINE_REPLAY_AUDIT.json')['passed']
    assert all(sha(out/name)==pin for name,pin in load(out/'FROZEN.json').items())
    rows=load(out/'COHORT.json');totals=Counter();pairs=Counter();by_kind=Counter();details=[];examples=[]
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256']
        events=load(out/row['file']);by_id={e['span_id']:e for e in events};regions=bind_regions(source,events)
        process=load(out/'cases'/row['case']/'full/PROCESS.json');read_tags={};case_counts=Counter()
        totals['verified_visible_spans']+=len(events)
        for r in process['reads']:
            tag=classify(r['quote'],r['offset'],by_id[r['span']],regions[r['span']]);read_tags[r['id']]=tag['region']
            totals['reads']+=1;totals[tag['region']]+=1;case_counts[tag['region']]+=1
            by_kind[(regions[r['span']]['kind'],tag['region'])]+=1
            if r.get('paired_with'):totals['paired_endpoint_reads']+=1;totals['paired_'+tag['region']]+=1
        seen=set()
        for r in process['reads']:
            peer=r.get('paired_with')
            if not peer:continue
            key=tuple(sorted((r['id'],peer)))
            if key in seen:continue
            seen.add(key);names=sorted((read_tags[r['id']],read_tags[peer]));pairs[' + '.join(names)]+=1
        if row['case']=='2209204b631e26f4cee4dc3dd995608c':
            accepted={e['handle'] for e in process['edits']}|{e.get('relation_witness') for e in process['edits']}
            examples.append(dict(case=row['case'],accepted_sources=[dict(handle=r['id'],span=r['span'],region=read_tags[r['id']],offset=r['offset']) for r in process['reads'] if r['id'] in accepted]))
        details.append(dict(case=row['case'],counts=dict(case_counts)))
    result=dict(source_run=str(out),source_protocol_sha256=sha(out/'PROTOCOL.json'),counts=dict(totals),pair_region_combinations=dict(pairs),
        by_kind=[dict(kind=k[0],region=k[1],count=n) for k,n in by_kind.most_common()],cases=details,prior_gain_source_regions=examples,
        all_rendered_fields_equal_existing_public_text=True,all_quoted_offsets_verified=True,new_model_calls=0,labels_used=False,
        inference_change=False,scope='Input-only structural source audit. input.value can include current instructions, tool arguments and inherited history; it is not automatically irrelevant or erroneous. output.value can propagate an earlier error. Provenance tag alone is not authorship or causal correctness.')
    save(report,result);print(build().canonical({k:v for k,v in result.items() if k not in ('cases','by_kind')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();main(a.out,a.report)
