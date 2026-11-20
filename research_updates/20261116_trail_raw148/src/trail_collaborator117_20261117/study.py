"""Fresh117GAIA run of collaborator preserved-local CERI and matched control."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import shutil
from runtime import *

PARENT=ROOT/'runs/trail_official_raw_full148_merged_20261116_01'


def prepare(out):
    rt=build();out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    original_rows=[r for r in load(PARENT/'COHORT.json') if r['domain']=='GAIA'];assert len(original_rows)==117
    original_rows.sort(key=lambda r:rt.digest(dict(gaia=Path(r['path']).stem,schedule='corex-complete-roles-v1')))
    rows=[];visible_step_count=0;visible_total=0;input_audit=[]
    for index,row in enumerate(original_rows):
        source=DATA/row['path'];assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        public,metadata=rt.trail_public(source);events=rt.native_events(public,metadata)
        assert events and len({e['span_id'] for e in events})==len(events)
        structure=rt.trace_structure(load(source),{e['span_id'] for e in events})
        for event in events:event['structure']=structure[event['span_id']]
        file=f'public/{index:03d}.json';rt.save(out/file,events)
        case=Path(row['path']).stem
        rows.append(dict(case=case,reference_case=row['case'],domain='GAIA',path=row['path'],file=file,sha256=sha(out/file),
            input_sha256=row['input_sha256'],input_blob=row['input_blob']))
        catalog=rt.catalog_for(events);payload=dict(allowed_categories=rt.CATEGORIES,span_catalogue=catalog)
        class Capture:
            def generate(self,request):self.request=request;return {}
        capture=Capture();rt.ask(capture,rt.FINAL+'\n'+rt.CALIBRATION,payload)
        _,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(capture.request)
        assert reserve<=300000 and reserve<=rt.CASE_TOKENS
        steps=sum(e['name'].startswith('Step ') for e in events);visible_step_count+=steps;visible_total+=len(events)
        input_audit.append(dict(case=case,visible_spans=len(events),visible_step_wrappers=steps,initial_request_reservation=reserve,
            initial_request_hash=rt.digest(capture.request)))
    rt.save(out/'COHORT.json',rows);rt.save(out/'PUBLIC_INPUT_AUDIT.json',dict(cases=input_audit,visible_spans=visible_total,visible_step_wrappers=visible_step_count,
        owner_applicability='Frozen source-owner rule requires Step wrapper. Count is input-only, not label-guided. Do not add a no-op ablation if no such nodes are visible.'))
    unknown=set()
    for path in (ROOT/'runs').rglob('api.json'):
        for receipt in load(path).get('receipts',[]):
            if receipt.get('status') in ('UNKNOWN','IN_FLIGHT') and receipt.get('request_hash'):unknown.add(receipt['request_hash'])
    rt.save(out/'HISTORICAL_UNKNOWN_HASHES.json',sorted(unknown))
    pins=source_pins()
    for rel in pins:
        dest=out/'code_snapshot/upstream'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((UPSTREAM/rel).read_bytes())
    localpins={}
    for path in LOCAL.glob('*.py'):
        localpins[path.name]=sha(path);dest=out/'code_snapshot/local'/path.name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    protocol=dict(n=117,upstream_commit='3166604ac0eaee0b6456e4a378c4aa02a7987c62',source_pins=pins,local_pins=localpins,
        cohort_sha256=sha(out/'COHORT.json'),unknown_hashes_sha256=sha(out/'HISTORICAL_UNKNOWN_HASHES.json'),
        model='deepseek-flash',thinking='disabled',temperature=0,top_p='omitted exactly as upstream',response_format='json_object',max_output_tokens=4096,
        preserve_local=True,arms=list(rt.ARMS),shared='one draft call + three local review calls; then each arm has3morecalls. Max7logicalcalls perarm,10physical percase before exact-request coupling.',
        physical_caps=dict(calls=1170,known_plus_reserved_tokens=30000000),per_case_arm=dict(logical_calls=7,read_slots=32,known_plus_reserved_tokens=360000),
        per_request_reservation_cap=300000,timeout_seconds=120,block=8,
        strategy='Original source-hash order and per-arm query-mode policy update after each block8. Same seed empty policy. Original case_run and all algorithm functions compiled verbatim.',
        input_permissions='Original trail_public whitelist and render, sorted native spans, original trace_structure. Exclude root dataset-loader metadata/reference answer/patch per collaborator adapter. No lossless factoring or source-owner postprocess.',
        comparison='Faithful fresh implementation replication of collaborator preserved-local CERI versus local_control. Not exact recreation of its prior server responses; no original frozen raw directory available.',
        known_differences=['Local path/key configuration and source-pinned function loader replace machine-local CLI/import chain.',
            'Local raw wire retention and metadata audit added; request body/reservation checked exactly against upstream prepare on every request.',
            'Stop on first UNKNOWN/context rejection/overrun or I/O fault, rather than upstream3consecutiveunknowns. Outstanding siblings may finish. No retry or automatic restart.',
            'No old response prefix reused; all117 scheduled fresh. Model alias cannot prove historical identical weights.'],
        labels='No scoring files read in prepare/live. Original benchmark previously evaluated in other local studies; not unseen data. Score only after final117 prediction seal.',
        failures='Keep all117 denominator, default empty reports for never-dispatched cases. Retain partial local reports on stage failures as originalcase_run. No silent context truncation beyond upstream catalogue/window algorithm.',
        inference_uses_attribution_labels=False,automatic_retry=False,actual_cost_cny=None)
    rt.save(out/'PROTOCOL.json',protocol);rt.save(out/'PROTOCOL_FROZEN.json',dict(sha256=rt.digest(protocol)))
    print(rt.canonical(dict(prepared=117,max_new_calls=1170,visible_spans=visible_total,visible_step_wrappers=visible_step_count,new_calls=0)))


def usage(out):
    ledgers=[load(p) for p in out.rglob('api.json') if 'code_snapshot' not in p.parts]
    return dict(physical_calls=sum(v['calls'] for v in ledgers),known_tokens=sum(v['used_tokens'] for v in ledgers),
        unknown_reserved_tokens=sum(v['unknown_reserved_tokens'] for v in ledgers),rejected_unmetered_reserved_tokens=sum(v.get('rejected_unmetered_reserved_tokens',0) for v in ledgers),
        cache_reuses=sum(1 for p in out.rglob('CACHE.json')),actual_cost_cny=None)


def live(out):
    rt=build(load(out/'HISTORICAL_UNKNOWN_HASHES.json'));protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json')
    assert rt.digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==protocol['cohort_sha256']
    assert sha(out/'HISTORICAL_UNKNOWN_HASHES.json')==protocol['unknown_hashes_sha256']
    for rel,pin in protocol['source_pins'].items():assert sha(UPSTREAM/rel)==pin['sha256']
    for name,pin in protocol['local_pins'].items():assert sha(LOCAL/name)==pin
    for row in rows:assert sha(out/row['file'])==row['sha256']
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    gate=rt.StrictGate(out);predictions={};policies={arm:{} for arm in rt.ARMS};lineage=[];fatal=None
    def execute_case(row):
        value=rt.case_run(out,row,gate,policies,preserve_local=True)
        rt.save(out/'cases'/row['case']/'PREDICTION.json',value)
        return value
    try:
        with ThreadPoolExecutor(max_workers=rt.BLOCK) as workers:
            for start in range(0,len(rows),rt.BLOCK):
                if gate.stop:break
                pending={row['case']:workers.submit(execute_case,row) for row in rows[start:start+rt.BLOCK]}
                updates={arm:{} for arm in rt.ARMS}
                for case,future in pending.items():
                    value=future.result();predictions[case]=value
                    for arm in rt.ARMS:
                        for feedback in value[arm]['feedback']:
                            slot=updates[arm].setdefault(feedback['key'],[0,0]);slot[0]+=feedback['used_novel_source'];slot[1]+=1
                for arm in rt.ARMS:
                    parent=rt.digest(policies[arm]);updated=policies[arm].copy()
                    for key,(yes,n) in updates[arm].items():
                        y,total=updated.get(key,(0,0));updated[key]=(y+yes,total+n)
                    policies[arm]=updated
                    lineage.append(dict(arm=arm,through=len(predictions),parent=parent,successor=rt.digest(updated),feedback=updates[arm]))
                rt.save(out/'POLICIES_PROGRESS.json',policies);rt.save(out/'LINEAGE_PROGRESS.json',lineage)
                progress=dict(completed=len(predictions),scheduled=117,stop=gate.stop,**usage(out));rt.save(out/'PROGRESS.json',progress)
                print(rt.canonical(progress),flush=True)
    except Exception as exc:fatal=type(exc).__name__;gate.stop=True
    finally:
        for row in rows:
            file=out/'cases'/row['case']/'PREDICTION.json'
            if row['case'] not in predictions and file.exists():predictions[row['case']]=load(file)
        rt.save(out/'PREDICTIONS.json',predictions);rt.save(out/'LINEAGE.json',lineage);rt.save(out/'POLICIES_FINAL.json',policies)
        rt.save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','LINEAGE.json','POLICIES_FINAL.json')})
        summary=dict(scheduled=117,processed=len(predictions),unprocessed=117-len(predictions),stopped=gate.stop,error=fatal,**usage(out))
        rt.save(out/'SUMMARY.json',summary);print(rt.canonical(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:live(args.out)
