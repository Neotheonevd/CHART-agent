"""Frozen1053-response mixed-origin prefix, at most117 new final calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import shutil
from bound_source_candidate import *
from study import usage

BASELINE=ROOT/'runs/trail_collaborator117_20261117_01'
PARENT=ROOT/'runs/trail_pair_schema117_20261117_01'
ORIGINS={'original':BASELINE,'schema_fixed':PARENT}
ELIGIBLE=(('shared_draft',0),('shared_local',0),('shared_local',1),('shared_local',2),
    ('full',0),('full',1),('local_control',0),('local_control',1),('local_control',2))


def slot(relative,key,manifest,cases,body):
    item=manifest['entries'].get(relative)
    if item is not None:
        if key!=item['request_hash']:raise ValueError('Frozen cache body mismatch; no network fallback')
        return 'cache'
    parts=Path(relative).parts
    if len(parts)!=4 or parts[0]!='cases' or parts[1] not in cases or parts[2:]!=('full','call_02'):
        raise ValueError('Only scheduled full-final requests may dispatch')
    if not body['messages'][0]['content'].startswith(BOUND_ADD_ONLY):raise ValueError('Bound-source final contract missing')
    return 'new'


def origin_folder(manifest,relative):
    item=manifest['entries'][relative];root=ORIGINS[item['origin']].resolve()
    folder=(root/relative).resolve();assert folder.is_relative_to(root/'cases')
    return folder


def verify_origin(rt,folder,item=None):
    request=load(folder/'REQUEST.json');body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(request)
    ledger=load(folder/'api.json');assert ledger['calls']==len(ledger['receipts'])==1
    r=ledger['receipts'][0];assert r['status']=='COMPLETE' and not ledger['unknown_reserved_tokens']
    assert rt.digest(body)==r['request_hash'] and reserve==r['reserved_tokens']
    result=load(folder/'RESULT.json');assert rt.digest(result)==r['parsed_response_hash']
    wire=folder/r['wire_response_file'];assert sha(wire)==r['response_sha256'];response=load(wire)
    assert json.loads(response['choices'][0]['message']['content'])==result
    assert response['usage']['total_tokens']==ledger['used_tokens']==r['usage']['total_tokens']
    assert response['usage']['prompt_tokens']+response['usage']['completion_tokens']==ledger['used_tokens']
    assert response['id']==r['response_id'] and response['model']==r['response_model'] and not r['usage_detail_issues']
    pins={name:sha(folder/name) for name in ('REQUEST.json','RESULT.json','api.json',r['wire_response_file'])}
    if item is not None:
        assert item['files']==pins and item['request_hash']==r['request_hash'] and item['logical_tokens']==ledger['used_tokens']
    return dict(request_hash=r['request_hash'],logical_tokens=ledger['used_tokens'],files=pins)


def preflight(out,write=True):
    rt=build_bound();p=load(out/'PROTOCOL.json');m=load(out/'CACHE_MANIFEST.json');rows=load(out/'COHORT.json')
    assert rt.digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for path,pin in p['code'].items():assert sha(path)==pin
    assert set(p['code'].values())<={sha(f) for f in (out/'code_snapshot').glob('*.py')}
    assert sha(out/'COHORT.json')==p['cohort_sha256'] and sha(out/'CACHE_MANIFEST.json')==p['cache_manifest_sha256']
    assert sha(out/'HISTORICAL_UNKNOWN_HASHES.json')==p['historical_unknown_hashes_sha256']
    assert rows==load(PARENT/'COHORT.json')==load(BASELINE/'COHORT.json') and len(rows)==117
    for name,root in ORIGINS.items():
        pins=m['origins'][name]
        for file,pin in pins['files'].items():assert sha(root/file)==pin
        for file,pin in load(root/'FROZEN.json').items():assert sha(root/file)==pin
        assert load(root/'OFFLINE_AUDIT.json')['passed'] and load(root/'OFFLINE_REPLAY_AUDIT.json')['passed']
    expected={f'cases/{r["case"]}/{leaf}/call_{i:02d}' for r in rows for leaf,i in ELIGIBLE}
    assert set(m['entries'])==expected and len(expected)==1053
    keys=set();total=0;counts={n:0 for n in ORIGINS}
    for relative,item in m['entries'].items():
        expected_origin='schema_fixed' if relative.endswith('/full/call_01') else 'original'
        assert item['origin']==expected_origin;verify_origin(rt,origin_folder(m,relative),item)
        keys.add(item['request_hash']);total+=item['logical_tokens'];counts[item['origin']]+=1
    assert len(keys)==1053 and total==p['charged_prefix_tokens']==m['known_prefix_tokens']
    assert counts==dict(original=936,schema_fixed=117)
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        public,metadata=rt.trail_public(source);events=rt.native_events(public,metadata)
        structure=rt.trace_structure(load(source),{e['span_id'] for e in events})
        for event in events:event['structure']=structure[event['span_id']]
        assert load(out/row['file'])==events and sha(out/row['file'])==row['sha256']
    result=dict(passed=True,scheduled=117,cached_responses=1053,physical_origins=counts,charged_prefix_tokens=total,new_calls=0,
        actual_complete_receipts_verified=True,public_adapter_exact=True,protocol_sha256=sha(out/'PROTOCOL.json'))
    if write:save(out/'PREFLIGHT_AUDIT.json',result)
    return result


def prepare(out):
    rt=build_bound();out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    rows=load(PARENT/'COHORT.json');assert len(rows)==117
    shutil.copyfile(PARENT/'COHORT.json',out/'COHORT.json');shutil.copytree(PARENT/'public',out/'public')
    shutil.copyfile(PARENT/'HISTORICAL_UNKNOWN_HASHES.json',out/'HISTORICAL_UNKNOWN_HASHES.json')
    origins={name:dict(path=str(root),files={f:sha(root/f) for f in ('FROZEN.json','PROTOCOL.json','PREDICTIONS.json','OFFLINE_AUDIT.json','OFFLINE_REPLAY_AUDIT.json')}) for name,root in ORIGINS.items()}
    entries={}
    for row in rows:
        for leaf,index in ELIGIBLE:
            relative=f'cases/{row["case"]}/{leaf}/call_{index:02d}';name='schema_fixed' if (leaf,index)==('full',1) else 'original'
            entries[relative]=dict(origin=name,**verify_origin(rt,ORIGINS[name]/relative))
    total=sum(v['logical_tokens'] for v in entries.values())
    save(out/'CACHE_MANIFEST.json',dict(origins=origins,entries=entries,known_prefix_tokens=total,charged_prefix_calls=1053))
    sources={path:pin for path,pin in load(PARENT/'PROTOCOL.json')['code'].items()}
    for path,pin in sources.items():assert sha(path)==pin
    for path in HERE.glob('*.py'):sources[str(path)]=sha(path)
    for index,(path,pin) in enumerate(sources.items()):
        target=out/'code_snapshot'/f'{index:02d}_{Path(path).name}';target.parent.mkdir(exist_ok=True);target.write_bytes(Path(path).read_bytes())
    protocol=dict(n=117,parent=str(PARENT),original_baseline=str(BASELINE),code=sources,cohort_sha256=sha(out/'COHORT.json'),
        cache_manifest_sha256=sha(out/'CACHE_MANIFEST.json'),historical_unknown_hashes_sha256=sha(out/'HISTORICAL_UNKNOWN_HASHES.json'),
        primary='Officialmacro joint boundfull minus frozen schemafixedfull; all117scheduled. Report categoryF1,location,pairprecision,pairedcases and editbinding separately.',
        scope='Conditional same-response coupled development comparison; all117 previously exposed. Not unseen or historicalexactreplication/SOTA.',
        change='Only full final systemcontract and deterministic sourceaddress binding. Model chooses qhandle/category/reason. Location and reciprocal pair derive from exact Reader record. Unknown/legacy conflictingfields rejected. Original category/quote/duplicate guards retained.',
        max_new_calls=117,charged_prefix_calls=1053,charged_prefix_tokens=total,equivalent_call_cap=1170,equivalent_known_plus_reserved_cap=30000000,
        per_arm=dict(logical_calls=7,known_plus_reserved_tokens=360000,read_slots=32),block=8,
        model='deepseek-flash',temperature=0,thinking='disabled',response_format='json_object',max_output_tokens=4096,timeout_seconds=120,
        cache='936originalCOMPLETE +117schemafixedcomparisonCOMPLETE. Resolveeachphysicalorigin; exactrequestbody andrawreceipt/result hashes, full logicalcharges. Cache mismatch stopsbefore network, no paidfallback. Oldfullfinal never reused.',
        policy='Originalemptyseed/block8update; fullpolicy can diverge because ofnew finaledits. Shared/localcontrol exactunchanged; verifyall117 andpolicylineage.',
        stop='FirstUNKNOWN/rejection/overrun/IOfailure/cachemismatch stops subsequentdispatch; inflightsiblingsfinish. No retryorrestart.',
        labels='No attribution labels inprepare/live. Freezeallpredictions beforescoring. Candidatefrompriorinterfaceerrors, no casefiltering.',
        actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=rt.digest(protocol)))
    print(rt.canonical(preflight(out)),flush=True)


def make_gate(rt,out,manifest,rows):
    cases={r['case'] for r in rows}
    class BoundGate(rt.StrictGate):
        def generate(self,folder,request,output=4096):
            body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request);key=rt.digest(body)
            try:
                mode=slot(folder.relative_to(out).as_posix(),key,manifest,cases,body)
                if mode=='cache' and key not in self.bank:raise ValueError('Frozen response absent')
            except Exception:self.stop=True;raise
            return super().generate(folder,request,output)
    gate=BoundGate(out)
    for rel,item in manifest['entries'].items():
        folder=origin_folder(manifest,rel)
        for name,pin in item['files'].items():assert sha(folder/name)==pin
        gate.bank[item['request_hash']]=(load(folder/'RESULT.json'),item['logical_tokens'],str(folder))
    gate.prefix=dict(physical_calls=1053,known_tokens=manifest['known_prefix_tokens'],reserved_tokens=0,source='CACHE_MANIFEST explicit936+117 physical origins')
    rt.save(out/'GLOBAL_LEDGER.json',dict(physical_calls=0,known_tokens=0,reserved_or_inflight_tokens=0,new_unknowns=0,recovery_prefix_cost=gate.prefix,stopped=False))
    return gate


def live(out):
    preflight(out,write=False);rt=build_bound(unknown_hashes=load(out/'HISTORICAL_UNKNOWN_HASHES.json'));rows=load(out/'COHORT.json');manifest=load(out/'CACHE_MANIFEST.json')
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    gate=make_gate(rt,out,manifest,rows);predictions={};policies={a:{} for a in rt.ARMS};lineage=[];fatal=None
    def execute_case(row):
        value=rt.case_run(out,row,gate,policies,preserve_local=True);rt.save(out/'cases'/row['case']/'PREDICTION.json',value);return value
    try:
        with ThreadPoolExecutor(max_workers=8) as workers:
            for start in range(0,117,8):
                if gate.stop:break
                jobs={row['case']:workers.submit(execute_case,row) for row in rows[start:start+8]};updates={a:{} for a in rt.ARMS}
                for case,future in jobs.items():
                    value=future.result();predictions[case]=value
                    for arm in rt.ARMS:
                        for feedback in value[arm]['feedback']:
                            cell=updates[arm].setdefault(feedback['key'],[0,0]);cell[0]+=feedback['used_novel_source'];cell[1]+=1
                for arm in rt.ARMS:
                    parent=rt.digest(policies[arm]);updated=policies[arm].copy()
                    for key,(yes,n) in updates[arm].items():
                        y,total=updated.get(key,(0,0));updated[key]=(y+yes,total+n)
                    policies[arm]=updated;lineage.append(dict(arm=arm,through=len(predictions),parent=parent,successor=rt.digest(updated),feedback=updates[arm]))
                rt.save(out/'POLICIES_PROGRESS.json',policies);rt.save(out/'LINEAGE_PROGRESS.json',lineage)
                progress=dict(completed=len(predictions),scheduled=117,stopped=gate.stop,**usage(out));rt.save(out/'PROGRESS.json',progress);print(rt.canonical(progress),flush=True)
    except Exception as exc:fatal=type(exc).__name__;gate.stop=True
    finally:
        for row in rows:
            path=out/'cases'/row['case']/'PREDICTION.json'
            if row['case'] not in predictions and path.exists():predictions[row['case']]=load(path)
        rt.save(out/'PREDICTIONS.json',predictions);rt.save(out/'LINEAGE.json',lineage);rt.save(out/'POLICIES_FINAL.json',policies)
        rt.save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','LINEAGE.json','POLICIES_FINAL.json')})
        summary=dict(scheduled=117,processed=len(predictions),unprocessed=117-len(predictions),stopped=gate.stop,error=fatal,
            charged_prefix_calls=1053,charged_prefix_tokens=manifest['known_prefix_tokens'],**usage(out))
        rt.save(out/'SUMMARY.json',summary);print(rt.canonical(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    (prepare if args.phase=='prepare' else live)(args.out)
