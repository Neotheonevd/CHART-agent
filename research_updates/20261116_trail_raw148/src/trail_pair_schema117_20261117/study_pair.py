"""Bounded matched schema repair: 936 charged cache responses + <=234 new calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'trail_collaborator117_20261117'))
from runtime import *
from pair_schema_candidate import build_fixed,NEW_SCHEMA
from study import usage

BASELINE=ROOT/'runs/trail_collaborator117_20261117_01'
ELIGIBLE=(('shared_draft',0),('shared_local',0),('shared_local',1),('shared_local',2),
    ('full',0),('local_control',0),('local_control',1),('local_control',2))


def check_slot(relative,request_hash,entries,cases,body):
    if relative in entries:
        if request_hash!=entries[relative]['request_hash']:raise ValueError('Frozen cache request changed; no fallback dispatch')
        return 'cache'
    parts=Path(relative).parts
    if len(parts)!=4 or parts[0]!='cases' or parts[1] not in cases or parts[2]!='full' or parts[3] not in ('call_01','call_02'):
        raise ValueError('Only full comparison/final may issue fresh requests')
    if parts[3]=='call_01' and NEW_SCHEMA not in body['messages'][0]['content']:raise ValueError('Schema candidate not applied')
    return 'new'


def prepare(out):
    rt=build_fixed();out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    seal=load(BASELINE/'FROZEN.json');assert all(sha(BASELINE/name)==pin for name,pin in seal.items())
    assert load(BASELINE/'OFFLINE_AUDIT.json')['passed'] and load(BASELINE/'OFFLINE_REPLAY_AUDIT.json')['passed']
    rows=load(BASELINE/'COHORT.json');assert len(rows)==117
    shutil.copyfile(BASELINE/'COHORT.json',out/'COHORT.json');shutil.copytree(BASELINE/'public',out/'public')
    shutil.copyfile(BASELINE/'HISTORICAL_UNKNOWN_HASHES.json',out/'HISTORICAL_UNKNOWN_HASHES.json')
    entries={};keys=set();prior_tokens=0
    for row in rows:
        for leaf,index in ELIGIBLE:
            relative=f'cases/{row["case"]}/{leaf}/call_{index:02d}';folder=BASELINE/relative
            request=load(folder/'REQUEST.json');result=load(folder/'RESULT.json');ledger=load(folder/'api.json')
            assert ledger['calls']==1 and len(ledger['receipts'])==1 and not ledger['unknown_reserved_tokens']
            receipt=ledger['receipts'][0];body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(request)
            key=rt.digest(body);assert receipt['status']=='COMPLETE' and receipt['request_hash']==key and key not in keys
            assert receipt['reserved_tokens']==reserve and receipt['parsed_response_hash']==rt.digest(result)
            wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256']
            assert load(wire)['usage']['total_tokens']==ledger['used_tokens']
            keys.add(key);prior_tokens+=ledger['used_tokens']
            entries[relative]=dict(request_hash=key,logical_tokens=ledger['used_tokens'],
                files={name:sha(folder/name) for name in ('REQUEST.json','RESULT.json','api.json',receipt['wire_response_file'])})
    assert len(entries)==len(keys)==936
    manifest=dict(parent=str(BASELINE.resolve()),parent_prediction_sha256=sha(BASELINE/'PREDICTIONS.json'),
        parent_protocol_sha256=sha(BASELINE/'PROTOCOL.json'),entries=entries,physical_equivalent_prefix=936,known_prefix_tokens=prior_tokens)
    save(out/'CACHE_MANIFEST.json',manifest)
    base_protocol=load(BASELINE/'PROTOCOL.json');sources={}
    for rel,pin in base_protocol['source_pins'].items():
        assert sha(UPSTREAM/rel)==pin['sha256'];sources[str(UPSTREAM/rel)]=pin['sha256']
    for name in ('runtime.py','study.py','pair_schema_candidate.py','test_pair_schema.py'):
        path=LOCAL/name;sources[str(path)]=sha(path)
    for name in ('common.py','transport.py'):
        path=LOCAL.parent/'trail_full148_20261116'/name;sources[str(path)]=sha(path)
    for path in HERE.glob('*.py'):sources[str(path)]=sha(path)
    for index,(path,pin) in enumerate(sources.items()):
        target=out/'code_snapshot'/f'{index:02d}_{Path(path).name}';target.parent.mkdir(exist_ok=True);target.write_bytes(Path(path).read_bytes())
    protocol=dict(n=117,scope='Matched schema repair on the same already development-exposed117GAIA. No pristine holdout claim.',
        parent=str(BASELINE.resolve()),parent_seal_sha256=sha(BASELINE/'FROZEN.json'),parent_protocol_sha256=sha(BASELINE/'PROTOCOL.json'),
        cohort_sha256=sha(out/'COHORT.json'),cache_manifest_sha256=sha(out/'CACHE_MANIFEST.json'),code=sources,
        historical_unknown_hashes_sha256=sha(out/'HISTORICAL_UNKNOWN_HASHES.json'),
        arms=['full_schema_fixed','frozen_full','unchanged_local_control'],primary='Official macro joint fixedfull minus originalfrozenfull, all117 scheduled. Report paired endpoint activation separately fromaccuracy.',
        change='Only full preserved-local comparison JSON schema adds relation_id:null plus exactexistingrelationID/null instruction. Original relation expert,Reader guards,finaleditvalidator,promptselsewhere unchanged.',
        max_new_calls=234,charged_prefix_calls=936,equivalent_call_cap=1170,equivalent_known_plus_reserved_cap=30000000,
        charged_prefix_tokens=prior_tokens,per_arm=dict(logical_calls=7,known_plus_reserved_tokens=360000,read_slots=32),
        model='deepseek-flash',response_format='json_object',thinking='disabled',temperature=0,max_output_tokens=4096,timeout_seconds=120,block=8,
        cache='Only8 eligible source calls percase are admissible. Full comparison/final excluded. Every cached response hashes source request/result/ledger/wire, is exact-body matched, and incurs full logical tokens/call charges. Any unexpected cache miss stops before network, never pays for a fallback.',
        global_cost='Prefix936 previous completed calls are counted against original1170-equivalent cap, and their tokens against30M. Newphysical usage reported separately. Same-response coupling is deliberate; this does not replicate an independent fresh117 run.',
        policies='Same emptyseed and block8onlineupdate. New fullpolicy may diverge because ofnew readfeedback. Localcontrol should remain request/prediction/policyidentical; audit this.',
        decision='Do notdeclaregraphuseful from activation alone. Keepall117 and failures. If pairbranchstillinactive diagnoseinterface withoutclaimingsemanticfailure. If activebutnoaccuracygain preserve negative andinspectdistinctviolation evidence beforemorecalls.',
        labels='Candidate derived from previousrun labels/activation diagnosis; no new scoringlabels inprepare/live. Freeze allcandidatepredictions before scoring. No outcome-based sample selection.',
        stop='First UNKNOWN/contextreject/overrun/IOfailure orcachemismatch stops subsequentdispatch, inflight siblingsfinish. No automaticretry orrestart.',actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=rt.digest(protocol)))
    print(rt.canonical(dict(prepared=117,cached_responses=936,charged_prefix_tokens=prior_tokens,max_new_calls=234,new_calls=0)))


def make_gate(rt,out,manifest,rows):
    entries=manifest['entries'];parent=Path(manifest['parent']);cases={r['case'] for r in rows}
    class CacheBoundary(rt.StrictGate):
        def generate(self,folder,request,output=4096):
            body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request);key=rt.digest(body)
            try:
                mode=check_slot(folder.relative_to(out).as_posix(),key,entries,cases,body)
                if mode=='cache' and key not in self.bank:raise ValueError('Frozen response missing from cache bank')
            except Exception:
                self.stop=True;raise
            return super().generate(folder,request,output)
    gate=CacheBoundary(out)
    for rel,item in entries.items():
        folder=parent/rel
        for name,pin in item['files'].items():assert sha(folder/name)==pin
        gate.bank[item['request_hash']]=(load(folder/'RESULT.json'),item['logical_tokens'],str(folder.resolve()))
    gate.prefix=dict(physical_calls=manifest['physical_equivalent_prefix'],known_tokens=manifest['known_prefix_tokens'],reserved_tokens=0,source=str(parent))
    rt.save(out/'GLOBAL_LEDGER.json',dict(physical_calls=0,known_tokens=0,reserved_or_inflight_tokens=0,new_unknowns=0,recovery_prefix_cost=gate.prefix,stopped=False))
    return gate


def live(out):
    rt=build_fixed(unknown_hashes=load(out/'HISTORICAL_UNKNOWN_HASHES.json'));protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json')
    assert rt.digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'];assert len(rows)==117
    for path,pin in protocol['code'].items():assert sha(path)==pin
    assert sha(out/'COHORT.json')==protocol['cohort_sha256'] and sha(out/'CACHE_MANIFEST.json')==protocol['cache_manifest_sha256']
    assert sha(out/'HISTORICAL_UNKNOWN_HASHES.json')==protocol['historical_unknown_hashes_sha256']
    assert sha(BASELINE/'FROZEN.json')==protocol['parent_seal_sha256']
    manifest=load(out/'CACHE_MANIFEST.json');assert sha(BASELINE/'PREDICTIONS.json')==manifest['parent_prediction_sha256']
    for row in rows:assert sha(out/row['file'])==row['sha256']
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    gate=make_gate(rt,out,manifest,rows);predictions={};policies={a:{} for a in rt.ARMS};lineage=[];fatal=None
    def execute_case(row):
        result=rt.case_run(out,row,gate,policies,preserve_local=True);rt.save(out/'cases'/row['case']/'PREDICTION.json',result);return result
    try:
        with ThreadPoolExecutor(max_workers=8) as workers:
            for start in range(0,117,8):
                if gate.stop:break
                jobs={row['case']:workers.submit(execute_case,row) for row in rows[start:start+8]};updates={a:{} for a in rt.ARMS}
                for case,future in jobs.items():
                    value=future.result();predictions[case]=value
                    for arm in rt.ARMS:
                        for feedback in value[arm]['feedback']:
                            slot=updates[arm].setdefault(feedback['key'],[0,0]);slot[0]+=feedback['used_novel_source'];slot[1]+=1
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
            charged_prefix_calls=936,charged_prefix_tokens=manifest['known_prefix_tokens'],**usage(out))
        rt.save(out/'SUMMARY.json',summary);print(rt.canonical(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:live(args.out)
