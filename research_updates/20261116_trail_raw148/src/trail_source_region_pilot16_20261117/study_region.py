"""One-step source-region assay at16 previously frozen decision snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile
TASK=Path(__file__).resolve().parent
sys.path.insert(0,str(TASK.parent/'trail_source_regions_20261117'))
from region_candidate import annotate,SOURCE_INSTRUCTION,bind_regions
sys.path.insert(0,str(TASK.parent/'trail_collaborator117_20261117'))
from pair_schema_candidate import *
from study import usage
sys.path.insert(0,str(TASK.parent/'trail_bound_source117_20261117'))
from study_bound import verify_origin,ORIGINS,ELIGIBLE

PARENT=ROOT/'runs/trail_pair_schema117_20261117_01'
PREVIEW=ROOT/'runs/trail_source_region_preview117_20261117_01'
BOUND_RUN=ROOT/'runs/trail_bound_source117_20261117_01'
TOKEN_CAP=4100000


def snapshot_policies(rt,rows):
    lineage=load(PARENT/'LINEAGE.json');snapshots={};policies={a:{} for a in rt.ARMS}
    for start in range(0,117,8):
        for row in rows[start:start+8]:snapshots[row['case']]=copy.deepcopy(policies)
        through=min(start+8,117);updates=[r for r in lineage if r['through']==through]
        assert len(updates)==2
        for record in updates:
            arm=record['arm'];assert rt.digest(policies[arm])==record['parent']
            for key,(yes,n) in record['feedback'].items():
                y,total=policies[arm].get(key,(0,0));policies[arm][key]=(y+yes,total+n)
            assert rt.digest(policies[arm])==record['successor']
    assert rt.digest(policies)==rt.digest(load(PARENT/'POLICIES_FINAL.json'))
    return snapshots


def source_folder(item,relative):
    root=ORIGINS[item['origin']].resolve();path=(root/relative).resolve();assert path.is_relative_to(root/'cases')
    return path


def slot(relative,key,manifest):
    entries=manifest['entries']
    if relative in entries:
        if key!=entries[relative]['request_hash']:raise ValueError('Cached request mismatch; no fallback')
        return 'cache'
    if relative in manifest['new_requests'] and key==manifest['new_requests'][relative]['request_hash']:return 'new'
    raise ValueError('Unscheduled or changed request blocked before network')


def replay_snapshots(out,actual=False):
    rt=build_fixed();rows=load(out/'COHORT.json');policies=load(out/'FIXED_POLICIES.json');checked=[]
    expected=load(out/'PREDICTIONS.json') if actual else load(PARENT/'PREDICTIONS.json')
    base=out if actual else PARENT
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        target=Path(tmp).resolve();assert target.is_relative_to(ROOT/'runs')
        class RecordedModel:
            def __init__(self,gate,folder,calls=24,token_cap=600000):
                self.folder=folder;self.calls=0;self.used_tokens=0;self.unknown_reserved_tokens=0;self.cap=token_cap;self.max_calls=calls
            def generate(self,request):
                rel=(self.folder/('call_%02d'%self.calls)).relative_to(target);old=PARENT/rel
                assert load(old/'REQUEST.json')==request,'Frozen currentpolicy does not reproduce old request'
                if actual and rel.parts[-2:]==('full','call_02'):request=load(out/'requests'/f'{rel.parts[1]}.json')
                _,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(request)
                if self.calls>=self.max_calls or self.used_tokens+reserve>self.cap:raise RuntimeError('Recorded budget stop')
                self.calls+=1;folder=base/rel;assert load(folder/'REQUEST.json')==request
                checked.append(rel.as_posix())
                if (folder/'CACHE.json').exists():self.used_tokens+=load(folder/'CACHE.json')['logical_tokens']
                else:
                    cost=load(folder/'api.json');self.used_tokens+=cost['used_tokens'];self.unknown_reserved_tokens+=cost['unknown_reserved_tokens']
                if not (folder/'RESULT.json').exists():raise ValueError('Recorded unsuccessful result; no retry')
                return copy.deepcopy(load(folder/'RESULT.json'))
        rt.case_run.__globals__['Model']=RecordedModel
        failures=[]
        for row in rows:
            if actual and row['case'] not in expected:continue
            value=rt.case_run(target,dict(row,file=str((out/row['file']).resolve())),SimpleNamespace(),policies[row['case']],preserve_local=True)
            for arm in ('draft','local_floor','full','local_control'):
                # Error messages differ across offline/live boundary; their predictions must still agree.
                a=copy.deepcopy(value[arm]);b=copy.deepcopy(expected[row['case']][arm]);a.pop('error',None);b.pop('error',None)
                if rt.digest(a)!=rt.digest(b):failures.append(dict(case=row['case'],arm=arm))
            for leaf in ('shared_local','full','local_control'):
                original=base/'cases'/row['case']/leaf/'PROCESS.json'
                if original.exists():
                    a=load(original);b=load(target/'cases'/row['case']/leaf/'PROCESS.json')
                    for field in ('relations','comparisons','reads','edits'):
                        if a[field]!=b[field]:failures.append(dict(case=row['case'],arm=leaf,field=field))
        evidence=dict(passed=not failures,scheduled=16,exact_requests_checked=len(checked),failures=failures,
            new_model_calls=0,method='No-network original-case-function replay at frozen per-case policy snapshots.',actual_candidate=actual)
        save(out/('OFFLINE_REPLAY_AUDIT.json' if actual else 'PARENT_REPLAY_PREFLIGHT.json'),evidence)
        assert evidence['passed'];return evidence


def verify(out):
    rt=build_fixed();p=load(out/'PROTOCOL.json');m=load(out/'CACHE_MANIFEST.json');rows=load(out/'COHORT.json')
    assert rt.digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for path,pin in p['code'].items():assert sha(path)==pin
    assert set(p['code'].values())<={sha(f) for f in (out/'code_snapshot').glob('*.py')}
    for filename,pin in p['frozen_inputs'].items():assert sha(out/filename)==pin
    assert sha(PREVIEW/'PREVIEW.json')==p['preview_sha256'] and sha(PARENT/'FROZEN.json')==p['parent_seal_sha256']
    for name,pin in load(PARENT/'FROZEN.json').items():assert sha(PARENT/name)==pin
    expected={f'cases/{r["case"]}/{leaf}/call_{index:02d}' for r in rows for leaf,index in ELIGIBLE}
    assert set(m['entries'])==expected and len(expected)==144
    assert set(m['new_requests'])=={f'cases/{r["case"]}/full/call_02' for r in rows}
    total=0;keys=set()
    for rel,item in m['entries'].items():
        assert item['origin']==('schema_fixed' if rel.endswith('/full/call_01') else 'original')
        verify_origin(rt,source_folder(item,rel),item);total+=item['logical_tokens'];keys.add(item['request_hash'])
    assert len(keys)==144 and total==p['charged_prefix_tokens']==m['known_prefix_tokens']
    for row in rows:
        assert sha(out/row['file'])==row['sha256'] and sha(DATA/row['path'])==row['input_sha256']
        prefix=sum(item['logical_tokens'] for rel,item in m['entries'].items() if rel.startswith(f'cases/{row["case"]}/') and '/local_control/' not in rel)
        assert prefix==row['prefix_known_tokens']
        req=load(out/'requests'/f'{row["case"]}.json');body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(req)
        rt.reject_gold(json.loads(req['messages'][1]['content']))
        assert rt.digest(body)==m['new_requests'][f'cases/{row["case"]}/full/call_02']['request_hash']
        assert row['prefix_known_tokens']+reserve<=360000
    assert total+sum(r['reservation'] for r in rows)<=TOKEN_CAP
    assert load(out/'PARENT_REPLAY_PREFLIGHT.json')['passed']
    return dict(passed=True,scheduled=16,cached_responses=144,new_calls=0,charged_prefix_tokens=total)


def prepare(out):
    rt=build_fixed();out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    preview=load(PREVIEW/'PREVIEW.json');assert sha(PREVIEW/'PREVIEW.json')==load(PREVIEW/'PREVIEW_FROZEN.json')['sha256']
    for path,pin in preview['code'].items():assert sha(path)==pin
    allrows=load(PARENT/'COHORT.json');by_id={r['case']:r for r in allrows};manifest_rows={r['case']:r for r in preview['cases']}
    selected=preview['pilot_cases'];assert len(selected)==len(set(selected))==16
    assert selected==[r['case'] for r in sorted(allrows,key=lambda r:rt.digest(dict(case=r['case'],seed=preview['selection_seed'])))[:16]]
    rows=[];entries={};new={}
    for case in selected:
        row=copy.deepcopy(by_id[case]);p=manifest_rows[case];assert p['pilot_selected']
        path=out/row['file'];path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PARENT/row['file'],path)
        req=load(PREVIEW/p['file']);assert sha(PREVIEW/p['file'])==p['request_sha256']
        events=load(path);regions=bind_regions(DATA/row['path'],events);process=load(PARENT/'cases'/case/'full/PROCESS.json')
        assert annotate(load(PARENT/'cases'/case/'full/call_02/REQUEST.json'),process['reads'],events,regions)==req
        save(out/'requests'/f'{case}.json',req);row.update(prefix_known_tokens=p['prefix_known_tokens'],reservation=p['reservation']);rows.append(row)
        for leaf,index in ELIGIBLE:
            rel=f'cases/{case}/{leaf}/call_{index:02d}';origin='schema_fixed' if (leaf,index)==('full',1) else 'original'
            entries[rel]=dict(origin=origin,**verify_origin(rt,ORIGINS[origin]/rel))
        new[f'cases/{case}/full/call_02']=dict(request_hash=p['prepared_hash'],file=f'requests/{case}.json')
    total=sum(i['logical_tokens'] for i in entries.values());save(out/'COHORT.json',rows)
    save(out/'CACHE_MANIFEST.json',dict(entries=entries,new_requests=new,known_prefix_tokens=total))
    policies=snapshot_policies(rt,allrows);save(out/'FIXED_POLICIES.json',{case:policies[case] for case in selected})
    shutil.copyfile(PARENT/'HISTORICAL_UNKNOWN_HASHES.json',out/'HISTORICAL_UNKNOWN_HASHES.json')
    replay_snapshots(out,actual=False)
    sources={**load(BOUND_RUN/'PROTOCOL.json')['code'],**preview['code']}
    for path in TASK.glob('*.py'):sources[str(path)]=sha(path)
    for index,(path,pin) in enumerate(sources.items()):
        assert sha(path)==pin;dest=out/'code_snapshot'/f'{index:02d}_{Path(path).name}';dest.parent.mkdir(exist_ok=True);dest.write_bytes(Path(path).read_bytes())
    inputs={name:sha(out/name) for name in ('COHORT.json','CACHE_MANIFEST.json','FIXED_POLICIES.json','HISTORICAL_UNKNOWN_HASHES.json','PARENT_REPLAY_PREFLIGHT.json')}
    inputs.update({f'requests/{case}.json':sha(out/'requests'/f'{case}.json') for case in selected})
    protocol=dict(n=16,parent=str(PARENT),preview_sha256=sha(PREVIEW/'PREVIEW.json'),parent_seal_sha256=sha(PARENT/'FROZEN.json'),
        code=sources,frozen_inputs=inputs,primary='Official macro joint annotatedfull minus frozen parentfull on the fixed16; allscheduled including failures.',
        change='Only exact quote source-field intervals/kind plus finalsystem provenance instruction. Original quote/handles/categories/pairlinks and original editor remain unchanged. Uses schema-fixed reference, not rejected bound-source.',
        selection_seed=preview['selection_seed'],max_new_calls=16,charged_prefix_calls=144,charged_prefix_tokens=total,
        equivalent_call_cap=160,equivalent_known_plus_reserved_cap=TOKEN_CAP,per_arm=dict(logical_calls=7,known_plus_reserved_tokens=360000,read_slots=32),
        accounting='Eachfullarm6prefix+1final. The unchangedlocalcontrol3slots percase are also reconstructed and charged, making9cached+1new percase. Prefixphysicalorigins verified; no doublebilling historicalcache. Parentfinal16 alreadyexistingresponses are comparator evidence, notnewcalls.',
        policy='Eachcase uses its original preblock parentpolicy, reconstructed fromoriginal lineage. No newcrosscaselearning; one-step conditional assay, not onlineRSI.',
        model='deepseek-flash',temperature=0,thinking='disabled',response_format='json_object',max_output_tokens=4096,timeout_seconds=120,workers=4,
        labels='No labels inprepare/live. All16 frompriorfrozenhashselection. Freezeallpredictions then officialscore.',
        expansion='Require strict positive macrojoint, no lost parentcorrectpair, sourcevalidation, and no absolute F1 or pairprecision reduction. Otherwise do notexpand or redraw. Allalreadydevelopment-exposed.',
        stop='FirstUNKNOWN/rejection/overrun/IOfailure/requestmismatch stops newdispatch; inflightfinish, no automaticretryorrestart.',actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=rt.digest(protocol)))
    save(out/'PREFLIGHT_AUDIT.json',verify(out));print(rt.canonical(load(out/'PREFLIGHT_AUDIT.json')))


def make_gate(rt,out):
    m=load(out/'CACHE_MANIFEST.json')
    class PinnedGate(rt.StrictGate):
        def generate(self,folder,request,output=4096):
            body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request);key=rt.digest(body)
            try:
                mode=slot(folder.relative_to(out).as_posix(),key,m)
                if mode=='cache' and key not in self.bank:raise ValueError('Missing frozen response')
            except Exception:self.stop=True;raise
            return super().generate(folder,request,output)
    gate=PinnedGate(out)
    for rel,item in m['entries'].items():
        origin=source_folder(item,rel);gate.bank[item['request_hash']]=(load(origin/'RESULT.json'),item['logical_tokens'],str(origin))
    gate.prefix=dict(physical_calls=144,known_tokens=m['known_prefix_tokens'],reserved_tokens=0,source='Explicit144physicalprefixorigins')
    rt.save(out/'GLOBAL_LEDGER.json',dict(physical_calls=0,known_tokens=0,reserved_or_inflight_tokens=0,new_unknowns=0,recovery_prefix_cost=gate.prefix,stopped=False))
    return gate


def live(out):
    verify(out);rt=build_fixed(unknown_hashes=load(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_calls=160,max_tokens=TOKEN_CAP)
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),started_unix=time.time()),f)
    gate=make_gate(rt,out);rows=load(out/'COHORT.json');policies=load(out/'FIXED_POLICIES.json');predictions={};fatal=None
    original_model=rt.Model
    class SnapshotModel(original_model):
        def generate(self,request):
            rel=(self.folder/('call_%02d'%self.calls)).relative_to(out)
            if load(PARENT/rel/'REQUEST.json')!=request:gate.stop=True;raise ValueError('Original snapshot request drifted')
            if rel.parts[-2:]==('full','call_02'):request=load(out/'requests'/f'{rel.parts[1]}.json')
            return super().generate(request)
    rt.case_run.__globals__['Model']=SnapshotModel
    def run_case(row):
        value=rt.case_run(out,row,gate,policies[row['case']],preserve_local=True);rt.save(out/'cases'/row['case']/'PREDICTION.json',value);return value
    try:
        with ThreadPoolExecutor(max_workers=4) as workers:
            for start in range(0,16,4):
                if gate.stop:break
                jobs={r['case']:workers.submit(run_case,r) for r in rows[start:start+4]}
                for case,future in jobs.items():predictions[case]=future.result()
                progress=dict(processed=len(predictions),scheduled=16,stopped=gate.stop,**usage(out));rt.save(out/'PROGRESS.json',progress);print(rt.canonical(progress),flush=True)
    except Exception as exc:fatal=type(exc).__name__;gate.stop=True
    finally:
        for row in rows:
            path=out/'cases'/row['case']/'PREDICTION.json'
            if row['case'] not in predictions and path.exists():predictions[row['case']]=load(path)
        rt.save(out/'PREDICTIONS.json',predictions)
        rt.save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','FIXED_POLICIES.json')})
        summary=dict(scheduled=16,processed=len(predictions),unprocessed=16-len(predictions),stopped=gate.stop,error=fatal,**usage(out))
        rt.save(out/'SUMMARY.json',summary);print(rt.canonical(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live','replay']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.phase=='replay':print(build_fixed().canonical(replay_snapshots(a.out,actual=True)))
    else:(prepare if a.phase=='prepare' else live)(a.out)
