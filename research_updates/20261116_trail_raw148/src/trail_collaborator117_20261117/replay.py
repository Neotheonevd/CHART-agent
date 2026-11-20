"""Replay the unchanged upstream algorithm on recorded responses, no network.

Checks every generated request against its actual saved request and requires
the same final reports, Reader queries, accepted edits and policy lineage.
Runtime error strings are not treated as new predictions or correctness.
"""
from analyze import *


def replay(out):
    rt=build();seal=load(out/'FROZEN.json');assert all(sha(out/name)==pin for name,pin in seal.items())
    rows=load(out/'COHORT.json');actual=load(out/'PREDICTIONS.json');replay_root=out/'OFFLINE_REPLAY';replay_root.mkdir(exist_ok=False)
    ns=rt.case_run.__globals__;checked=[];failures=[]
    class RecordedModel:
        def __init__(self,gate,folder,calls=24,token_cap=600000):
            self.folder=folder;self.calls=0;self.used_tokens=0;self.unknown_reserved_tokens=0
            self.max_calls=calls;self.cap=token_cap
        def generate(self,request):
            _,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(request)
            if self.calls>=self.max_calls or self.used_tokens+reserve>self.cap:raise RuntimeError('Recorded budget boundary')
            folder=out/self.folder.relative_to(replay_root)/('call_%02d'%self.calls)
            if not (folder/'REQUEST.json').exists():raise RuntimeError('Recorded model stopped before dispatch')
            self.calls+=1
            assert load(folder/'REQUEST.json')==request,'Replayed request differs: '+str(folder.relative_to(out))
            checked.append(folder.relative_to(out).as_posix())
            if (folder/'CACHE.json').exists():
                cost=load(folder/'CACHE.json');self.used_tokens+=cost['logical_tokens']
            elif (folder/'api.json').exists():
                cost=load(folder/'api.json');self.used_tokens+=cost['used_tokens'];self.unknown_reserved_tokens+=cost['unknown_reserved_tokens']
            if (folder/'RESULT.json').exists():return deepcopy(load(folder/'RESULT.json'))
            raise ValueError('Recorded unsuccessful response; no network replay')
    ns['Model']=RecordedModel
    policies={a:{} for a in rt.ARMS};lineage=[];processed=0
    for start in range(0,117,8):
        updates={a:{} for a in rt.ARMS};block_rows=[r for r in rows[start:start+8] if r['case'] in actual]
        if not block_rows:break
        for row in block_rows:
            replay_row=dict(row,file=str((out/row['file']).resolve()))
            value=rt.case_run(replay_root,replay_row,SimpleNamespace(),policies,preserve_local=True);processed+=1
            for arm in ARMS:
                expected=actual[row['case']][arm];received=value[arm]
                if received['prediction']!=expected['prediction']:failures.append(dict(case=row['case'],arm=arm,field='prediction'))
                for key in ('logical_calls','tokens','reserved','reader_slots','novel_reads','edits','feedback','policy_version'):
                    if expected.get(key)!=received.get(key):failures.append(dict(case=row['case'],arm=arm,field=key))
            for arm in rt.ARMS:
                for feedback in value[arm]['feedback']:
                    slot=updates[arm].setdefault(feedback['key'],[0,0]);slot[0]+=feedback['used_novel_source'];slot[1]+=1
            for leaf in ('shared_local','full','local_control'):
                original=out/'cases'/row['case']/leaf/'PROCESS.json';reconstructed=replay_root/'cases'/row['case']/leaf/'PROCESS.json'
                if original.exists():
                    a=load(original);b=load(reconstructed)
                    for key in ('relations','comparisons','reads','edits'):
                        if a[key]!=b[key]:failures.append(dict(case=row['case'],arm=leaf,field='process.'+key))
        for arm in rt.ARMS:
            parent=rt.digest(policies[arm]);updated=policies[arm].copy()
            for key,(yes,n) in updates[arm].items():
                y,total=updated.get(key,(0,0));updated[key]=(y+yes,total+n)
            policies[arm]=updated
            lineage.append(dict(arm=arm,through=processed,parent=parent,successor=rt.digest(updated),feedback=updates[arm]))
    lineage_agrees=lineage==load(out/'LINEAGE.json');policy_agrees=rt.digest(policies)==rt.digest(load(out/'POLICIES_FINAL.json'))
    evidence=dict(passed=not failures and lineage_agrees and policy_agrees,processed=processed,exact_requests_checked=len(checked),
        failures=failures,lineage_agrees=lineage_agrees,final_policies_agree=policy_agrees,new_model_calls=0,
        method='No-network response replay of pinned originalfunctions, not an independent accuracy experiment.',checked_requests=checked)
    save(out/'OFFLINE_REPLAY_AUDIT.json',evidence);assert evidence['passed'],'Inspect replay mismatch; do not call the run verified'
    print(rt.canonical({k:v for k,v in evidence.items() if k!='checked_requests'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();replay(args.out)
