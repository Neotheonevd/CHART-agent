"""Explicit pre-scoring recovery amendment, one never-dispatched shard only.

HTTP500 is retained as UNKNOWN, including its reservation. It is never resent.
One metadata-only probe may establish endpoint reachability. It does not prove
inference recovery or resolve billing. Another uncertainty ends this shard.
"""
import shutil
import urllib.request
from study import *


def prepare(parent,out):
    assert not (parent/'SCORES.json').exists() and not (parent/'MERGE_PROVENANCE.json').exists()
    frozen=load(parent/'PREDICTIONS_FROZEN.json');assert digest(frozen['predictions'])==frozen['sha256']
    summary=load(parent/'SUMMARY.json');assert summary['attempted']==80 and summary['unattempted']==48 and summary['stopped']==1
    unknown=next(r for r in frozen['predictions'] if r['status']=='stopped')
    receipt=load(parent/unknown['case']/'api.json')['receipts'][0]
    assert receipt['status']=='UNKNOWN' and receipt.get('http_status')==500
    attempted={r['case'] for r in frozen['predictions']};rows=[r for r in load(parent/'COHORT.json') if r['case'] not in attempted]
    assert len(rows)==48 and all(not (parent/r['case']/'api.json').exists() for r in rows)
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    save(out/'COHORT.json',rows)
    for row in rows:
        target=out/row['case'];target.mkdir();shutil.copyfile(parent/row['case']/'REQUEST.json',target/'REQUEST.json')
    amendment=dict(reason='One completed HTTP500 with no response usage/id is conservatively UNKNOWN. One explicit pre-scoring recovery amendment, with a metadata health probe, for only48 never-dispatched requests. No inference/method/prompt/scoring/cohort change.',
        parent=str(parent.resolve()),parent_protocol_sha256=sha(parent/'PROTOCOL.json'),parent_seal_sha256=sha(parent/'PREDICTIONS_FROZEN.json'),
        raw_owner_seal_sha256=sha(parent/'RAW_OWNER_FROZEN.json'),unknown_case_excluded=unknown['case'],
        carried_unknown_reserved_tokens=summary['unknown_reserved_tokens'],carried_rejected_unmetered_reserved_tokens=summary['rejected_unmetered_reserved_tokens'],
        carried_known_tokens=summary['known_tokens'],cohort_sha256=sha(out/'COHORT.json'),n=48,max_calls=48,max_inflight=2,
        new_max_reserved_tokens=sum(r['new_reservation'] for r in rows),code_sha256=sha(Path(__file__)),
        policy='Changes original no-continuation procedure explicitly, before candidate scoring. Preserve initial80 seal and all128 denominator. Never resend UNKNOWN. Stop on any new uncertainty; no third shard. A metadata200 is reachability only, not inference/billing resolution.',
        candidate_labels_read=False,actual_cost_cny=None)
    save(out/'AMENDMENT_FROZEN.json',dict(sha256=digest(amendment),amendment=amendment))
    (out/'recover_unattempted.py').write_bytes(Path(__file__).read_bytes())
    print(canonical(dict(prepared=48,unknown_case_excluded=unknown['case'],new_model_calls=0)))


def probe(out):
    assert not (out/'HEALTH_PROBE.json').exists();configure();key=os.environ['DEEPSEEK_API_KEY']
    request=urllib.request.Request('https://api.deepseek.com/models',headers={'Authorization':'Bearer '+key},method='GET')
    result=dict(method='GET',endpoint='https://api.deepseek.com/models',inference_calls=0,started_unix=time.time())
    try:
        with urllib.request.urlopen(request,timeout=30) as response:
            value=json.loads(response.read(1000000));result.update(http_status=response.status,
                expected_model_listed=any(r.get('id')=='deepseek-flash' for r in value.get('data',[]) if isinstance(r,dict)))
    except Exception as exc:result.update(error_type=type(exc).__name__)
    result['finished_unix']=time.time();save(out/'HEALTH_PROBE.json',result);print(canonical(result))


def live(out):
    frozen=load(out/'AMENDMENT_FROZEN.json');amendment=frozen['amendment'];assert digest(amendment)==frozen['sha256']
    assert sha(Path(__file__))==amendment['code_sha256']
    health=load(out/'HEALTH_PROBE.json');assert health.get('http_status')==200 and health.get('expected_model_listed')
    parent=Path(amendment['parent']);assert not (parent/'SCORES.json').exists()
    for file,pin in (('PROTOCOL.json','parent_protocol_sha256'),('PREDICTIONS_FROZEN.json','parent_seal_sha256'),('RAW_OWNER_FROZEN.json','raw_owner_seal_sha256')):
        assert sha(parent/file)==amendment[pin]
    for path,pin in load(parent/'PROTOCOL.json')['code'].items():assert sha(path)==pin
    rows=load(out/'COHORT.json');assert len(rows)==48 and sha(out/'COHORT.json')==amendment['cohort_sha256']
    for row in rows:
        assert not (parent/row['case']/'api.json').exists()
        assert sha(out/row['case']/'REQUEST.json')==row['new_request_sha256'] and sha(DATA/row['path'])==row['input_sha256']
    configure()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    stop=threading.Event();records=[];error=None
    def completed(record):
        records.append(record);save(out/'PROGRESS.json',dict(completed=len(records),scheduled=48,stop_dispatch=stop.is_set(),latest_case=record['case']))
        print(canonical(dict(completed=len(records),case=record['case'],status=record['status'],known_tokens=record['known_tokens'])),flush=True)
    try:bounded_groups(rows,lambda row,event:run_case(row,out,event),completed,stop,2)
    except Exception as exc:error=type(exc).__name__;stop.set()
    finally:
        records=recover_records(rows,out);save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(records),predictions=records))
        summary=dict(scheduled=48,attempted=len(records),parsed=sum(r['status']=='parsed' for r in records),
            complete_invalid=sum(r['status']=='complete_invalid' for r in records),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in records),
            stopped=sum(r['status']=='stopped' for r in records),unattempted=48-len(records),error=error,dispatch_stopped=stop.is_set(),**usage(out))
        save(out/'SUMMARY.json',summary);print(canonical(summary))


def assemble(shard,out):
    frozen=load(shard/'AMENDMENT_FROZEN.json');amendment=frozen['amendment'];assert digest(amendment)==frozen['sha256']
    parent=Path(amendment['parent']);assert sha(parent/'PREDICTIONS_FROZEN.json')==amendment['parent_seal_sha256']
    assert not (parent/'SCORES.json').exists() and not (shard/'SCORES.json').exists()
    first=load(parent/'PREDICTIONS_FROZEN.json');second=load(shard/'PREDICTIONS_FROZEN.json')
    assert all(digest(v['predictions'])==v['sha256'] for v in (first,second))
    assert not ({r['case'] for r in first['predictions']}&{r['case'] for r in second['predictions']})
    rows=load(parent/'COHORT.json');second_cases={r['case'] for r in load(shard/'COHORT.json')}
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    for row in rows:shutil.copytree((shard if row['case'] in second_cases else parent)/row['case'],out/row['case'])
    for file in ('COHORT.json','EXCLUDED_DEVELOPMENT.json','RAW_OWNER_FROZEN.json'):shutil.copyfile(parent/file,out/file)
    shutil.copytree(parent/'code_snapshot',out/'code_snapshot');shutil.copyfile(Path(__file__),out/'code_snapshot/recover_unattempted.py')
    lookup={r['case']:r for r in first['predictions']+second['predictions']};records=[lookup[r['case']] for r in rows if r['case'] in lookup]
    save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(records),predictions=records))
    protocol=load(parent/'PROTOCOL.json');protocol['transport_recovery_amendment']=amendment
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    save(out/'MERGE_PROVENANCE.json',dict(parent=str(parent),shard=str(shard.resolve()),first_seal_sha256=sha(parent/'PREDICTIONS_FROZEN.json'),
        second_seal_sha256=sha(shard/'PREDICTIONS_FROZEN.json'),amendment_sha256=sha(shard/'AMENDMENT_FROZEN.json'),
        health_probe=load(shard/'HEALTH_PROBE.json'),new_calls_in_assembly=0))
    summary=dict(scheduled=128,attempted=len(records),parsed=sum(r['status']=='parsed' for r in records),
        complete_invalid=sum(r['status']=='complete_invalid' for r in records),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in records),
        stopped=sum(r['status']=='stopped' for r in records),unattempted=128-len(records),error='Original HTTP500 remains UNKNOWN',**usage(out))
    save(out/'SUMMARY.json',summary);print(canonical(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','probe','live','assemble']);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--parent',type=Path);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.parent,args.out)
    elif args.phase=='probe':probe(args.out)
    elif args.phase=='live':live(args.out)
    else:assemble(args.parent,args.out)
