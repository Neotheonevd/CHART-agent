"""One explicit transport-recovery shard, never resend an uncertain case.

The first frozen run stays immutable. A metadata-only health probe permits a
new finite shard of cases with NO prior journal. Outstanding reservations carry
forward. This is not a same-request retry or automatic restart loop. Labels
remain unopened until this final shard is sealed, including if it also stops.
"""
import argparse
import shutil
import time
import urllib.request
from common import *
from run_reference import OfficialProvider,parse_prediction


def prepare(parent,out):
    assert not (parent/'scoring_labels').exists(),'Freeze continuation before label access'
    summary=load(parent/'SUMMARY.json');assert summary['stopped']==1
    frozen=load(parent/'PREDICTIONS_FROZEN.json');assert digest(frozen['predictions'])==frozen['sha256']
    attempted={r['case'] for r in frozen['predictions']}
    unknown=next(r for r in frozen['predictions'] if r['status']=='stopped')
    receipt=load(parent/unknown['case']/'api.json')['receipts'][-1]
    assert receipt['status']=='UNKNOWN' and receipt['transport_reason_type']=='SSLEOFError'
    assert receipt.get('http_status') is None,'Not authorized to bypass auth/rate/server rejection'
    rows=[r for r in load(parent/'COHORT.json') if r['case'] not in attempted]
    assert len(rows)==summary['unattempted']==57
    for r in rows:assert not (parent/r['case']/'api.json').exists()
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    save(out/'COHORT.json',rows)
    for row in rows:
        target=out/row['case'];target.mkdir();shutil.copyfile(parent/row['case']/'REQUEST.json',target/'REQUEST.json')
    amendment=dict(reason='A single SSLEOF transport disconnect ended the original run. Freeze exactly the57 never-dispatched inputs before labels, probe read-only models endpoint once, and permit one new bounded shard. No automatic resend/recovery loop.',
        parent=str(parent.resolve()),parent_protocol_sha256=sha(parent/'PROTOCOL.json'),parent_seal_sha256=sha(parent/'PREDICTIONS_FROZEN.json'),
        unknown_case_excluded=unknown['case'],carried_unknown_reserved_tokens=summary['unknown_reserved_tokens'],
        carried_rejected_unmetered_reserved_tokens=summary['rejected_unmetered_reserved_tokens'],carried_known_tokens=summary['known_tokens'],
        cohort_sha256=sha(out/'COHORT.json'),n=57,max_physical_calls=57,max_reserved_tokens=sum(r['reservation_tokens'] for r in rows),
        inference_code_sha256=sha(Path(__file__)),same_model_prompt_and_options=True,
        rules='Metadata HTTP200 establishes reachability only, not prior billing resolution. Original uncertain request remains unknown and a scored miss. New uncertainty stops this final shard. No third shard is planned. No processed labels read until final seal.',
        actual_cost_cny=None)
    save(out/'AMENDMENT_FROZEN.json',dict(sha256=digest(amendment),amendment=amendment))
    print(canonical(dict(prepared=57,excluded_unknown_case=unknown['case'],model_calls=0)))


def probe(out):
    assert not (out/'HEALTH_PROBE.json').exists()
    configure();started=time.time();key=os.environ['DEEPSEEK_API_KEY']
    request=urllib.request.Request('https://api.deepseek.com/models',headers={'Authorization':'Bearer '+key},method='GET')
    result=dict(endpoint='https://api.deepseek.com/models',method='GET',inference_calls=0,started_unix=started)
    try:
        with urllib.request.urlopen(request,timeout=30) as response:
            body=json.loads(response.read(1000000));result.update(http_status=response.status,
                expected_model_listed=any(r.get('id')=='deepseek-flash' for r in body.get('data',[]) if isinstance(r,dict)))
    except Exception as exc:result.update(error_type=type(exc).__name__)
    result['finished_unix']=time.time();save(out/'HEALTH_PROBE.json',result);print(canonical(result))


def live(out):
    frozen=load(out/'AMENDMENT_FROZEN.json');amendment=frozen['amendment'];assert digest(amendment)==frozen['sha256']
    assert sha(Path(__file__))==amendment['inference_code_sha256']
    health=load(out/'HEALTH_PROBE.json');assert health.get('http_status')==200 and health.get('expected_model_listed')
    parent=Path(amendment['parent']);protocol=load(parent/'PROTOCOL.json');rows=load(out/'COHORT.json')
    assert sha(parent/'PROTOCOL.json')==amendment['parent_protocol_sha256'] and sha(parent/'PREDICTIONS_FROZEN.json')==amendment['parent_seal_sha256']
    assert sha(out/'COHORT.json')==amendment['cohort_sha256'] and not (parent/'scoring_labels').exists()
    for name,pin in protocol['code'].items():assert sha(HERE/name)==pin
    for row in rows:
        assert sha(out/row['case']/'REQUEST.json')==row['request_sha256'] and not (parent/row['case']/'api.json').exists()
        assert sha(DATA/row['path'])==row['input_sha256']
    configure()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    records=[];error=None
    try:
        for row in rows:
            folder=out/row['case'];provider=OfficialProvider(HTTPConfig(base_url=protocol['endpoint'],model=protocol['model'],dry_run=False,
                max_calls=1,max_total_tokens=protocol['max_reserved_tokens_per_case'],max_output_tokens=8000,timeout_seconds=300,
                journal_path=str(folder/'api.json'),response_mode='plain_text',retain_response_body=True))
            record=dict(case=row['case'],status='not_dispatched',prediction=None)
            try:
                raw=provider.generate(load(folder/'REQUEST.json'));save(folder/'RESULT.json',raw)
                text=raw['text'];(folder/'RAW_MODEL_OUTPUT.txt').write_text(text,encoding='utf-8')
                prediction=parse_prediction(text);save(folder/'PREDICTION.json',prediction);record.update(status='parsed',prediction=prediction)
            except Exception as exc:
                status=provider.receipts[-1]['status'] if provider.receipts else 'not_dispatched'
                record.update(status={'COMPLETE':'complete_invalid','REJECTED_INPUT_LIMIT':'input_limit_rejected'}.get(status,'stopped'),request_status=status,error_type=type(exc).__name__)
                save(folder/'ERROR.json',dict(error_type=type(exc).__name__,request_status=status,retry=False))
            record.update(physical_calls=provider.calls,known_tokens=provider.used_tokens,unknown_reserved_tokens=provider.unknown_reserved_tokens,
                rejected_unmetered_reserved_tokens=provider.rejected_unmetered_reserved_tokens)
            save(folder/'CASE_SUMMARY.json',record);records.append(record)
            save(out/'PROGRESS.json',dict(attempted=len(records),scheduled=len(rows),latest={k:v for k,v in record.items() if k!='prediction'}))
            print(canonical(dict(attempted=len(records),case=row['case'],status=record['status'],tokens=record['known_tokens'])),flush=True)
            if record['status']=='stopped':error=record.get('error_type');break
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(records),predictions=records))
        summary=dict(scheduled=len(rows),attempted=len(records),parsed=sum(r['status']=='parsed' for r in records),
            complete_invalid=sum(r['status']=='complete_invalid' for r in records),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in records),
            stopped=sum(r['status']=='stopped' for r in records),unattempted=len(rows)-len(records),error=error,**usage(out))
        save(out/'SUMMARY.json',summary);print(canonical(summary))


def assemble(shard,out):
    amendment=load(shard/'AMENDMENT_FROZEN.json')['amendment'];parent=Path(amendment['parent'])
    assert sha(parent/'PREDICTIONS_FROZEN.json')==amendment['parent_seal_sha256']
    assert not (parent/'scoring_labels').exists() and not (shard/'scoring_labels').exists()
    first=load(parent/'PREDICTIONS_FROZEN.json');second=load(shard/'PREDICTIONS_FROZEN.json')
    assert all(digest(r['predictions'])==r['sha256'] for r in (first,second))
    assert not ({r['case'] for r in first['predictions']} & {r['case'] for r in second['predictions']})
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    rows=load(parent/'COHORT.json');which={r['case'] for r in load(shard/'COHORT.json')}
    for row in rows:shutil.copytree((shard if row['case'] in which else parent)/row['case'],out/row['case'])
    for name in ('COHORT.json','LABEL_SOURCE_MANIFEST.json'):shutil.copyfile(parent/name,out/name)
    shutil.copytree(parent/'code_snapshot',out/'code_snapshot')
    shutil.copyfile(Path(__file__),out/'code_snapshot/continue_unattempted.py')
    records=first['predictions']+second['predictions'];save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(records),predictions=records))
    protocol=load(parent/'PROTOCOL.json');protocol['transport_recovery_amendment']=amendment
    protocol['continuation_note']='Original shard stopped after uncertain request; metadata health probe then exactly never-dispatched cases in one additional frozen shard. Same148 scheduled cohort, no uncertain request reissued, no labels accessed before both shards sealed. Original first-shard results remain immutable.'
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    save(out/'MERGE_PROVENANCE.json',dict(parent=str(parent),shard=str(shard.resolve()),
        first_seal_sha256=sha(parent/'PREDICTIONS_FROZEN.json'),second_seal_sha256=sha(shard/'PREDICTIONS_FROZEN.json'),
        amendment_sha256=sha(shard/'AMENDMENT_FROZEN.json'),health_probe=load(shard/'HEALTH_PROBE.json'),inference_calls_in_assembly=0))
    summary=dict(scheduled=148,attempted=len(records),parsed=sum(r['status']=='parsed' for r in records),
        complete_invalid=sum(r['status']=='complete_invalid' for r in records),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in records),
        stopped=sum(r['status']=='stopped' for r in records),unattempted=148-len(records),error='Prior unknown status retained',**usage(out))
    save(out/'SUMMARY.json',summary);print(canonical(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','probe','live','assemble']);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--parent',type=Path);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.parent,args.out)
    elif args.phase=='probe':probe(args.out)
    elif args.phase=='live':live(args.out)
    else:assemble(args.parent,args.out)
