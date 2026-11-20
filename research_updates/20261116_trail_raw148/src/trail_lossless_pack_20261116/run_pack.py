"""Predeclared12-case representation comparison; official prompt, one call."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'trail_full148_20261116'))
import argparse
import time
from common import *
from run_reference import OfficialProvider,parse_prediction
from pack import pack,unpack,compact

LOCAL=Path(__file__).resolve().parent
PREPARED=ROOT/'runs/trail_lossless_pack_offline148_20261116_01'

def prepare(out):
    assert not (ROOT/'runs/trail_official_raw_full148_merged_20261116_01/scoring_labels').exists()
    selected=load(PREPARED/'DEVELOPMENT_COHORT_PREDECLARED.json');rows=selected['rows'];assert len(rows)==12
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    prompt=prompt_function();new=[]
    for row in rows:
        value=load(DATA/row['path']);factored=pack(value);assert unpack(factored)==value
        alternatives={'factored':compact(factored),'compact':compact(value)}
        which=min(alternatives,key=lambda k:len(alternatives[k].encode('utf-8')));text=alternatives[which]
        assert text==(PREPARED/row['case']/'MODEL_INPUT.txt').read_text(encoding='utf-8')
        request=dict(messages=[dict(role='user',content=prompt(text))]);save(out/row['case']/'REQUEST.json',request)
        _,reserve=OfficialProvider(HTTPConfig(response_mode='plain_text',max_output_tokens=8000)).prepare(request)
        assert reserve<=16000000
        new.append(dict(**row,representation=which,packed_request_sha256=sha(out/row['case']/'REQUEST.json'),packed_reservation_tokens=reserve))
    save(out/'COHORT.json',new)
    code={}
    for path in (Path(__file__),LOCAL/'pack.py',HERE/'run_reference.py',HERE/'common.py',HERE/'transport.py'):
        code[str(path)]=sha(path);target=out/'code_snapshot'/path.name;target.parent.mkdir(exist_ok=True);target.write_bytes(path.read_bytes())
    protocol=dict(n=12,cohort_sha256=sha(out/'COHORT.json'),selection_sha256=sha(PREPARED/'DEVELOPMENT_COHORT_PREDECLARED.json'),code=code,
        primary='Paired difference in unchanged official per-trace location-category joint. Also weighted category F1, localization, parse failure, input tokens, output tokens.',
        interpretation='12 development traces,6 per domain, fixed before label access, disjoint prior6. Raw control is the already scheduled frozen raw148 reference. Paired same inputs/model/calls/output cap, actual input tokens intentionally differ. Sequential runs and alias do not guarantee identical server weights or remove sampling noise.',
        hypothesis='Lossless factoring of repeated long strings plus JSON whitespace removal reduces context/cost while preserving usable attribution evidence. Exact JSON-value roundtrip alone cannot establish equal model performance.',
        input='All JSON values and span occurrence positions retained. Shared-text IDs are not span IDs. The official prompt is unchanged around the explicitly documented representation wrapper. No attribution labels in inference.',
        decision='Do not adopt on12 alone. Only consider larger prospective comparison if joint does not decrease in either domain, aggregate prompt tokens fall at least20%, and invalid predictions do not increase. Otherwise keep raw control and diagnose using these12 development cases. Do not tune on remaining130 labels.',
        max_physical_calls=12,calls_per_case=1,model='deepseek-flash',temperature=0,top_p=1,thinking='disabled',max_output_tokens=8000,response_format=None,
        max_reserved_tokens=sum(r['packed_reservation_tokens'] for r in new),max_reserved_tokens_per_case=16000000,
        carried_unknown_reserved_tokens=1316384,actual_cost_cny=None,
        error_policy='No automatic retry. Known completed input-limit rejects/invalid completions remain misses. Any unknown/auth/rate/transport result stops this batch; no new continuation for this development pilot.')
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(canonical(dict(prepared=12,physical_calls=0)))

def live(out):
    protocol=load(out/'PROTOCOL.json');assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    rows=load(out/'COHORT.json');assert sha(out/'COHORT.json')==protocol['cohort_sha256']
    for path,pin in protocol['code'].items():assert sha(path)==pin
    for row in rows:assert sha(out/row['case']/'REQUEST.json')==row['packed_request_sha256'] and sha(DATA/row['path'])==row['input_sha256']
    configure()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    records=[];error=None
    try:
        for row in rows:
            folder=out/row['case'];provider=OfficialProvider(HTTPConfig(dry_run=False,max_calls=1,max_total_tokens=16000000,
                max_output_tokens=8000,timeout_seconds=300,journal_path=str(folder/'api.json'),response_mode='plain_text',retain_response_body=True))
            record=dict(case=row['case'],status='not_dispatched',prediction=None)
            try:
                result=provider.generate(load(folder/'REQUEST.json'));save(folder/'RESULT.json',result)
                text=result['text'];(folder/'RAW_MODEL_OUTPUT.txt').write_text(text,encoding='utf-8')
                prediction=parse_prediction(text);save(folder/'PREDICTION.json',prediction);record.update(status='parsed',prediction=prediction)
            except Exception as exc:
                status=provider.receipts[-1]['status'] if provider.receipts else 'not_dispatched'
                record.update(status={'COMPLETE':'complete_invalid','REJECTED_INPUT_LIMIT':'input_limit_rejected'}.get(status,'stopped'),request_status=status,error_type=type(exc).__name__)
                save(folder/'ERROR.json',dict(error_type=type(exc).__name__,request_status=status,retry=False))
            record.update(physical_calls=provider.calls,known_tokens=provider.used_tokens,unknown_reserved_tokens=provider.unknown_reserved_tokens,
                rejected_unmetered_reserved_tokens=provider.rejected_unmetered_reserved_tokens)
            save(folder/'CASE_SUMMARY.json',record);records.append(record)
            save(out/'PROGRESS.json',dict(attempted=len(records),scheduled=12,latest={k:v for k,v in record.items() if k!='prediction'}))
            print(canonical(dict(attempted=len(records),case=row['case'],status=record['status'],tokens=record['known_tokens'])),flush=True)
            if record['status']=='stopped':error=record.get('error_type');break
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(records),predictions=records))
        summary=dict(scheduled=12,attempted=len(records),parsed=sum(r['status']=='parsed' for r in records),
            complete_invalid=sum(r['status']=='complete_invalid' for r in records),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in records),
            stopped=sum(r['status']=='stopped' for r in records),unattempted=12-len(records),error=error,**usage(out))
        save(out/'SUMMARY.json',summary);print(canonical(summary))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:live(args.out)
