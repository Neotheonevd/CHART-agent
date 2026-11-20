"""Prospectively fixed128 comparison of representation and source ownership.

Inference never loads scoring labels or prior per-case scores. Two simultaneous
requests maximum; a dispatched uncertainty stops subsequent groups. No retry.
Original raw reference has a prior unresolved request, carried separately.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse
import sys
import threading
import time

LOCAL=Path(__file__).resolve().parent
sys.path.insert(0,str(LOCAL.parent/'trail_full148_20261116'))
sys.path.insert(0,str(LOCAL.parent/'trail_lossless_pack_20261116'))
from common import *
from run_reference import OfficialProvider,parse_prediction
from pack import pack,unpack,compact

REFERENCE=ROOT/'runs/trail_official_raw_full148_merged_20261116_01'
PILOT=ROOT/'runs/trail_lossless_pilot12_20261116_01'
OWNER_SOURCE=LOCAL.parent/'trail_lossless_pack_20261116/resolve_source_owner.py'


def owner_function():
    # Compile only the frozen pure transformation. Do not import its scoring
    # driver, execute its main, or read any gold/per-case reference prediction.
    from copy import deepcopy
    tree=ast.parse(OWNER_SOURCE.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('spans','resolve') or
        isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DECISION_CATEGORIES' for t in n.targets)]
    scope=dict(deepcopy=deepcopy);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(OWNER_SOURCE),'exec'),scope)
    return scope['resolve']


def cohort():
    rows=load(REFERENCE/'COHORT.json')
    old_paths={r['path'] for r in load(ROOT/'src/trail_endpoint_salvage_20261116/COHORT_PREDECLARED.json')['rows']}
    old={r['case'] for r in rows if r['path'] in old_paths}
    pilot={r['case'] for r in load(PILOT/'COHORT.json')}
    format_seen={'gaia_5bbd1534b199c57861f55b58be9949a0','gaia_14be0e98b825d2da5665e2e10f6cc927'}
    assert len(old)==6 and len(pilot)==12 and len(old|pilot|format_seen)==20
    excluded=old|pilot|format_seen
    return [r for r in rows if r['case'] not in excluded],dict(prior_development6=sorted(old),pilot12=sorted(pilot),output_tail_diagnostic2=sorted(format_seen))


def prepare(out):
    rows,excluded=cohort();assert len(rows)==128
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    provider=OfficialProvider(HTTPConfig(response_mode='plain_text',max_output_tokens=8000));prompt=prompt_function();new=[]
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        value=load(source);factored=pack(value);assert unpack(factored)==value
        options={'factored':compact(factored),'compact':compact(value)};which=min(options,key=lambda k:len(options[k].encode('utf-8')))
        request=dict(messages=[dict(role='user',content=prompt(options[which]))]);save(out/row['case']/'REQUEST.json',request)
        _,reserve=provider.prepare(request);assert reserve<=16000000
        new.append(dict(**row,representation=which,new_request_sha256=sha(out/row['case']/'REQUEST.json'),new_reservation=reserve))
    save(out/'COHORT.json',new);save(out/'EXCLUDED_DEVELOPMENT.json',excluded)
    code={}
    for path in (Path(__file__),LOCAL/'test_study.py',HERE/'common.py',HERE/'transport.py',HERE/'run_reference.py',
            LOCAL.parent/'trail_lossless_pack_20261116/pack.py',OWNER_SOURCE):
        code[str(path)]=sha(path);target=out/'code_snapshot'/path.parent.name/path.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    protocol=dict(scope='128 cases excluded from the20 development/format-inspection cases, prospective candidate comparison on familiar public benchmark. Original raw baseline aggregate already known. No pristine benchmark or pretraining-unseen claim.',
        n=128,split_counts={d:sum(r['domain']==d for r in rows) for d in ('GAIA','SWE Bench')},
        cohort_sha256=sha(out/'COHORT.json'),exclusions_sha256=sha(out/'EXCLUDED_DEVELOPMENT.json'),code=code,
        reference_predictions_sha256=sha(REFERENCE/'PREDICTIONS_FROZEN.json'),pilot_protocol_sha256=sha(PILOT/'PROTOCOL.json'),
        owner_rule_sha256=sha(OWNER_SOURCE),official_prompt_blob=PROMPT_BLOB,official_scorer_blob=SCORER_BLOB,
        arms=['raw_identity','raw_owner','packed_identity','packed_owner'],
        contrast='Representation: packed_identity minus raw_identity; ownership on each representation: owner minus identity. All owner arms share exact cached model errors/categories with identity; only eligible locations may change.',
        primary='Per-trace official location-category joint, all128 scheduled, separatelyGAIA/SWE. Report paired deltas and both signs; source-owner cannot alter categoryF1. Also report categoryF1,location,parse/coverage,sourcevalidity,andusage.',
        limits='One new DeepSeek call percase; maximum128newcalls, at most2inflight in a fixed group. Existing raw controls are not resent. Same official prompt/temperature0/top_p1/thinkingdisabled/plaintext/max8000output. Actualinputtokens intentionally differ; raw and packed predictions occurred at different times.',
        max_calls=128,max_inflight=2,max_output_tokens=8000,timeout_seconds=300,max_reserved_tokens_per_case=16000000,
        new_max_reserved_tokens=sum(r['new_reservation'] for r in new),
        carried_unknown_reserved_tokens=1316384,carried_rejected_unmetered_reserved_tokens=77597158,actual_cost_cny=None,
        uncertainty='Any new UNKNOWN/auth/rate/connection error or usage overrun stops subsequentgroups; in-flight sibling may finish and is accounted. Never resend an unknowncase. Known completed contextrejects/invalidoutputs count as misses and permit nextgroup. No automatic continuation. All scheduled remain denominator.',
        long_inputs='No truncation, clipping, timeout-based sample removal or estimatedcontext filtering. All JSONvalues/occurrencepositions retained. Explicit rejection recorded withunmeteredreservation,not assertedfree.',
        labels='No scoring labels/percase reference predictions read in prepare/live. They already exist for prior baseline, but new requests/method are fixed before this evaluation; only score after newpredictionseal.',
        ownership='Use unchanged dev12 resolve function, including category whitelist, Stepwrapper, unique directLLMchild and nonemptyoutput. Structural producer hypothesis only,not semanticcausality. Transformationfailure safelyreturnsidentity and isreported separately.',
        decision='No productionadoption/SOTA from this batch. If ownership gains fail in eitherdomain, keepidentity for thatdomain and analyze development failures. If bothgain, proceed to semantic evidence/localcompetition negativecases and replicated tests; do not claim fullresponsibility. Representationefficiency andjoint evaluated separately, preserving domain regressions.',
        gold_exception='Original source hasonegoldtrailingcomma; scoreunmodifiedgold/scorer and separately syntax-onlynormalized148reference-derivedlabels; no labelcontent edits. Currentcohort retains every eligiblecase regardless labelsyntax.',
        automatic_retry=False)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(canonical(dict(prepared=128,split_counts=protocol['split_counts'],new_calls=0,max_inflight=2)))


def bounded_groups(rows,worker,on_result,stop,max_inflight=2):
    with ThreadPoolExecutor(max_workers=max_inflight) as pool:
        for i in range(0,len(rows),max_inflight):
            if stop.is_set():break
            jobs=[pool.submit(worker,row,stop) for row in rows[i:i+max_inflight]]
            for future in as_completed(jobs):
                result=future.result()
                if result is not None:
                    if result.get('stop_dispatch'):stop.set()
                    on_result(result)


def run_case(row,out,stop):
    if stop.is_set():return None
    folder=out/row['case'];provider=OfficialProvider(HTTPConfig(dry_run=False,max_calls=1,max_total_tokens=16000000,
        max_output_tokens=8000,timeout_seconds=300,journal_path=str(folder/'api.json'),response_mode='plain_text',retain_response_body=True))
    record=dict(case=row['case'],domain=row['domain'],status='not_dispatched',prediction=None,owner_prediction=None,owner_changes=[])
    try:
        result=provider.generate(load(folder/'REQUEST.json'));save(folder/'RESULT.json',result)
        text=result['text'];(folder/'RAW_MODEL_OUTPUT.txt').write_text(text,encoding='utf-8')
        prediction=parse_prediction(text);save(folder/'PREDICTION.json',prediction);record.update(status='parsed',prediction=prediction)
        try:
            owner,changes=owner_function()(load(DATA/row['path']),prediction)
            record.update(owner_prediction=owner,owner_changes=changes,owner_status='transformed' if changes else 'identity')
        except Exception as exc:
            record.update(owner_prediction=prediction,owner_status='fallback_identity',owner_error_type=type(exc).__name__)
        save(folder/'OWNER_PREDICTION.json',dict(prediction=record['owner_prediction'],changes=record['owner_changes'],status=record['owner_status']))
    except Exception as exc:
        status=provider.receipts[-1]['status'] if provider.receipts else 'not_dispatched'
        record.update(status={'COMPLETE':'complete_invalid','REJECTED_INPUT_LIMIT':'input_limit_rejected'}.get(status,'stopped'),request_status=status,error_type=type(exc).__name__)
        save(folder/'ERROR.json',dict(error_type=type(exc).__name__,request_status=status,retry=False))
    overrun=any(r.get('budget_overrun') for r in provider.receipts)
    record.update(physical_calls=provider.calls,known_tokens=provider.used_tokens,unknown_reserved_tokens=provider.unknown_reserved_tokens,
        rejected_unmetered_reserved_tokens=provider.rejected_unmetered_reserved_tokens,stop_dispatch=record['status']=='stopped' or overrun)
    if record['stop_dispatch']:stop.set()
    save(folder/'CASE_SUMMARY.json',record);return record


def recover_records(rows,out):
    recovered=[]
    for row in rows:
        folder=out/row['case'];file=folder/'CASE_SUMMARY.json'
        if file.exists():recovered.append(load(file));continue
        journal=folder/'api.json'
        if not journal.exists():continue
        ledger=load(journal)
        if not ledger['calls']:continue
        # A post-dispatch local failure is still an attempted request. Preserve
        # durable accounting without re-parsing, guessing success, or retrying.
        record=dict(case=row['case'],domain=row['domain'],status='stopped',prediction=None,
            owner_prediction=None,owner_changes=[],physical_calls=ledger['calls'],
            known_tokens=ledger['used_tokens'],unknown_reserved_tokens=ledger['unknown_reserved_tokens'],
            rejected_unmetered_reserved_tokens=ledger.get('rejected_unmetered_reserved_tokens',0),
            stop_dispatch=True,request_status=ledger['receipts'][-1]['status'],
            error_type='MissingCaseSummaryAfterDispatch',recovered_accounting_only=True)
        save(file,record);recovered.append(record)
    return recovered


def live(out):
    protocol=load(out/'PROTOCOL.json');assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    rows=load(out/'COHORT.json');assert len(rows)==128 and sha(out/'COHORT.json')==protocol['cohort_sha256']
    assert sha(REFERENCE/'PREDICTIONS_FROZEN.json')==protocol['reference_predictions_sha256']
    for path,pin in protocol['code'].items():assert sha(path)==pin
    for row in rows:
        assert sha(out/row['case']/'REQUEST.json')==row['new_request_sha256'] and sha(DATA/row['path'])==row['input_sha256']
    configure()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time()),stream)
    records=[];stop=threading.Event();error=None
    def completed(record):
        records.append(record);save(out/'PROGRESS.json',dict(completed=len(records),scheduled=128,stop_dispatch=stop.is_set(),
            latest={k:v for k,v in record.items() if k not in ('prediction','owner_prediction','owner_changes')}))
        print(canonical(dict(completed=len(records),case=record['case'],status=record['status'],tokens=record['known_tokens'],owner_changes=len(record['owner_changes']))),flush=True)
    try:bounded_groups(rows,lambda row,event:run_case(row,out,event),completed,stop,2)
    except Exception as exc:error=type(exc).__name__;stop.set()
    finally:
        # Sort by original fixedcohort, not completion timing. Any completed
        # durable case missed by a callback is recovered without a network call.
        recovered=recover_records(rows,out)
        save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(recovered),predictions=recovered))
        summary=dict(scheduled=128,attempted=len(recovered),parsed=sum(r['status']=='parsed' for r in recovered),
            complete_invalid=sum(r['status']=='complete_invalid' for r in recovered),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in recovered),
            stopped=sum(r['status']=='stopped' for r in recovered),unattempted=128-len(recovered),error=error,dispatch_stopped=stop.is_set(),**usage(out))
        save(out/'SUMMARY.json',summary);print(canonical(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:live(args.out)
