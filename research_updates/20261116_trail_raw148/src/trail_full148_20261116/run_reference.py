"""Full raw148 official-prompt reference, frozen before any model response."""
import argparse
import time
from common import *

class OfficialProvider(HTTPDiagnosisProvider):
    def prepare(self,request):
        body,reservation=super().prepare(request)
        # Original non-thinking run_eval settings, text transport. Do not add
        # JSON mode or another system prompt to an official-prompt reference.
        body.update(temperature=0,top_p=1)
        return body,reservation


EXTRACT_JSON=official_functions(['extract_json_from_text'])['extract_json_from_text']

def parse_prediction(text):
    # Execute the pinned official parser, including its permissive trailing
    # character removal. No LLM format repair or per-example rescoring rules.
    value=EXTRACT_JSON(text)
    if not isinstance(value,dict):raise ValueError('Non-object prediction')
    errors=value.get('errors',[])
    if not isinstance(errors,list) or any(not isinstance(e,dict) for e in errors):raise ValueError('Invalid errors list')
    # Do not filter/normalize categories or locations here. The actual
    # official metric function owns their treatment, including empty fields.
    scores=value.get('scores',[])
    if not isinstance(scores,list) or any(not isinstance(s,dict) for s in scores):raise ValueError('Invalid scores')
    return value


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    prompt=prompt_function();manifest=load(DATA/'SOURCE_MANIFEST.json');audit=load(ROOT/'reports/TRAIL_FULL148_INPUT_AUDIT_20261116.json')
    inspected={r['path']:r for r in audit['cases']};rows=[]
    for row in manifest['files']:
        raw=(DATA/row['path']).read_bytes();assert blob(raw)==row['git_blob_sha'] and len(raw)==row['size']
        # Preserve original text/nesting/metadata/reference task material. The
        # audit separately confirms annotation/evaluation arrays are empty.
        item=inspected[row['path']]
        if any(h['nonempty'] and h['key'] in ('annotations','evaluations','ground_truth_errors','error_labels') for h in item['field_hits']):raise ValueError('Nonempty attribution annotation in public raw trace')
        domain=Path(row['path']).parts[2];case=domain.replace(' ','_').lower()+'_'+Path(row['path']).stem
        request=dict(messages=[dict(role='user',content=prompt(raw.decode('utf-8').replace('\r\n','\n')))])
        _,reservation=OfficialProvider(HTTPConfig(response_mode='plain_text',max_output_tokens=8000)).prepare(request)
        assert reservation<=16000000,'Increase declared per-case cap before freezing; never discover an insufficient reserve mid-run'
        save(out/case/'REQUEST.json',request)
        rows.append(dict(case=case,domain=domain,path=row['path'],input_sha256=sha(DATA/row['path']),input_blob=row['git_blob_sha'],
            request_sha256=sha(out/case/'REQUEST.json'),reservation_tokens=reservation,prompt_text_tokens_demo=item['prompt_text_tokens_demo']))
    # Interleave GAIA/SWE deterministically, independent of outcome/labels.
    rows.sort(key=lambda r:digest(r['case']));save(out/'COHORT.json',rows)
    files=[Path(__file__),HERE/'common.py',HERE/'transport.py',HERE/'test_reference.py'];pins={}
    for file in files:
        pins[file.name]=sha(file);target=out/'code_snapshot'/file.name;target.parent.mkdir(exist_ok=True);target.write_bytes(file.read_bytes())
    for source in (PROMPT_SOURCE,SCORER_SOURCE):(out/'code_snapshot'/source.name).write_bytes(source.read_bytes())
    labels=ROOT/'reports/TRAIL_LABEL_SOURCE_MANIFEST_20261116.json';(out/'LABEL_SOURCE_MANIFEST.json').write_bytes(labels.read_bytes())
    protocol=dict(scope='All148 pinned official raw nested TRAIL traces, unchanged official prompt and one DeepSeek call per trace. Model substitution, not published-model SOTA comparison.',
        n=148,split_counts={'GAIA':117,'SWE Bench':31},code=pins,cohort_sha256=sha(out/'COHORT.json'),official_prompt_blob=PROMPT_BLOB,official_scorer_blob=SCORER_BLOB,
        label_manifest_sha256=sha(out/'LABEL_SOURCE_MANIFEST.json'),input_audit_sha256=sha(ROOT/'reports/TRAIL_FULL148_INPUT_AUDIT_20261116.json'),
        model='deepseek-flash',endpoint='https://api.deepseek.com',thinking='disabled',temperature=0,top_p=1,max_output_tokens=8000,response_format=None,
        calls_per_case=1,max_physical_calls=148,max_reserved_tokens_per_case=16000000,max_batch_reserved_tokens=sum(r['reservation_tokens'] for r in rows),timeout_seconds=300,
        native_input='Unmodified official raw text, original nesting, all spans and original task-reference fields. No text truncation/flattening or outcome-selected cases. Nonempty attribution annotation/evaluation arrays prohibited. Empty arrays retained.',
        gold_access='Processed error annotations remain separate, not opened during preparation or inference. They may be fetched/scored only after PREDICTIONS_FROZEN is sealed. Public original task answers/patch metadata are retained because official run_eval passes the whole raw trace; this is not an online solver setup.',
        context='Official API docs say1M. Offline official demo tokenizer is an estimate only. All148 raw requests are eligible; no estimate-based filtering. Explicit completed HTTP400 context/413 JSON rejection is recorded without retry, with unreported-usage reservation retained. Other uncertain dispatches stop new calls.',
        invalid='Completed unparseable/blank/truncated outputs retained as misses, not resent; continue to next fixed case if accounting is COMPLETE. Unknown requests/authentication/rate-limit/connection failures stop dispatch and preserve remaining scheduled misses. No credential/account switching.',
        scoring='Report official per-trace metrics and weighted category F1 by split and pooled. Primary fixed all148 denominator fills invalid/unattempted with empty predictions. Also report original-script parsed-only denominator separately. No dedup/filter of otherwise valid predicted categories/locations.',
        parser_difference='Unchanged official extract_json_from_text compiled from pinned AST, including trailing-character removal. Only object/list-of-object shape checked before scoring; no per-field filtering, evidence quote gate or correction of official category/location handling.',
        exposure='Prior6 selected development traces are included and tagged in reports; remaining142 are a prospective reference run, public benchmark familiarity cannot be excluded. No prompts updated mid-run.',
        automatic_retry=False,actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),n=148,new_model_calls=0)))


def live(out):
    protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json');assert len(rows)==148
    assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==protocol['cohort_sha256']
    for name,pin in protocol['code'].items():assert sha(HERE/name)==pin
    for row in rows:assert sha(out/row['case']/'REQUEST.json')==row['request_sha256'] and sha(DATA/row['path'])==row['input_sha256']
    configure()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),started_unix=time.time(),protocol=digest(protocol)),stream)
    results=[];error=None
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
                record.update(status={'COMPLETE':'complete_invalid','REJECTED_INPUT_LIMIT':'input_limit_rejected'}.get(status,'stopped'),
                    request_status=status,error_type=type(exc).__name__)
                save(folder/'ERROR.json',dict(error_type=type(exc).__name__,request_status=status,retry=False))
            record.update(physical_calls=provider.calls,known_tokens=provider.used_tokens,
                unknown_reserved_tokens=provider.unknown_reserved_tokens,rejected_unmetered_reserved_tokens=provider.rejected_unmetered_reserved_tokens)
            save(folder/'CASE_SUMMARY.json',record);results.append(record)
            save(out/'PROGRESS.json',dict(attempted=len(results),scheduled=148,latest={k:v for k,v in record.items() if k!='prediction'}))
            print(json.dumps(dict(attempted=len(results),case=row['case'],status=record['status'],tokens=record['known_tokens'])),flush=True)
            if record['status']=='stopped':error=record.get('error_type');break
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(results),predictions=results))
        summary=dict(scheduled=148,attempted=len(results),parsed=sum(r['status']=='parsed' for r in results),
            complete_invalid=sum(r['status']=='complete_invalid' for r in results),input_limit_rejected=sum(r['status']=='input_limit_rejected' for r in results),
            stopped=sum(r['status']=='stopped' for r in results),unattempted=148-len(results),error=error,**usage(out))
        save(out/'SUMMARY.json',summary);print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    if args.phase=='prepare':prepare(args.out)
    else:live(args.out)
