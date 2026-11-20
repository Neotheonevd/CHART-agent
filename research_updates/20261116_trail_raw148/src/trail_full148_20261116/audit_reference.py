"""Independent offline reconstruction of the sealed raw148 inference ledger."""
import argparse
from collections import Counter
from common import *
from run_reference import OfficialProvider,parse_prediction


def audit(out):
    protocol=load(out/'PROTOCOL.json');cohort=load(out/'COHORT.json')
    assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(out/'COHORT.json')==protocol['cohort_sha256']
    assert len(cohort)==148 and len({r['case'] for r in cohort})==148
    assert Counter(r['domain'] for r in cohort)==protocol['split_counts']
    for name,pin in protocol['code'].items():
        assert sha(out/'code_snapshot'/name)==pin and sha(HERE/name)==pin
    assert sha(out/'LABEL_SOURCE_MANIFEST.json')==protocol['label_manifest_sha256']
    frozen=load(out/'PREDICTIONS_FROZEN.json');assert digest(frozen['predictions'])==frozen['sha256']
    records={r['case']:r for r in frozen['predictions']};prompt=prompt_function()
    statuses=Counter();models=Counter();finishes=Counter();ids=[];details=[];last_finish=0
    used=physical=rejected=unknown=0
    for row in cohort:
        folder=out/row['case'];source=DATA/row['path']
        assert sha(source)==row['input_sha256'] and blob(source.read_bytes())==row['input_blob']
        request=load(folder/'REQUEST.json');assert sha(folder/'REQUEST.json')==row['request_sha256']
        assert request==dict(messages=[dict(role='user',content=prompt(source.read_bytes().decode('utf-8').replace('\r\n','\n')))])
        body,reservation=OfficialProvider(HTTPConfig(response_mode='plain_text',max_output_tokens=8000)).prepare(request)
        assert reservation==row['reservation_tokens']
        record=records.get(row['case']);entry=dict(case=row['case'],source_and_request_exact=True)
        if record is None:
            assert not (folder/'api.json').exists();statuses['unattempted']+=1;details.append(entry);continue
        assert record==load(folder/'CASE_SUMMARY.json')
        ledger=load(folder/'api.json');assert ledger['calls']==1 and len(ledger['receipts'])==1
        receipt=ledger['receipts'][0];assert receipt['request_hash']==digest(body)
        assert receipt['reserved_tokens']==reservation and not receipt['automatic_retry']
        assert receipt['requested_model']=='deepseek-flash' and not receipt['dry_run']
        assert ledger['used_tokens']==record['known_tokens'] and ledger['unknown_reserved_tokens']==record['unknown_reserved_tokens']
        assert ledger['rejected_unmetered_reserved_tokens']==record['rejected_unmetered_reserved_tokens']
        physical+=1;used+=ledger['used_tokens'];rejected+=ledger['rejected_unmetered_reserved_tokens'];unknown+=ledger['unknown_reserved_tokens']
        statuses[record['status']]+=1;entry.update(status=record['status'],receipt_status=receipt['status'])
        last_finish=max(last_finish,receipt.get('finished_unix',receipt['started_unix']))
        if receipt['status']=='COMPLETE':
            wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256'];response=load(wire)
            assert response['usage']['total_tokens']==ledger['used_tokens']
            assert response['usage']['prompt_tokens']+response['usage']['completion_tokens']==ledger['used_tokens']
            assert not receipt['usage_detail_issues']
            for key,value in receipt['usage'].items():assert response['usage'][key]==value
            assert ledger['unknown_reserved_tokens']==0 and ledger['rejected_unmetered_reserved_tokens']==0
            assert response['id']==receipt['response_id'] and response['model']==receipt['response_model']
            ids.append(response['id']);models[response['model']]+=1
            finish=response['choices'][0]['finish_reason'];assert finish==receipt['finish_reason'];finishes[finish]+=1
            content=response['choices'][0]['message']['content']
            raw_path=folder/'RAW_MODEL_OUTPUT.txt'
            if raw_path.exists():assert raw_path.read_text(encoding='utf-8')==content.strip()
            if record['status']=='parsed':
                assert parse_prediction(content)==record['prediction']==load(folder/'PREDICTION.json')
            else:
                assert record['status']=='complete_invalid' and record['prediction'] is None
                try:parse_prediction(content)
                except (ValueError,TypeError):pass
                else:raise AssertionError('Completed invalid case is parseable; inspect separately')
            entry.update(response_hash_verified=True,finish_reason=finish,prompt_tokens=response['usage']['prompt_tokens'],completion_tokens=response['usage']['completion_tokens'])
        elif receipt['status']=='REJECTED_INPUT_LIMIT':
            assert record['status']=='input_limit_rejected' and receipt['usage'] is None
            error_path=folder/receipt['rejection_file'];assert sha(error_path)==receipt['rejection_sha256']
            error=load(error_path);message=error.get('error',{}).get('message','').lower()
            assert receipt['http_status']==413 or (receipt['http_status']==400 and 'context' in message and any(s in message for s in ('exceed','maximum','too long','length')))
            assert ledger['used_tokens']==0 and ledger['unknown_reserved_tokens']==0 and ledger['rejected_unmetered_reserved_tokens']==reservation
            entry.update(rejection_hash_verified=True,usage_unreported=True)
        else:
            assert receipt['status'] in ('UNKNOWN','IN_FLIGHT') and record['status']=='stopped'
            assert ledger['unknown_reserved_tokens']==reservation
        details.append(entry)
    assert len(ids)==len(set(ids)),'Duplicate server response IDs'
    summary=load(out/'SUMMARY.json');assert summary['physical_calls']==physical and summary['known_tokens']==used
    assert summary['unknown_reserved_tokens']==unknown and summary['rejected_unmetered_reserved_tokens']==rejected
    assert sum(statuses.values())==148
    for state in ('parsed','complete_invalid','input_limit_rejected','stopped','unattempted'):assert summary[state]==statuses[state]
    if (out/'MERGE_PROVENANCE.json').exists():
        provenance=load(out/'MERGE_PROVENANCE.json');parent=Path(provenance['parent']);shard=Path(provenance['shard'])
        assert sha(parent/'PREDICTIONS_FROZEN.json')==provenance['first_seal_sha256']
        assert sha(shard/'PREDICTIONS_FROZEN.json')==provenance['second_seal_sha256']
        assert sha(shard/'AMENDMENT_FROZEN.json')==provenance['amendment_sha256']
        amendment=load(shard/'AMENDMENT_FROZEN.json')['amendment']
        assert protocol['transport_recovery_amendment']==amendment
        assert sha(out/'code_snapshot/continue_unattempted.py')==amendment['inference_code_sha256']
        assert provenance['health_probe']==load(shard/'HEALTH_PROBE.json') and provenance['health_probe']['http_status']==200
        second_cases={r['case'] for r in load(shard/'COHORT.json')}
        assert len(second_cases)==57 and amendment['unknown_case_excluded'] not in second_cases
        for row in cohort:
            source=(shard if row['case'] in second_cases else parent)/row['case']
            if row['case'] in second_cases:assert not (parent/row['case']/'api.json').exists()
            for name in ('REQUEST.json','CASE_SUMMARY.json','api.json','WIRE_RESPONSE_1.json','REJECTED_RESPONSE_1.json'):
                if (source/name).exists():assert sha(source/name)==sha(out/row['case']/name)
    evidence=dict(passed=True,n=148,statuses=dict(statuses),response_models=dict(models),finish_reasons=dict(finishes),
        physical_calls=physical,known_tokens=used,unknown_reserved_tokens=unknown,rejected_unmetered_reserved_tokens=rejected,
        actual_cost_cny=None,unique_response_ids=len(ids),all_inputs_and_original_prompt_exact=True,
        attribution_labels_not_used_in_inference=True,per_case=details)
    if (out/'scoring_labels/ACQUISITION_PROTOCOL.json').exists():
        acquisition=load(out/'scoring_labels/ACQUISITION_PROTOCOL.json')
        assert acquisition['predictions_seal_sha256']==sha(out/'PREDICTIONS_FROZEN.json')
        assert (out/'scoring_labels/ACQUISITION_PROTOCOL.json').stat().st_mtime>=last_finish
        assert all((out/'scoring_labels'/(r['case']+'.json')).stat().st_mtime>=last_finish for r in cohort)
        evidence['label_acquisition_after_last_model_response']=True
    if (out/'SCORES.json').exists():
        scores=load(out/'SCORES.json');assert scores['n']==148 and scores['counts']==summary
        for domain,n in [('GAIA',117),('SWE Bench',31),('ALL',148)]:
            assert scores['scores'][domain]['all_scheduled']['n']==n
            assert scores['original_scorer_crosscheck'][domain]['parsed_only_agrees']
        evidence['original_complete_scorer_crosscheck_passed']=True
    save(out/'INDEPENDENT_AUDIT.json',evidence);save(ROOT/'reports/TRAIL_RAW_FULL148_AUDIT_20261116.json',evidence)
    print(canonical({k:v for k,v in evidence.items() if k!='per_case'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();audit(args.out)
