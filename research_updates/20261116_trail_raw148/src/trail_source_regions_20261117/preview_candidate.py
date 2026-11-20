"""Freeze all public transformed requests and a label-blind pilot selection."""
import argparse
from region_candidate import *

PARENT=ROOT/'runs/trail_pair_schema117_20261117_01'
SEED='source-region-context16-v1'


def main(out):
    rt=build();assert load(PARENT/'OFFLINE_AUDIT.json')['passed'] and load(PARENT/'OFFLINE_REPLAY_AUDIT.json')['passed']
    assert all(sha(PARENT/name)==pin for name,pin in load(PARENT/'FROZEN.json').items())
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False)
    rows=load(PARENT/'COHORT.json');selection=sorted(rows,key=lambda r:rt.digest(dict(case=r['case'],seed=SEED)))[:16]
    selected={r['case'] for r in selection};details=[]
    for row in rows:
        source=DATA/row['path'];assert sha(source)==row['input_sha256'];events=load(PARENT/row['file'])
        regions=bind_regions(source,events);folder=PARENT/'cases'/row['case']/'full'
        original=load(folder/'call_02/REQUEST.json');process=load(folder/'PROCESS.json');changed=annotate(original,process['reads'],events,regions)
        original_payload=json.loads(original['messages'][1]['content']);changed_payload=json.loads(changed['messages'][1]['content'])
        restored=copy.deepcopy(changed_payload)
        for r in restored['reader_evidence']:r.pop('source_field_spans');r.pop('source_kind')
        assert restored==original_payload and changed['messages'][0]['content']==original['messages'][0]['content']+SOURCE_INSTRUCTION
        old_body,old_reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(original)
        body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=4096)).prepare(changed)
        cost=sum(load(PARENT/'cases'/row['case']/leaf/'MODEL_COST.json')['tokens'] for leaf in ('shared_draft','shared_local','full'))
        final_tokens=load(folder/'api.json')['used_tokens'] if (folder/'api.json').exists() else load(folder/'call_02/api.json')['used_tokens']
        prefix_tokens=cost-final_tokens
        assert prefix_tokens+reserve<=360000
        filename=f'requests/{row["case"]}.json';save(out/filename,changed)
        details.append(dict(case=row['case'],file=filename,request_sha256=sha(out/filename),prepared_hash=rt.digest(body),
            original_prepared_hash=rt.digest(old_body),original_request_sha256=sha(folder/'call_02/REQUEST.json'),
            prefix_logical_calls=6,prefix_known_tokens=prefix_tokens,reservation=reserve,prior_reservation=old_reserve,
            pilot_selected=row['case'] in selected,source_file=row['path'],source_sha256=row['input_sha256']))
    manifest=dict(parent=str(PARENT),parent_prediction_sha256=sha(PARENT/'PREDICTIONS.json'),selection_seed=SEED,
        pilot_cases=[r['case'] for r in selection],n=117,pilot_n=16,all_quotes_and_existing_payload_fields_unchanged=True,
        max_new_pilot_calls=16,new_model_calls=0,code={str(p):sha(p) for p in HERE.glob('*.py')},cases=details,
        scope='Preview only, not ready-to-claim accuracy. Conditional one-step final-stage comparison on16hashselected development cases; frozen current policies/readbacks. Same7logicalcall budget percase, allprefix6charged. No cross-task RSI claim.',
        before_live='Implement finalstage executor, exact address validation/replay and typed budget/unknown guards; freeze fullprotocol/runtime before API. Selection already fixed here.',
        expansion_rule='Expand only if pilot has net jointgain, no lost parent jointpairs, valid sourceproofs and no material F1/precision degradation. Otherwise preserve negative and change the evidence-driven hypothesis rather than repeat until success.')
    save(out/'PREVIEW.json',manifest);save(out/'PREVIEW_FROZEN.json',dict(sha256=sha(out/'PREVIEW.json')))
    print(rt.canonical(dict(prepared=117,pilot_n=16,new_model_calls=0,all_quotes_unchanged=True,
        pilot_max_reserved=sum(r['reservation'] for r in details if r['pilot_selected']),all_case_budgets_fit=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
