"""Development-only deterministic span ownership candidate, no new API call.

Resolve only decision-error locations on Step wrapper spans with exactly one
direct LLM child. No temporal-nearest, category relabel, gold ID, or added error.
This is a structural ownership hypothesis, not a claim of causal responsibility.
"""
from copy import deepcopy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'trail_full148_20261116'))
from common import *
from score_reference import aggregate

DECISION_CATEGORIES={'language-only','tool-related','poor information retrieval','incorrect memory usage',
    'tool output misinterpretation','incorrect problem identification','tool selection errors','formatting errors',
    'instruction non-compliance','resource abuse','goal deviation','task orchestration','context handling failures'}

def spans(value):
    if isinstance(value,dict):
        if isinstance(value.get('span_id'),str) and 'span_name' in value:yield value
        for child in value.values():yield from spans(child)
    elif isinstance(value,list):
        for child in value:yield from spans(child)

def resolve(trace,prediction):
    nodes={s['span_id']:s for s in spans(trace)};result=deepcopy(prediction);changes=[]
    for i,error in enumerate(result.get('errors',[])):
        old=error.get('location');parent=nodes.get(old,{})
        if not parent.get('span_name','').startswith('Step '):continue
        category=(error.get('category') or '').lower().strip()
        if category not in DECISION_CATEGORIES:continue
        candidates=[s for s in nodes.values() if s.get('parent_span_id')==old and s.get('span_name')=='LiteLLMModel.__call__']
        if len(candidates)!=1:continue
        child=candidates[0];attributes=child.get('span_attributes') or {}
        if not any(k.startswith('output') and value for k,value in attributes.items()):continue
        error['location']=child['span_id']
        changes.append(dict(error_index=i,category=error.get('category'),from_span=old,to_span=child['span_id'],
            rule='Step wrapper -> unique direct LLM child with nonempty output',
            evidence=dict(parent_span_name=parent['span_name'],child_parent_span_id=child['parent_span_id'],
                child_span_name=child['span_name'],output_field_names=[k for k in attributes if k.startswith('output')]),
            limitation='Structural source ownership only; no semantic entailment, outcome causality or gold correctness assumed.'))
    return result,changes

def main():
    out=ROOT/'runs/trail_owner_graph_dev12_20261116_01';out.mkdir(exist_ok=False)
    pilot=ROOT/'runs/trail_lossless_pilot12_20261116_01';reference=ROOT/'runs/trail_official_raw_full148_merged_20261116_01'
    rows=load(pilot/'COHORT.json');source={r['case']:r for r in load(pilot/'PREDICTIONS_FROZEN.json')['predictions']}
    save(out/'PROTOCOL_FROZEN.json',dict(n=12,scope='Exposed development diagnostic only, generated after examining node-type mismatches in these12. No held-out claim.',
        prediction_source_sha256=sha(pilot/'PREDICTIONS_FROZEN.json'),cohort_sha256=sha(pilot/'COHORT.json'),code_sha256=sha(Path(__file__)),
        rule='Eligible decision-error category; Step wrapper; exactlyone direct LiteLLMModel child with nonempty output. Change only location. Ambiguous/missing parents and tool/environment failures unchanged.',
        removed_graph_control='Identity mapping on exact same cached predictions; zero additional model calls for both.',
        diagnostic='Can known metadata hierarchy explain localization misses? Positive result would motivate evidence-backed endpoint competition, not validate responsibility or RSI.'))
    # Freeze every candidate prediction before opening labels in this script.
    predictions=[]
    for row in rows:
        assert sha(DATA/row['path'])==row['input_sha256'];prediction=source[row['case']]['prediction']
        proposed,changes=resolve(load(DATA/row['path']),prediction)
        predictions.append(dict(case=row['case'],domain=row['domain'],prediction=proposed,changes=changes))
    save(out/'PREDICTIONS_FROZEN.json',dict(sha256=digest(predictions),predictions=predictions))
    calculate=official_functions(['calculate_metrics','normalize_category'])['calculate_metrics'];categories=official_categories()
    metrics={'identity':[],'owner_graph':[]};cases=[]
    for row in predictions:
        truth=load(reference/'scoring_labels'/(row['case']+'.json'));record=dict(case=row['case'],domain=row['domain'],changes=row['changes'])
        for arm,pred in [('identity',source[row['case']]['prediction']),('owner_graph',row['prediction'])]:
            m=calculate(truth,pred,categories);m.update(case=row['case'],domain=row['domain']);metrics[arm].append(m)
            record[arm]=dict(location=m['location_accuracy'],joint=m['joint_accuracy'])
        cases.append(record)
    totals={domain:{arm:aggregate([r for r in records if domain=='ALL' or r['domain']==domain]) for arm,records in metrics.items()} for domain in ('GAIA','SWE Bench','ALL')}
    result=dict(scope='Development12 only, same cached model output. Graph metadata directly changes location; this is not a held-out graph benefit.',
        n=12,new_model_calls=0,changed_errors=sum(len(r['changes']) for r in cases),changed_cases=sum(bool(r['changes']) for r in cases),scores=totals,per_case=cases,
        deployed=False,next='If useful, validate source support and mixed/tool/ambiguous counterexamples, then freeze prospective128-case candidate. Do not map every wrapper to a model node without conditions.')
    save(out/'SCORES.json',result);save(ROOT/'reports/TRAIL_OWNER_GRAPH_DEV12_SCORES_20261116.json',result)
    print(canonical(dict(changed_errors=result['changed_errors'],changed_cases=result['changed_cases'],new_model_calls=0,
        scores={d:{a:{k:v for k,v in t.items() if k!='per_category'} for a,t in arms.items()} for d,arms in totals.items()})))

if __name__=='__main__':main()
