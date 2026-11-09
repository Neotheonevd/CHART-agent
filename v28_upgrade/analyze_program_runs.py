"""Read-only aggregation of frozen program experiments and actual API ledgers."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from run_attribution import HERE,save
from v28_rsi.benchmarks import RECOVERED
from v28_rsi.trail_native import summarize_native


def analyze(name):
    root=HERE/'studies'/name
    if (root/'INVALID_RUN.json').exists():return {'invalid':True,'reason':'No model was executed; excluded from experiment metrics'}
    hashes=json.loads((root/'PREDICTIONS_FROZEN.json').read_text())
    for path,value in hashes.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=value:raise ValueError('Prediction changed after freezing')
    scores=json.loads((root/'scores.json').read_text());groups=defaultdict(list)
    for row in scores:groups[(row['dataset'],row['arm'])].append(row)
    aggregate={}
    for (dataset,arm),rows in groups.items():
        key=dataset+'/'+arm;metrics={}
        for metric in ('agent','step','mode','joint','all','success','primary_span_hit'):
            if any(metric in r['score'] for r in rows):metrics[metric]=sum(bool(r['score'].get(metric)) for r in rows)
        aggregate[key]={'n':len(rows),'correct':metrics,
            'stage_calls_including_prefix':sum(r.get('total_stage_calls') or r.get('new_calls') or r.get('calls',0) for r in rows),
            'stage_tokens_including_prefix':sum(r.get('total_stage_tokens') or r.get('new_tokens',0) for r in rows),
            'new_continuation_calls':sum(r.get('new_calls',0) for r in rows),
            'new_continuation_tokens':sum(r.get('new_tokens',0) for r in rows),
            'logical_stage_calls':sum(r.get('logical_stage_calls',r.get('total_stage_calls',r.get('new_calls',0))) for r in rows),
            'logical_stage_tokens':sum(r.get('logical_stage_tokens',r.get('total_stage_tokens',r.get('new_tokens',0))) for r in rows),
            'paired_response_reuses':sum(r.get('paired_response_reuses',0) for r in rows),
            'cross_arm_response_reuses':sum(r.get('cross_arm_response_reuses',0) for r in rows),
            'meta_policy_gain_cases':sum(r.get('meta_policy_gains',0)>0 for r in rows),
            'observed_meta_gain_cases':sum(r.get('meta_gains',r.get('meta_probe_gains',0))>0 for r in rows)}
        if any('trail_native' in r['score'] for r in rows):
            if not all('trail_native' in r['score'] for r in rows):raise ValueError('Native TRAIL denominator is incomplete')
            aggregate[key]['native_trail']=summarize_native([r['score']['trail_native'] for r in rows])
        if dataset=='pro' and all(r['score'].get('canonical_gold_mode') is not None for r in rows):
            sys.path.insert(0,str(RECOVERED/'vendor/whowhen_pro'))
            from whowhen_eval.leaderboard import cell_metrics
            aggregate[key]['official_pro_subset_axes']=cell_metrics([{'fw':s['framework'],'a_correct':s['agent'],
                's_correct':s['step'],'m_correct':s['mode'],'pr_mode':s['predicted_mode'] or '',
                'gt_mode':s['canonical_gold_mode']} for s in (r['score'] for r in rows)])
    ledgers=[json.loads(p.read_text()) for p in root.rglob('api.json')]
    accounting={'new_api_calls':sum(d['calls'] for d in ledgers),'known_new_tokens':sum(d['used_tokens'] for d in ledgers),
        'unknown_reserved_tokens':sum(d['unknown_reserved_tokens'] for d in ledgers),
        'unknown_requests':sum(r['status']=='UNKNOWN' for d in ledgers for r in d['receipts']),
        'in_flight_requests':sum(r['status']=='IN_FLIGHT' for d in ledgers for r in d['receipts'])}
    behavior={'new_meta_invocations':0,'valid_new_meta_children':0,'new_meta_children_executed':0,'measured_meta_gains':0}
    for p in root.rglob('recursive.json'):
        d=json.loads(p.read_text(encoding='utf-8'))
        for probe in d.get('meta_continuation_probes',[]):
            new=probe['branches']['new'];behavior['new_meta_invocations']+=1
            generated=new.get('descendant_generated',bool(new.get('child_hash')))
            behavior['valid_new_meta_children']+=bool(generated)
            behavior['new_meta_children_executed']+=bool(generated and new.get('child_hash') and any(
                r.get('stage')=='program_execution' and r.get('function')=='improve'
                and (r.get('mode')=='continuation_new_descendant' or r.get('mode','').startswith('continuation_new_meta:program_self_test')) and r.get('program_hash')==new['child_hash']
                for r in d.get('records',[])))
            behavior['measured_meta_gains']+=probe['new_meta_measured_gain']
    return {'aggregate':aggregate,'accounting':accounting,'recursive_behavior':behavior,
        'scope':'Development subset / same-context recovery, not independent full benchmark. Shared preparation/history costs remain referenced in each protocol.'}


if __name__=='__main__':
    names=['self_program_pilot_01','self_program_repair_02','self_program_repair_03','self_program_diagnosis_03b',
           'frozen_repair_04','frozen_diagnosis_04','frozen_repair_05','frozen_diagnosis_05']
    names += sorted(p.name for p in (HERE/'studies').glob('role_*')
                    if (p/'PREDICTIONS_FROZEN.json').exists() and (p/'scores.json').exists())
    results={name:analyze(name) for name in names}
    save(HERE/'studies/PROGRAM_EXPERIMENT_AUDIT.json',results)
    for name in ('frozen_repair_05','frozen_diagnosis_05'):
        print(name,json.dumps(results[name],ensure_ascii=False))
