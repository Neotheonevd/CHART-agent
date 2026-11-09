"""Offline scoring/accounting. Never launches a model or changes predictions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from run_attribution import HERE,save
from v28_rsi.benchmarks import RECOVERED,PRO,score_frozen


def accounting(root):
    journals=[(p,json.loads(p.read_text())) for p in root.rglob('api.json')]
    return {'calls':sum(d['calls'] for _,d in journals),'tokens':sum(d['used_tokens'] for _,d in journals),
            'unknown_reserved_tokens':sum(d['unknown_reserved_tokens'] for _,d in journals),
            'in_flight':sum(x['status']=='IN_FLIGHT' for _,d in journals for x in d['receipts']),
            'unknown':sum(x['status']=='UNKNOWN' for _,d in journals for x in d['receipts']),
            'by_stage':{str(p.parent.relative_to(root)):{k:d[k] for k in ('calls','used_tokens','unknown_reserved_tokens')} for p,d in journals}}


def attribution(root):
    frozen=json.loads((root/'PREDICTIONS_FROZEN.json').read_text())
    for name,h in frozen.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError('Frozen prediction was modified')
    cohort=json.loads((root/'cohort.json').read_text(encoding='utf-8'))
    pro_labels=json.loads((PRO/'scoring_only/labels.json').read_text(encoding='utf-8'))
    all_rows=[];by_dataset=defaultdict(list);u_trials=[]
    for row in cohort['rows']:
        folder=root/row['dataset']/row['case_id'];meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        for arm in ('legacy','fixed_u','rsi'):
            result=json.loads((folder/(arm+'.json')).read_text(encoding='utf-8'))
            score=score_frozen(row,result,meta)
            if row['dataset']=='pro':score['canonical_gold_mode']=pro_labels[row['case_id']]['ground_truth'].get('mode','')
            record={'dataset':row['dataset'],'case_id':row['case_id'],'arm':arm,'score':score,
                    'u_version':result.get('u_version',0),'u_used_later':result.get('adopted_u_used_in_later_live_generation',False),
                    'error':bool(result.get('error_type') or result.get('execution_error'))}
            all_rows.append(record);by_dataset[row['dataset']].append(record)
            if arm=='rsi':
                for t in result.get('u_trials',[]):
                    if t['kind']!='U_trial':continue
                    old=score_frozen(row,{'decision':t['old_decision']},meta)
                    new=score_frozen(row,{'decision':t['new_decision']},meta)
                    u_trials.append({'case_id':row['case_id'],'dataset':row['dataset'],'admitted':t['admitted'],
                        'old_score':old,'new_score':new,'later_live_use':record['u_used_later']})
    aggregate={}
    sys.path.insert(0,str(RECOVERED/'vendor/whowhen_pro'))
    from whowhen_eval.leaderboard import cell_metrics
    for dataset,records in by_dataset.items():
        aggregate[dataset]={}
        for arm in ('legacy','fixed_u','rsi'):
            rows=[r for r in records if r['arm']==arm];n=len(rows)
            keys=('agent','step','joint') if dataset=='who' else ('agent','step','mode','joint','all') if dataset=='pro' else ('primary_span_hit',)
            value={'n':n,'correct':{k:sum(bool(r['score'].get(k)) for r in rows) for k in keys},'errors':sum(r['error'] for r in rows),
                   'adopted_u_cases':sum(r['u_version']>0 for r in rows),'adopted_u_later_used_cases':sum(r['u_used_later'] for r in rows)}
            if dataset=='pro':
                value['official_subset_axes']=cell_metrics([{'fw':r['score']['framework'],
                    'a_correct':r['score']['agent'],'s_correct':r['score']['step'],'m_correct':r['score']['mode'],
                    'pr_mode':r['score']['predicted_mode'] or '', 'gt_mode':r['score']['canonical_gold_mode']} for r in rows])
            aggregate[dataset][arm]=value
        metric='primary_span_hit' if dataset=='trail' else 'joint'
        paired={}
        for base in ('legacy','fixed_u'):
            wins=[];losses=[]
            for case in {r['case_id'] for r in records}:
                a=next(r for r in records if r['case_id']==case and r['arm']==base)['score'][metric]
                b=next(r for r in records if r['case_id']==case and r['arm']=='rsi')['score'][metric]
                if b and not a:wins.append(case)
                if a and not b:losses.append(case)
            paired[base]={'wins':wins,'losses':losses,'net':len(wins)-len(losses)}
        aggregate[dataset]['paired_rsi']=paired
    return {'aggregate':aggregate,'rows':all_rows,'U_counterfactuals':u_trials,'accounting':accounting(root),
            'scope':'Development subsets. WHO cached original preparation; Pro/TRAIL fresh bounded transfer. TRAIL metric is custom primary localization.'}


def repair(root):
    if not (root/'scores.json').exists():raise ValueError('Repair run is not complete')
    rows=json.loads((root/'scores.json').read_text());aggregate={}
    for arm in ('initial','fixed_u','rsi'):
        selected=[r for r in rows if r['arm']==arm]
        aggregate[arm]={'n':len(selected),'success':sum(r['success'] for r in selected),
            'u_adopted':sum(r['u_version']>0 for r in selected),'u_later_used':sum(r['u_used_later'] for r in selected),
            'execution_errors':sum(r['execution_error'] for r in selected)}
    wins=[];losses=[]
    for case in {r['case_id'] for r in rows}:
        a=next(r for r in rows if r['case_id']==case and r['arm']=='fixed_u')
        b=next(r for r in rows if r['case_id']==case and r['arm']=='rsi')
        if b['success'] and not a['success']:wins.append(case)
        if a['success'] and not b['success']:losses.append(case)
    return {'aggregate':aggregate,'paired_rsi_fixed':{'wins':wins,'losses':losses,'net':len(wins)-len(losses)},
            'accounting':accounting(root),'rows':rows,'scope':'Controlled tau2 state recovery, not official full-dialogue score'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--attribution');p.add_argument('--repair');args=p.parse_args()
    result={}
    if args.attribution:result['attribution']=attribution(HERE/'studies'/args.attribution)
    if args.repair:result['repair']=repair(HERE/'studies'/args.repair)
    target=HERE/'studies'/('summary_'+(args.attribution or '')+'_'+(args.repair or '')+'.json')
    save(target,result)
    for k,v in result.items():print(k,json.dumps(v['aggregate'],ensure_ascii=False));print('COST',v['accounting']['calls'],v['accounting']['tokens'])
    print('SAVED',target)


if __name__=='__main__':main()
