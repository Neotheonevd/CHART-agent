"""Post-hoc U contribution audit. Refuses to load labels before predictions freeze."""
import argparse
import json
import sys
from pathlib import Path

from corex_rsi.data import score_whowhen
from corex_rsi.pro_adapter import pro_public, score_pro


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    root=args.run
    if not (root/'predictions_frozen_before_scoring.json').exists() or not (root/'results.json').exists():
        print(json.dumps({'status':'pending_no_gold_loaded'}))
        return 0
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    results=json.loads((root/'results.json').read_text(encoding='utf-8'))
    cases={c['case_id']:c for c in manifest['cases']}
    u_rows=[]
    for path in root.glob('*/session.json'):
        session=json.loads(path.read_text(encoding='utf-8'))
        if session['arm']!='rsi' or path.parent.name.endswith('-common'):
            continue
        item=cases[session['case_id']]
        for probe in session['log']:
            if probe['type']!='matched_probe' or not probe['meta']:
                continue
            row={'case_id':session['case_id'],'dataset':item['dataset'],'admitted':probe['admitted'],
                 'layer':probe['proposal']['patch']['layer'],'changed_descendant':probe['changed_descendant'],
                 'old_objective':probe['branches'].get('old',{}).get('objective'),
                 'new_objective':probe['branches'].get('new',{}).get('objective')}
            if item['dataset']!='tau2':
                for name in ('old','new'):
                    decision=probe['branches'].get(name,{}).get('diagnosis',{}).get('decision')
                    if item['dataset']=='whowhen':
                        scored=score_whowhen(item['path'],decision)
                    else:
                        case=pro_public(item['path'],manifest['pro_taxonomy'])
                        scored=score_pro(case,decision,manifest['pro_labels_scorer_only'],manifest['pro_harness'])
                    row[name+'_gold_score_after_freeze']=scored
                row['local_joint_gain']=int(row['new_gold_score_after_freeze']['joint_correct'])-int(row['old_gold_score_after_freeze']['joint_correct'])
            u_rows.append(row)
    pairs=[]
    for case_id,item in cases.items():
        group={s['arm']:s for s in results['sessions'] if s['case_id']==case_id}
        if set(group)!={'fixed_u','rsi'}:
            continue
        metric='successful_replay_observed' if item['dataset']=='tau2' else 'joint_correct'
        values={arm:bool(row.get(metric,False) if item['dataset']=='tau2' else row.get('score',{}).get(metric,False)) for arm,row in group.items()}
        gain=int(values['rsi'])-int(values['fixed_u'])
        pairs.append({'case_id':case_id,'dataset':item['dataset'],'metric':metric,'fixed_u':values['fixed_u'],'rsi':values['rsi'],'gain':gain,
                      'u_adopted':group['rsi'].get('u_adoptions',0)>0,
                      'new_u_live_invocations':group['rsi'].get('modified_u_live_invocations',0),
                      'recursive_revisions_adopted':group['rsi'].get('recursive_revision_adoptions',0),
                      'control_error':group['fixed_u']['status'] in {'error','shared_error','not_run'},
                      'rsi_error':group['rsi']['status'] in {'error','shared_error','not_run'},
                      'interpretation':'A win with a failed control requires paired revalidation; a win without U adoption is not U-specific evidence.'})
    official={}
    sys.path.insert(0,manifest['pro_harness'])
    from whowhen_eval.leaderboard import cell_metrics
    labels=json.loads(Path(manifest['pro_labels_scorer_only']).read_text(encoding='utf-8'))
    for arm in manifest['arms']:
        rows=[]
        for r in results['sessions']:
            if r['dataset']!='whowhen_pro' or r['arm']!=arm:
                continue
            sc=r['score'];lab=labels[r['case_id']]
            rows.append({'fw':lab['framework'],'a_correct':sc['agent_correct'],'s_correct':sc['step_correct'],'m_correct':sc['mode_correct'],
                         'gt_mode':str(lab['ground_truth'].get('mode') or ''),'pr_mode':str((r.get('decision') or {}).get('error_mode') or '')})
        official[arm]=cell_metrics(rows)
    result={'pairs':pairs,'u_local_counterfactuals_scored_only_after_freeze':u_rows,
            'pro_official_metric_recipe_on_small_requested_slice':official,
            'summary':{'raw_wins':sum(p['gain']>0 for p in pairs),'raw_losses':sum(p['gain']<0 for p in pairs),
                       'wins_with_u_and_no_control_error':sum(p['gain']>0 and p['u_adopted'] and not p['control_error'] and not p['rsi_error'] for p in pairs),
                       'admitted_u_with_positive_local_joint_gain':sum(r['admitted'] and r.get('local_joint_gain',0)>0 for r in u_rows),
                       'recursive_revision_adoptions':sum(p['recursive_revisions_adopted'] for p in pairs)},
            'limits':'Development pilot, small sample, fallible model admission reviewer; no statistical generalization or SOTA claim.'}
    (root/'u_contribution_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
