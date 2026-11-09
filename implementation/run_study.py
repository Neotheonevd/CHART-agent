"""Bounded cross-dataset study; attribution gold loaded only after predictions freeze."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

from run_experiment import HTTPConfig, HTTPDiagnosisProvider, ROOT, freeze_sources, load_provider_dotenv, summarize
from corex_rsi.data import digest, score_whowhen, whowhen_public
from corex_rsi.engine import Session
from corex_rsi.pro_adapter import pro_public, score_pro
from corex_rsi.checkpoint import restore


def write(path, value):
    temp=path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


def metrics(rows, plan):
    result={}
    for dataset in sorted({c['dataset'] for c in plan['cases']}):
        count=sum(c['dataset']==dataset for c in plan['cases'])
        result[dataset]={}
        for arm in plan['arms']:
            group=[r for r in rows if r['dataset']==dataset and r['arm']==arm]
            d={'planned_denominator':count,'sessions':len(group),'errors':sum(r['status'] in {'error','not_run','shared_error'} for r in group),
               'attributed_model_calls':sum(r.get('attributed_calls',0) for r in group),
               'attributed_tokens':sum(r.get('attributed_tokens',0) for r in group),
               'u_adoptions':sum(r.get('u_adoptions',0) for r in group),'recursive_revision_adoptions':sum(r.get('recursive_revision_adoptions',0) for r in group)}
            if dataset=='tau2':
                d['successful_recoveries']=sum(r.get('successful_replay_observed',False) for r in group)
            else:
                for axis in ('agent_correct','step_correct','joint_correct','mode_correct','all_correct'):
                    d[axis]=sum(r.get('score',{}).get(axis,False) for r in group)
                if dataset=='whowhen_pro':
                    d['note']='Development slice; report by framework. This pooled count is not the official framework-macro benchmark score.'
            result[dataset][arm]=d
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dotenv',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True,exist_ok=False)
    code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.py') if 'runs' not in p.parts}
    frozen={**copy.deepcopy(plan),'code_sha256':code,'plan_sha256':hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            'inference_gold_access':False,'diagnostic_admission':'source-grounded blind model review: fallible, never a substitute for gold scoring',
            'order_rule':'alternate arm order by case position, independent of outcomes'}
    write(args.output/'manifest.json',frozen)
    freeze_sources(args.output,code)
    if not args.execute:
        print(json.dumps({'status':'prepared_no_network','case_count':len(plan['cases']),'budgets':plan['budgets']}))
        return 0
    if not args.dotenv:
        raise ValueError('Provide an existing provider config for real execution')
    cfg=load_provider_dotenv(args.dotenv)
    original=os.environ.get('DEEPSEEK_API_KEY')
    os.environ['DEEPSEEK_API_KEY']=cfg['DEEPSEEK_API_KEY']
    rows,shared,objects=[],[],{}
    try:
        b=plan['budgets']
        provider=HTTPDiagnosisProvider(HTTPConfig(base_url=cfg['DEEPSEEK_API_BASE'],model=cfg['DEEPSEEK_MODEL'],dry_run=False,
            max_calls=b['global_calls'],max_total_tokens=b['global_tokens'],max_output_tokens=b['max_output_tokens'],timeout_seconds=90,
            journal_path=str(args.output/'provider_journal.json')))
        frozen['provider_model']=cfg['DEEPSEEK_MODEL']
        write(args.output/'manifest.json',frozen)
        stop=False
        for position, item in enumerate(plan['cases']):
            if stop or provider.blocked_unknown:
                break
            dataset=item['dataset']
            workflow=None
            if dataset in {'whowhen','whowhen_pro'}:
                path=Path(item['path'])
                if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                    raise ValueError('Frozen source changed')
                case=whowhen_public(path) if dataset=='whowhen' else pro_public(path,plan['pro_taxonomy'])
            elif dataset=='tau2':
                from corex_rsi.tau2_adapter import Tau2Recovery
                workflow=Tau2Recovery(plan['tau2_root'],item['task_id'],actors=tuple(item['actors']),max_changes=item['max_changes'])
                case=workflow.case(item['case_id'])
            else:
                raise ValueError('Unknown dataset adapter')
            objects[case.case_id]=case
            cache=plan.get('shared_checkpoints',{}).get(case.case_id)
            if cache:
                warm_ws,warm_calls=restore(case,cache['session'],cache['hash'])
                warm_tokens=cache['tokens'];okay=True
                shared.append({'case_id':case.case_id,'status':'prepared','calls':warm_calls,'tokens':warm_tokens,
                               'checkpoint':warm_ws.hash,'initial_recovery':False,'environment_cost':cache['environment_cost'],
                               'reused_public_checkpoint':cache['session'],'model_cost_billed_in_prior_run':True})
            else:
                before=provider.used_tokens
                common=Session(case,provider,args.output/(case.case_id+'-common'),arm='fixed_u',workflow=workflow,max_calls=6,max_rounds=1,
                               probe_horizon=b.get('probe_horizon',2))
                okay=common.prepare()
                warm_ws,warm_calls=common.workspace,common.calls
                warm_tokens=provider.used_tokens-before
                shared.append({'case_id':case.case_id,'status':common.status,'calls':warm_calls,'tokens':warm_tokens,
                               'checkpoint':warm_ws.hash,'initial_recovery':bool(common.best_repair),
                               'environment_cost':dict(workflow.stats) if workflow else None})
            write(args.output/'progress.json',{'sessions':rows,'shared':shared,'accounting':provider.accounting()})
            if not okay:
                for arm in plan['arms']:
                    rows.append({'case_id':case.case_id,'dataset':dataset,'arm':arm,'status':'shared_error','decision':warm_ws.decision,
                                 'successful_replay_observed':bool(common.best_repair),'attributed_calls':warm_calls,'attributed_tokens':warm_tokens})
                stop=provider.blocked_unknown or any(e.get('error_type') in {'BudgetExceeded','UnknownResult'} for e in common.log)
                continue
            order=list(plan['arms']) if position%2==0 else list(reversed(plan['arms']))
            for arm in order:
                start_calls,start_tokens=provider.calls,provider.used_tokens
                if dataset=='tau2':
                    # Each arm owns its replay budget and environment counters.
                    # Sharing a mutable counter would penalize the second arm.
                    workflow=Tau2Recovery(plan['tau2_root'],item['task_id'],actors=tuple(item['actors']),max_changes=item['max_changes'],
                                          max_replays=b.get('replays_per_arm',max(200,b['calls_per_arm']*6)))
                tools_before=dict(workflow.stats) if workflow else None
                session=Session(case,provider,args.output/(case.case_id+'-'+arm),arm=arm,workflow=workflow,max_calls=b['calls_per_arm'],
                    max_rounds=b['rounds'],warm_start=warm_ws,warm_calls=warm_calls,diagnostic_validation='blind_review',
                    probe_horizon=b.get('probe_horizon',2))
                output=session.run()
                row={**summarize(output),'dataset':dataset,'actual_provider_calls':provider.calls-start_calls,
                     'actual_tokens':provider.used_tokens-start_tokens,'attributed_calls':provider.calls-start_calls+warm_calls,
                     'attributed_tokens':provider.used_tokens-start_tokens+warm_tokens,
                     'initial_recovery':shared[-1]['initial_recovery'],'framework':item.get('framework')}
                if workflow:
                    row['additional_environment_cost']={k:workflow.stats[k]-tools_before[k] for k in tools_before}
                    row['arm_initialization_environment_cost']=tools_before
                    row['attributed_environment_cost']={k:row['additional_environment_cost'][k]+tools_before[k]+shared[-1]['environment_cost'][k] for k in tools_before}
                rows.append(row)
                write(args.output/'progress.json',{'sessions':rows,'shared':shared,'accounting':provider.accounting()})
                print(json.dumps({k:row.get(k) for k in ('dataset','case_id','arm','status','attributed_calls','u_adoptions','recursive_revision_adoptions','successful_replay_observed')},ensure_ascii=False),flush=True)
                if provider.blocked_unknown or any(e.get('error_type') in {'BudgetExceeded','UnknownResult'} for e in output['log']):
                    stop=True
                    break
        # No attribution gold has been read by any participant up to this point.
        predictions={'sessions':rows,'shared_preparation':shared,'accounting':provider.accounting(),
                     'attribution_gold_not_yet_loaded':True}
        write(args.output/'predictions_frozen_before_scoring.json',predictions)
        lookup={(r['case_id'],r['arm']):r for r in rows}
        for item in plan['cases']:
            for arm in plan['arms']:
                key=(item['case_id'],arm)
                if key not in lookup:
                    row={'case_id':key[0],'dataset':item['dataset'],'arm':arm,'status':'not_run','decision':None}
                    rows.append(row);lookup[key]=row
                row=lookup[key]
                if item['dataset']=='whowhen':
                    row['score']=score_whowhen(Path(item['path']),row.get('decision'))
                elif item['dataset']=='whowhen_pro':
                    case=objects.get(item['case_id']) or pro_public(item['path'],plan['pro_taxonomy'])
                    row['score']=score_pro(case,row.get('decision'),plan['pro_labels_scorer_only'],plan['pro_harness'])
        result={'sessions':rows,'shared_preparation':shared,'metrics':metrics(rows,plan),'accounting':provider.accounting(),
                'predictions_frozen_sha256':hashlib.sha256((args.output/'predictions_frozen_before_scoring.json').read_bytes()).hexdigest(),
                'scope':plan['scope'],'stopped_by_global_budget_or_unknown':stop or provider.blocked_unknown}
        write(args.output/'results.json',result)
        print(json.dumps({'metrics':result['metrics'],'calls':provider.calls,'tokens':provider.used_tokens,'stopped':result['stopped_by_global_budget_or_unknown']},ensure_ascii=False),flush=True)
        return 2 if stop or provider.blocked_unknown else 0
    finally:
        if original is None:
            os.environ.pop('DEEPSEEK_API_KEY',None)
        else:
            os.environ['DEEPSEEK_API_KEY']=original


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'status':'study_error','error_type':type(exc).__name__}))
        raise SystemExit(2)
