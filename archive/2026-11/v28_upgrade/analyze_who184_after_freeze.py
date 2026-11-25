"""Post-run coverage and learning diagnostics. Never used by inference."""
import argparse
from collections import Counter
import json

import run_who184_accumulation as m


def analyze(name):
    out=m.study(name)
    manifest=m.read(out/'PREDICTIONS_FROZEN.json')
    assert len(manifest)==368 and all(m.sha(out/p)==v for p,v in manifest.items())
    scores=m.read(out/'SCORES.json')
    assert scores['all_inference_completed'],'Do not diagnose a stopped queue as a full run'
    rows=m.read(out/'COHORT.json')
    coverage=Counter();details=[]
    behavior={arm:Counter() for arm in m.ARMS}
    for row in rows:
        truth=m.read(row['public_path'])
        packet=json.loads(row['request']['messages'][1]['content'])
        cards=packet['event_cards']
        wanted_step=str(truth['mistake_step'])
        gold_cards=[c for c in cards if str(c['step'])==wanted_step]
        agents={c.get('agent') for c in cards}|{c.get('recorded_speaker') for c in cards}
        step_possible=bool(gold_cards)
        protocol_joint_possible=step_possible and truth['mistake_agent'] in agents
        recorded_joint_possible=any(truth['mistake_agent'] in (c.get('agent'),c.get('recorded_speaker')) for c in gold_cards)
        coverage['step_representable']+=step_possible
        coverage['joint_protocol_representable']+=protocol_joint_possible
        coverage['joint_recorded_at_gold_step']+=recorded_joint_possible
        old=row['baseline'];old_joint=old['agent']==truth['mistake_agent'] and str(old['step'])==wanted_step
        coverage['original_wrong_with_step_missing']+=not old_joint and not step_possible
        coverage['original_wrong_but_joint_protocol_representable']+=not old_joint and protocol_joint_possible
        for arm in m.ARMS:
            pred=m.read(out/'cases'/row['case']/arm/'PREDICTION.json').get('decision')
            if not pred:
                behavior[arm]['failed']+=1
                behavior[arm]['original_correct_on_failed_rows']+=old_joint
                continue
            current_joint=pred['agent']==truth['mistake_agent'] and str(pred['step'])==wanted_step
            behavior[arm]['valid_predictions']+=1
            behavior[arm]['original_joint_on_these_rows']+=old_joint
            behavior[arm]['current_joint_on_these_rows']+=current_joint
            behavior[arm]['joint_wins_over_original']+=current_joint and not old_joint
            behavior[arm]['joint_losses_to_original']+=old_joint and not current_joint
            behavior[arm]['changed_point_predictions']+=(pred['agent'],str(pred['step']))!=(old['agent'],str(old['step']))
        details.append({'case':row['case'],'step_representable':step_possible,
            'joint_protocol_representable':protocol_joint_possible,'joint_recorded_at_gold_step':recorded_joint_possible})
    learning={arm:Counter() for arm in m.ARMS};rejects={arm:Counter() for arm in m.ARMS}
    meta_changes=[]
    for p in out.glob('blocks/*/learning/*/UPDATE.json'):
        r=m.read(p);arm='fixed' if p.parent.name.startswith('fixed') else 'recursive'
        learning[arm]['attempts']+=1
        learning[arm]['adopted']+=r['changed']
        learning[arm]['declined']+=not r['changed'] and not r['error']
        if r['error']:rejects[arm][r['error']['message']]+=1
        if r['function']=='revise' and r['changed']:
            meta_changes.append({'block':int(p.parents[2].name),'updates':r['raw']['updates'],
                'defect':r['raw'].get('defect'),'expected_effect':r['raw'].get('expected_effect')})
    result={'run':name,'n':184,'evaluation_after_full_prediction_freeze':True,
        'counts':scores['counts'],'coverage':dict(coverage),'coverage_details':details,
        'completed_request_behavior_diagnostic':{a:dict(c) for a,c in behavior.items()},
        'learning':{a:dict(c) for a,c in learning.items()},'rejection_reasons':{a:dict(c) for a,c in rejects.items()},
        'adopted_updater_changes':sorted(meta_changes,key=lambda x:x['block']),
        'limitations':['Historical development stream, not an unseen test.',
            'Original v28 baseline is cached historical output; recursive-vs-fixed compares current matched call ceilings.',
            'First16cases and identical requests share recorded responses; cache savings are not algorithmic efficiency.',
            'Transport failures remain in the full184 denominator. Coverage ceilings are post-hoc oracle diagnostics, not achieved scores.',
            'This run updates only comparison prompts, not evidence acquisition, candidate generation or native task repair.']}
    m.save(out/'POSTFREEZE_ANALYSIS.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('coverage_details','adopted_updater_changes')},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    analyze(p.parse_args().run)
