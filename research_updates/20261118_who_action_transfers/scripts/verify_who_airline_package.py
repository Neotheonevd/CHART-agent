"""Verify independently sealed Who&When and Airline evidence and create the research update manifest."""
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'runs'
WHO = ['who_retrospective184_20261118_01','who_blind_challenge184_20261118_01',
       'who_vote_registration184_20261118_01','who_rejected_claims184_20261118_01']
AIR = ['tau2_airline_transfer800_20261118_01','tau2_airline_contracts800_20261118_01']
MANIFEST = ROOT/'reports/NEXT_WHO_CORRECTION_RESEARCH_20261118.json'


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    files = {Path(__file__).resolve()}
    def include(run):
        files.update(f for f in run.iterdir() if f.suffix=='.json' or f.name.startswith('OFFICIAL_'))
    def check_codes(entries):
        for path,pin in entries.items():
            file = ROOT/path
            assert digest(file)==pin
            files.add(file)
    for name in WHO:
        run = RUNS/name
        done, audit, score, protocol = (load(run/f) for f in ('DONE.json','AUDIT.json','SCORES.json','PROTOCOL.json'))
        assert done['passed'] and audit['passed'] and score['passed'] and audit['exact_parent_ledgers']==184
        assert len(load(run/'PREDICTIONS.json'))==184
        assert done['score_sha256']==digest(run/'SCORES.json')
        assert done['audit_sha256']==score['audit_sha256']==digest(run/'AUDIT.json')
        assert score['predictions_sha256']==audit['predictions_sha256']==digest(run/'PREDICTIONS.json')
        assert audit['protocol_sha256']==load(run/'PROTOCOL_FROZEN.json')['sha256']==digest(run/'PROTOCOL.json')
        assert all(digest(run/k)==v for k,v in load(run/'PREDICTIONS_FROZEN.json').items())
        check_codes(protocol['code'])
        include(run)
    primary = RUNS/WHO[-1]
    deployment = load(primary/'DEPLOYMENT_VERIFIED.json')
    assert deployment['passed'] and deployment['exact_per_case_ledgers']==184 and deployment['completed_restart_submissions']==0
    assert deployment['predictions_sha256']==digest(primary/'PREDICTIONS.json')
    check_codes({'scripts/deploy_who_terminal_rejection.py':deployment['script_sha256']})
    control = RUNS/'who_correction_coverage_controls184_20261118_01'
    result = load(control/'RESULT.json')
    assert result['passed'] and result['official_primary_ranks_verified']==184 and result['plans_sha256']==digest(control/'PLANS.json')
    assert all(digest(control/k)==h for k,h in load(control/'FROZEN.json').items())
    check_codes({'scripts/compare_who_nomination_controls.py':load(control/'PROTOCOL.json')['code_sha256']})
    include(control)
    for name in AIR:
        run = RUNS/name
        p,score = load(run/'PROTOCOL.json'),load(run/'SCORES.json')
        assert score['total']['n']==800 and score['new_remote_calls']==score['new_agent_dialogues']==0
        assert score['protocol_sha256']==load(run/'PROTOCOL_FROZEN.json')['sha256']==digest(run/'PROTOCOL.json')
        assert score['predictions_sha256']==digest(run/'PREDICTIONS.json') and score['paired_sha256']==digest(run/'PAIRED.json')
        assert len(load(run/'PREDICTIONS.json'))==len(load(run/'PAIRED.json'))==800
        assert all(digest(run/k)==v for k,v in load(run/'PREDICTIONS_FROZEN.json').items())
        check_codes(p['code'] if 'code' in p else p['new_codes'])
        include(run)
    air = RUNS/AIR[-1]
    ap,audit = load(air/'AUDIT_PROTOCOL.json'),load(air/'AUDIT.json')
    assert audit['passed'] and audit['all_original_trajectories_reconstructed']==audit['official_communication_checks']==800
    assert audit['native_gold_tasks']==50 and audit['reward_pairs_sha256']==digest(air/'REWARD_PAIRS.json')
    assert audit['audit_protocol_sha256']==load(air/'AUDIT_PROTOCOL_FROZEN.json')['sha256']==digest(air/'AUDIT_PROTOCOL.json')
    assert ap['scores_sha256']==digest(air/'SCORES.json') and ap['frozen_predictions_sha256']==digest(air/'PREDICTIONS.json')
    check_codes({'scripts/audit_airline_contracts.py':ap['script_sha256']})
    prefix = RUNS/'tau2_airline_prefix800_20261118_01'
    prefix_protocol, prefix_scores = (load(prefix/f) for f in ('PROTOCOL.json','SCORES.json'))
    assert prefix_scores['passed'] and prefix_scores['total']['n']==800
    assert prefix_protocol['base_audit_sha256']==digest(air/'AUDIT.json')
    assert prefix_scores['protocol_sha256']==load(prefix/'PROTOCOL_FROZEN.json')['sha256']==digest(prefix/'PROTOCOL.json')
    assert prefix_scores['predictions_sha256']==digest(prefix/'PREDICTIONS.json') and prefix_scores['paired_sha256']==digest(prefix/'PAIRED.json')
    assert all(digest(prefix/k)==h for k,h in load(prefix/'PREDICTIONS_FROZEN.json').items())
    check_codes(prefix_protocol['code'])
    include(prefix)
    forward = prefix_scores['total']['arms']['first_three']
    total = audit['total']
    main,control_arm = total['arms']['full'],total['arms']['last_attempt_on_flagged']
    note = dict(date='2026-11-18',main='3166604ac0eaee0b6456e4a378c4aa02a7987c62',
        research_parent='488d6b73f50124db773ea7b35b71df5bffe375a0',
        previous_publication='reports/github_updates/who_cohort_budget_20261118',
        publication='reports/github_updates/who_correction_research_20261118',
        study=primary.relative_to(ROOT).as_posix(),report='reports/WhoWhen_纠错提名与终局来源裁决_20261118.txt',
        all_joint={k:v['joint'] for k,v in load(primary/'SCORES.json')['summary']['all']['arms'].items()},
        additional_verified_files={f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)},
        summary=(f"τ² Airline 的 800 条官方历史对话上，订单证据与航空政策触发 {main['attempts']} 次单步干预。"
                 f"固定后续对话，官方数据库及沟通合成成功数从 {total['archived_successes']} 升至 {main['successes']}/800，"
                 f"新增 {main['wins']} 条、损失 {main['losses']} 条，涉及 {len(main['winning_tasks'])} 个任务。"
                 f"同一批逐例删除最后一次尝试写入，对照为 {control_arm['successes']}/800。"
                 f"只读取调用前信息的三项精简版达到 {forward['successes']}/800，修对 {forward['wins']} 条、改错 {forward['losses']} 条。"
                 "Who&When 的 184 题完整回放得到 83 个联合正确，唯一新增题曾参与设计，另 183 题的预测相同。"
                 "附来源提名、独立复读与裁决消融，两项研究均无新增模型调用。"),
        commit_title='Verify offline Airline policy interventions across 800 trajectories and document the 83/184 Who development candidate',
        next='Evaluate the Airline decision at intervention time in fresh paired dialogues when live assessment is available. Keep Who 82 as the development reference for prospective work. Get missing frozen materials for the historical matched comparison.')
    MANIFEST.write_bytes((json.dumps(note,ensure_ascii=False,indent=2)+'\n').encode())
    print({'checked_files':len(files),'airline_fixed_reward':main['successes'],'matched_last_write_reward':control_arm['successes']})


if __name__=='__main__':
    build()
