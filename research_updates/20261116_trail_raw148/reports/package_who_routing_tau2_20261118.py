"""Build a checked research-branch update from sealed studies, then verify remote blobs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports'
STAGE=REPORT/'github_updates'
TAG='WHO_ROUTING_TAU2_PROGRESS9_20261118'
PREFIX='research_updates/20261116_trail_raw148/'
BRANCH='codex/trail-raw148-research-20261116'
PR='https://github.com/Neotheonevd/corex-rsi/pull/1'
PARENT=STAGE/'TAU2_PROGRESS_OBLIGATION_PROGRESS8_COMMIT_20261117.json'
MAIN='3166604ac0eaee0b6456e4a378c4aa02a7987c62'
RUN=ROOT/'runs'
WHO=RUN/'who_evidence_routing184_20261118_01'
SYM=RUN/'who_decisive_pair_preflight184_20261118_01'
ABL=RUN/'tau2_independent_ablation114_live_20261117_01'
PROBE=RUN/'tau2_independent_ablation114_probe_20261117_01'
LIVE=RUN/'tau2_chronological114_live_20261117_01'
EXT=RUN/'tau2_chronological_offline_extension_20261118_01'
REC=RUN/'tau2_chronological_checkpoint_recovery97_20261118_01'
NEXT=REPORT/'NEXT_RESEARCH_TASK_ACTIVE_20261118.json'
CHINESE=REPORT/'CERI_三数据集研究进展_20261118.txt'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(suffix):
    return STAGE/(TAG+'_'+suffix)


def check_result(folder,name,seal,key):
    assert load(folder/seal)[key]==sha(folder/name)
    return load(folder/name)


def artifact_state():
    w=check_result(WHO,'SCORES.json','DONE.json','score_sha256')
    for name,pin in load(WHO/'PREDICTIONS_FROZEN.json').items():
        assert sha(WHO/name)==pin
    for rel,pin in load(WHO/'PROTOCOL.json')['code'].items():
        assert sha(ROOT/rel)==pin
    assert w['passed'] and w['predictions_sha256']==sha(WHO/'PREDICTIONS.json')
    ceiling=load(REPORT/'WHO_ROUTING_CEILING_20261118.json')
    assert ceiling['scores_sha256']==sha(WHO/'SCORES.json') and ceiling['n']==184
    a=load(ABL/'OFFLINE_AUDIT.json')
    assert a['passed'] and a['native_paths_or_exact_cap_stops']==570 and a['summary_sha256']==sha(ABL/'SUMMARY.json')
    for rel,pin in load(ABL/'STUDY_FROZEN.json')['files'].items():
        assert sha(ABL/rel)==pin
    live=load(LIVE/'AUDIT_097.json'); rec=load(REC/'RESULT.json')
    assert live['passed'] and live['own_chronological_chains'] and live['paths']==194
    assert live['pairs_sha256']==sha(LIVE/'PAIRS.json') and live['summary_sha256']==sha(LIVE/'SUMMARY.json')
    assert rec['passed'] and rec['original_bytes_preserved'] and rec['recovery_api_calls']==0
    assert load(LIVE/'BATCH_013_DONE.json')['proof_sha256']==sha(REC/'RESULT.json')
    ext=check_result(EXT,'RESULT.json','DONE.json','result_sha256')
    assert ext['passed'] and ext['prefix_audit_sha256']==sha(LIVE/'AUDIT_097.json')
    assert ext['summary']['full_learning']['scored']==114 and ext['summary']['frozen_learning']['scored']==97
    pre=load(SYM/'RESULT.json'); commit=load(REPORT/'WHO_DECISIVE_NATIVE_COMMIT_FIXTURES_20261118.json')
    assert pre['passed'] and pre['rows_sha256']==sha(SYM/'ROWS.json')
    assert all(sha(ROOT/'src/who_decisive_pair_20261118'/k)==v for k,v in pre['code'].items())
    assert commit['passed'] and commit['prior_preflight_sha256']==sha(SYM/'RESULT.json') and commit['measured_accuracy'] is None
    trail=load(REPORT/'TRAIL_PAIR_SCHEMA117_SCORES_20261117.json')
    old=load(RUN/'tau2_full_ceri114_compat_20261117_01/OFFLINE_AUDIT.json')
    assert old['passed'] and old['completed_pairs']==114 and trail['n']==117
    return w,ceiling,a,live,rec,ext,pre,commit,trail,old


def prepare():
    w,b,a,l,r,x,s,c,t,old=artifact_state()
    base=load(PARENT)
    assert base['sha']=='e042bee7e99a0e4d166fb5bf3f127ad4455c36bd'
    who=w['summary']
    lines=['CERI 研究进展　2026-11-18','',
        'Who&When 的学习版在 184 条公开开发轨迹上达到 73 条联合正确。原本地版本为 72，合作者报告 79。τ² 完整学习组沿自己的经验状态运行，114 条全部成功。用相同任务复现的原合作源码成功 113 条。TRAIL-GAIA 本轮沿用 117 条的已有分数。','',
        'Who&When　原文补充策略与学习消融','',
        '每一题先根据原始输入判断所有步骤是否都有正文可见，再决定是否给候选提议器补充遗漏的原文窗口。每组沿用同一组种子、两次取证、每题最多三次种子后调用、200,000 token 预算和相同的 DeepSeek Flash。先固定划分、路由规则、投票条件和评分办法，再封存逐例预测，最后调用原评测程序解析主体与步骤。',
        '训练阶段从算法生成和人工构造两组各取 24 题。在每种可见性条件下交替使用两种视图。可验证的生产者与使用者关系记一分，原文支持的责任交接再记一分。两组接收相同的 48 次路由选择。验收阶段的 136 题中，学习组使用冻结的反馈统计，移除学习的组使用原来的简短视图。训练与验收分开，这 184 条公开题在项目前期均有开发暴露。','',
        '版本                       训练 Joint/48   验收 Joint/136   合计 Joint/184   验收逻辑 tokens']
    for key,label in [('compact','固定原文视图'),('expanded','每题都补充原文'),('missing_step_only','仅向缺少整步正文的题补原文'),('learned','使用学习结果'),('learning_removed','移除学习结果')]:
        lines.append(f"{label}    {who['calibration']['arms'][key]['joint']}/48    {who['evaluation']['arms'][key]['joint']}/136    {who['all']['arms'][key]['joint']}/184    {who['evaluation']['arms'][key]['tokens']:,}")
    lines += ['',f"验收阶段学习组逐题 4 胜、2 负、130 平，主体从 81 正确增加到 83，步骤从 59 增加到 60。逻辑 token 增加 {100*b['holdout_logical_token_change']:.2f}%，调用从 518 增加到 521。6 个成绩不同的案例都来自算法生成组。双侧配对符号检验的描述性 p 值为 {b['exact_two_sided_sign_p']:.4f}，目前的优势只相差两例。",
        '反馈本身也值得核对。学习组在验收阶段取得 91 条验证关系和 28 条有依据的交接，控制组分别为 93 和 30。用这种反馈选策略并没有在验收阶段增加证据计数。分数上升的具体机制仍待验证。',
        '两条固定路线共同做对 68 题，各有另外 4 题做对，108 题两条路线都错。即使事先知道每题哪条路是对的，两组既有最终答案合起来也只能覆盖 76 题。按“是否缺少整步正文”决定路由的四种固定搭配，上限是 73。这两个事后界限只用于确定研发方向。合作者的 79 对应另外一批历史请求，尚缺逐例对齐。',
        '这里实际执行了 366 条有效种子路径，逐一匹配 1,056 个既有 DeepSeek 请求和原始响应，同样的种子成本和模型用量均计入各版本。两个固定控制复原原来的所有逐题预测与评分。本次评测新增 API 请求为零。','',
        'Who&When　指向终局的解释图与局部责任竞争','',
        '新 Reader 用同一证据表分别审查两个匿名候选，引用其行动、当时可知的约束、实际使用该行动结果的步骤，以及带有失败结果的终局原句。另有错误仍会阻塞修复时需引用对应的另一项行动。最终裁决器重新审查两个候选，并把选择交给原系统的步骤、主体与引文登记程序。',
        '与原方法相比，这一版本同时改变候选表示、Reader 提问和裁决规则。原文窗口完全相同。候选先前的理由与备选的提议文字去掉，以减少先验身份提示。由原取证顺序仍可能推测候选角色。',
        f"10 项行为测试通过。184 条输入中保留 1 条无效种子，其余 183 条完整复用原提议。{s['actual_new_reader_requests']} 条进入比较，11 条没有备选，1 条提议无效。在这些比较上，回退分支与正向提交分支均可执行。{c['native_commitments']} 个机械构造的正向测试均通过原系统的登记检查。这些测试检验程序能否正常工作，新裁决器的模型准确率仍待实测。",'',
        'τ²　从空经验开始的连续学习与模块消融','',
        f"两组从各自的空经验开始，只有学习组会在每题结束后更新策略。暂停时，第 97 题的原生评分和 10 条新模型回执已完成，本地经验记录只写了前 {r['partial_checkpoint_prefix_bytes']:,} 字节。重新执行全部 38 条历史回复，取得相同评分和经验前缀后补全了这对结果。全部 97 对、194 条路径及两组自身经验链均已核验，第 97 题恢复过程中新增调用为零。",
        f"学习组剩余 17 题均能使用原指定的响应完成。全程 114/114，逻辑调用 {x['summary']['full_learning']['logical_calls']:,} 次，逻辑 tokens {x['summary']['full_learning']['logical_tokens']:,}，策略实际更新 {x['summary']['full_learning']['policy_updates']} 次。相同 114 题的原合作源码为 {old['arms']['full_learning']['solved']}/114，配对 1 胜 0 负 113 平。响应有共享，单个净胜例限制了对稳定性的判断。",
        '关闭学习组 97/97。第 98 题复用 22 条原回复后，所需的下一条模型请求与已存轨迹分歧，尚缺 17 条完整控制结果。因此已配对的 97 题上两组成功率持平，连续全量的学习收益仍未知。合作者转述的 95/95 尚缺对应名单与协议。','',
        '工程修正的独立消融。五组各 114 题，从同一批原始题前状态出发。']
    names={'full':'完整组','no_permission_facts':'移除逐项权限事实','no_unanswered_followup':'移除未回答追问','no_progress_guard':'移除重复检查抑制','no_permission_action':'移除必要权限行动'}
    for key,g in a['variants'].items():
        lines.append(f"{names[key]}    预算内成功 {g['completed_successes']}/114    获得原生评分 {g['native_scored']} 条    预算耗尽 {g['cap_failures']} 条    逻辑 tokens {g['logical_tokens']:,}")
    lines += ['','两项权限修正影响同一题，各自移除都损失 1 条。移除重复检查抑制导致两题耗尽模拟用户的 60 次预算，两个最终原生分数保留为空。未回答追问的移除保持 114 成功，仅多消耗 121,406 个逻辑 token。真实评测了 16 个变化的版本与案例组合，新增 354 次调用。全部 570 条路径或预算停止均通过重放。','',
        'TRAIL-GAIA 与数据来源','',
        f"定位与类别联合指标越高越好。在 117 条轨迹上，本地候选为 {100*t['scores']['full']['location_category_joint']:.5f}%，相同输入的合作源码复现为 {100*t['scores']['frozen_full']['location_category_joint']:.5f}%，1 条改善、116 条持平。论文报告 22.33%，历史逐例账本未共享。此次没有再调用模型评测 TRAIL。",
        f"自上次提交以来，τ² 消融和连续实验共取得 {a['new_calls']+l['summary']['new_calls']} 条真实 API 回执，已知用量 {a['new_tokens']+l['summary']['new_tokens']:,} tokens，未知请求 0。11 月 18 日的恢复、路由研究、裁决预检和剩余学习组重放新增 API 调用均为 0。人民币实扣金额以服务商账单为准，目前没有该账单。",'',
        '复核顺序。先看 WHO_ROUTING_CEILING_20261118.json 和 evidence/who_routing/SCORES.json，再看 evidence/chronological_extension/RESULT.json 与 evidence/ablation/OFFLINE_AUDIT.json。逐题路由在读取该题的模型回答前封存。评分入口为 reports/score_who_evidence_routing_20261118.py，它确保加载已冻结的正确模块。',
        '下一步需要新的主体或步骤判断才能突破 76 的既有答案上界。优先测新 Reader 与裁决器，在相同证据和预算下分别移除解释图、局部竞争，记录每题首次变化，同时补齐 τ² 控制组。']
    CHINESE.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    state=dict(status='audited_development_results',goal_active=True,no_live_job=True,live_handles=[],
        as_of='2026-11-18',main_checked=MAIN,pr=PR,previous_published=base['sha'],root=str(ROOT),
        who=dict(run=str(WHO.relative_to(ROOT)),compact=72,routing=73,always_expanded=72,learning_removed=71,
            train_n=48,evaluation_n=136,evaluation_learned=57,evaluation_removal=55,heldout_wins=4,heldout_losses=2,
            reported_external=79,external_raw_aligned=False,fixed_two_route_union_upper_bound=76,
            shared_responses=True,new_api_calls=0,score_sha256=sha(WHO/'SCORES.json'),symmetric_model_score=None,
            symmetric_preflight=str(SYM.relative_to(ROOT)),planned_changed_cases=171),
        tau2=dict(original_full=113,full_own_state=114,full_own_state_n=114,frozen_own_state=97,frozen_own_state_n=97,
            matched_pairs=97,remaining_frozen=17,conditional_ablation={k:v['completed_successes'] for k,v in a['variants'].items()},
            cap_stops_without_native_ALL=2,recovery=str(REC.relative_to(ROOT)),extension=str(EXT.relative_to(ROOT)),
            original_paired_run=str(LIVE.relative_to(ROOT)),extension_result_sha256=sha(EXT/'RESULT.json'),
            first_missing_control_request=x['stopped']['frozen_learning'],reported95_aligned=False),
        trail=dict(n=117,local_joint=t['scores']['full']['location_category_joint'],reproduced_source_joint=t['scores']['frozen_full']['location_category_joint'],reported_paper_percent=22.33),
        accounting=dict(since_previous_commit_calls=a['new_calls']+l['summary']['new_calls'],since_previous_commit_tokens=a['new_tokens']+l['summary']['new_tokens'],this_resumed_turn_calls=0,unknown=0,actual_cost_cny=None),
        next_who='Evaluate the frozen anonymous pair Reader and Judger with real responses. Equal-budget independent graph and local competition removals, richer RSI, additional stable comparisons remain.',
        next_tau2='Retain the114 completed chronological full paths and verified97 pairs. Continue the never-dispatched control request from case index97 under the governing live-evaluation authorization; do not resample completed full arms.',
        publication=dict(base_commit=base['sha'],branch=BRANCH,pr=PR))
    save(NEXT,state)
    files=[CHINESE,NEXT,Path(__file__),REPORT/'WHO_ROUTING_CEILING_20261118.json',REPORT/'audit_who_routing_ceiling_20261118.py',
        REPORT/'score_who_evidence_routing_20261118.py',REPORT/'verify_who_decisive_native_commit_20261118.py',REPORT/'WHO_DECISIVE_NATIVE_COMMIT_FIXTURES_20261118.json',
        REPORT/'diagnose_who_handoff_bindings_20261117.py',REPORT/'WHO_HANDOFF_BINDING_DIAGNOSIS_20261117.json',REPORT/'WHO_对称决定性修正假设_20261117.txt',
        REPORT/'TAU2_ABLATION_CAP_AUDITOR_PREFLIGHT_20261117.json']
    for name in ('who_decisive_pair_20261118','who_evidence_routing_20261118','tau2_chronological_recovery_20261118','tau2_chronological_offline_extension_20261118',
            'tau2_independent_ablation_20261117','tau2_independent_ablation_live_20261117','tau2_chronological_20261117'):
        files.extend((ROOT/'src'/name).glob('*.py'))
    mapping={f.relative_to(ROOT).as_posix():f for f in files}
    for stem,folder,names_json in (
        ('who_routing',WHO,('PROTOCOL','PROTOCOL_FROZEN','PUBLIC_COHORT','TRAINED_POLICY','PREDICTIONS','PREDICTIONS_FROZEN','SCORES','DONE')),
        ('symmetric_preflight',SYM,('PROTOCOL','ROWS','RESULT')),
        ('ablation_probe',PROBE,('PROTOCOL','PROTOCOL_FROZEN','RESULT')),
        ('ablation',ABL,('PROTOCOL','PROTOCOL_FROZEN','PREFLIGHT/RESULT','COMPLETED','SUMMARY','OFFLINE_AUDIT','STUDY_FROZEN')),
        ('chronological_pairs',LIVE,('PROTOCOL','PROTOCOL_FROZEN','PREFLIGHT/RESULT','PAIRS','SUMMARY','AUDIT_097','BATCH_013_DONE')),
        ('chronological_recovery',REC,('BEFORE','RESULT')),
        ('chronological_extension',EXT,('PROTOCOL','PROTOCOL_FROZEN','RESULT','DONE'))):
        for item in names_json:
            mapping['evidence/'+stem+'/'+item+'.json']=folder/(item+'.json')
    for case in a['variants']['no_progress_guard']['losses_vs_full']:
        mapping['evidence/ablation/cap_'+case+'.json']=ABL/'no_progress_guard'/case/'CAPPED_REPLAY_AUDIT.json'
    updates={PREFIX+k:f.read_text(encoding='utf-8-sig') for k,f in mapping.items()}
    updates[PREFIX+'NEXT_EXPERIMENT.json']=NEXT.read_text(encoding='utf-8')
    intro='Who&When 在 184 条公开轨迹上由 72 提高到 73。用 48 条训练路由后，其余 136 条上的联合正确是 57 对 55，4 胜 2 负。两种既有答案的逐题并集为 76，低于合作者报告的 79。新的对称责任裁决已通过全部 171 个可比较案例的输入与提交路径检查，模型分数待测。\n\nτ² 完整学习组从空经验开始按顺序通过 114/114，原合作源码为 113/114。两版共享精确匹配的历史模型回复。关闭学习组已核验 97/97，剩 17 条。五组工程消融的成功数分别为 114、113、114、112、113。TRAIL-GAIA 沿用 22.38996%。\n\n'
    updates[PREFIX+'LATEST_STATUS.zh-CN.txt']=intro+'完整报告见 reports/CERI_三数据集研究进展_20261118.txt。接续状态见 NEXT_EXPERIMENT.json。\n'
    body=intro+f"[中文报告](https://github.com/Neotheonevd/corex-rsi/blob/{BRANCH}/{PREFIX}reports/CERI_三数据集研究进展_20261118.txt) · [Who&When 逐例评分](https://github.com/Neotheonevd/corex-rsi/blob/{BRANCH}/{PREFIX}evidence/who_routing/SCORES.json)\n"
    stage('PR_BODY.txt').write_text(body,encoding='utf-8')
    sys.path.insert(0,str(ROOT/'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key=dotenv_values(r'F:\projects\asi\corex-rsi\.env',encoding='utf-8-sig').get('DEEPSEEK_API_KEY')
    assert key and all(key not in value for value in [*updates.values(),body])
    assert all(not any(tag in k for tag in ('/network/','WIRE_RESPONSE_','/PUBLIC.json','/REQUEST.json','/.env')) for k in updates)
    parent_expected=load(STAGE/'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']
    assert len(parent_expected)==449
    entries=[dict(path=k,mode='100644',type='blob',content=v) for k,v in sorted(updates.items())]
    expected={x['path']:x for x in parent_expected}
    expected.update({x['path']:x for x in entries})
    save(stage('TREE_PAYLOAD.json'),dict(base_tree=base['tree']['sha'],tree=entries))
    save(stage('EXPECTED_TREE.json'),dict(tree=list(expected.values())))
    save(stage('PACKAGE.json'),dict(parent=base['sha'],updated_files=len(entries),all_expected_files=len(expected),credential_scan=True))
    print(json.dumps(load(stage('PACKAGE.json'))))


def verify_upload():
    commit=load(stage('COMMIT.json'));tree=load(stage('REMOTE_TREE.json'));pr=load(stage('PR_SNAPSHOT.json'))
    assert [p['sha'] for p in commit['parents']]==[load(PARENT)['sha']]
    assert tree['sha']==commit['tree']['sha'] and not tree['truncated']
    assert pr['isDraft'] and pr['state']=='OPEN' and pr['headRefOid']==commit['sha']
    assert pr['headRefName']==BRANCH and pr['baseRefName']=='main' and pr['url']==PR
    expected=load(stage('EXPECTED_TREE.json'))['tree']
    actual={v['path']:v for v in tree['tree'] if v['type']=='blob' and v['path'].startswith(PREFIX)}
    assert set(actual)=={e['path'] for e in expected}
    files={}
    for e in expected:
        b=e['content'].encode('utf-8')
        h=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        assert actual[e['path']]['sha']==h and actual[e['path']]['mode']=='100644',e['path']
        files[e['path']]=h
    proof=dict(passed=True,commit=commit['sha'],tree=tree['sha'],verified_files=len(files),pr=PR,files=files)
    save(stage('UPLOAD_VERIFIED.json'),proof)
    (STAGE/'TRAIL_FINAL_TREE_PAYLOAD_20261116.json').write_bytes(stage('EXPECTED_TREE.json').read_bytes())
    state=load(NEXT)
    state['publication'].update(commit=commit['sha'],verified_files=len(files),verified_by=stage('UPLOAD_VERIFIED.json').relative_to(ROOT).as_posix())
    save(NEXT,state)
    pointer=dict(status='superseded_by_20261118_verified_update',goal_active=True,no_live_job=True,live_handles=[],
                 active_state=NEXT.relative_to(ROOT).as_posix(),publication=state['publication'])
    for path in (REPORT/'LIVE_RESEARCH_PROGRESS9_20261117.json',REPORT/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'):
        prior=load(path)
        prior.update(pointer)
        if 'terminal_sessions_do_not_restart' in prior:
            prior['terminal_sessions_do_not_restart']=sorted(set(prior['terminal_sessions_do_not_restart']+[62221,83201,21306,6860,88964,44082,88585,46424,90652]))
        save(path,prior)
    objective=ROOT/'OBJECTIVE.md'
    text=objective.read_text(encoding='utf-8')
    if commit['sha'] not in text:
        text+=f"\n\n2026-11-18。Who&When 学习路由73/184，原固定72，合作历史79。48条校准、136条验收57对55，4胜2负，逻辑tokens增加7.60%。现有两路线逐题可选并集最多76，108条均错，需要改变提议或裁决。新对称裁决171条真实输入预检，10行为测试，171个机械正向路径可提交，模型准确率待测。τ²条件工程消融114/113/114/112/113，570路径通过。恢复暂停时已完成评测的第97对，0重发；97对两组均成功、194路径全部重放。完整学习组沿自身状态、以相同已存响应完成剩余17，最终114/114，原合作源码113/114，1胜0负；关闭学习组97/97，17尚缺。TRAIL仍22.389958%。本次恢复后的新增API请求0，上次提交以来共622条真实回执、4,263,306 tokens。草稿PR#1已核验commit {commit['sha']}，{len(files)}个远端研究文件。长期目标保持active，下一步见reports/NEXT_RESEARCH_TASK_ACTIVE_20261118.json。\n"
        objective.write_text(text,encoding='utf-8')
    print(json.dumps({k:v for k,v in proof.items() if k!='files'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','verify-upload'))
    {'prepare':prepare,'verify-upload':verify_upload}[parser.parse_args().phase]()
